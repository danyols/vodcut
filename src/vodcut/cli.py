"""Command-line entry point: ``vodcut <command>``."""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv

from vodcut import __version__, doctor
from vodcut.config import ScoringConfig, load_scoring_config
from vodcut.eval.ground_truth import merge_moments, usable_clips
from vodcut.eval.harness import MIN_USABLE_CLIPS
from vodcut.eval.helix import HelixClient, HelixError, Progress
from vodcut.eval.report import (
    append_to_eval_md,
    check_eval_md,
    git_state,
    render_run,
    render_sweep,
    run_record,
    sweep_record,
    write_run,
)
from vodcut.eval.run import (
    VodInputs,
    check_duration,
    check_heights,
    check_request,
    check_split,
    evaluate_inputs,
    prepare_vod,
    sweep_inputs,
)
from vodcut.eval.snapshot import take_snapshot, write_snapshot
from vodcut.eval.sweep import parse_lags
from vodcut.ingest import media
from vodcut.ingest.chat import load_chat
from vodcut.ingest.download import (
    DownloadError,
    download_chat,
    download_video,
    parse_video_id,
    vod_lock,
    vod_paths,
)
from vodcut.ingest.media import MediaError
from vodcut.pipeline import check_weights, score_vod
from vodcut.scorers.registry import DEFAULT_SCORERS
from vodcut.timing import StageTiming, stage

DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"

app = typer.Typer(help="GPU-accelerated highlight clipper for Twitch VODs.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """GPU-accelerated highlight clipper for Twitch VODs."""
    # Load .env from the working directory (or a parent) before any subcommand reads its
    # options. Real environment variables win over the file.
    load_dotenv(find_dotenv(usecwd=True))
    # Redirected output uses a legacy code page on Windows, which cannot encode every label.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")


@app.command()
def version() -> None:
    """Print the vodcut version."""
    typer.echo(__version__)


@app.command("doctor")
def doctor_command(
    deep: bool = typer.Option(
        False, "--deep", help="Also load the tiny whisper model on the GPU and run one inference."
    ),
    redis_url: str = typer.Option(
        DEFAULT_REDIS_URL,
        envvar="REDIS_URL",
        # The URL can contain a password, so never echo the resolved value in --help.
        show_default=False,
        show_envvar=True,
        help=f"Redis to check. Defaults to {DEFAULT_REDIS_URL}.",
    ),
) -> None:
    """Check this machine and print exactly what to install for anything missing."""
    results = doctor.run_all(redis_url=redis_url, deep=deep)
    typer.echo(doctor.render_report(results))
    raise typer.Exit(doctor.exit_code(results))


@app.command("score")
def score_command(
    video: Path = typer.Argument(..., help="Local video file to score."),
    chat: Path | None = typer.Option(
        None, "--chat", help="Chat log JSON (TwitchDownloader or simple format)."
    ),
    config: Path | None = typer.Option(None, "--config", help="TOML file with a [scoring] table."),
    top_k: int | None = typer.Option(
        None, "--top-k", min=1, help="Clips to return. Default: clips_per_hour scaled to the VOD length."
    ),
) -> None:
    """Score a local video (plus optional chat) and print the ranked clips as JSON."""
    try:
        cfg = load_scoring_config(config)
        messages = load_chat(chat) if chat is not None else None
        result = score_vod(video, messages, cfg, top_k=top_k)
    except (MediaError, ValueError, OSError) as exc:
        # Expected failures (bad path, bad file, bad config) get one clear line, not a traceback.
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    payload = {
        "video": str(video),
        "duration_s": result.duration_s,
        "signals": [signal.name for signal in result.signals],
        "clips": [
            {"rank": rank, "start_s": w.start_s, "end_s": w.end_s, "score": round(w.score, 4)}
            for rank, w in enumerate(result.windows, start=1)
        ],
        "timings": [{"stage": t.name, "seconds": round(t.seconds, 4)} for t in result.timings],
    }
    typer.echo(json.dumps(payload, indent=2))


DATA_DIR_OPTION = typer.Option(Path("data"), "--data-dir", help="Where VODs, snapshots and runs are kept.")


OLD_VOD_DAYS = 60  # snapshot warns past this: one or more requests per day of age


class Split(StrEnum):
    dev = "dev"
    test = "test"


@app.command("download")
def download_command(
    vod: str = typer.Argument(..., help="Twitch VOD ID or URL."),
    max_height: int | None = typer.Option(
        None, "--max-height", min=1, help="Cap the resolution, e.g. 480: enough for scoring, far smaller."
    ),
    chat: bool = typer.Option(True, "--chat/--no-chat", help="Also download the chat replay."),
    data_dir: Path = DATA_DIR_OPTION,
) -> None:
    """Download a VOD and its chat replay into data/vods/<id>/. Finished files are kept."""
    timings: list[StageTiming] = []
    try:
        video_id = parse_video_id(vod)
        paths = vod_paths(data_dir, video_id)
        with vod_lock(paths.video.parent):
            # Chat first: it is small, and a missing tool shows up before a multi-GB download.
            if chat:
                with stage("download_chat", sink=timings):
                    fresh = download_chat(video_id, paths.chat)
                if not fresh:
                    typer.echo(f"already downloaded: {paths.chat}", err=True)
            with stage("download_video", sink=timings):
                fresh = download_video(video_id, paths.video, max_height)
            if not fresh:
                typer.echo(f"already downloaded: {paths.video} (delete it to change resolution)", err=True)
    except (DownloadError, MediaError, ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    payload = {
        "video_id": video_id,
        "video": str(paths.video),
        "chat": str(paths.chat) if paths.chat.exists() else None,
        "timings": [{"stage": t.name, "seconds": round(t.seconds, 4)} for t in timings],
    }
    typer.echo(json.dumps(payload, indent=2))


def _helix_from_env() -> HelixClient:
    client_id = os.environ.get("TWITCH_CLIENT_ID", "").strip()
    client_secret = os.environ.get("TWITCH_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError("set TWITCH_CLIENT_ID and TWITCH_CLIENT_SECRET in .env (see .env.example)")
    return HelixClient(client_id, client_secret)


def snapshot_progress(video_id: str, interactive: bool) -> Progress:
    """Progress on stderr, plus a warning up front if the sweep will be a long one.

    Clips are fetched one day at a time from the VOD's start until now, so the time taken
    depends on the VOD's age, not its length. ``interactive``: stderr is a terminal, where
    one line can be rewritten in place.
    """

    def show(done: int, total: int, clips: int) -> None:
        if done == 0 and total > OLD_VOD_DAYS:
            typer.echo(
                f"warning: VOD {video_id} is {total} days old. Its clips are fetched one day at a time, "
                "so this can take a long time. Press Ctrl+C to stop and check the VOD number.",
                err=True,
            )
        if interactive:
            line = f"\rVOD {video_id}: day {done} of {total}, {clips} clips found"
            typer.echo(line, err=True, nl=done == total)

    return show


@app.command("snapshot")
def snapshot_command(
    vods: list[str] = typer.Argument(..., help="Twitch VOD IDs or URLs."),
    data_dir: Path = DATA_DIR_OPTION,
) -> None:
    """Save each VOD's viewer clips from Twitch as ground truth, and say if there are enough."""
    try:
        video_ids = [parse_video_id(vod) for vod in vods]
        helix = _helix_from_env()
        for video_id in video_ids:
            with stage("snapshot"):
                snapshot = take_snapshot(
                    helix, video_id, datetime.now(UTC), snapshot_progress(video_id, sys.stderr.isatty())
                )
            path = write_snapshot(snapshot, data_dir / "helix")
            clips, dropped = usable_clips(snapshot.clips, video_id)
            summary = {
                "video_id": video_id,
                "snapshot": str(path),
                "duration_s": snapshot.video.duration_s,
                "usable_clips": len(clips),
                "moments": len(merge_moments(clips)),
                "dropped": dropped,
                "eligible": len(clips) >= MIN_USABLE_CLIPS,
            }
            typer.echo(json.dumps(summary))  # one line per VOD, as each one is saved
    except (HelixError, ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _prepare_eval(
    vods: list[str], cfg: ScoringConfig, split: Split, use_chat: bool, data_dir: Path, eval_md: Path
) -> list[VodInputs]:
    """Every check that can fail without decoding, for every VOD, before any work starts."""
    video_ids = [parse_video_id(vod) for vod in vods]
    if len(set(video_ids)) != len(video_ids):
        raise ValueError("the same VOD is listed twice")
    check_weights(DEFAULT_SCORERS, cfg)
    check_eval_md(eval_md)
    check_split(data_dir / "eval", video_ids, split.value)
    prepared = [prepare_vod(data_dir, video_id, use_chat) for video_id in video_ids]
    heights: dict[str, int | None] = {}
    for inputs in prepared:
        info = media.probe(inputs.video)
        check_duration(inputs.video_id, info.duration_s, inputs.twitch_duration_s)
        check_request(inputs.video_id, info.duration_s, cfg)
        heights[inputs.video_id] = info.height
    check_heights(heights)
    return prepared


@app.command("eval")
def eval_command(
    vods: list[str] = typer.Argument(..., help="VOD IDs already fetched with `download` and `snapshot`."),
    label: str = typer.Option(..., "--label", help="What this run is, e.g. 'real NMS'. Shown in EVAL.md."),
    split: Split = typer.Option(..., "--split", help="dev: used for tuning. test: held out."),
    config: Path | None = typer.Option(None, "--config", help="TOML file with a [scoring] table."),
    chat: bool = typer.Option(True, "--chat/--no-chat", help="Use the chat signals."),
    data_dir: Path = DATA_DIR_OPTION,
    eval_md: Path = typer.Option(Path("EVAL.md"), "--eval-md", help="Report to append the results to."),
) -> None:
    """Compare vodcut's clips with viewers' clips; record the run and append it to EVAL.md."""
    try:
        cfg = load_scoring_config(config)
        prepared = _prepare_eval(vods, cfg, split, chat, data_dir, eval_md)
        # Read before scoring: the code that runs is the code as it is now, not at the end.
        sha, dirty = git_state(Path(__file__).parent)

        results = []
        for inputs in prepared:
            typer.echo(f"evaluating VOD {inputs.video_id}", err=True)
            with stage("eval_vod"):
                results.append(evaluate_inputs(inputs, cfg))
        record = run_record(
            [result for result, _ in results],
            cfg,
            git_sha=sha,
            git_dirty=dirty,
            timestamp=f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
            label=label,
            split=split.value,
            inputs=[entry for _, entry in results],
        )
        path = write_run(record, data_dir / "eval")
        section = render_run(record)
        append_to_eval_md(eval_md, section)
    except (MediaError, ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(section)
    typer.echo(f"run record: {path}", err=True)


@app.command("sweep-lag")
def sweep_lag_command(
    vods: list[str] = typer.Argument(..., help="Dev VOD IDs. Never sweep on held-out VODs."),
    label: str = typer.Option("chat lag sweep", "--label", help="Shown in EVAL.md."),
    lags: str = typer.Option("0,5,10,15,20,25,30,35,40", "--lags", help="Chat lags to try, in seconds."),
    config: Path | None = typer.Option(None, "--config", help="TOML file with a [scoring] table."),
    data_dir: Path = DATA_DIR_OPTION,
    eval_md: Path = typer.Option(Path("EVAL.md"), "--eval-md", help="Report to append the results to."),
) -> None:
    """Try several chat lags on the dev VODs; record the sweep and append it to EVAL.md."""
    try:
        lag_values = parse_lags(lags)
        cfg = load_scoring_config(config)
        prepared = _prepare_eval(vods, cfg, Split.dev, True, data_dir, eval_md)
        sha, dirty = git_state(Path(__file__).parent)

        results = []
        for inputs in prepared:
            typer.echo(f"sweeping VOD {inputs.video_id}", err=True)
            with stage("sweep_vod"):
                results.append(sweep_inputs(inputs, cfg, lag_values))
        record = sweep_record(
            [result for result, _ in results],
            cfg,
            git_sha=sha,
            git_dirty=dirty,
            timestamp=f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
            label=label,
            inputs=[entry for _, entry in results],
        )
        path = write_run(record, data_dir / "eval", kind="sweep")
        section = render_sweep(record)
        append_to_eval_md(eval_md, section)
    except (MediaError, ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(section)
    typer.echo(f"run record: {path}", err=True)
