"""Command-line entry point: ``vodcut <command>``."""

from __future__ import annotations

import io
import json
import logging
import os
import socket
import sys
import tempfile
import threading
import webbrowser
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import redis
import typer
from dotenv import find_dotenv, load_dotenv

from vodcut import __version__, doctor
from vodcut.api.jobs import Lane
from vodcut.api.queue import JobQueue
from vodcut.bench.cases import make_cases, sample_command, shift_chat
from vodcut.bench.measure import measure_all
from vodcut.bench.report import bench_record, environment, render_bench
from vodcut.config import RenderConfig, ScoringConfig, load_render_config, load_scoring_config
from vodcut.core import Window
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
from vodcut.ingest.chat import load_chat, load_streamer
from vodcut.ingest.download import (
    DownloadError,
    VodBusyError,
    download_chat,
    download_video,
    parse_video_id,
    stream_url,
    vod_lock,
    vod_paths,
)
from vodcut.ingest.media import MediaError
from vodcut.names import load_all, merge_names, save_names, saved_names, split_names
from vodcut.pipeline import check_weights, score_vod
from vodcut.render.asr import AsrError, load_transcriber
from vodcut.render.render import (
    add_names,
    choose_encoder,
    clip_name,
    data_dir_of,
    parse_box,
    parse_span,
    parse_time,
    render_clip,
    vod_id_of,
)
from vodcut.render.select import choose_windows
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


DATA_DIR_OPTION = typer.Option(
    Path("data"),
    "--data-dir",
    envvar="VODCUT_DATA_DIR",
    show_envvar=False,
    help="Where VODs, clips and runs are kept. Can be set for good with VODCUT_DATA_DIR in .env.",
)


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


@app.command("bench")
def bench_command(
    video: Path = typer.Argument(..., help="A VOD saved by `download`; its chat.json is used too."),
    label: str = typer.Option(..., "--label", help="What this run is. Shown in BENCHMARKS.md."),
    start: str = typer.Option("1:00:00", "--start", help="Where in the VOD the sample starts."),
    minutes: float = typer.Option(10.0, "--minutes", min=1, help="Length of the sample."),
    config: Path | None = typer.Option(None, "--config", help="TOML file with [scoring] and [render]."),
    data_dir: Path = DATA_DIR_OPTION,
    bench_md: Path = typer.Option(Path("BENCHMARKS.md"), "--bench-md", help="Report to append to."),
) -> None:
    """Time each stage on a piece of a VOD; record the run and append it to BENCHMARKS.md."""
    try:
        check_eval_md(bench_md)
        keep_models_in(data_dir)
        scoring, rendering = load_scoring_config(config), load_render_config(config)
        start_s, vod = parse_time(start), vod_id_of(video)
        if start_s + minutes * 60 > media.probe_duration(video):
            raise ValueError(f"{minutes:g} minutes from {start} is past the end of the video")
        chat_log = video.with_name("chat.json")
        chat = load_chat(chat_log) if chat_log.is_file() else []
        sha, dirty = git_state(Path(__file__).parent)
        folder = data_dir / "bench"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder, prefix=".run-") as name:
            work = Path(name).resolve()
            sample = work / "sample.mp4"
            media.run_in(work, sample_command(video.resolve(), start_s, minutes * 60, sample))
            info = media.probe(sample)
            heard = shift_chat(chat, start_s, info.duration_s)
            cases = make_cases(sample, heard, work, scoring, rendering)
            results = measure_all(cases, lambda c: typer.echo(f"measuring {c.stage}: {c.variant}", err=True))
        record = bench_record(
            results,
            environment(),
            {
                "vod": vod,
                "start_s": start_s,
                "length_s": info.duration_s,
                "height": info.height,
                "chat_messages": len(heard),
            },
            scoring,
            rendering,
            sha,
            dirty,
            f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
            label,
        )
        path = write_run(record, folder, kind="bench")
        section = render_bench(record)
        append_to_eval_md(bench_md, section)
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


def keep_models_in(data_dir: Path) -> None:
    """Download speech models (1.6 GB) to the data folder, unless the user has chosen another place."""
    if "HF_HOME" not in os.environ:
        os.environ.setdefault("HF_HUB_CACHE", str(data_dir.resolve() / "models"))


@app.command("render")
def render_command_(
    video: Path = typer.Argument(..., help="Local video file, e.g. data/vods/<id>/video.mp4."),
    chat: Path | None = typer.Option(None, "--chat", help="Chat log JSON, used to pick the clips."),
    at: list[str] = typer.Option(
        [], "--at", help="Render this stretch, e.g. 1:30-2:00, and skip scoring. Repeatable."
    ),
    top_k: int | None = typer.Option(None, "--top-k", min=1, help="How many of the best clips to render."),
    out: Path | None = typer.Option(None, "--out", help="Output folder. Default: clips/ beside the video."),
    facecam: str | None = typer.Option(
        None, "--facecam", help="left,top,width,height as fractions: puts the facecam above the gameplay."
    ),
    hq: bool = typer.Option(
        False, "--hq", help="Take the picture from Twitch in full quality, only for the clips rendered."
    ),
    names: str = typer.Option(
        "", "--names", help='More names to spell right, e.g. "Marlon, Jason". See `vodcut names`.'
    ),
    captions: bool = typer.Option(True, "--captions/--no-captions", help="Burn in captions."),
    caption_style: str | None = typer.Option(None, "--caption-style", help="plain, highlight or big."),
    encoder: str | None = typer.Option(None, "--encoder", help="auto, h264_nvenc or libx264."),
    config: Path | None = typer.Option(None, "--config", help="TOML file with [scoring] and [render]."),
) -> None:
    """Find a video's best clips and render them as captioned vertical videos."""
    timings: list[StageTiming] = []
    clips: list[dict[str, object]] = []
    skipped: list[Window] = []
    try:
        cfg = load_render_config(config)
        changes: dict[str, object] = {}
        if facecam is not None:
            changes["facecam"] = parse_box(facecam)
        if encoder is not None:
            changes["encoder"] = encoder
        if caption_style is not None:
            changes["caption_style"] = caption_style
        cfg = RenderConfig(**{**cfg.model_dump(), **changes})
        spans = [parse_span(text) for text in at]
        info = media.probe(video)
        if not info.has_video:
            raise ValueError(f"{video} has no picture to render")
        if captions and not info.has_audio:
            typer.echo("the video has no sound, so there will be no captions", err=True)
            captions = False
        duration_s = info.duration_s
        picture_url = None
        if hq:
            with stage("stream_url", sink=timings):
                picture_url = stream_url(vod_id_of(video))
        late = [text for text, (_, end_s) in zip(at, spans, strict=True) if end_s > duration_s]
        if late:
            raise ValueError(f"{', '.join(late)} ends after the video does ({duration_s:.0f}s)")
        if not spans:
            messages = load_chat(chat) if chat is not None else None
            scoring = load_scoring_config(config)
            windows, skipped = choose_windows(video, messages, scoring, cfg, top_k, timings)
            for window in skipped:
                typer.echo(f"skipping {window.start_s:.0f}s: the picture is mostly dark", err=True)
            spans = [(window.start_s, window.end_s) for window in windows]

        folder = out if out is not None else video.parent / "clips"
        chosen = choose_encoder(cfg.encoder)
        transcribe = None
        if captions and spans:
            with stage("load_asr", sink=timings):
                data_dir = data_dir_of(video)
                if data_dir is not None:
                    keep_models_in(data_dir)
                chat_log = chat if chat is not None else video.with_name("chat.json")
                saved = saved_names(data_dir, load_streamer(chat_log)) if data_dir is not None else []
                hotwords = add_names(cfg.hotwords, ", ".join(merge_names(saved, split_names(names))))
                transcribe = load_transcriber(cfg.whisper_model, cfg.language, hotwords)
        for rank, (start_s, end_s) in enumerate(spans, start=1):
            typer.echo(f"rendering clip {rank} of {len(spans)}", err=True)
            target = folder / clip_name(rank, start_s)
            render_clip(video, start_s, end_s, target, cfg, chosen, transcribe, timings, picture_url)
            clips.append({"rank": rank, "start_s": start_s, "end_s": end_s, "file": str(target)})
    except (AsrError, DownloadError, MediaError, ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    payload = {
        "encoder": chosen,
        "clips": clips,
        "skipped_dark": [{"start_s": w.start_s, "end_s": w.end_s} for w in skipped],
        "timings": [{"stage": t.name, "seconds": round(t.seconds, 4)} for t in timings],
    }
    typer.echo(json.dumps(payload, indent=2))


@app.command("names")
def names_command(
    streamer: str | None = typer.Argument(None, help="Twitch name, e.g. jasontheween. Omit to list all."),
    names: str = typer.Argument("", help='Names to add, e.g. "Lacy, Chibu, CORE".'),
    remove: bool = typer.Option(False, "--remove", help="Take these names off the list instead."),
    data_dir: Path = DATA_DIR_OPTION,
) -> None:
    """Save the names a streamer's captions should spell right. Used for all of their VODs."""
    try:
        if streamer is not None and names:
            old, given = saved_names(data_dir, streamer), split_names(names)
            gone = {name.casefold() for name in given}
            new = [n for n in old if n.casefold() not in gone] if remove else merge_names(old, given)
            save_names(data_dir, streamer, new)
        everyone = load_all(data_dir)
    except (ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    shown = everyone if streamer is None else {streamer.casefold(): everyone.get(streamer.casefold(), [])}
    for name, saved in shown.items():
        typer.echo(f"{name}: {', '.join(saved) or '(no names yet)'}")


@app.command("frame")
def frame_command_(
    video: Path = typer.Argument(..., help="Local video file."),
    at: str = typer.Argument(..., help="When, e.g. 1:30 or 1:02:03."),
    out: Path = typer.Option(Path("frame.png"), "--out", help="Image to write."),
) -> None:
    """Save one frame with a ruler grid (tenths), for reading off a --facecam position."""
    try:
        at_s = parse_time(at)
        duration_s = media.probe_duration(video)
        if at_s >= duration_s:
            raise ValueError(f"{at} is past the end of the video (it ends at {duration_s:.0f}s)")
        media.save_frame(video, at_s, out)
    except (MediaError, ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(str(out))


REDIS_OPTION = typer.Option(
    DEFAULT_REDIS_URL,
    "--redis-url",
    envvar="REDIS_URL",
    show_envvar=False,
    show_default=False,
    help=f"Redis for the job queue. Defaults to {DEFAULT_REDIS_URL}.",
)


# Without a limit, a Redis that accepts the connection but never answers would hang the program
# silently. Must be longer than a worker's wait for a job (worker.CLAIM_WAIT_S).
REDIS_TIMEOUT_S = 10.0


def _job_queue(redis_url: str) -> JobQueue:
    """Connect, and find out now rather than at the first job if Redis is not there."""
    client = redis.Redis.from_url(
        redis_url, decode_responses=True, socket_connect_timeout=2, socket_timeout=REDIS_TIMEOUT_S
    )
    try:
        client.ping()
    except redis.RedisError as exc:
        typer.echo(f"error: Redis is not reachable ({exc}). Start it: docker compose up -d redis", err=True)
        raise typer.Exit(1) from exc
    return JobQueue(client)


@app.command("app")
def app_command(
    port: int = typer.Option(8000, "--port", min=1, max=65535),
    data_dir: Path = DATA_DIR_OPTION,
    config: Path | None = typer.Option(None, "--config", help="TOML file with [scoring] and [render]."),
    browser: bool = typer.Option(True, "--browser/--no-browser", help="Open the page."),
) -> None:
    """Open a page in the browser for making clips. Needs nothing else: no Docker, no Redis."""
    from vodcut.api.local import LocalJobs, run_local
    from vodcut.api.stages import Stages

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # On Windows asyncio logs a traceback whenever a browser drops a connection, as video players do.
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)
    url = f"http://127.0.0.1:{port}"
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            typer.echo(f"error: {url} is already in use. Is vodcut open in another terminal?", err=True)
            raise typer.Exit(1)
    try:
        stages = Stages(data_dir, load_scoring_config(config), load_render_config(config), 480)
        keep_models_in(data_dir)
        with vod_lock(data_dir / "jobs"):  # two of them would do the same jobs
            jobs = LocalJobs(data_dir, stages.run_all)
            typer.echo(f"vodcut is at {url}\nVODs and clips are kept in {data_dir.resolve()}")
            typer.echo("Ctrl+C closes it.")
            if browser:
                threading.Timer(1.5, webbrowser.open, [url]).start()
            run_local(jobs, data_dir, port)
    except VodBusyError as exc:
        typer.echo(f"error: vodcut is already open with the data folder {data_dir}", err=True)
        raise typer.Exit(1) from exc
    except (ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command("serve")
def serve_command(
    port: int = typer.Option(8000, "--port", min=1, max=65535),
    data_dir: Path = DATA_DIR_OPTION,
    redis_url: str = REDIS_OPTION,
) -> None:
    """Run the web API, on this PC only. The jobs themselves need workers: `vodcut worker`."""
    import uvicorn

    from vodcut.api.app import create_app

    queue = _job_queue(redis_url)
    typer.echo(f"try it in a browser: http://127.0.0.1:{port}/docs", err=True)
    uvicorn.run(create_app(queue, data_dir), host="127.0.0.1", port=port)


@app.command("worker")
def worker_command(
    lane: Lane = typer.Argument(..., help="cpu: download and score. gpu: captions and encoding."),
    data_dir: Path = DATA_DIR_OPTION,
    config: Path | None = typer.Option(None, "--config", help="TOML file with [scoring] and [render]."),
    max_height: int | None = typer.Option(
        480, "--max-height", min=1, help="Resolution to download. Use hq in the job for sharp clips."
    ),
    redis_url: str = REDIS_OPTION,
) -> None:
    """Do jobs from the queue until stopped with Ctrl+C. A job needs one worker of each kind."""
    from vodcut.api.stages import Stages
    from vodcut.api.worker import Worker

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    keep_models_in(data_dir)
    try:
        stages = Stages(data_dir, load_scoring_config(config), load_render_config(config), max_height)
    except (ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    try:
        Worker(_job_queue(redis_url), lane, stages.run).run()
    except KeyboardInterrupt:
        typer.echo("stopped", err=True)
