"""Command-line entry point: ``vodcut <command>``."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv

from vodcut import __version__, doctor
from vodcut.config import load_scoring_config
from vodcut.ingest.chat import load_chat
from vodcut.ingest.media import MediaError
from vodcut.pipeline import score_vod

DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"

app = typer.Typer(help="GPU-accelerated highlight clipper for Twitch VODs.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """GPU-accelerated highlight clipper for Twitch VODs."""
    # Load .env from the working directory (or a parent) before any subcommand reads its
    # options. Real environment variables win over the file.
    load_dotenv(find_dotenv(usecwd=True))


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
