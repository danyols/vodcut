"""Command-line entry point: ``vodcut <command>``."""

from __future__ import annotations

import typer
from dotenv import find_dotenv, load_dotenv

from vodcut import __version__, doctor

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
