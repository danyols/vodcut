"""Environment checks behind ``vodcut doctor``.

Design: each check is a pure function of what it is told about the outside world. Running
a command, probing CTranslate2, and pinging Redis are passed in as arguments, so the
decision logic (what counts as OK / WARN / FAIL, and what fix to print) is unit-tested
without ffmpeg, a GPU, or Redis installed.

Status policy:
  FAIL  the pipeline cannot run at all (wrong Python, no ffmpeg, no Redis for the job system)
  WARN  the pipeline runs but degraded (no NVENC -> libx264, no CUDA -> CPU whisper)
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

NVIDIA_DRIVER_URL = "https://www.nvidia.com/Download/index.aspx"
TWITCH_DOWNLOADER_URL = "https://github.com/lay295/TwitchDownloader/releases"

# Return codes run_command invents for commands that never really ran.
RC_TIMEOUT = 124
RC_CANNOT_EXECUTE = 126


class Status(Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str
    fix: str | None = None


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


# Runs a command. Returns None when the executable does not exist.
Runner = Callable[[Sequence[str]], CommandResult | None]


def run_command(args: Sequence[str], timeout_s: float = 60.0) -> CommandResult | None:
    """The real Runner: no shell, captured output, bounded time, no stdin."""
    executable = shutil.which(args[0])
    if executable is None:
        return None
    try:
        proc = subprocess.run(
            # Run the resolved path, not the bare name. On Windows ``which`` also finds
            # .cmd/.bat shims, which CreateProcess cannot launch from a bare name.
            [executable, *args[1:]],
            capture_output=True,
            stdin=subprocess.DEVNULL,  # ffmpeg otherwise reads keystrokes from our console
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(RC_TIMEOUT, stdout="", stderr=f"timed out after {timeout_s:.0f}s")
    except OSError as exc:
        return CommandResult(RC_CANNOT_EXECUTE, stdout="", stderr=str(exc))
    return CommandResult(proc.returncode, proc.stdout, proc.stderr)


def _last_lines(text: str, count: int = 3) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-count:])


def _first_lines(text: str, count: int = 2) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[:count])


def _failure_reason(result: CommandResult) -> str:
    """Why a command failed, never empty."""
    return _last_lines(result.stderr or result.stdout) or f"exited {result.returncode}"


def _problem(tool: str, result: CommandResult | None) -> str | None:
    """None if the command ran cleanly. Otherwise says whether it is missing or broken.

    Those two need different fixes (install versus repair), so they must not be merged.
    """
    if result is None:
        return f"{tool} not found on PATH"
    if result.returncode != 0:
        return f"{tool} is installed but failed to run: {_failure_reason(result)}"
    return None


def _listed(listing: str, name: str, column: int) -> bool:
    """True if ``name`` is the token in ``column`` of some line of an ffmpeg listing.

    Matching the column, not a substring, avoids false positives from descriptions
    ("Render ASS subtitles ...") and legend lines.
    """
    return any(line.split()[column : column + 1] == [name] for line in listing.splitlines())


# --- individual checks ----------------------------------------------------------------


def check_os() -> CheckResult:
    detail = f"{platform.system()} {platform.release()} ({platform.machine()})"
    if platform.system() == "Windows":
        detail += "; Redis runs in Docker, everything else natively"
    return CheckResult("os", Status.OK, detail)


def check_python(version: tuple[int, int, int]) -> CheckResult:
    text = ".".join(str(part) for part in version)
    if version[:2] == (3, 11):
        return CheckResult("python", Status.OK, text)
    return CheckResult(
        "python",
        Status.FAIL,
        f"{text} (project requires 3.11)",
        fix="uv python install 3.11 ; uv sync   then always run via `uv run vodcut ...`",
    )


def check_gpu(run: Runner) -> CheckResult:
    result = run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    )
    driver_fix = f"Install or update the NVIDIA driver: {NVIDIA_DRIVER_URL}"
    if result is None:
        return CheckResult("gpu", Status.WARN, "nvidia-smi not found; will run on CPU", fix=driver_fix)
    if result.returncode != 0:
        return CheckResult("gpu", Status.WARN, f"{_failure_reason(result)}; will run on CPU", fix=driver_fix)

    gpus: list[str] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        # Split from the right: the name is free text and may itself contain commas.
        parts = [part.strip() for part in line.rsplit(",", 2)]
        if len(parts) != 3 or not all(parts):
            return CheckResult(
                "gpu",
                Status.WARN,
                f"could not parse nvidia-smi output: {line.strip()!r}",
                fix="Run `nvidia-smi` yourself to see what it reports",
            )
        name, driver, memory_mib = parts
        gpus.append(f"{name}, driver {driver}, {memory_mib} MiB")
    if not gpus:
        return CheckResult("gpu", Status.WARN, "nvidia-smi listed no GPUs; will run on CPU", fix=driver_fix)
    prefix = f"{len(gpus)} GPUs: " if len(gpus) > 1 else ""
    return CheckResult("gpu", Status.OK, prefix + "; ".join(gpus))


def _ffmpeg_install_fix(system: str) -> str:
    if system == "Windows":
        return "winget install Gyan.FFmpeg   then open a new terminal so PATH is refreshed"
    if system == "Darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg"


def _ffmpeg_full_build_fix(system: str) -> str:
    return f"install a full ffmpeg build: {_ffmpeg_install_fix(system)}"


def check_ffmpeg(run: Runner, system: str) -> CheckResult:
    result = run(["ffmpeg", "-version"])
    problem = _problem("ffmpeg", result)
    if result is None or problem is not None:
        prefix = "" if result is None else "reinstall: "
        return CheckResult("ffmpeg", Status.FAIL, problem or "", fix=prefix + _ffmpeg_install_fix(system))
    lines = result.stdout.splitlines()
    first = lines[0] if lines else "unknown version"
    return CheckResult("ffmpeg", Status.OK, first.split(" Copyright")[0])


def check_ffprobe(run: Runner) -> CheckResult:
    problem = _problem("ffprobe", run(["ffprobe", "-version"]))
    if problem is not None:
        return CheckResult(
            "ffprobe", Status.FAIL, problem, fix="ffprobe ships with ffmpeg; (re)install ffmpeg"
        )
    return CheckResult("ffprobe", Status.OK, "found")


def nvenc_test_command() -> list[str]:
    """Encode one second of a synthetic test pattern with NVENC and discard the output.

    This is the only reliable NVENC check. An ffmpeg build can list ``h264_nvenc`` and
    still fail at runtime because the installed driver is older than the NVENC API the
    build was compiled against. Version tables go stale; a real encode does not.
    """
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
        "-t", "1", "-c:v", "h264_nvenc", "-f", "null", "-",
    ]  # fmt: skip


def _ffmpeg_listing(name: str, run: Runner, flag: str) -> CommandResult | CheckResult:
    """Run ``ffmpeg <flag>``. Returns the output, or the WARN result explaining why not."""
    result = run(["ffmpeg", "-hide_banner", flag])
    problem = _problem("ffmpeg", result)
    if result is None or problem is not None:
        return CheckResult(name, Status.WARN, f"not checked: {problem}", fix="fix the ffmpeg check first")
    return result


def check_nvenc(run: Runner, system: str) -> CheckResult:
    fallback = "will fall back to libx264 (CPU)"
    encoders = _ffmpeg_listing("nvenc", run, "-encoders")
    if isinstance(encoders, CheckResult):
        return encoders
    if not _listed(encoders.stdout, "h264_nvenc", column=1):
        return CheckResult(
            "nvenc",
            Status.WARN,
            f"this ffmpeg build has no h264_nvenc encoder; {fallback}",
            fix=_ffmpeg_full_build_fix(system),
        )
    encode = run(nvenc_test_command())
    if encode is not None and encode.returncode == 0:
        return CheckResult("nvenc", Status.OK, "h264_nvenc test encode succeeded")
    if encode is None:
        reason = "ffmpeg not found on PATH"
    else:
        # ffmpeg prints the root cause first ("Driver does not support the required nvenc
        # API version ... minimum required Nvidia driver is X") and then a cascade of
        # generic follow-on errors. The first lines are the ones worth showing.
        reason = _first_lines(encode.stderr) or _failure_reason(encode)
    return CheckResult(
        "nvenc",
        Status.WARN,
        f"h264_nvenc is listed but the test encode failed: {reason}; {fallback}",
        fix=(
            "If the message above names a minimum driver version, update the NVIDIA driver: "
            f"{NVIDIA_DRIVER_URL}"
        ),
    )


def check_nvdec(run: Runner, system: str) -> CheckResult:
    result = _ffmpeg_listing("nvdec", run, "-hwaccels")
    if isinstance(result, CheckResult):
        return result
    if _listed(result.stdout, "cuda", column=0):
        return CheckResult("nvdec", Status.OK, "cuda hwaccel available for decode")
    return CheckResult(
        "nvdec",
        Status.WARN,
        "this ffmpeg build has no cuda hwaccel; video will be decoded on the CPU",
        fix=_ffmpeg_full_build_fix(system),
    )


def check_subtitles_filter(run: Runner, system: str) -> CheckResult:
    result = _ffmpeg_listing("captions", run, "-filters")
    if isinstance(result, CheckResult):
        return result
    if _listed(result.stdout, "subtitles", column=1):
        return CheckResult("captions", Status.OK, "ffmpeg has the subtitles (libass) filter")
    return CheckResult(
        "captions",
        Status.WARN,
        "this ffmpeg build lacks the subtitles filter (libass); captions cannot be burned in",
        fix=_ffmpeg_full_build_fix(system),
    )


@dataclass(frozen=True)
class WhisperProbe:
    """What we learned about faster-whisper / CTranslate2 on this machine."""

    installed: bool
    cuda_devices: int
    compute_types: tuple[str, ...]
    error: str | None = None
    deep_ran: bool = False
    deep_error: str | None = None
    deep_stage: str | None = None  # "model load" or "inference": where the deep check failed


def pick_compute_type(supported: Sequence[str]) -> str:
    """Smallest/fastest numeric precision this GPU supports.

    float16 halves VRAM and is the usual GPU choice; int8 is the next best; "default"
    lets CTranslate2 decide when we know nothing.
    """
    for candidate in ("float16", "int8", "float32"):
        if candidate in supported:
            return candidate
    return "default"


def probe_whisper(deep: bool) -> WhisperProbe:
    """The real probe. ``deep`` loads the tiny model on the GPU and runs one inference."""
    # Windows without Developer Mode cannot symlink in the model cache; that only costs
    # some disk space, so keep the warning out of the report.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from vodcut.gpu_runtime import register_nvidia_dll_dirs

        register_nvidia_dll_dirs()
        import ctranslate2
        import faster_whisper
    except Exception as exc:  # a broken native wheel raises OSError, not ImportError
        return WhisperProbe(installed=False, cuda_devices=0, compute_types=(), error=str(exc))

    try:
        devices = int(ctranslate2.get_cuda_device_count())
        types = tuple(sorted(ctranslate2.get_supported_compute_types("cuda"))) if devices else ()
    except Exception as exc:
        return WhisperProbe(installed=True, cuda_devices=0, compute_types=(), error=str(exc))

    if not deep or devices == 0:
        return WhisperProbe(installed=True, cuda_devices=devices, compute_types=types)

    def failed(stage: str, exc: Exception) -> WhisperProbe:
        return WhisperProbe(
            installed=True,
            cuda_devices=devices,
            compute_types=types,
            deep_ran=True,
            deep_error=f"{type(exc).__name__}: {exc}",
            deep_stage=stage,
        )

    # Two stages, reported separately: loading can fail for network reasons (the model is
    # downloaded on first use), inference fails for CUDA-library reasons.
    try:
        model = faster_whisper.WhisperModel("tiny", device="cuda", compute_type=pick_compute_type(types))
    except Exception as exc:
        return failed("model load", exc)
    try:
        import numpy as np

        segments, _info = model.transcribe(np.zeros(16000, dtype=np.float32), language="en")
        list(segments)  # transcription is lazy; iterating is what actually runs the GPU
    except Exception as exc:
        return failed("inference", exc)
    return WhisperProbe(installed=True, cuda_devices=devices, compute_types=types, deep_ran=True)


def check_whisper(probe: WhisperProbe) -> CheckResult:
    name = "faster-whisper"
    if not probe.installed:
        return CheckResult(name, Status.FAIL, f"not importable: {probe.error}", fix="uv sync")
    if probe.cuda_devices == 0:
        reason = f" ({probe.error})" if probe.error else ""
        return CheckResult(
            name,
            Status.WARN,
            f"CTranslate2 sees no CUDA device{reason}; ASR will run on the CPU",
            fix=f"Check the NVIDIA driver ({NVIDIA_DRIVER_URL}), then: uv sync",
        )
    types = ", ".join(probe.compute_types)
    if probe.deep_ran and probe.deep_error:
        if probe.deep_stage == "model load":
            return CheckResult(
                name,
                Status.WARN,
                f"CUDA is visible but the tiny model load failed: {probe.deep_error}",
                fix="The model is downloaded from Hugging Face on first use: check the network "
                "connection and re-run `vodcut doctor --deep`",
            )
        return CheckResult(
            name,
            Status.WARN,
            f"CUDA is visible but GPU inference failed: {probe.deep_error}; ASR will run on the CPU",
            fix="uv sync (reinstalls the nvidia-cublas-cu12 / nvidia-cudnn-cu12 runtime wheels)",
        )
    if probe.deep_ran:
        return CheckResult(name, Status.OK, f"GPU inference with the tiny model succeeded ({types})")
    return CheckResult(
        name,
        Status.OK,
        f"{probe.cuda_devices} CUDA device(s), compute types: {types}; "
        "run `vodcut doctor --deep` to prove inference works",
    )


def check_redis(ping: Callable[[], None], system: str) -> CheckResult:
    try:
        ping()
    except Exception as exc:
        start = "Start Docker Desktop, then: " if system == "Windows" else ""
        return CheckResult(
            "redis",
            Status.FAIL,
            f"not reachable: {exc}",
            fix=f"{start}docker compose up -d redis",
        )
    return CheckResult("redis", Status.OK, "PING ok")


def check_chat_downloader(run: Runner) -> CheckResult:
    name = "chat-downloader"
    fix = f"Download TwitchDownloaderCLI and put it on PATH: {TWITCH_DOWNLOADER_URL}"
    optional = "only needed to download chat replays (local chat JSON still works)"
    result = run(["TwitchDownloaderCLI", "--version"])
    if result is None:
        return CheckResult(name, Status.WARN, f"TwitchDownloaderCLI not on PATH; {optional}", fix=fix)
    # Only our own "never started" codes count as broken. The tool's own exit code for
    # --version is not something we rely on, so any other code means it launched.
    if result.returncode in (RC_TIMEOUT, RC_CANNOT_EXECUTE):
        return CheckResult(
            name,
            Status.WARN,
            f"TwitchDownloaderCLI is on PATH but could not be run: {_failure_reason(result)}; {optional}",
            fix=fix,
        )
    return CheckResult(name, Status.OK, "TwitchDownloaderCLI found")


# --- orchestration and reporting ------------------------------------------------------


def _redis_ping(url: str) -> None:
    import redis

    client = redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
    try:
        client.ping()
    finally:
        client.close()


def _guarded(name: str, check: Callable[[], CheckResult]) -> CheckResult:
    """Run one check. A crash in it becomes a FAIL line instead of killing the report."""
    try:
        return check()
    except Exception as exc:
        return CheckResult(
            name,
            Status.FAIL,
            f"the check itself crashed: {type(exc).__name__}: {exc}",
            fix="This is a bug in vodcut doctor; please report it with the line above",
        )


def run_all(
    redis_url: str,
    deep: bool = False,
    run: Runner = run_command,
    probe: Callable[[bool], WhisperProbe] = probe_whisper,
    ping: Callable[[str], None] = _redis_ping,
) -> list[CheckResult]:
    system = platform.system()
    version = (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    checks: list[tuple[str, Callable[[], CheckResult]]] = [
        ("os", check_os),
        ("python", lambda: check_python(version)),
        ("gpu", lambda: check_gpu(run)),
        ("ffmpeg", lambda: check_ffmpeg(run, system)),
        ("ffprobe", lambda: check_ffprobe(run)),
        ("nvenc", lambda: check_nvenc(run, system)),
        ("nvdec", lambda: check_nvdec(run, system)),
        ("captions", lambda: check_subtitles_filter(run, system)),
        ("faster-whisper", lambda: check_whisper(probe(deep))),
        ("redis", lambda: check_redis(lambda: ping(redis_url), system)),
        ("chat-downloader", lambda: check_chat_downloader(run)),
    ]
    return [_guarded(name, check) for name, check in checks]


_LABELS = {Status.OK: "[ OK ]", Status.WARN: "[WARN]", Status.FAIL: "[FAIL]"}


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def render_report(results: Sequence[CheckResult]) -> str:
    lines: list[str] = []
    for result in results:
        lines.append(f"{_LABELS[result.status]} {result.name}: {result.detail}")
        if result.fix and result.status is not Status.OK:
            lines.append(f"       fix: {result.fix}")
    counts = {status: sum(1 for r in results if r.status is status) for status in Status}
    lines.append("")
    lines.append(
        f"{counts[Status.OK]} ok, {_plural(counts[Status.WARN], 'warning')}, "
        f"{_plural(counts[Status.FAIL], 'failure')}"
    )
    # Keep the report pure ASCII: legacy Windows consoles choke on anything else.
    return "\n".join(lines).encode("ascii", errors="replace").decode("ascii")


def exit_code(results: Sequence[CheckResult]) -> int:
    return 1 if any(result.status is Status.FAIL for result in results) else 0
