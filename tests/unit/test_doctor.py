"""Tests for the doctor checks.

Every check takes its outside-world access (running a command, pinging Redis) as an
argument, so these tests run with no ffmpeg, GPU, or Redis present.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from vodcut import doctor
from vodcut.doctor import CheckResult, CommandResult, Status, WhisperProbe


def fake_runner(responses: dict[str, CommandResult | None]) -> doctor.Runner:
    """Build a runner that answers by matching a key against the joined command line.

    The longest matching key wins, so a specific key ("-encoders") beats a general
    one ("ffmpeg"). A command with no matching key behaves like a missing executable.
    """

    def run(args: Sequence[str]) -> CommandResult | None:
        line = " ".join(args)
        matches = [key for key in responses if key in line]
        if not matches:
            return None
        return responses[max(matches, key=len)]

    return run


def ok(stdout: str = "", stderr: str = "") -> CommandResult:
    return CommandResult(returncode=0, stdout=stdout, stderr=stderr)


def failed(stderr: str) -> CommandResult:
    return CommandResult(returncode=1, stdout="", stderr=stderr)


# --- python ---------------------------------------------------------------------------


def test_python_311_is_ok() -> None:
    assert doctor.check_python((3, 11, 9)).status is Status.OK


@pytest.mark.parametrize("version", [(3, 10, 14), (3, 12, 1), (3, 14, 4)])
def test_other_python_versions_fail_with_uv_fix(version: tuple[int, int, int]) -> None:
    result = doctor.check_python(version)
    assert result.status is Status.FAIL
    assert result.fix is not None
    assert "uv" in result.fix


# --- gpu ------------------------------------------------------------------------------


def test_gpu_parses_nvidia_smi_csv() -> None:
    run = fake_runner({"nvidia-smi": ok("NVIDIA GeForce RTX 4060 Laptop GPU, 536.45, 8188\n")})
    result = doctor.check_gpu(run)
    assert result.status is Status.OK
    assert "RTX 4060" in result.detail
    assert "536.45" in result.detail
    assert "8188" in result.detail


def test_gpu_missing_nvidia_smi_is_a_warning_not_a_failure() -> None:
    result = doctor.check_gpu(fake_runner({}))
    assert result.status is Status.WARN  # CPU fallback keeps the pipeline usable
    assert result.fix is not None


def test_gpu_nvidia_smi_error_is_a_warning() -> None:
    run = fake_runner({"nvidia-smi": failed("NVIDIA-SMI has failed")})
    result = doctor.check_gpu(run)
    assert result.status is Status.WARN
    assert "NVIDIA-SMI has failed" in result.detail


def test_gpu_unparseable_output_is_a_warning() -> None:
    result = doctor.check_gpu(fake_runner({"nvidia-smi": ok("garbage")}))
    assert result.status is Status.WARN


# --- ffmpeg ---------------------------------------------------------------------------

FFMPEG_VERSION = "ffmpeg version 8.0-full_build-www.gyan.dev Copyright (c) 2000-2025\nbuilt with gcc\n"


def test_ffmpeg_missing_fails_with_install_command() -> None:
    result = doctor.check_ffmpeg(fake_runner({}), system="Windows")
    assert result.status is Status.FAIL
    assert result.fix is not None
    assert "winget install Gyan.FFmpeg" in result.fix


def test_ffmpeg_missing_on_linux_suggests_apt() -> None:
    result = doctor.check_ffmpeg(fake_runner({}), system="Linux")
    assert result.fix is not None
    assert "apt" in result.fix


def test_ffmpeg_present_reports_version() -> None:
    result = doctor.check_ffmpeg(fake_runner({"ffmpeg -version": ok(FFMPEG_VERSION)}), system="Windows")
    assert result.status is Status.OK
    assert "8.0-full_build" in result.detail


def test_ffprobe_missing_fails() -> None:
    assert doctor.check_ffprobe(fake_runner({})).status is Status.FAIL


# --- nvenc ----------------------------------------------------------------------------

ENCODERS_WITH_NVENC = " V....D libx264  H.264\n V....D h264_nvenc  NVIDIA NVENC H.264 encoder\n"
ENCODERS_WITHOUT_NVENC = " V....D libx264  H.264\n"


def test_nvenc_skipped_when_ffmpeg_missing() -> None:
    result = doctor.check_nvenc(fake_runner({}), "Windows")
    assert result.status is Status.WARN
    assert "ffmpeg" in result.detail


def test_nvenc_build_without_encoder_warns() -> None:
    run = fake_runner({"-encoders": ok(ENCODERS_WITHOUT_NVENC)})
    result = doctor.check_nvenc(run, "Windows")
    assert result.status is Status.WARN
    assert "libx264" in result.detail  # tells the user what the fallback is


def test_nvenc_real_encode_success_is_ok() -> None:
    run = fake_runner({"-encoders": ok(ENCODERS_WITH_NVENC), "h264_nvenc": ok()})
    assert doctor.check_nvenc(run, "Windows").status is Status.OK


def test_nvenc_listed_but_test_encode_fails_warns_with_driver_message() -> None:
    stderr = (
        "[h264_nvenc @ 000001] Driver does not support the required nvenc API version. "
        "Required: 13.0 Found: 12.1\n"
        "[h264_nvenc @ 000001] The minimum required Nvidia driver for nvenc is 570.0 or newer\n"
    )
    run = fake_runner({"-encoders": ok(ENCODERS_WITH_NVENC), "h264_nvenc": failed(stderr)})
    result = doctor.check_nvenc(run, "Windows")
    assert result.status is Status.WARN
    assert "570.0" in result.detail  # ffmpeg's own explanation is surfaced, not swallowed
    assert result.fix is not None
    assert "driver" in result.fix.lower()


def test_nvenc_test_command_really_uses_the_encoder() -> None:
    seen: list[list[str]] = []

    def run(args: Sequence[str]) -> CommandResult | None:
        seen.append(list(args))
        return ok(ENCODERS_WITH_NVENC)

    doctor.check_nvenc(run, "Windows")
    encode = seen[-1]
    assert encode[encode.index("-c:v") + 1] == "h264_nvenc"
    assert "lavfi" in encode  # synthetic input: no file needed


# --- filters / hwaccel ----------------------------------------------------------------


def test_subtitles_filter_present_is_ok() -> None:
    run = fake_runner({"-filters": ok(" ... subtitles         V->V       Render text subtitles\n")})
    assert doctor.check_subtitles_filter(run, "Windows").status is Status.OK


def test_subtitles_filter_absent_warns() -> None:
    run = fake_runner({"-filters": ok(" ... scale             V->V       Scale\n")})
    assert doctor.check_subtitles_filter(run, "Windows").status is Status.WARN


def test_nvdec_listed_is_ok() -> None:
    run = fake_runner({"-hwaccels": ok("Hardware acceleration methods:\ncuda\ndxva2\n")})
    assert doctor.check_nvdec(run, "Windows").status is Status.OK


def test_nvdec_not_listed_warns() -> None:
    run = fake_runner({"-hwaccels": ok("Hardware acceleration methods:\ndxva2\n")})
    assert doctor.check_nvdec(run, "Windows").status is Status.WARN


# --- whisper --------------------------------------------------------------------------


def test_whisper_not_installed_fails() -> None:
    probe = WhisperProbe(installed=False, cuda_devices=0, compute_types=(), error="No module")
    result = doctor.check_whisper(probe)
    assert result.status is Status.FAIL
    assert result.fix is not None
    assert "uv sync" in result.fix


def test_whisper_without_cuda_warns_about_cpu_fallback() -> None:
    probe = WhisperProbe(installed=True, cuda_devices=0, compute_types=())
    result = doctor.check_whisper(probe)
    assert result.status is Status.WARN
    assert "CPU" in result.detail


def test_whisper_with_cuda_is_ok_and_lists_compute_types() -> None:
    probe = WhisperProbe(installed=True, cuda_devices=1, compute_types=("float16", "int8"))
    result = doctor.check_whisper(probe)
    assert result.status is Status.OK
    assert "float16" in result.detail


def test_whisper_deep_failure_overrides_a_good_shallow_probe() -> None:
    """CUDA can be visible while cuDNN/cuBLAS DLLs are missing; only inference reveals it."""
    probe = WhisperProbe(
        installed=True,
        cuda_devices=1,
        compute_types=("float16",),
        deep_ran=True,
        deep_error="Could not load library cudnn_ops64_9.dll",
    )
    result = doctor.check_whisper(probe)
    assert result.status is Status.WARN
    assert "cudnn_ops64_9.dll" in result.detail


def test_whisper_deep_success_is_reported() -> None:
    probe = WhisperProbe(installed=True, cuda_devices=1, compute_types=("float16",), deep_ran=True)
    result = doctor.check_whisper(probe)
    assert result.status is Status.OK
    assert "inference" in result.detail


# --- redis ----------------------------------------------------------------------------


def test_redis_ping_ok() -> None:
    assert doctor.check_redis(lambda: None, system="Windows").status is Status.OK


def test_redis_unreachable_fails_with_docker_fix_on_windows() -> None:
    def ping() -> None:
        raise ConnectionError("Error 10061 connecting to localhost:6379")

    result = doctor.check_redis(ping, system="Windows")
    assert result.status is Status.FAIL
    assert "10061" in result.detail
    assert result.fix is not None
    assert "Docker Desktop" in result.fix
    assert "docker compose up -d redis" in result.fix


# --- report ---------------------------------------------------------------------------


def test_exit_code_is_nonzero_only_on_failures() -> None:
    good = CheckResult("a", Status.OK, "fine")
    warn = CheckResult("b", Status.WARN, "degraded", fix="do x")
    bad = CheckResult("c", Status.FAIL, "broken", fix="do y")
    assert doctor.exit_code([good, warn]) == 0
    assert doctor.exit_code([good, warn, bad]) == 1


def test_report_shows_status_detail_and_fix_for_each_check() -> None:
    results = [
        CheckResult("ffmpeg", Status.FAIL, "not found", fix="winget install Gyan.FFmpeg"),
        CheckResult("python", Status.OK, "3.11.9"),
    ]
    report = doctor.render_report(results)
    assert "[FAIL] ffmpeg" in report
    assert "not found" in report
    assert "winget install Gyan.FFmpeg" in report
    assert "[ OK ] python" in report
    assert report.isascii()  # safe on legacy Windows consoles


def test_report_summary_counts_statuses() -> None:
    results = [
        CheckResult("a", Status.OK, ""),
        CheckResult("b", Status.WARN, "", fix="x"),
        CheckResult("c", Status.FAIL, "", fix="y"),
    ]
    assert "1 ok, 1 warning, 1 failure" in doctor.render_report(results)
