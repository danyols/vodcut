"""Regression tests for the M0 review findings.

Each test pins a case the first version of doctor got wrong or left untested.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from typing import Any

import pytest

from vodcut import doctor
from vodcut.doctor import CheckResult, CommandResult, Status, WhisperProbe

TIMED_OUT = CommandResult(124, "", "timed out after 60s")
NOT_EXECUTABLE = CommandResult(126, "", "[WinError 193] %1 is not a valid Win32 application")

# Real-shaped ffmpeg output, including the legend header that precedes the list.
REAL_ENCODERS = """Encoders:
 V..... = Video
 A..... = Audio
 ------
 V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)
 V....D h264_nvenc           NVIDIA NVENC H.264 encoder (codec h264)
 V....D hevc_nvenc           NVIDIA NVENC hevc encoder (codec hevc)
"""
REAL_ENCODERS_HEVC_ONLY = """Encoders:
 ------
 V....D libx264              libx264 H.264 (not h264_nvenc)
 V....D hevc_nvenc           NVIDIA NVENC hevc encoder (codec hevc)
"""
REAL_FILTERS = """Filters:
  T.. = Timeline support
  .S. = Slice threading
 ... scale             V->V       Scale the input video size and/or convert the image format.
 ... subtitles         V->V       Render text subtitles onto input video using the libass library.
"""
FILTERS_MENTION_ONLY = """Filters:
 ... ass               V->V       Render ASS subtitles onto input video using the libass library.
 ... scale             V->V       Scale. Unrelated to subtitles rendering.
"""


def runner(mapping: dict[str, CommandResult | None]) -> doctor.Runner:
    def run(args: Sequence[str]) -> CommandResult | None:
        line = " ".join(args)
        matches = [key for key in mapping if key in line]
        return mapping[max(matches, key=len)] if matches else None

    return run


# --- run_command ----------------------------------------------------------------------


def test_run_command_returns_none_for_missing_executable() -> None:
    assert doctor.run_command(["definitely-not-a-real-program-xyz"]) is None


def test_run_command_executes_the_resolved_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """shutil.which finds .cmd/.bat shims that CreateProcess cannot launch by bare name."""
    seen: dict[str, Any] = {}

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen["args"] = args
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(args, 0, "out", "")

    monkeypatch.setattr("vodcut.doctor.shutil.which", lambda name: r"C:\shims\ffmpeg.cmd")
    monkeypatch.setattr("vodcut.doctor.subprocess.run", fake_run)
    result = doctor.run_command(["ffmpeg", "-version"])
    assert seen["args"] == [r"C:\shims\ffmpeg.cmd", "-version"]
    assert seen["kwargs"]["stdin"] is subprocess.DEVNULL  # ffmpeg must not read our console
    assert result == CommandResult(0, "out", "")


def test_run_command_timeout_becomes_124(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(args, 60)

    monkeypatch.setattr("vodcut.doctor.shutil.which", lambda name: "x")
    monkeypatch.setattr("vodcut.doctor.subprocess.run", fake_run)
    result = doctor.run_command(["ffmpeg"])
    assert result is not None
    assert result.returncode == 124
    assert "timed out" in result.stderr


def test_run_command_oserror_becomes_126(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise OSError("not a valid Win32 application")

    monkeypatch.setattr("vodcut.doctor.shutil.which", lambda name: "x")
    monkeypatch.setattr("vodcut.doctor.subprocess.run", fake_run)
    result = doctor.run_command(["ffmpeg"])
    assert result is not None
    assert result.returncode == 126


# --- "installed but broken" is not "not found" -----------------------------------------


def test_ffmpeg_that_fails_to_run_is_not_reported_as_missing() -> None:
    result = doctor.check_ffmpeg(runner({"ffmpeg": TIMED_OUT}), system="Windows")
    assert result.status is Status.FAIL
    assert "not found" not in result.detail
    assert "timed out" in result.detail


def test_ffmpeg_empty_version_output() -> None:
    result = doctor.check_ffmpeg(runner({"ffmpeg": CommandResult(0, "", "")}), system="Windows")
    assert result.status is Status.OK
    assert "unknown version" in result.detail


def test_ffmpeg_missing_on_macos_suggests_brew() -> None:
    result = doctor.check_ffmpeg(runner({}), system="Darwin")
    assert result.fix == "brew install ffmpeg"


def test_ffprobe_present_is_ok() -> None:
    assert doctor.check_ffprobe(runner({"ffprobe": CommandResult(0, "ffprobe version 8", "")})).status is (
        Status.OK
    )


def test_ffprobe_that_fails_to_run_is_not_reported_as_missing() -> None:
    result = doctor.check_ffprobe(runner({"ffprobe": NOT_EXECUTABLE}))
    assert result.status is Status.FAIL
    assert "not found" not in result.detail
    assert "Win32" in result.detail


@pytest.mark.parametrize("check", [doctor.check_nvenc, doctor.check_nvdec, doctor.check_subtitles_filter])
def test_ffmpeg_dependent_checks_distinguish_missing_from_broken(
    check: Any,
) -> None:
    missing = check(runner({}), "Windows")
    broken = check(runner({"ffmpeg": TIMED_OUT}), "Windows")
    assert missing.status is Status.WARN
    assert "not found" in missing.detail
    assert broken.status is Status.WARN
    assert "timed out" in broken.detail
    assert "not found" not in broken.detail


@pytest.mark.parametrize("check", [doctor.check_nvenc, doctor.check_nvdec, doctor.check_subtitles_filter])
def test_full_build_fix_matches_the_operating_system(check: Any) -> None:
    empty_listing = CommandResult(0, "nothing useful\n", "")
    result = check(runner({"ffmpeg": empty_listing}), "Linux")
    assert result.status is Status.WARN
    assert result.fix is not None
    assert "winget" not in result.fix
    assert "apt" in result.fix


# --- nvenc ----------------------------------------------------------------------------


def test_nvenc_found_in_real_encoder_listing() -> None:
    run = runner(
        {"-encoders": CommandResult(0, REAL_ENCODERS, ""), "-c:v h264_nvenc": CommandResult(0, "", "")}
    )
    assert doctor.check_nvenc(run, "Windows").status is Status.OK


def test_nvenc_not_fooled_by_name_in_another_encoders_description() -> None:
    encode_calls: list[Sequence[str]] = []

    def run(args: Sequence[str]) -> CommandResult | None:
        if "-encoders" in args:
            return CommandResult(0, REAL_ENCODERS_HEVC_ONLY, "")
        encode_calls.append(args)
        return CommandResult(0, "", "")

    result = doctor.check_nvenc(run, "Windows")
    assert result.status is Status.WARN
    assert "no h264_nvenc" in result.detail
    assert encode_calls == []  # no point test-encoding with an encoder the build lacks


def test_nvenc_silent_encode_failure_still_gives_a_reason() -> None:
    run = runner(
        {"-encoders": CommandResult(0, REAL_ENCODERS, ""), "-c:v h264_nvenc": CommandResult(1, "", "")}
    )
    result = doctor.check_nvenc(run, "Windows")
    assert result.status is Status.WARN
    assert "failed: ;" not in result.detail
    assert "exited 1" in result.detail


def test_nvenc_encode_step_executable_vanishing() -> None:
    run = runner({"-encoders": CommandResult(0, REAL_ENCODERS, ""), "-c:v h264_nvenc": None})
    result = doctor.check_nvenc(run, "Windows")
    assert result.status is Status.WARN
    assert "not found" in result.detail


def test_nvenc_test_command_does_not_read_stdin() -> None:
    assert "-nostdin" in doctor.nvenc_test_command()


# --- filters / hwaccels ---------------------------------------------------------------


def test_subtitles_found_in_real_filter_listing() -> None:
    result = doctor.check_subtitles_filter(
        runner({"-filters": CommandResult(0, REAL_FILTERS, "")}), "Windows"
    )
    assert result.status is Status.OK


def test_subtitles_not_fooled_by_word_in_another_filters_description() -> None:
    run = runner({"-filters": CommandResult(0, FILTERS_MENTION_ONLY, "")})
    assert doctor.check_subtitles_filter(run, "Windows").status is Status.WARN


def test_nvdec_requires_an_exact_cuda_line() -> None:
    listing = "Hardware acceleration methods:\ncuda_extra\nnotcuda\ndxva2\n"
    assert doctor.check_nvdec(runner({"-hwaccels": CommandResult(0, listing, "")}), "Windows").status is (
        Status.WARN
    )


# --- gpu ------------------------------------------------------------------------------


def test_gpu_reports_every_gpu() -> None:
    out = "NVIDIA RTX 4090, 560.1, 24564\nNVIDIA RTX 3060, 560.1, 12288\n"
    result = doctor.check_gpu(runner({"nvidia-smi": CommandResult(0, out, "")}))
    assert result.status is Status.OK
    assert "RTX 4090" in result.detail
    assert "RTX 3060" in result.detail
    assert "2 GPUs" in result.detail


def test_gpu_name_containing_a_comma() -> None:
    result = doctor.check_gpu(runner({"nvidia-smi": CommandResult(0, "Foo, Inc. GPU, 1.0, 100\n", "")}))
    assert result.status is Status.OK
    assert "Foo, Inc. GPU" in result.detail
    assert "driver 1.0" in result.detail


def test_gpu_failure_with_no_output_names_the_exit_code() -> None:
    result = doctor.check_gpu(runner({"nvidia-smi": CommandResult(9, "", "")}))
    assert result.status is Status.WARN
    assert "exited 9" in result.detail


def test_gpu_missing_says_cpu_fallback_and_points_at_driver() -> None:
    result = doctor.check_gpu(runner({}))
    assert "CPU" in result.detail
    assert result.fix is not None
    assert doctor.NVIDIA_DRIVER_URL in result.fix


def test_gpu_unparseable_output_does_not_claim_the_driver_is_missing() -> None:
    result = doctor.check_gpu(runner({"nvidia-smi": CommandResult(0, "garbage", "")}))
    assert result.status is Status.WARN
    assert "garbage" in result.detail
    assert result.fix is not None
    assert "Install" not in result.fix


# --- whisper --------------------------------------------------------------------------


def test_whisper_no_cuda_includes_the_probe_error() -> None:
    probe = WhisperProbe(installed=True, cuda_devices=0, compute_types=(), error="CUDA driver too old")
    assert "CUDA driver too old" in doctor.check_whisper(probe).detail


def test_whisper_model_load_failure_is_not_blamed_on_cuda_libraries() -> None:
    """Offline, the tiny model cannot be downloaded. That is a network problem."""
    probe = WhisperProbe(
        installed=True,
        cuda_devices=1,
        compute_types=("float16",),
        deep_ran=True,
        deep_error="LocalEntryNotFoundError: cannot reach huggingface.co",
        deep_stage="model load",
    )
    result = doctor.check_whisper(probe)
    assert result.status is Status.WARN
    assert "model load" in result.detail
    assert result.fix is not None
    assert "network" in result.fix


def test_whisper_inference_failure_points_at_runtime_wheels() -> None:
    probe = WhisperProbe(
        installed=True,
        cuda_devices=1,
        compute_types=("float16",),
        deep_ran=True,
        deep_error="RuntimeError: Could not load library cudnn_ops64_9.dll",
        deep_stage="inference",
    )
    result = doctor.check_whisper(probe)
    assert result.fix is not None
    assert "uv sync" in result.fix


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        (("float16", "float32", "int8"), "float16"),
        (("float32", "int8"), "int8"),
        (("float32",), "float32"),
        ((), "default"),
    ],
)
def test_pick_compute_type_prefers_what_the_gpu_supports(types: tuple[str, ...], expected: str) -> None:
    assert doctor.pick_compute_type(types) == expected


# --- redis / chat downloader ----------------------------------------------------------


def test_redis_fix_on_linux_does_not_mention_docker_desktop() -> None:
    def ping() -> None:
        raise ConnectionError("refused")

    result = doctor.check_redis(ping, system="Linux")
    assert result.fix == "docker compose up -d redis"


def test_chat_downloader_missing_warns_with_download_link() -> None:
    result = doctor.check_chat_downloader(runner({}))
    assert result.status is Status.WARN
    assert result.fix is not None
    assert doctor.TWITCH_DOWNLOADER_URL in result.fix


def test_chat_downloader_found() -> None:
    result = doctor.check_chat_downloader(runner({"TwitchDownloaderCLI": CommandResult(0, "1.56", "")}))
    assert result.status is Status.OK


@pytest.mark.parametrize("broken", [TIMED_OUT, NOT_EXECUTABLE])
def test_chat_downloader_that_cannot_run_is_not_ok(broken: CommandResult) -> None:
    result = doctor.check_chat_downloader(runner({"TwitchDownloaderCLI": broken}))
    assert result.status is Status.WARN
    assert "could not be run" in result.detail


# --- run_all --------------------------------------------------------------------------

EXPECTED_NAMES = [
    "os", "python", "gpu", "ffmpeg", "ffprobe", "nvenc", "nvdec",
    "captions", "faster-whisper", "redis", "chat-downloader",
]  # fmt: skip


def test_run_all_runs_every_check_in_order() -> None:
    seen_deep: list[bool] = []
    seen_url: list[str] = []

    def probe(deep: bool) -> WhisperProbe:
        seen_deep.append(deep)
        return WhisperProbe(installed=True, cuda_devices=0, compute_types=())

    results = doctor.run_all(
        "redis://example:1/0", deep=True, run=runner({}), probe=probe, ping=seen_url.append
    )
    assert [r.name for r in results] == EXPECTED_NAMES
    assert seen_deep == [True]
    assert seen_url == ["redis://example:1/0"]


def test_run_all_turns_a_crashing_check_into_a_result() -> None:
    """One broken probe must not cost the user the rest of the report."""

    def exploding_probe(deep: bool) -> WhisperProbe:
        raise OSError("native wheel is corrupt")

    results = doctor.run_all("redis://x", run=runner({}), probe=exploding_probe, ping=lambda url: None)
    assert [r.name for r in results] == EXPECTED_NAMES
    whisper = next(r for r in results if r.name == "faster-whisper")
    assert whisper.status is Status.FAIL
    assert "native wheel is corrupt" in whisper.detail
    assert next(r for r in results if r.name == "redis").status is Status.OK


# --- report ---------------------------------------------------------------------------


def test_report_replaces_non_ascii() -> None:
    report = doctor.render_report([CheckResult("gpu", Status.OK, "RTX\u2122 4060")])
    assert report.isascii()
    assert "RTX? 4060" in report


def test_report_omits_fix_for_ok_results() -> None:
    report = doctor.render_report([CheckResult("a", Status.OK, "fine", fix="should not show")])
    assert "should not show" not in report


def test_report_summary_plurals() -> None:
    results = [CheckResult("a", Status.WARN, "", fix="x"), CheckResult("b", Status.WARN, "", fix="y")]
    assert "0 ok, 2 warnings, 0 failures" in doctor.render_report(results)


# Verbatim stderr from this project's dev machine (ffmpeg 9.0.2, NVIDIA driver 536.45).
REAL_OLD_DRIVER_STDERR = """[h264_nvenc @ 0000021465cfc300] Driver does not support the required nvenc API version. Required: 13.1 Found: 12.1
[h264_nvenc @ 0000021465cfc300] The minimum required Nvidia driver for nvenc is 610.00 or newer
[vost#0:0/h264_nvenc @ 0000021463f86240] [enc:h264_nvenc @ 0000021463efc900] Error while opening encoder - maybe incorrect parameters such as bit_rate, rate, width or height.
[vf#0:0 @ 0000021465d171c0] Error sending frames to consumers: Function not implemented
[vf#0:0 @ 0000021465d171c0] Task finished with error code: -40 (Function not implemented)
[vf#0:0 @ 0000021465d171c0] Terminating thread with return code -40 (Function not implemented)
[vost#0:0/h264_nvenc @ 0000021463f86240] [enc:h264_nvenc @ 0000021463efc900] Could not open encoder before EOF
[vost#0:0/h264_nvenc @ 0000021463f86240] Task finished with error code: -22 (Invalid argument)
[vost#0:0/h264_nvenc @ 0000021463f86240] Terminating thread with return code -22 (Invalid argument)
[out#0/null @ 0000021463ec3200] Nothing was written into output file, because at least one of its streams received no packets.
"""


def test_nvenc_reports_the_root_cause_not_the_cascade_of_follow_on_errors() -> None:
    """Found by running doctor for real: the useful lines are the first two of ten."""
    run = runner(
        {
            "-encoders": CommandResult(0, REAL_ENCODERS, ""),
            "-c:v h264_nvenc": CommandResult(234, "", REAL_OLD_DRIVER_STDERR),
        }
    )
    result = doctor.check_nvenc(run, "Windows")
    assert result.status is Status.WARN
    assert "Required: 13.1 Found: 12.1" in result.detail
    assert "610.00" in result.detail
    assert "Nothing was written" not in result.detail
