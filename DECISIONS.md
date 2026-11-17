# Decisions

One entry per major technical choice. Each has the problem, the options, what we chose, why,
and the tradeoff we accepted. Entries are added in the milestone where the choice becomes real
code; choices that are still only planned live in PLAN.md until then.

---

## D1. Run natively on Windows, with Redis in Docker

**Problem.** The dev machine is Windows 11 with an NVIDIA GPU. The pipeline needs CUDA, NVENC,
and Redis. Redis has no supported native Windows build.

**Options.**
1. Everything inside WSL2.
2. Everything inside Docker containers with GPU passthrough.
3. Native Windows for the pipeline, Docker only for Redis.

**Chose.** Option 3.

**Why.** The GPU work is the point of the project, and native Windows talks to the driver
directly. Options 1 and 2 put a passthrough layer between ffmpeg/CTranslate2 and the GPU,
which is one more thing that can fail and one more variable in every benchmark. Redis is the
only component that needs Linux, and it is a stock image with no GPU needs.

**Tradeoff accepted.** Python libraries that rely on `fork()` (RQ, Celery's default pool) are
off the table, which shapes the queue design in M4. Windows path quoting in ffmpeg filter
strings also needs care (M3).

---

## D2. `uv` with a pinned Python 3.11

**Problem.** The machine's only Python was 3.14. The ML dependencies (CTranslate2, the NVIDIA
runtime wheels) publish builds for specific Python versions, and the newest Python is usually
the last to get them.

**Options.** System Python + `venv` + `pip`; conda; `uv`.

**Chose.** `uv`, with `requires-python = ">=3.11,<3.12"` and a committed `uv.lock`.

**Why.** `uv` installs the interpreter itself, so the project does not depend on what is
installed system-wide, and the lockfile makes the environment reproducible. That matters for
benchmarks: a number is only meaningful if the environment that produced it can be rebuilt.

**Tradeoff accepted.** One more tool to install. Commands must be run as `uv run ...`.

---

## D3. CUDA runtime libraries from pip wheels, not a system CUDA install

**Problem.** faster-whisper's engine (CTranslate2) needs cuBLAS and cuDNN 9 at runtime. On
Windows these are DLLs that must be findable when the first GPU inference runs.

**Options.**
1. Install the CUDA Toolkit and cuDNN system-wide and add them to `PATH`.
2. Depend on the `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` wheels.

**Chose.** Option 2, plus `gpu_runtime.register_nvidia_dll_dirs()` to put the wheel
directories on the DLL search path.

**Why.** The versions are pinned in the lockfile next to the code that needs them, setup is
one `uv sync`, and nothing on the machine outside the project changes. Verified by
`vodcut doctor --deep`, which ran a real GPU inference on this machine.

**Tradeoff accepted.** The wheels are large, and Windows does not search their directory by
default, so we own a small piece of path-registration code. The newest wheel versions are
Linux-only, so `pyproject.toml` declares Windows as a required environment to make the
resolver pick versions that exist for both.

---

## D4. `doctor` verifies capabilities by exercising them, not by reading version numbers

**Problem.** "Does NVENC work here?" depends on the GPU, the driver version, and which NVENC
API version this particular ffmpeg build was compiled against. The same question applies to
CUDA inference (driver, cuBLAS, cuDNN, CTranslate2 build).

**Options.**
1. Keep a table of minimum driver versions and compare.
2. Check that the feature is listed (`ffmpeg -encoders`, `get_cuda_device_count()`).
3. Actually do the thing on a tiny input: encode one second of a test pattern with
   `h264_nvenc`; transcribe one second of silence on the GPU.

**Chose.** Option 2 as a cheap first gate, then option 3 as the verdict.

**Why.** Listing is necessary but not sufficient: an ffmpeg build lists `h264_nvenc` even when
the installed driver is too old to run it, and CTranslate2 reports a CUDA device even when the
cuDNN DLLs cannot be loaded. A version table goes stale with every ffmpeg release. A real run
cannot be wrong about whether a real run works, and ffmpeg's own error message names the
minimum driver, so `doctor` passes that through instead of guessing.

**Tradeoff accepted.** The checks take a few seconds instead of milliseconds, and the whisper
check downloads a ~75 MB model the first time, so it sits behind `--deep`.

---

## D5. GPU problems are warnings, not failures

**Problem.** What should happen on a machine with no NVENC or no CUDA?

**Options.** Refuse to run; or fall back to CPU (libx264, CPU whisper).

**Chose.** Fall back. `doctor` reports FAIL only for things with no fallback (wrong Python, no
ffmpeg, no Redis) and WARN for anything that merely makes the pipeline slower.

**Why.** The tests and the pure scoring logic should run anywhere, including CI with no GPU.
It also gives the benchmarks their comparison for free: the CPU path is the baseline the GPU
path is measured against.

**Tradeoff accepted.** Two code paths to keep working. The fallback must be logged loudly,
otherwise a silently-CPU run could be mistaken for a slow GPU run in a benchmark.

---

## D6. Outside-world access is passed into the logic as an argument

**Problem.** `doctor` runs commands, imports GPU libraries, and opens sockets. Code like that
is normally untestable without the real ffmpeg, GPU, and Redis.

**Options.** Patch `subprocess` with mocks in tests; or have each check take a `Runner`
function (and a probe result, and a `ping` function) as a parameter.

**Chose.** Parameters. `check_nvenc(run)` decides OK/WARN/FAIL from whatever `run` returns;
the real `run_command` is supplied only at the top level in `run_all`.

**Why.** Tests hand in a fake runner that returns canned ffmpeg output, including the exact
"driver too old" error text, and run in milliseconds on any machine. No patching of global
state. The same pattern (pure decision logic, I/O at the edges) is used for the injectable
clock in `timing.stage` and will be used for ffmpeg command builders.

**Tradeoff accepted.** Slightly more parameters on each function, and the thin real
implementations (`run_command`, `probe_whisper`, `_redis_ping`) are verified by actually
running `vodcut doctor` rather than by unit tests.
