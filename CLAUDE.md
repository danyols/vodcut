# vodcut

Self-hosted, GPU-accelerated highlight clipper for Twitch VODs. Portfolio project aimed at
systems / GPU-performance roles: optimize for engineering quality that can be explained and
measured, not feature count.

## Stack

- Python 3.11 (managed by `uv`; the system Python is 3.14 and must not be used), fully typed
- ffmpeg / ffprobe (NVENC + NVDEC, libx264 fallback), invoked as subprocesses
- faster-whisper (CTranslate2, CUDA with CPU fallback) for word-timestamped captions
- numpy for signal math
- FastAPI + Redis (Redis runs in Docker on Windows) for the job system
- yt-dlp for VODs, TwitchDownloaderCLI for chat replay, Twitch Helix API for ground-truth clips
- pytest, ruff, mypy

## Commands

```powershell
uv sync                         # install deps into .venv (Python 3.11)
uv run vodcut doctor            # check environment, prints exactly what to install
uv run pytest                   # all tests (tests/integration needs ffmpeg on PATH)
uv run pytest tests/unit        # pure-logic tests only (no ffmpeg / GPU / Redis needed)
uv run pytest tests/student     # specs for Dan's reserved tasks (expected failures until done)
uv run vodcut score tests/fixtures/fixture.mp4 --chat tests/fixtures/chat.json --config tests/fixtures/fixture.toml
uv run python tests/fixtures/make_fixture.py   # regenerate the synthetic fixture (rarely needed)
uv run ruff check . ; uv run ruff format .
uv run mypy src
uv run vodcut app               # web page for making clips; no Docker or Redis needed
uv run vodcut names jasontheween "Lacy, CORE"   # names the captions should spell right
uv run vodcut bench <video> --label "..."        # time each stage, appends to BENCHMARKS.md
docker compose up -d redis      # Redis for the job system
uv run vodcut serve             # web API on http://127.0.0.1:8000/docs
uv run vodcut worker cpu        # one terminal each: a job needs a cpu and a gpu worker
uv run vodcut worker gpu
```

## Layout

```
src/vodcut/
  cli.py  config.py  doctor.py  timing.py
  ingest/    VOD download, chat parsing, media probing/decoding
  scorers/   one module per signal, all implementing the Scorer protocol
  fusion/    normalisation, weighted fusion, windowing, NMS
  eval/      Helix ground truth, matching rule, metrics, baselines, report generation
  render/    cut, 9:16 layout, ASR, caption (ASS) generation
  api/       FastAPI app, Redis queue, workers
  bench/     benchmark harness and report generation
tests/unit/  tests/integration/  tests/fixtures/
data/        gitignored: VODs, chat logs, Helix snapshots, outputs, raw eval/bench JSON
```

## Rules

- Never skip, delete, weaken, or xfail a test to make the suite pass. Fix the code. The only
  permitted xfails are the `student` tasks listed in PLAN.md, and they must be `strict=True`.
- TDD for pure logic (spike detection, fusion, NMS, timestamp math, metric math): write the
  test first, watch it fail, then implement.
- Never write a number into EVAL.md or BENCHMARKS.md by hand. Both are generated from raw
  result JSON in `data/` produced by a real run; every table row carries the git SHA and
  config hash of the run that produced it. Same for numbers quoted in INTERVIEW.md.
- Re-run the eval after every change to scoring or fusion and record before/after in EVAL.md.
- Benchmarks go in BENCHMARKS.md: median of 3 warm runs, with GPU model, driver/CUDA version,
  and ffmpeg version recorded.
- Keep PLAN.md status current: update the milestone table when a milestone starts or finishes.
- Every major technical choice gets an entry in DECISIONS.md (problem, options, choice, why,
  tradeoff accepted). Keep LEARNING.md and INTERVIEW.md in step with the code;
  they are Dan's private notes: gitignored, never committed.
- No real stream footage, chat logs, or API keys in the repo. Real data lives in `data/`;
  secrets live in `.env` (`.env.example` is committed).
- Do not implement the `student` tasks (see PLAN.md). They are reserved for Dan. Keep their
  temporary implementations clearly marked `TEMPORARY`.

## Conventions

- Time is always float seconds from the start of the VOD. Names carry the unit: `start_s`,
  `lag_s`, `hop_s`. Intervals are half-open `[start_s, end_s)`.
- Pure logic takes and returns numpy arrays / dataclasses and does no I/O, so it is testable
  without ffmpeg, a GPU, or Redis. I/O lives at the edges (ingest, render, api).
- ffmpeg commands are built as argument lists by pure functions (unit-tested) and executed by
  a single runner that logs the command and stage timing. Never use `shell=True`.
- Every pipeline stage is wrapped in `timing.stage(...)` and emits a structured log line.
- GPU features degrade gracefully: detect capability once, log the fallback, never crash.
- Config is typed (pydantic) and loaded from TOML; no magic numbers in scorer/fusion code.

## Milestone workflow

After each milestone: run all tests, lint, and mypy; have the `milestone-reviewer` subagent review the milestone
diff for bugs and untested paths; fix findings; update PLAN.md status and the learning docs;
then commit with a clear message.
