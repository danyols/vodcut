# vodcut — plan

Status: **approved 2026-11-16**. Working through milestones in order.

| Milestone | Scope | Status |
|---|---|---|
| M0 | `doctor`, repo scaffold, test setup | **done** 2026-11-16 (reviewed; ffmpeg + NVENC checks still to be confirmed on this machine once ffmpeg is installed) |
| M1 | Offline scoring on local file + chat JSON | **done** 2026-11-16 (reviewed, findings fixed) |
| M2 | Eval harness against Helix clips | in progress. Done and tested: matching rule, moments, metrics, random baseline, Helix client, harness with ablations, report generator, EVAL.md rules, `vodcut download` (checked 2026-12-24 on a real 148 s public VOD, video and chat), `vodcut snapshot` (run by Dan against the real API 2026-12-24), `vodcut eval` (on the fixture). `vodcut sweep-lag`. First eval and the lag sweep recorded on the dev VODs; chat lag set to 5 s. Still to do: the held-out test VODs, once the settings are final and the student tasks are in. Reviewed by two subagents 2026-12-24, findings fixed. |
| M3 | Render: NVENC, captions, 9:16 | **done** 2026-12-24. Tested: both layouts, captions, ASR with CPU fallback, encoder choice, `vodcut render` (with `--hq` for full-quality picture), `vodcut frame`. Real 20 s clip rendered with NVENC and GPU ASR 2026-12-24; Dan confirmed the captions are in step. Reviewed by a subagent, findings fixed. |
| M4 | Job queue + API | **done** 2026-12-25. Tested: queue, dead-worker recovery (a real process killed), resume, API. Real run on Redis 7.0.15 and a real VOD on the desktop PC: a job sent over HTTP, the GPU worker killed after its first clip, and another worker finishing it. Reviewed by a subagent, findings fixed. Not tested: Redis in Docker (not installed on that PC) and Ctrl+C from a real Windows console. |
| M5 | Benchmarks | **done** 2026-12-25 for the desktop PC (RTX 2080). `vodcut bench`, BENCHMARKS.md, INTERVIEW.md. Scene detection turned off by default as a result (D33). Reviewed by a subagent, findings fixed. Not done: a run on the laptop, and moving render filters to the GPU. |
| Stretch | Search-first mode (transcript + OCR) | after M5 only |

## 1. What I found on this machine

Checked on 2026-11-16, before planning:

| Item | Found | Consequence |
|---|---|---|
| GPU | RTX 4060 Laptop, 8 GB VRAM, driver 536.45 | 8 GB limits concurrent GPU work (see 3.6). **Confirmed by `doctor`'s test encode: ffmpeg 9.0.2 needs driver 610.00 or newer (NVENC API 13.1; the installed driver provides 12.1). NVENC is unavailable until Dan updates the driver; libx264 fallback is used meanwhile.** Whisper GPU inference works on the current driver. |
| Python | 3.14 only | Use `uv` to pin and install 3.11. |
| ffmpeg | installed 2026-11-16: 9.0.2 full build (winget) | NVDEC and libass present. |
| Docker | 29.9.2 | Redis runs in Docker; no WSL setup needed. |
| WSL | Ubuntu, WSL2 | Available as a fallback, not used. |

**Second PC (found 2026-12-24).** The table above describes the laptop. M2 and M3 work since
2026-12-24 ran on a desktop: RTX 2080, 8 GB, driver 610.88. NVENC and GPU whisper both work
there. Benchmarks (M5) must name the machine, and never mix the two in one table.

Decision: **run natively on Windows**, Redis in Docker. Native gives direct NVENC/CUDA access
with no GPU passthrough layer to debug. The cost is that some Python queue libraries do not
support Windows (see 3.5).

## 2. Twitch API check (done against the live docs, 2026-11-16)

Get Clips (`GET /helix/clips`), app access token is sufficient:

- `video_id`: empty string if the VOD is not available.
- `vod_offset`: documented as integer seconds to where the clip **starts** in the VOD (**wrong: it is
  where the clip ends**, measured 2026-12-24, DECISIONS.md D20); `null` if the VOD is
  unavailable or the offset has not been set yet (set some minutes after clip creation).
- `duration`: float seconds, 0.1 precision.
- Query by `broadcaster_id` with `started_at` / `ended_at` (RFC3339, truncated to the minute).
  If `ended_at` is omitted the window is `started_at` + 1 week. `first` max 100.
- There is no filter by video. Results are sorted by view count, and one query pages to
  **about 1,000 results at most**; the docs say to narrow the time window to get more.
- Rate limit: token bucket, `Ratelimit-Limit/Remaining/Reset` headers, HTTP 429 when empty.
  The docs do not state a fixed points-per-minute number, so the client reads the headers.

What this forces in the design:

1. Fetch by broadcaster in time slices (start at the VOD's `created_at`, 1-day slices, split a
   slice further if it returns ~1,000), then filter client-side to `video_id == target`.
2. The time filter is on clip *creation* time, and clips can be cut from a VOD days later, so
   the sweep runs from VOD start to now, not just the stream's duration.
3. Ground truth only exists while the VOD exists. Every Helix response is snapshotted to
   `data/helix/` so an eval can be re-run offline, forever, on the same ground truth.
4. Drop clips with empty `video_id` or null `vod_offset`; report how many were dropped.

## 3. Architecture

```
ingest ──► scorers (N signals, same timeline) ──► fusion ──► ranked windows ──► render
  │                                                 │
  └─ VOD, chat, audio PCM, scene scores             └──► eval (vs Helix clips, vs baselines)

api (FastAPI) ──► Redis ──► workers: run the stages above, log per-stage timing
```

### 3.1 The one contract everything shares

Every scorer returns a `SignalSeries`: a float array sampled on a common **1 Hz timeline**
(`hop_s = 1.0`) covering the whole VOD. That makes scorers interchangeable, fusion a plain
array operation, and ablations trivial (set a weight to zero).

```python
class Scorer(Protocol):
    name: str

    def score(self, ctx: VodContext) -> SignalSeries: ...
```

Tradeoff: 1 s resolution is coarser than the audio allows, but ground-truth clips are 5–60 s
long, so finer resolution buys nothing measurable and costs memory on 8-hour VODs.

### 3.2 Signals

All four are normalised the same way: **robust z-score against a trailing baseline**
(rolling median and MAD over ~5 min). A fixed threshold fails because a loud streamer and a
quiet one, or a 200-viewer chat and a 20k-viewer chat, sit at different levels.

| Scorer | Raw measurement | Notes |
|---|---|---|
| `audio_rms` | RMS energy (dBFS) per 1 s of 16 kHz mono PCM, streamed from an ffmpeg pipe | Never loads the whole track into memory. |
| `chat_rate` | Messages per second | Shifted earlier by `lag_s` (default 5 s, from the M2 sweep) because chat reacts late. **Student task.** |
| `keyword_burst` | Messages matching a configurable emote/keyword lexicon, counted by unique chatter | Unique-chatter counting resists one user spamming. Same lag shift. |
| `scene_change` | ffmpeg scene score on a 2 fps, downscaled decode; cuts per 10 s | Off by default since M5: slowest signal, no measurable gain (DECISIONS.md D33). |

The chat lag is a config value, not a constant: M2 sweeps it on the dev VODs and records the
result in EVAL.md.

### 3.3 Fusion

1. Clip each z-score to `[0, z_max]` so one runaway signal cannot dominate.
2. Weighted sum with configurable weights.
3. Score every possible clip start by correlating with a triangular kernel the length of a
   clip, peaking 65% of the way through (configurable), so the best window puts the moment
   after its build-up. (Changed in M1 from "boxcar mean + pre-roll": a plain mean scores
   every window containing a spike identically. See DECISIONS.md D11.)
4. Every start with a positive score is a candidate.
5. Greedy 1-D **NMS** on temporal IoU: keep the best, drop anything overlapping it too much,
   repeat. **Student task.**

Alternative considered: a learned combiner (logistic regression on the signals). Rejected for
v1: roughly 20 clips per VOD is too little data, and fixed weights are explainable and easy to
ablate. It is the natural "what would you do next" answer.

### 3.4 Render

One ffmpeg process per clip:

- `-ss` before `-i` for fast seek, re-encode (so cuts are frame-accurate, unlike stream copy).
- `filter_complex`: crop facecam box → scale to 1080x608 (top); crop gameplay → scale to
  1080x1312 (bottom); `vstack` → 1080x1920; burn captions with libass.
- Encode `h264_nvenc`; fall back to `libx264` if the capability probe failed.
- Two layouts (changed in M3, DECISIONS.md D22): with a facecam box, the split above; without
  one, the whole picture over a blurred copy. Streams switch scenes within a VOD, so the box
  belongs to a clip or a config file, not to a streamer. No auto-detection in v1.

Captions: faster-whisper runs **only on the selected clips**, not the whole VOD. That is the
single biggest performance decision in the project: ASR cost scales with minutes of output,
not hours of input. Word timestamps are grouped into short caption chunks and written as an
ASS file; the grouping and timestamp math is pure logic under TDD.

Honest limitation, to be measured in M5: crop/scale/subtitle filters run on the CPU, so
frames go GPU decode → CPU filters → GPU encode. A fully on-GPU path (`scale_cuda`) exists but
libass burn-in needs CPU frames anyway. BENCHMARKS.md will show where the time actually goes.

### 3.5 Job system

- FastAPI: `POST /jobs`, `GET /jobs/{id}` (state + per-stage timings), `GET /jobs/{id}/clips`.
- Queue: a **small hand-written reliable queue on Redis** (about 200 lines): `BLMOVE` from a
  pending list to a per-worker processing list, job state in a hash, heartbeat plus a reaper
  that requeues jobs from dead workers, bounded retries.

Why not a library: RQ needs `fork()` and does not run on native Windows; Celery does not
support Windows either. `arq` works but hides exactly the parts worth explaining in an
interview (at-least-once delivery, visibility timeout, idempotent stages). Tradeoff accepted:
we own the failure-handling code, so it gets thorough tests (using `fakeredis`).

### 3.6 Concurrency on one 8 GB GPU

"Parallel workers" cannot mean N copies of everything. Two lanes:

- **CPU lane**, N workers: download, chat parsing, audio/scene scoring, fusion.
- **GPU lane**, one worker at a time, guarded by a lock in Redis (changed in M4 from two
  semaphores, DECISIONS.md D30: the loaded model holds VRAM between jobs).

Stages are idempotent and write to `data/jobs/<id>/<stage>/`, so a retried job resumes from
the last finished stage instead of re-downloading a multi-GB VOD.

### 3.7 Ingest

- VOD: `yt-dlp`. Chat: `TwitchDownloaderCLI` JSON. It relies on an unofficial Twitch endpoint
  and can break, so it sits behind a parser adapter; a local file plus chat JSON always works.
- Chat timestamps are already VOD-relative (`content_offset_seconds`), so alignment is only
  the lag shift, not clock sync.

## 4. Evaluation design (the centerpiece)

Proposed rules, to be finalised in EVAL.md in M2:

- **Ground-truth moments.** Many viewers clip the same moment. Overlapping clips are merged
  into one *moment*, otherwise one viral moment counts 30 times and inflates recall.
- **Matching rule.** A predicted window matches a moment if they overlap by at least 50% of
  the shorter of the two. Not IoU: IoU punishes length mismatch, and whether we emitted 30 s
  where a viewer clipped 12 s is not the question being asked.
- **Fixed prediction length (30 s) for every method**, including baselines, so no method can
  win by emitting longer windows.
- **k = 5 per VOD hour**, rounded up. Scaling with length keeps a 2-hour and an 8-hour VOD
  comparable; a fixed k would make long VODs look artificially precise.
- **Metrics.** precision@k = matched predictions / k. recall@k = moments hit / moments. Each
  moment can be credited once.
- **Baselines.** Random windows (mean and 95% interval over 1,000 seeds, same k and length),
  and each signal alone.
- **Dev/test split.** Weights and chat lag are tuned on dev VODs only; headline numbers come
  from held-out VODs. Without this the results table is just overfitting.
- **Eligibility.** At least 20 usable clips per VOD.
- **Stated limitation.** Viewer clips are incomplete: a good unclipped moment counts as a
  miss, so precision is a lower bound. Clips also skew toward large, active chats.

Every eval run writes `data/eval/<run_id>.json` (git SHA, config hash, per-VOD numbers);
EVAL.md tables are generated from those files, never typed.

## 5. Testing

- `tests/unit`: pure logic on arrays and dataclasses. No ffmpeg, GPU, Redis, or network.
- `tests/integration`: ffmpeg, fixture video, fakeredis.
- Fixture: a script generates a ~30 s video (test pattern + tone, a loud burst and a hard cut
  at known times) plus a synthetic chat log with a burst that trails the audio burst by the
  lag. The small outputs are committed so tests are deterministic.
- Helix client is tested against recorded-shape fake responses, including pagination, the
  1,000 cap, null offsets, and 429 handling.

## 6. Student tasks (reserved for Dan)

| Task | Temporary implementation | What the real one must do |
|---|---|---|
| `scorers/chat_rate.py` | z-score against the whole-VOD mean | Rolling robust baseline, lag shift, edge handling |
| `eval/metrics.py: precision_at_k` | none: **done** 2026-12-24, by Claude at Dan's request | Fewer than k predictions (still divide by k), no predictions, k <= 0 |
| `fusion/nms.py` | Minimum-gap filter | Greedy NMS on temporal IoU |

Each has a spec test file marked `xfail(strict=True)` with a TODO describing the task. Strict
xfail keeps them visible in every test run and makes the suite **fail** the moment a real
implementation passes, which forces removing the marker. Nothing is hidden or skipped.

Because the temporary metric and NMS affect eval numbers, EVAL.md rows produced with them are
labelled, and the eval is re-run with before/after once the real versions land.

## 7. Milestones and exit criteria

**M0 — doctor + scaffold.** `uv` project, ruff, mypy, pytest, `.gitignore`, `.env.example`,
`docker-compose.yml` for Redis. `vodcut doctor` checks OS, Python, GPU/driver, ffmpeg presence
and a real NVENC test encode, faster-whisper CUDA load, Redis reachability; prints the exact
install command for each failure. Seeds DECISIONS.md and LEARNING.md.
*Exit:* doctor runs and reports accurately on this machine; tests green.

**M1 — offline scoring.** Fixture generator, the four scorers, normalisation, fusion, NMS,
`vodcut score <video> --chat <json>` printing ranked windows as JSON.
*Exit:* on the fixture, the top window contains the planted burst; unit tests for every scorer.

**M2 — eval harness.** Helix client with snapshots, moment merging, matching, metrics,
baselines, ablations, report generator, EVAL.md. Lag sweep on dev VODs.
*Exit:* results table from real VODs, or, if credentials are still missing, a harness fully
tested on synthetic ground truth and an EVAL.md that says no real results exist yet.

**M3 — render.** ffmpeg command builders, encoder fallback, ASR, ASS captions, 9:16 layout.
*Exit:* fixture renders to a valid 1080x1920 file on both NVENC and libx264 paths.

**M4 — job queue + API.** Reliable queue, lanes, reaper, stage resume, timing logs, API.
*Exit:* a job submitted over HTTP produces clips; a worker killed mid-job is recovered.

**M5 — benchmarks.** `vodcut bench`: 1 cold + 3 warm runs per stage, median, GPU vs CPU,
NVENC vs libx264, environment captured. Generates BENCHMARKS.md. Then INTERVIEW.md, written
only from measured numbers.
*Exit:* BENCHMARKS.md and INTERVIEW.md complete; download time flagged as network-dependent.

Docs (DECISIONS.md, LEARNING.md) grow with each milestone rather than being written at the end.

## 8. What I need from you

| When | What |
|---|---|
| M0 | Run the installs `doctor` lists (ffmpeg; likely an NVIDIA driver update). I will not install system software without asking. |
| M2 | Twitch app Client ID + Secret (dev.twitch.tv → Register Your Application) in `.env`. |
| M2 | About 6 recent VOD IDs across 2–3 streamers (3 dev, 3 test), each likely to have 20+ clips. VODs expire, so pick ones from the last few days. |
| M3 | Facecam box for the clips that need the split layout. Measure it on the grid drawn by `vodcut frame <video> <time>`. |

Work that does not depend on these continues while they are pending.

## 9. Risks

- **Old driver vs NVENC.** Caught by doctor's test encode; fix is a driver update.
- **faster-whisper CUDA on Windows** needs cuBLAS and cuDNN DLLs on the path; doctor verifies
  by loading a tiny model on the GPU, and CPU fallback keeps the pipeline working.
- **VOD expiry** erases ground truth. Mitigated by Helix snapshots plus keeping the VOD in `data/`.
- **Windows path escaping in ffmpeg's `subtitles` filter** is a known source of bugs; covered
  by a dedicated unit test on the command builder and an integration render.
- **Weak eval result.** Possible, and fine: an honest table showing which signals beat random
  and which do not is a better interview story than an unexplained good number.

## 10. Known limitations carried forward (from the M1 review, not fixed)

- Scene detection still decodes every source frame; expected to dominate scoring time on a
  real 1080p60 VOD. To be measured in M5, with keyframe-only and NVDEC decode as candidates.
- Audio and scene detection are two separate passes over the file.
- `rolling_robust_z` costs rows x window. Fine at the defaults (28,800 x 300 in about 0.6 s);
  a much wider window or finer hop would want a sliding sorted window.
- ffmpeg subprocesses have no timeout.
- `window_s` that is not a multiple of `hop_s` is rounded to whole bins.
- Chat messages with no commenter all count as one user in the keyword scorer.
- A chat log that covers only part of the VOD, and the last `chat_lag_s` seconds of every
  VOD, contribute zeros for the chat signals while still taking their share of the weights.
- `vodcut score` on a fragmented MP4 whose timestamps do not start at 0 overstates its length.
  `vodcut download` fixes such files (DECISIONS.md D18); files from elsewhere are not checked.
- Every eval run decodes each VOD again. A cache was considered and not built: 480p VODs
  decode fast enough that a run over the dev VODs takes minutes.
- `timing.stage` log lines are shown by `vodcut worker` only; other commands print timings as JSON.
- If the reply to `POST /jobs` is lost on the way back, sending it again makes a second job.
- Job records and their clips are never deleted automatically.
- If yt-dlp is interrupted during its final container fix-up, a re-run skips that step.
- `vodcut render`: if one clip of a run fails, the run stops. Clips already finished stay on disk
  but are not listed. A variable-frame-rate source can lose some frames, though not sync.
