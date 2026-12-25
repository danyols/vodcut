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

---

## D7. Every signal is a z-score series on one shared 1 Hz timeline

**Problem.** Four signals with different units (dB, messages, users, cuts) and different
native rates must be combined and compared, and it must be easy to add or remove one.

**Options.**
1. Each scorer returns its own list of "interesting moments"; merge the lists.
2. Each scorer returns a dense array on a common timeline, in a common unit.

**Chose.** Option 2: `SignalSeries`, one float per second of VOD, in units of "robust standard
deviations above this stream's recent normal".

**Why.** Fusion becomes array arithmetic, an ablation is a weight set to zero, and a new signal
is one class in `scorers/registry.py`. Option 1 needs a matching rule between lists before
anything can be combined, and each scorer would need its own threshold.

**Tradeoff accepted.** 1 s resolution discards timing detail the audio has. Ground-truth clips
are 5 to 60 s long, so nothing measurable is lost. An 8-hour VOD is 28,800 floats per signal.

---

## D8. Spike detection: rolling median/MAD over the past only

**Problem.** Decide when a signal is "unusually high" for streams whose normal levels differ by
orders of magnitude and drift during the stream.

**Options.**
1. Fixed threshold per signal.
2. z-score with the whole VOD's mean and standard deviation.
3. z-score with a rolling mean and standard deviation.
4. z-score with a rolling median and MAD, from the preceding window only.

**Chose.** Option 4 (`scorers/normalize.py`), with a 5-minute window, a floor on the scale, and
no score until 30 s of history exists.

**Why.** (1) does not transfer between streamers. (2) makes a chat that grows over the stream
look like one long highlight, and uses the future. (3) is contaminated by the very spikes it is
looking for: one huge spike inflates the standard deviation and hides the next. Median and MAD
ignore a minority of outliers. Using only the past means no score depends on later events, so
the same code could run on a live stream. The scale floor matters for count data, where the
MAD is often exactly 0.

**Tradeoff accepted.** A highlight longer than about half the window becomes the new normal
and stops scoring. Medians cost more than means: the implementation builds a (rows x window)
matrix per block, which is O(n x window) work. That is fine at 28,800 x 300 and would need a
smarter structure (a sliding sorted window) for much longer windows.

---

## D9. Audio feature: RMS level in dBFS per second

**Problem.** Pick an audio measurement that rises on shouting, laughter and game climaxes.

**Options.** Peak amplitude; RMS energy; perceptual loudness (LUFS, ITU-R BS.1770); spectral
features or a trained audio-event classifier.

**Chose.** RMS in dB, per 1 s hop, from 16 kHz mono PCM streamed out of ffmpeg.

**Why.** RMS tracks sustained energy, where peak reacts to a single sample. dB makes "twice as
loud" the same step at any level, which suits a z-score. It costs one pass over the audio with
constant memory, and 16 kHz mono is also what whisper needs later. LUFS adds frequency weighting
and gating that matter for broadcast compliance, not for ranking moments within one stream.

**Tradeoff accepted.** It cannot tell a scream from loud music or a compressor pumping. That is
exactly what the single-signal ablation in EVAL.md will quantify.

---

## D10. Chat alignment: one configurable lag, applied by shifting the series

**Problem.** Viewers react after the moment: they watch a delayed stream, then type. A chat
spike at time t is evidence about roughly t minus some lag.

**Options.**
1. Ignore it.
2. Shift chat-derived series earlier by a fixed lag.
3. Estimate the lag per VOD by cross-correlating chat with audio.

**Chose.** Option 2 (`shift_earlier`, `chat_lag_s`). The first default, 25 s, was a guess. The M2
sweep on the dev VODs replaced it with 5 s; see D27 and EVAL.md.

**Why.** Chat timestamps in the replay are already VOD-relative, so there is no clock to sync,
only the reaction delay. A single shift is easy to reason about and to evaluate. Option 3 is
attractive but assumes chat and audio spikes come from the same events, which is the thing
being tested.

**Tradeoff accepted.** The true lag varies by streamer latency settings and by moment. A wrong
lag blurs agreement between chat and audio. The clip window (30 s) is wide enough to forgive a
few seconds of error.

---

## D11. Fusion: clipped weighted average, then a peaked kernel over each candidate clip

**Problem.** Turn several per-second z-score series into a score for every possible clip.

**Options.** Take the max across signals; a weighted sum; a learned combiner (logistic
regression). For the clip score: plain mean over the clip, or a weighted window.

**Chose.** Weighted average of signals clipped to `[0, z_max]`, with weights normalised over
the signals present. Clip score = correlation with a triangular kernel that peaks 65% of the
way through the clip.

**Why.** Clipping at 0 means a quiet signal cannot veto a highlight another signal sees;
clipping at `z_max` means one runaway signal cannot outvote the rest. Normalising over present
signals keeps scores comparable when there is no chat log. A plain mean scores every window
containing a spike identically, even one where the spike is the last frame; the kernel prefers
the window that puts the moment after its build-up and leaves room for the reaction. A learned
combiner needs far more labelled data than about 20 clips per VOD.

**Tradeoff accepted.** Weights are hand-set and then tuned on dev VODs, which risks
overfitting; the held-out VODs in the eval are the guard. The 65% is a judgement, exposed as
`peak_position`.

---

## D12. Scorers are pure; the pipeline loads their inputs

**Problem.** Scorers need decoded audio, scene scores, or chat. Decoding is slow I/O; scoring
is fast math. They need to be tested and timed separately.

**Options.**
1. Each scorer opens the file and decodes what it needs.
2. Scorers declare what they need (`needs = {"audio"}`); the pipeline decodes once and hands
   every scorer the same `VodContext`.

**Chose.** Option 2 (`scorers/base.py`, `pipeline.score_vod`).

**Why.** Scorers become pure functions of arrays, testable with no ffmpeg. Decode and scoring
get separate timing stages, which BENCHMARKS.md needs. Two scorers sharing an input (both chat
scorers) load it once. A scorer with weight 0 is dropped before loading, so a single-signal
ablation does not pay for the other signals' decodes.

**Tradeoff accepted.** Adding a signal that needs a new kind of input means touching
`VodContext` and the pipeline as well as the registry.

---

## D13. Scene detection on a 2 fps, 160-pixel-wide decode

**Problem.** Scene-change scoring needs decoded video, the most expensive thing to read from a
multi-hour VOD.

**Options.** Full-rate, full-resolution decode; keyframes only; a downsampled decode.

**Chose.** `fps=2,scale=160:-2` ahead of ffmpeg's scene score, in one filter chain.

**Why.** A cut is as visible at 160 pixels as at 1080, and the signal is cuts per ten seconds,
so two frames a second is enough. Dropping frames before scaling and comparing means the
expensive filters touch a tiny fraction of the pixels.

**Tradeoff accepted.** Two limits found by testing against real ffmpeg output, both kept as
comments in `tests/fixtures/make_fixture.py`: cuts closer together than the sampling interval
alias away, and ffmpeg's score suppresses a cut that immediately follows another. So rapid-fire
editing is under-counted. The decoder still has to decode every frame to produce the two it
keeps; whether NVDEC helps is a question for BENCHMARKS.md.

---

## D14. Student tasks are specified by strict expected-failure tests

**Problem.** Two pieces of core logic (the chat-rate scorer and NMS) are reserved for Dan to
write, but the pipeline has to run meanwhile, and the project rule is that tests are never
skipped or weakened.

**Options.**
1. Leave them unimplemented (`raise NotImplementedError`): the pipeline does not run.
2. Simple temporary implementations, with the real specification in tests that are skipped.
3. Temporary implementations, with the specification in tests marked `xfail(strict=True)`.

**Chose.** Option 3 (`tests/student/`).

**Why.** A skipped test is invisible. A strict expected failure is reported on every run, and
the moment the real implementation makes it pass, the suite fails until the marker is
removed, so the specification cannot be silently left switched off. Every spec test was
checked to fail against the temporary code; behaviour both versions share lives in the
ordinary unit tests.

**Tradeoff accepted.** The temporary NMS and chat scorer affect results. Any EVAL.md row
produced with them is labelled, and the eval is re-run with before/after when they are
replaced. Note that the precision@k metric, the third reserved task, arrives with M2.

---

## D15. Audio scores are held at zero while the baseline is mostly silence

**Problem.** Found in the M1 review. Twitch mutes copyrighted audio, and "starting soon"
screens are silent. Digital silence is a constant -100 dBFS, so while more than half of the
5-minute baseline is silent its median is -100 and its MAD is 0. Ordinary speech coming back
then scores a z of about 70, and the audio signal fills the top clips with "the sound came
back", which is not a highlight.

**Options.**
1. Leave it; rely on `z_max` clipping. (The clipped scores still win.)
2. Remove silent bins from the baseline before taking the median.
3. Hold the score at 0 for any bin whose baseline is at least half silence.

**Chose.** Option 3 (`audio_rms.silent_fraction_before`, computed with a cumulative sum).

**Why.** With a baseline that is mostly silence there is no trustworthy "normal" to compare
against, so the honest answer is "no opinion", the same answer as during warm-up. It is a
few lines, one pass, and does not touch the shared `rolling_robust_z` used by other signals.
Option 2 is more precise but needs masked medians in the shared routine.

**Tradeoff accepted.** A real highlight in the minutes right after a long muted stretch gets
no audio score; the chat signals can still find it. The -90 dBFS silence threshold is a
judgement.

---

## D16. Inputs that do not exist switch their signals off; they do not fail the run

**Problem.** Found in the M1 review. A video with no audio track, an audio-only file, and an
empty chat log each either crashed mid-decode or quietly shrank every score (all-zero signals
still took their share of the weights).

**Chose.** Probe the file once for its stream types, treat an empty chat log as no chat, and
run only the scorers whose inputs exist, logging which were skipped. Weights naming a signal
that does not exist are an error rather than being ignored.

**Why.** It is the same rule already used for a missing chat log and for a missing GPU:
degrade and say so. Failing on a typo'd weight, by contrast, is right because that is a
mistake in the request, not a property of the input.

**Tradeoff accepted.** Scores from a VOD with fewer signals are on the same scale but carry
less evidence; the output lists which signals ran so that is visible.

---

## D17. Ground truth is an append-only snapshot, and the eval runs offline

**Problem.** Clips lose their link to a VOD when Twitch deletes it, and new clips keep arriving
until then. Asking Twitch during an eval would give a different answer each time.

**Options.**
1. Query Twitch in every eval run.
2. Save one filtered file per VOD and overwrite it on refresh.
3. Save the raw API objects in a new timestamped file each time.

**Chose.** Option 3. `vodcut snapshot` is the only command that calls Helix. `vodcut eval` reads
the newest snapshot and records its name and hash.

**Why.** A before/after comparison is only about the code if the ground truth is identical, and
the hash proves that it was. Raw objects let a changed filtering rule be applied to old
snapshots. Overwriting could replace good data with a snapshot taken after the VOD expired.

**Tradeoff accepted.** Taking a new snapshot between two runs changes the ground truth. The
recorded hash shows it, but nothing prevents it. Files also hold the broadcaster's clips from
other VODs.

---

## D18. Downloads are checked and re-based before they are accepted

**Problem.** Found by downloading a real VOD. Twitch's fragmented MP4 segments keep the live
stream's clock: a 148 s VOD had timestamps starting at 62 s, and ffprobe reported 211 s. That
changes k, the random baseline, and pads every signal with a minute of nothing.

**Options.**
1. Subtract the start time from the duration in `probe`. Wrong for ordinary files, where
   ffprobe's duration already excludes it.
2. Measure the length by decoding. Slow, and every other tool would still see the wrong length.
3. Copy the streams into a new file that starts at 0 (`ffmpeg -c copy`), only when needed.

**Chose.** Option 3, on a `.partial` file that gets its final name last.

**Why.** It fixes the file once, for every later stage, with no re-encode. The rename means a
file under its final name is always complete, so a repeated command can skip it. Chat is parsed
before it is accepted for the same reason: its endpoint is unofficial and may change.

**Tradeoff accepted.** Disk space for two copies of the VOD while it is copied.

---

## D19. `vodcut eval` refuses doubtful inputs, and checks them all before decoding

**Problem.** Decoding a long VOD is slow, and several input mistakes (a truncated file, no chat
log, a snapshot taken mid-stream) would not crash. They would give a plausible wrong number.

**Options.** Warn and continue, as `vodcut score` does (D16); or stop.

**Chose.** Stop, before the first decode, for every VOD in the run. Leaving out chat has to be
asked for with `--no-chat`, and `--split` has no default.

**Why.** `score` serves someone who wants clips from whatever they have. An eval result is kept
and quoted, so a wrong one costs more than a refused one.

**Tradeoff accepted.** One bad VOD blocks the whole run until it is fixed or left out.

---

## D20. A clip ends at `vod_offset`, although Twitch documents it as the start

**Problem.** Found in the M2 review, before any result was recorded. Many clips had been created
before the moment they were supposed to start. Reading `vod_offset` as documented puts the
ground truth one clip length (often 30 to 60 s) too late, which makes every metric wrong and
would have pushed the chat-lag sweep towards a false answer.

**Options.**
1. Trust the documentation.
2. Infer the meaning from clip creation times.
3. Measure it: download clips and find their audio in the VOD by cross-correlation.

**Chose.** Option 3. For 20 clips from two channels, 5 to 60 s long, the clip's audio ended
between 0 and 1.8 s after `vod_offset` every time. So a clip covers
`[vod_offset - duration, vod_offset)`, clamped at 0.

**Why.** The timing evidence was strong but indirect, and did not settle short, trimmed clips.
The audio match does, and it also confirms that the downloaded video and Twitch's offsets share
the same zero.

**Tradeoff accepted.** We rely on undocumented behaviour that Twitch could change. Snapshots keep
the raw fields, so ground truth can be rebuilt without fetching anything again.

---

## D21. A download with a missing piece fails; a gap in the audio becomes silence

**Problem.** Found in the M2 review. yt-dlp leaves out a segment it cannot fetch and still
reports success. Raw PCM has no timestamps, so after a gap all later audio moved earlier while
the video stayed put.

**Chose.** Abort on a missing segment, and fill timestamp gaps with silence when decoding. Each
VOD folder is locked during a download, because two at once can produce an overlong file.

**Why.** Each of these gave a plausible file and a wrong signal, with no error.

**Tradeoff accepted.** A VOD with a segment that is permanently gone cannot be downloaded with
`vodcut download`.

---

## D22. Two vertical layouts, and "full" when nothing is known about the facecam

**Problem.** The plan assumed one facecam position per streamer. Frames from three real VODs
showed otherwise: one VOD moved between gameplay with a facecam and a full-camera scene, and
another showed no facecam in the frames checked. A fixed crop then shows a random piece of the
picture.

**Options.**
1. One facecam box per streamer.
2. Detect faces and choose the layout automatically.
3. Two layouts, chosen by whether a facecam box is given; without one, keep the whole picture.

**Chose.** Option 3. `split` puts the facecam above the gameplay. `full` puts the whole picture
over a blurred copy of itself. Boxes are fractions of the frame, not pixels.

**Why.** `full` never cuts out the thing the clip is about, so it is the safe default. Fractions
let a box measured on a 480p download work at 1080p.

**Tradeoff accepted.** The person has to say when `split` fits, and one `vodcut render` run uses
one layout for all its clips. Face detection is the natural next step.

---

## D23. Captions: one short ASS file per clip, burned in from its own folder

**Problem.** Words with timestamps have to appear on the video, in time, on Windows.

**Options.** A subtitle track beside the video; `drawtext` once per caption; libass burn-in.

**Chose.** libass burn-in of a generated ASS file. ffmpeg runs in the folder that holds the file
and is given a bare file name.

**Why.** Short-form players do not reliably show subtitle tracks. ASS separates style from text,
and one filter handles any number of captions. A full Windows path inside a filter graph needs
several levels of escaping; a bare name needs none. Spoken text is escaped so that braces cannot
turn into styling commands.

**Tradeoff accepted.** Burned-in text cannot be turned off or corrected without a new render.

---

## D24. Speech recognition proves the GPU works before relying on it

**Problem.** A missing CUDA library does not show up when the model loads, only when it first
runs, which would be in the middle of a job.

**Options.** Trust that loading worked; or run something small first.

**Chose.** After loading, transcribe one second of silence. If anything fails, log the reason and
load the model on the CPU. The encoder is chosen the same way, with doctor's test encode. One
model is shared by all clips of a run.

**Why.** It is D4's rule (verify by doing) applied where the work happens, and D5's (fall back,
loudly).

**Tradeoff accepted.** A short check on every run. The `small` model is a guess at the balance of
speed and accuracy, and has not been measured against larger ones.

---

## D25. Find clips in a small download, render them from the full-quality stream

**Problem.** A 480p download is enough for scoring and 480p VODs are a few GB each, but clips
rendered from it looked poor. The facecam was about 200 pixels wide, stretched to 1080.

**Options.**
1. Download every VOD in full quality.
2. Download just the chosen stretches in full quality, then render those files.
3. Give ffmpeg the address of the full-quality stream and let it seek there.

**Chose.** Option 3, with `vodcut render --hq`.

**Why.** Only the clip's own seconds are fetched, and there is no extra file to align or clean up.
Alignment was measured at two times that are not on a segment boundary: the sound of the stream
and of the 480p file matched exactly, so times found in one are valid in the other.

**Tradeoff accepted.** It needs the VOD to still exist on Twitch, so it is an option and not the
default. The address contains an access token, so URLs are removed from error messages. A lost
connection could end a clip early, so each clip's length is checked before it is accepted.

---

## D26. Captions get a list of expected words

**Problem.** The first real clip spelled "lowkey" as "Loki". The model does not expect slang.

**Options.** A larger model; or a list of expected words (`hotwords`) for the small one.

**Chose.** The list, in `[render] hotwords`, with a short default.

**Why.** On the one clip where the error was heard, the list fixed it with the `small` model, and
`large-v3-turbo` without the list still wrote "Loki". The large model also left out speech in a
noisy clip that the small one caught.

**Tradeoff accepted.** This was judged by eye on three clips, not measured. The list also changed
other words, not always for the better. A real comparison needs hand-written transcripts.

---

## D27. Chat lag: 5 s, the middle of a plateau

**Problem.** The 25 s default was a guess made before there was any data (D10).

**Options.** The single best lag in the sweep; a value inside the range where results are stable; a
lag per VOD.

**Chose.** 5 s for every VOD.

**Why.** In the sweep in EVAL.md, all three chat-dependent methods hold up from 0 to about 15 s and
get worse from 20 to 25 s on, most of all on the VOD with few viewer clips. Within the plateau the
differences are one or two clips, which is noise, so picking the top number would be fitting to it.
5 s sits well inside the plateau, and also fits what the review saw in one clear moment: chat
reacting to a basket within about 5 s.

**Tradeoff accepted.** Three dev VODs is a small sample, and the sweep ran with the temporary
chat-rate scorer and NMS. Repeat it when those are replaced. 0 s would have scored about the same.

---

## D28. Clips with a dark picture are skipped when rendering, not when scoring

**Problem.** Dan judged five real clips. One was useless: the lights were off in the room, so it
was loud and chat was busy, but there was almost nothing to see.

**Options.** A darkness signal in the fusion; a filter on the ranked clips before rendering.

**Chose.** The filter. A clip that is dark for more than half its length is passed over and the
next best takes its place (`[render] max_dark_frac`). Asking for a time with `--at` is never filtered.

**Why.** Viewers do clip dark moments, so a signal would work against the ground truth. "Did
something happen" and "can it be posted" are different questions, and only the second is about the
picture. It is also cheap: only the top few candidates are decoded, at 2 tiny frames per second.

**Tradeoff accepted.** The eval does not see this filter, so its numbers describe the ranking and
not the rendered set. The limit was checked on five clips only.

---

## D29. The job queue: ownership is a list entry, checked in the same transaction

**Problem.** A job takes minutes to hours. Workers get killed, PCs go to sleep, Redis restarts. No
job may be lost, and a worker that comes back late must not overwrite its replacement's result.

**Options.** A queue library (RQ needs `fork`, Celery does not support Windows, `arq` hides the part
worth understanding); Lua scripts inside Redis; plain commands with `WATCH` / `MULTI`.

**Chose.** A small hand-written queue. `BLMOVE` takes a job off the queue and puts it on the worker's
own list in one step. A heartbeat key expires if the worker dies, and any other worker then puts its
jobs back. Every report first checks, in the same `WATCH` transaction, that the job is still on the
reporting worker's list.

**Why.** The list entry already says who owns the job, so no separate token is needed. `WATCH`
retries when something changed in between; there is almost no contention here, so that is cheap, and
the logic stays in typed Python where it can be tested.

**Tradeoff accepted.** Delivery is at-least-once: a job can run twice. So each stage writes to a
temporary name, renames when complete, and skips what already exists. Failed jobs wait 10 s, then
20 s, and are given up after three attempts. Errors about the input itself are not retried.

---

## D30. The GPU belongs to a worker, not to a job

**Problem.** PLAN.md 3.6 asked for separate limits on speech recognition and on NVENC sessions.

**Options.** Two semaphores, taken around each step; one lock held for the length of a job; one lock
held for as long as the worker lives.

**Chose.** The last. A second GPU worker waits and takes over if the first one goes away.

**Why.** What fills the 8 GB is the loaded speech model, and it stays loaded between jobs to save
the loading time. A lock released between jobs would let two workers each keep a model in memory.

**Tradeoff accepted.** Speech recognition for one clip never overlaps with encoding another, which
might be faster. M5 can measure whether that is worth having. The lock expires after 30 s without a
heartbeat. If the PC sleeps longer than that in the middle of a job, a second worker can take over
while the first finishes its job, and both use the GPU until then. The first one's report is refused.

---

## D31. Names for the captions: a short list per streamer, not one long list

**Problem.** The most common caption mistakes were names: "Shibu" for Chibu, "Lacey" for Lacy.

**Options.** One list of about a hundred well-known streamers for every video; a short list per
streamer; correcting the text afterwards by similarity.

**Chose.** A short list per streamer in `<data>/names.json`, edited with `vodcut names`. The chat log
says whose VOD it is. At most 30 names.

**Why.** On nine real clips the long list spelled some names right, but it also wrote a name that
nobody said, glued words together ("theCore") and lost half of one clip's speech. It was 411 tokens,
and the library keeps only the first 223 or so. The short list fixed the names without those effects.

**Tradeoff accepted.** Someone has to type the names, and the comparison was by eye. The model still
misses a name it cannot hear, such as "Lacy" said quickly.

---

## D32. Caption times are checked with a second pass when there is a long pause

**Problem.** In one clip "Next" was shown at 2.5 s and said at 6.0 s. Silence is cut out before
recognition. Crowd noise before the cut was taken for speech, and the word was placed on it.

**Options.** Do not cut silence; tune the silence detector; recognise a second time without cutting
and use only its times.

**Chose.** The second pass, only for clips with a gap of over 1 s between words, and only to move the
words right before a gap.

**Why.** Without cutting, the model invented whole sentences over music with no speech. Its times were
right in the case that was checked, though. Of 858 words compared in 19 clips, 17 differed by more
than half a second, so a narrow correction is enough.

**Tradeoff accepted.** Recognition takes about twice as long for those clips. A word that the two
passes hear differently is not corrected.

---

## D33. Scene detection is off by default

**Problem.** In a real job, finding scene cuts took 78 of the roughly 90 seconds spent choosing
clips from a 3.4 h VOD.

**Options.** Decode on the GPU; read only keyframes; split the video and decode the parts at once;
stop using the signal.

**Chose.** To stop using it. The scorer stays, with weight 0, and can be switched on in a config file.

**Why.** A quick trial showed the first three do not solve it. At 480p, decoding on the GPU was
slower than on the CPU. Keyframes come every 2 s here, and comparing only those reports about four
times as many cuts, which is a different signal. Splitting gives identical output but gained little,
because one ffmpeg already keeps the CPU busy. Removing the signal, on the other hand, cost nothing
measurable: in EVAL.md, fusion without it is one good clip worse on one dev VOD and two better on
each of the other two. That is within chance, so the claim is "not worse", not "better".

**Tradeoff accepted.** Three dev VODs of three streamers. For a stream edited live with many cuts the
signal could still help. A video with no sound and no chat can no longer be scored by default.

---

## D34. A simple mode for one person: a page and one thread, no Redis

**Problem.** Using the job system meant Docker, Redis and three terminals. That is a lot for one
person making clips on one PC.

**Options.** Keep only the full system; run it against an in-memory stand-in for Redis; a small
separate job list for a single process.

**Chose.** The last: `vodcut app`. The web API and the work itself (`Stages`) are shared. Only the
part that hands out jobs differs.

**Why.** The Redis queue solves problems that appear with several processes: who owns a job, and what
if they die. With one process there is one owner, and saving each job as a file is enough to go on
after a restart. The stages were already safe to repeat, so resuming came for free.

**Tradeoff accepted.** Two ways to run jobs to keep working. One job at a time, and a failed job waits
for a click on "Try again" instead of being retried by itself.

---

## D35. Full-quality clips are made from downloaded pieces, not by seeking in the stream

**Problem.** In one clip the captions were about 10 s ahead of the speech. The captions were made from
the downloaded file and the clip from Twitch's stream, and the two were different moments. Twitch
serves a VOD in pieces of about 10 s. In 4 of the 13 places checked, ffmpeg started the stream one
whole piece too early.

**Options.** Take the sound for the captions from the stream too; correct the time by comparing the
sound of both; download the pieces that are needed and cut from those.

**Chose.** The last. The pieces are joined into a small local file with a clock that starts at 0, and
both the speech recognition and the clip use that file.

**Why.** The first option would give matching captions on the wrong moment. Cutting from a local file
is the path that already worked. With one source for both, captions and clip cannot drift apart.
Checked against the full download, both clips tried were within 0.02 s.

**Tradeoff accepted.** The playlist is read by vodcut itself, and a form it does not know is refused.
Up to two pieces more than needed are downloaded per clip.

---

## D36. A larger speech model, and three caption styles

**Problem.** The "small" model wrote "Jason The -" for "Jason the Ween" and cut words in half
("Sub" / "-Athon II"). One look for the captions does not suit every clip.

**Options.** For the words: small, medium or large-v3-turbo. For the look: free choice of font, size
and colour, or a few fixed styles.

**Chose.** large-v3-turbo, and three styles: plain, highlight (the spoken word is yellow) and big (one
or two words in capitals). Pieces of a word are joined again, and a sentence end starts a new caption.

**Why.** On the two clips that showed the problem, the larger model got the words right that the small
one missed. The full name also had to be on the streamer's list of names. Three styles that are known
to be readable are easier to choose from than settings.

**Tradeoff accepted.** Judged on two clips, not measured on a labelled set. The model is a 1.6 GB
download, kept in the data folder. In BENCHMARKS.md it is slower than the small model without a GPU.
With one it was faster on the sample, where it needed one run and the small model two.
