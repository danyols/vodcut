# Evaluation

How vodcut's clip suggestions are measured, why the rules are what they are, and the results.

Nothing below the "Results" heading is typed by hand: it is generated from run records in
`data/eval/`. If it says there are no runs yet, there are no real results.

## Running it

    uv run vodcut snapshot <vod> <vod> ...                  # save ground truth; do this first, it expires
    uv run vodcut download <vod> --max-height 480           # video + chat, once per VOD
    uv run vodcut eval <id> <id> ... --split dev --label "what this run is"
    uv run vodcut sweep-lag <id> <id> ...                   # try several chat lags, dev VODs only

`eval` never contacts Twitch. It uses the newest snapshot of each VOD, and records that
snapshot's name and hash with the results. Use the same `--max-height` for every VOD and every
run being compared, because scene detection reads the picture. Mixed resolutions within a run
are refused, and the height is recorded.

## The question

Given a VOD, vodcut returns a ranked list of fixed-length clips. Are those the moments viewers
themselves thought were worth clipping?

## Ground truth

Viewer-created clips from the Twitch Helix API (`Get Clips`), filtered to the target VOD.

- A clip covers `[vod_offset - duration, vod_offset)`. Twitch documents `vod_offset` as where the
  clip starts, but it is where the clip ends: 20 of 20 clips located in their VODs by audio
  ended within 2 s of it (DECISIONS.md D20).
- Clips are dropped, and counted in every result, when they belong to another VOD, have an
  empty `video_id` (the VOD is gone), or have a null `vod_offset` (not computed yet).
- Twitch has no "clips of this video" query. Clips are fetched by broadcaster in time slices
  from the VOD's start until now, because the time filter is on when the clip was *created*,
  and viewers clip from a VOD for days afterwards. One query returns about 1,000 results at
  most, so a slice that comes back full is split and re-queried.
- The raw API responses are saved under `data/helix/`. Ground truth disappears when Twitch
  deletes the VOD, and the snapshot is what lets a result be reproduced later.

- Snapshots are never overwritten. Clips lose their link to a VOD when Twitch deletes it, so a
  later snapshot can hold less than an earlier one.
- The run is refused if the video file and Twitch disagree on the VOD's length by more than
  60 s: k and the random baseline depend on length, and clips past the end of a truncated file
  could never be found.
- The run is also refused if the chat log is missing, unless `--no-chat` is given. The results
  then list the signals that could not run.

**Moments.** Overlapping clips are merged into one *moment*. Thirty viewers clipping the same
play is one thing found, not thirty. Without merging, recall would mostly measure whether the
single most famous moment was found.

**Eligibility.** A VOD needs at least 20 usable clips. Below that, one clip more or less moves
the numbers too much to report. Ineligible VODs are still shown, marked, for debugging.

## Matching rule

A predicted clip matches a moment if the two overlap by **at least 50% of the shorter one**.

- Not IoU. A 30 s prediction that fully contains a 12 s viewer clip has IoU 0.4 and would fail
  a 0.5 threshold, though it plainly found the moment. IoU also measures length agreement,
  which is not the question.
- "Of the shorter" could be gamed by predicting very long clips. It cannot be here: **every
  method, the baselines included, returns clips of the same fixed length** (30 s).
- A long merged moment (many chained clips) is easy to hit. That is accepted: every second of
  it was clipped by someone. The random baseline is hit by it equally, so the comparison
  stays fair.

## Metrics

- **precision@k**: of the k clips returned, the fraction that match any moment. If a method
  returns fewer than k, the missing ones count as wrong.
- **recall**: of the moments, the fraction matched by at least one returned clip. A moment
  counts once however many clips land on it.

**k = 5 per hour of VOD, rounded up.** A fixed k would make long VODs look better: finding 10
good moments in 8 hours is easier than in 1. Scaling k with length asks the same thing of
every VOD, "the best five moments of each hour", which is also how the tool would be used.
Five an hour is about the density of viewer clips on an active stream and a realistic number
of clips to review. It is a setting (`clips_per_hour`), and is recorded with every run.

Because k is capped, recall is capped too: with 100 moments and 17 clips, most moments cannot be
found (one clip can match two neighbouring moments, so the ceiling is a little above 17/100).
Compare recall against the random row, not against 1.0.

## Baselines, always shown together

Every results table has these rows, for the same VOD, k, and clip length:

- **fusion**: all signals with the configured weights.
- **each signal alone**: the ablations. They show which signals carry the result and which
  add nothing.
- **random**: k non-overlapping random clips, mean and 95% range over 1,000 seeded trials.

The random row is what gives the others meaning. On a VOD where viewers clipped a third of the
runtime, random scores about 0.33 precision, and a method scoring 0.40 has found very little.
On the busiest channels viewers clip about half of the stream. Each VOD's results therefore say
how much of it the moments cover, and a precision is only ever compared with the random row of
the same VOD.

## Tuning without fooling ourselves

Weights and the chat lag are tuned on **dev VODs** only. Headline numbers come from **held-out
VODs** that were not looked at while tuning. `--split dev|test` is required, and every run
records it along with the VODs used. A VOD already recorded under one split is refused under the
other, and `sweep-lag` always counts as dev.

## What these numbers cannot tell you

- **Precision is a lower bound.** Viewers do not clip every good moment. A clip vodcut finds
  that nobody happened to clip counts as wrong.
- **Viewer clips are biased** toward large, active chats and toward what is funny or shocking,
  and are 5 to 60 seconds long.
- **The chat signal and the ground truth share a cause.** Excited viewers both type and clip.
  A chat signal that scores well is partly measuring that, not insight into the video. The
  audio-only and scene-only rows are the ones free of this.
- A handful of VODs from a few streamers is a small sample. Results are per VOD so the spread
  is visible; no average is reported without the per-VOD numbers beside it.

## Change log rule

After any change to scoring or fusion, the eval is re-run on the same VODs and snapshots, and
a new run is appended below with a label saying what changed. Earlier runs are never edited or
removed, so the before and after sit one above the other.

## Results

<!-- BEGIN GENERATED RESULTS: do not edit by hand -->

### first run, default settings (2026-12-25T07:49:11Z)

Commit `5a2257e`, config `d6aa02078698`, dev VODs.
- VOD 2962608313: ground truth `20261225T063745Z.json` (sha256 `b33318339bca`), 480p video
- VOD 2967957756: ground truth `20261225T064143Z.json` (sha256 `209e4b913bbd`), 480p video
- VOD 2964885773: ground truth `20261225T072833Z.json` (sha256 `a216fdf91b88`), 480p video

**Produced with temporary implementations of: chat_rate scorer, nms.** Re-run and record before/after when they are replaced.

**VOD 2962608313**: 3.37 h, 326 usable clips in 113 moments, k = 17, 30 s windows. Moments cover 47% of the VOD; the longest is 209 s. Dropped: 1660 other_video, 1 no_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.76 | 0.10 | 17 | |
| audio_rms only | 0.94 | 0.12 | 17 | |
| chat_rate only | 0.71 | 0.10 | 17 | |
| keyword_burst only | 0.53 | 0.08 | 17 | |
| scene_change only | 0.59 | 0.08 | 17 | |
| random | 0.48 [0.24, 0.71] | 0.07 [0.04, 0.11] | 17 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2967957756**: 5.42 h, 446 usable clips in 163 moments, k = 28, 30 s windows. Moments cover 54% of the VOD; the longest is 452 s. Dropped: 21 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.79 | 0.12 | 28 | |
| audio_rms only | 0.57 | 0.10 | 28 | |
| chat_rate only | 0.64 | 0.10 | 28 | |
| keyword_burst only | 0.68 | 0.09 | 28 | |
| scene_change only | 0.64 | 0.10 | 28 | |
| random | 0.55 [0.39, 0.71] | 0.09 [0.06, 0.12] | 28 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2964885773**: 6.13 h, 39 usable clips in 36 moments, k = 31, 30 s windows. Moments cover 6% of the VOD; the longest is 62 s. Dropped: 115 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.13 | 0.11 | 31 | |
| audio_rms only | 0.26 | 0.17 | 31 | |
| chat_rate only | 0.13 | 0.11 | 31 | |
| keyword_burst only | 0.13 | 0.11 | 31 | |
| scene_change only | 0.06 | 0.06 | 31 | |
| random | 0.06 [0.00, 0.16] | 0.05 [0.00, 0.14] | 31 | mean and 95% range over 1000 trials, seed 0 |

### chat lag sweep (2026-12-25T07:57:29Z)

Commit `5a2257e`, config `d6aa02078698`, dev VODs.
- VOD 2962608313: ground truth `20261225T063745Z.json` (sha256 `b33318339bca`), 480p video
- VOD 2967957756: ground truth `20261225T064143Z.json` (sha256 `209e4b913bbd`), 480p video
- VOD 2964885773: ground truth `20261225T072833Z.json` (sha256 `a216fdf91b88`), 480p video

**Produced with temporary implementations of: chat_rate scorer, nms.** Re-run and record before/after when they are replaced.

Each cell is precision@k / recall.
- VOD 2962608313: 3.37 h, 326 usable clips in 113 moments, k = 17.
- VOD 2967957756: 5.42 h, 446 usable clips in 163 moments, k = 28.
- VOD 2964885773: 6.13 h, 39 usable clips in 36 moments, k = 31.

**fusion**

| chat lag | VOD 2962608313 | VOD 2967957756 | VOD 2964885773 | mean |
|---|---|---|---|---|
| 0 s | 0.76 / 0.10 | 0.75 / 0.11 | 0.42 / 0.33 | 0.64 / 0.18 |
| 5 s | 0.76 / 0.11 | 0.75 / 0.10 | 0.42 / 0.33 | 0.64 / 0.18 |
| 10 s | 0.76 / 0.11 | 0.82 / 0.12 | 0.39 / 0.31 | 0.66 / 0.18 |
| 15 s | 0.76 / 0.11 | 0.82 / 0.12 | 0.32 / 0.22 | 0.64 / 0.15 |
| 20 s | 0.76 / 0.11 | 0.79 / 0.12 | 0.29 / 0.22 | 0.61 / 0.15 |
| 25 s | 0.76 / 0.10 | 0.79 / 0.12 | 0.13 / 0.11 | 0.56 / 0.11 |
| 30 s | 0.65 / 0.08 | 0.79 / 0.12 | 0.16 / 0.14 | 0.53 / 0.11 |
| 35 s | 0.71 / 0.10 | 0.75 / 0.11 | 0.13 / 0.11 | 0.53 / 0.11 |
| 40 s | 0.76 / 0.10 | 0.71 / 0.10 | 0.10 / 0.08 | 0.53 / 0.09 |
| random | 0.48 / 0.07 | 0.55 / 0.09 | 0.06 / 0.05 | 0.36 / 0.07 |

**chat_rate only**

| chat lag | VOD 2962608313 | VOD 2967957756 | VOD 2964885773 | mean |
|---|---|---|---|---|
| 0 s | 0.71 / 0.10 | 0.79 / 0.12 | 0.35 / 0.31 | 0.62 / 0.17 |
| 5 s | 0.76 / 0.11 | 0.79 / 0.12 | 0.35 / 0.31 | 0.64 / 0.18 |
| 10 s | 0.76 / 0.11 | 0.75 / 0.11 | 0.32 / 0.28 | 0.61 / 0.16 |
| 15 s | 0.82 / 0.12 | 0.71 / 0.10 | 0.35 / 0.31 | 0.63 / 0.17 |
| 20 s | 0.76 / 0.11 | 0.71 / 0.11 | 0.32 / 0.28 | 0.60 / 0.16 |
| 25 s | 0.71 / 0.10 | 0.64 / 0.10 | 0.13 / 0.11 | 0.49 / 0.10 |
| 30 s | 0.71 / 0.10 | 0.61 / 0.09 | 0.10 / 0.08 | 0.47 / 0.09 |
| 35 s | 0.65 / 0.09 | 0.61 / 0.09 | 0.10 / 0.08 | 0.45 / 0.09 |
| 40 s | 0.65 / 0.09 | 0.57 / 0.09 | 0.10 / 0.08 | 0.44 / 0.09 |
| random | 0.48 / 0.07 | 0.55 / 0.09 | 0.06 / 0.05 | 0.36 / 0.07 |

**keyword_burst only**

| chat lag | VOD 2962608313 | VOD 2967957756 | VOD 2964885773 | mean |
|---|---|---|---|---|
| 0 s | 0.82 / 0.12 | 0.79 / 0.11 | 0.45 / 0.39 | 0.69 / 0.20 |
| 5 s | 0.76 / 0.11 | 0.79 / 0.11 | 0.45 / 0.39 | 0.67 / 0.20 |
| 10 s | 0.76 / 0.11 | 0.79 / 0.11 | 0.42 / 0.36 | 0.66 / 0.19 |
| 15 s | 0.76 / 0.11 | 0.79 / 0.11 | 0.42 / 0.36 | 0.66 / 0.19 |
| 20 s | 0.76 / 0.11 | 0.75 / 0.10 | 0.26 / 0.22 | 0.59 / 0.14 |
| 25 s | 0.53 / 0.08 | 0.68 / 0.09 | 0.13 / 0.11 | 0.45 / 0.09 |
| 30 s | 0.53 / 0.08 | 0.71 / 0.09 | 0.10 / 0.08 | 0.45 / 0.09 |
| 35 s | 0.53 / 0.08 | 0.68 / 0.09 | 0.13 / 0.11 | 0.45 / 0.09 |
| 40 s | 0.47 / 0.08 | 0.71 / 0.09 | 0.10 / 0.08 | 0.43 / 0.09 |
| random | 0.48 / 0.07 | 0.55 / 0.09 | 0.06 / 0.05 | 0.36 / 0.07 |

### chat lag 25 s -> 5 s (2026-12-25T08:05:58Z)

Commit `7d2d716`, config `1ef4bbec7667`, dev VODs.
- VOD 2962608313: ground truth `20261225T063745Z.json` (sha256 `b33318339bca`), 480p video
- VOD 2967957756: ground truth `20261225T064143Z.json` (sha256 `209e4b913bbd`), 480p video
- VOD 2964885773: ground truth `20261225T072833Z.json` (sha256 `a216fdf91b88`), 480p video

**Produced with temporary implementations of: chat_rate scorer, nms.** Re-run and record before/after when they are replaced.

**VOD 2962608313**: 3.37 h, 326 usable clips in 113 moments, k = 17, 30 s windows. Moments cover 47% of the VOD; the longest is 209 s. Dropped: 1660 other_video, 1 no_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.76 | 0.11 | 17 | |
| audio_rms only | 0.94 | 0.12 | 17 | |
| chat_rate only | 0.76 | 0.11 | 17 | |
| keyword_burst only | 0.76 | 0.11 | 17 | |
| scene_change only | 0.59 | 0.08 | 17 | |
| random | 0.48 [0.24, 0.71] | 0.07 [0.04, 0.11] | 17 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2967957756**: 5.42 h, 446 usable clips in 163 moments, k = 28, 30 s windows. Moments cover 54% of the VOD; the longest is 452 s. Dropped: 21 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.75 | 0.10 | 28 | |
| audio_rms only | 0.57 | 0.10 | 28 | |
| chat_rate only | 0.79 | 0.12 | 28 | |
| keyword_burst only | 0.79 | 0.11 | 28 | |
| scene_change only | 0.64 | 0.10 | 28 | |
| random | 0.55 [0.39, 0.71] | 0.09 [0.06, 0.12] | 28 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2964885773**: 6.13 h, 39 usable clips in 36 moments, k = 31, 30 s windows. Moments cover 6% of the VOD; the longest is 62 s. Dropped: 115 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.42 | 0.33 | 31 | |
| audio_rms only | 0.26 | 0.17 | 31 | |
| chat_rate only | 0.35 | 0.31 | 31 | |
| keyword_burst only | 0.45 | 0.39 | 31 | |
| scene_change only | 0.06 | 0.06 | 31 | |
| random | 0.06 [0.00, 0.16] | 0.05 [0.00, 0.14] | 31 | mean and 95% range over 1000 trials, seed 0 |

### without scene_change, to see if it earns its cost (2026-12-25T08:50:47Z)

Commit `08722bc`, config `78b81237a8c7`, dev VODs.
- VOD 2962608313: ground truth `20261225T063745Z.json` (sha256 `b33318339bca`), 480p video
- VOD 2967957756: ground truth `20261225T064143Z.json` (sha256 `209e4b913bbd`), 480p video
- VOD 2964885773: ground truth `20261225T072833Z.json` (sha256 `a216fdf91b88`), 480p video

**Produced with temporary implementations of: chat_rate scorer, nms.** Re-run and record before/after when they are replaced.

**VOD 2962608313**: 3.37 h, 326 usable clips in 113 moments, k = 17, 30 s windows. Moments cover 47% of the VOD; the longest is 209 s. Dropped: 1660 other_video, 1 no_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.71 | 0.09 | 17 | |
| audio_rms only | 0.94 | 0.12 | 17 | |
| chat_rate only | 0.76 | 0.11 | 17 | |
| keyword_burst only | 0.76 | 0.11 | 17 | |
| random | 0.48 [0.24, 0.71] | 0.07 [0.04, 0.11] | 17 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2967957756**: 5.42 h, 446 usable clips in 163 moments, k = 28, 30 s windows. Moments cover 54% of the VOD; the longest is 452 s. Dropped: 21 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.82 | 0.13 | 28 | |
| audio_rms only | 0.57 | 0.10 | 28 | |
| chat_rate only | 0.79 | 0.12 | 28 | |
| keyword_burst only | 0.79 | 0.11 | 28 | |
| random | 0.55 [0.39, 0.71] | 0.09 [0.06, 0.12] | 28 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2964885773**: 6.13 h, 39 usable clips in 36 moments, k = 31, 30 s windows. Moments cover 6% of the VOD; the longest is 62 s. Dropped: 115 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.48 | 0.36 | 31 | |
| audio_rms only | 0.26 | 0.17 | 31 | |
| chat_rate only | 0.35 | 0.31 | 31 | |
| keyword_burst only | 0.45 | 0.39 | 31 | |
| random | 0.06 [0.00, 0.16] | 0.05 [0.00, 0.14] | 31 | mean and 95% range over 1000 trials, seed 0 |

### scene_change off by default (before: chat lag 25 s -> 5 s) (2026-12-25T08:53:22Z)

Commit `537f35e`, config `1e4e0c89965d`, dev VODs.
- VOD 2962608313: ground truth `20261225T063745Z.json` (sha256 `b33318339bca`), 480p video
- VOD 2967957756: ground truth `20261225T064143Z.json` (sha256 `209e4b913bbd`), 480p video
- VOD 2964885773: ground truth `20261225T072833Z.json` (sha256 `a216fdf91b88`), 480p video

**Produced with temporary implementations of: chat_rate scorer, nms.** Re-run and record before/after when they are replaced.

**VOD 2962608313**: 3.37 h, 326 usable clips in 113 moments, k = 17, 30 s windows. Moments cover 47% of the VOD; the longest is 209 s. Dropped: 1660 other_video, 1 no_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.71 | 0.09 | 17 | |
| audio_rms only | 0.94 | 0.12 | 17 | |
| chat_rate only | 0.76 | 0.11 | 17 | |
| keyword_burst only | 0.76 | 0.11 | 17 | |
| random | 0.48 [0.24, 0.71] | 0.07 [0.04, 0.11] | 17 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2967957756**: 5.42 h, 446 usable clips in 163 moments, k = 28, 30 s windows. Moments cover 54% of the VOD; the longest is 452 s. Dropped: 21 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.82 | 0.13 | 28 | |
| audio_rms only | 0.57 | 0.10 | 28 | |
| chat_rate only | 0.79 | 0.12 | 28 | |
| keyword_burst only | 0.79 | 0.11 | 28 | |
| random | 0.55 [0.39, 0.71] | 0.09 [0.06, 0.12] | 28 | mean and 95% range over 1000 trials, seed 0 |

**VOD 2964885773**: 6.13 h, 39 usable clips in 36 moments, k = 31, 30 s windows. Moments cover 6% of the VOD; the longest is 62 s. Dropped: 115 other_video.

| Method | precision@k | recall | clips returned | note |
|---|---|---|---|---|
| fusion | 0.48 | 0.36 | 31 | |
| audio_rms only | 0.26 | 0.17 | 31 | |
| chat_rate only | 0.35 | 0.31 | 31 | |
| keyword_burst only | 0.45 | 0.39 | 31 | |
| random | 0.06 [0.00, 0.16] | 0.05 [0.00, 0.14] | 31 | mean and 95% range over 1000 trials, seed 0 |

<!-- END GENERATED RESULTS -->
