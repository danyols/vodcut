"""Chat-rate scorer: bursts of chat messages relative to how busy chat normally is.

##########################################################################################
# TEMPORARY IMPLEMENTATION. STUDENT TASK 1, reserved for Dan. Do not "fix" this for him.
##########################################################################################

TODO(Dan): replace the body of `chat_rate_series` with the real scorer.

What it must do (the full specification is tests/student/test_chat_rate_spec.py):

  1. Count messages per timeline bin (bin i covers [i*hop_s, (i+1)*hop_s)).
  2. For each bin, compare its count with the *recent past only*:
         baseline = the `cfg.baseline_bins` bins before it (not including it)
         z = (count - median(baseline)) / max(1.4826 * MAD(baseline), 1.0)
     where MAD is the median of |baseline - median(baseline)|.
  3. Give 0 to every bin that has fewer than `cfg.min_baseline_bins` bins of history.
  4. Shift the result `cfg.chat_lag_s` earlier, because chat reacts late.

What is wrong with the temporary version below: it compares every second with the mean
and standard deviation of the *whole VOD*. So a chat that gets busier over the stream
looks like one long highlight, one big spike shrinks every other score, and a score at
minute 5 changes depending on what happens at minute 50.

How to approach it:
  - Write step 2 yourself, in this file, as a plain Python loop over bins first. Get the
    spec tests passing. A loop over 28,800 bins (8 hours) with a 300-bin window is fine.
  - Only then look at scorers/normalize.py, which does the same thing vectorised for the
    other scorers, and decide whether to call it or keep yours. Being able to explain
    both versions, and why the vectorised one is faster, is a good interview answer.
  - `bin_counts` and `shift_earlier` in scorers/timeline.py do steps 1 and 4.

When you are done: delete this banner, follow the steps at the top of the spec test file,
then re-run the eval and record before/after in EVAL.md (the scorer changed).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vodcut.config import ScoringConfig
from vodcut.core import SignalSeries
from vodcut.ingest.chat import ChatMessage
from vodcut.scorers.timeline import bin_counts, shift_earlier

NAME = "chat_rate"

# The eval harness reads this flag and labels every result produced while it is True.
# TODO(Dan): delete this line when you replace the temporary implementation below.
TEMPORARY = True


def chat_rate_series(messages: Sequence[ChatMessage], duration_s: float, cfg: ScoringConfig) -> SignalSeries:
    # TEMPORARY: global mean / standard deviation over the whole VOD. See the TODO above.
    counts = bin_counts([message.t_s for message in messages], duration_s, cfg.hop_s)
    spread = float(counts.std()) if len(counts) else 0.0
    z = (counts - counts.mean()) / spread if spread > 0 else np.zeros_like(counts)
    return SignalSeries(NAME, cfg.hop_s, shift_earlier(z, cfg.chat_lag_s, cfg.hop_s))
