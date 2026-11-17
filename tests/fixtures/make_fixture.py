"""Generate the synthetic test fixture: a 30 s video and a matching chat log.

No real stream footage is ever committed. This script builds everything from ffmpeg's
test sources, with one planted "highlight" whose position the tests know:

    17-20.6 s hard cuts (the picture inverts every 1.2 s: four cuts)
    18-20 s   loud audio (the tone jumps from 5% to 100% volume)
    21-23 s   chat burst full of reaction emotes: 3 s after the audio, like real chat

With the 3 s lag in fixture.toml, all four signals point at 18-20 s.

Run from the repo root (needs ffmpeg on PATH):

    uv run python tests/fixtures/make_fixture.py

The outputs (fixture.mp4, chat.json) are committed so the tests do not depend on the
exact bytes a particular ffmpeg version produces.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
VIDEO = HERE / "fixture.mp4"
CHAT = HERE / "chat.json"

DURATION_S = 30
CUTS_START_S, CUTS_END_S = 17, 20.6
CUT_INTERVAL_S = 1.2
LOUD_START_S, LOUD_END_S = 18, 20
CHAT_BURST_START_S, CHAT_BURST_END_S = 21, 23
CHAT_LAG_S = CHAT_BURST_START_S - LOUD_START_S

SMALL_TALK = ["hello", "nice", "what game is this", "gg"]
REACTIONS = ["KEKW", "LUL", "OMEGALUL clip it", "KEKW KEKW"]
BURST_MESSAGES_PER_SECOND = 12


def video_command() -> list[str]:
    # The picture flips every 1.2 s. Two things learned the hard way set that number:
    #   1. Scene detection samples 2 frames per second. Flipping every 0.5 s lands every
    #      sample in the same phase, so the sampler sees no change at all (aliasing).
    #   2. ffmpeg's scene score is min(difference, change in difference from the previous
    #      frame). Two cuts on consecutive samples have the same large difference, so the
    #      second scores near zero. A cut is only seen after a calm sample.
    # 1.2 s leaves at least one unchanged sample between flips.
    flip = f"lt(mod(t-{CUTS_START_S},{2 * CUT_INTERVAL_S}),{CUT_INTERVAL_S})"
    cuts = f"negate=enable='between(t,{CUTS_START_S},{CUTS_END_S})*{flip}'"
    loud = f"volume='if(between(t,{LOUD_START_S},{LOUD_END_S}),1.0,0.05)':eval=frame"
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size=240x136:rate=15:duration={DURATION_S}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={DURATION_S}",
        "-filter_complex", f"[0:v]{cuts}[v];[1:a]{loud}[a]",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "38", "-pix_fmt", "yuv420p", "-g", "30",
        "-c:a", "aac", "-b:a", "32k",
        "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
        str(VIDEO),
    ]  # fmt: skip


def chat_messages() -> list[dict[str, object]]:
    messages: list[dict[str, object]] = [
        {"t": second + 0.3, "user": f"viewer{second % 12}", "text": SMALL_TALK[second % len(SMALL_TALK)]}
        for second in range(DURATION_S)
    ]
    for second in range(CHAT_BURST_START_S, CHAT_BURST_END_S):
        for index in range(BURST_MESSAGES_PER_SECOND):
            messages.append(
                {
                    "t": round(second + (index + 0.5) / BURST_MESSAGES_PER_SECOND, 3),
                    "user": f"hyped{second}_{index}",
                    "text": REACTIONS[index % len(REACTIONS)],
                }
            )
    return sorted(messages, key=lambda message: float(str(message["t"])))


def main() -> None:
    subprocess.run(video_command(), check=True)
    CHAT.write_text(json.dumps(chat_messages(), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {VIDEO} ({VIDEO.stat().st_size} bytes) and {CHAT}")


if __name__ == "__main__":
    main()
