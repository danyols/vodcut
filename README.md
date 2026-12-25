# vodcut

Finds the best moments in a Twitch VOD and turns them into vertical, captioned clips. It runs on
your own PC and uses the GPU where that helps.

1. **Score.** Loudness, chat speed and reaction emotes are each compared with their own recent past,
   added up, and ranked.
2. **Check.** The ranking is measured against the clips that viewers made themselves
   ([EVAL.md](EVAL.md)).
3. **Render.** Each chosen moment becomes a 1080x1920 video with word-timed captions, encoded on the
   GPU, or on the CPU if there is none.
4. **Queue.** Optionally, jobs arrive over HTTP and are done by background workers that can crash
   without losing work.

## Try it

Needs Windows or Linux, [uv](https://docs.astral.sh/uv/) and ffmpeg. An NVIDIA GPU is optional.

```powershell
uv sync
uv run vodcut doctor                                    # says what is missing and how to get it
uv run vodcut app                                       # opens a page: paste a VOD link, get clips
```

Or without the page:

```powershell
uv run vodcut download <vod link> --max-height 480      # video and chat
uv run vodcut render data/vods/<id>/video.mp4 --chat data/vods/<id>/chat.json --top-k 5 --hq
```

These clips are in `data/vods/<id>/clips`. `--hq` takes the picture from Twitch in full quality, only
for the seconds that are needed. `vodcut names <streamer> "Name, Name"` teaches the captions how to
spell the names a streamer uses. `--caption-style highlight` (or `big`) changes how the captions look.

## Read more

- [EVAL.md](EVAL.md): how good the clips are, how that is measured, and what the numbers cannot say
- [BENCHMARKS.md](BENCHMARKS.md): how long each stage takes
- [DECISIONS.md](DECISIONS.md): every major choice, with the options that were rejected

Work in progress: the final evaluation on held-out VODs has not been run, and two components
(non-max suppression and the chat scorer) are still simple placeholders. EVAL.md marks every result
made with them.
