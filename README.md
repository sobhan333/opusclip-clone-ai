# OpusClip Clone — AI

Local, offline-*ish* pipeline that turns a 25–60 minute 16:9 video (podcast, interview,
webinar, talking head) into N vertical 9:16 clips with face-tracked framing and burned-in
word-level subtitles.

Only the moment *selection* leaves the machine (one DeepInfra LLM call). Transcription,
face tracking and rendering run locally on the RTX 3060 Ti.

```
input.mp4 (16:9, 45 min)
      │
      ├── transcriber.py   faster-whisper large-v2, CUDA int8_float16  →  words + timestamps
      ├── analyzer.py      Qwen2.5-72B-Instruct on DeepInfra           →  top N moments
      ├── cropper.py       MediaPipe face detection + EMA smoothing    →  9:16 crop path
      └── renderer.py      FFmpeg + libass + h264_nvenc                 →  clip_1.mp4 …
```

---

## 1. Install (Windows, Python 3.11)

Python **3.11** is required: `mediapipe` and `faster-whisper` publish no wheels for 3.13/3.14.

```powershell
cd "C:\Users\sug\Documents\code\OpusClip Clone - AI"
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

FFmpeg must be a **full build** (libass + NVENC). This machine already has Gyan's 9.0.2 build;
the code finds it automatically and skips the ancient 2.x stub that is first on `PATH`:

```powershell
winget install Gyan.FFmpeg        # only if find_ffmpeg() reports nothing usable
```

API key for the analyzer — one of:

```powershell
setx DEEPINFRA_API_KEY "your_key"            # permanent, new shells only
# or put DEEPINFRA_API_KEY=your_key in a .env file next to analyzer.py
```

The key is also read from `%LOCALAPPDATA%\hermes\.env` if it is already there.

## 2. Run

```powershell
python main.py --input "D:\talks\episode_42.mp4"
```

Output lands in `D:\talks\clips_episode_42\`:

| file | meaning |
|---|---|
| `clip_1.mp4` … `clip_N.mp4` | finished 1080×1920 clips, H.264 + AAC, faststart |
| `transcript.json` | word-level ASR (reusable, see `--resume`) |
| `clips.json` | the validated moment list from the LLM |
| `manifest.json` | source info, settings, per-clip stats, timings |

Useful flags (full list: `python main.py --help`):

```
--clips 5                     how many clips to cut
--clips-min-duration 20       reject moments shorter than this
--clips-max-duration 90       and longer than this
--whisper-model medium        large-v2 (default) | medium | small
--device cuda|cpu|auto        auto = CUDA, then CPU fallback
--framing auto|speaker|center auto frames two similar faces together
--uppercase                   UPPERCASE CAPTIONS
--subtitle-size 88            ASS size at 1920 px height (88 ≈ 18 at ASS's 288 default)
--no-subs                     render without captions
--encoder auto|nvenc|x264     auto probes NVENC with a 0.1 s test encode
--resume                      reuse transcript.json + clips.json (skip ASR and LLM)
--dry-run                     analyse only, render nothing
--keep-temp                   keep subs.ass / graph.txt / ffmpeg.log per clip
```

Each module also runs standalone:

```powershell
python transcriber.py talk.mp4 -o talk.transcript.json
python analyzer.py talk.transcript.json --clips 5
python cropper.py talk.mp4 --start 124.5 --end 182.0 --json crop.json
python renderer.py talk.mp4 --start 124.5 --end 182.0 --transcript talk.transcript.json -o clip.mp4
```

## 3. How each part works

### transcriber.py
`large-v2` with `device="cuda"`, `compute_type="int8_float16"` — weights are 8-bit, activations
fp16, so the model occupies ~1.6 GB of the 8 GB card instead of ~10 GB. `word_timestamps=True`
gives exact per-word start/end; `vad_filter=True` (Silero) stops whisper hallucinating over
music and silence, and `condition_on_previous_text=False` prevents repetition loops on long
files. Device/compute-type pairs are tried in order (`int8_float16 → int8 → float16 → CPU int8`)
so a missing cuDNN degrades speed, not the whole run.

### analyzer.py
A 45-minute talk is ~9 000 words; word-level JSON would be a ~600 KB prompt. The transcript is
compressed to timestamped segment lines and pair-merged until it fits a 60 000-char budget
(~15 k tokens), so the whole timeline stays visible. The system prompt encodes Hook → Body →
Payoff, standalone-ness, 20–90 s length, no overlap, and a strict JSON array schema.
Replies are parsed leniently (code fences, object wrappers, camelCase keys, trailing commas)
and the model is asked exactly once to repair invalid JSON.

**Every** returned boundary is then snapped to a real word boundary (`_snap_start` /
`_snap_end`), re-checked for min/max duration, and overlapping candidates are trimmed or
dropped. LLMs are good at *finding* moments and bad at *arithmetic*; this layer makes their
timestamps harmless.

### cropper.py
Samples the clip window at 5 fps (full-frame decode, no seeking thrash), runs MediaPipe face
detection on frames downscaled to ≤960 px, then picks the subject by area with a continuity
bonus — so a two-person podcast does not ping-pong between faces, and `--framing auto` frames
both speakers when they are similar in size.

The crop path is then made stable, in this order:

1. **3-tap median** — kills single-sample detection spikes.
2. **EMA with a frame-rate-independent alpha** (`alpha = 1 - exp(-dt/tau)`, tau 0.45 s).
3. **Dead-band** (1 % of frame width) — wobble smaller than this is ignored entirely.
4. **Pan-speed clamp** (22 % of frame width per second) — a cut to another speaker glides
   instead of teleporting.
5. **Hysteresis quantisation + short-run merging** into a handful of constant-x runs.

Skipping any of these is exactly how "OpusClip clones" end up with a violently jittering crop.
The runs are emitted as one FFmpeg `crop` x-expression: each run **holds** its x, then glides
for ≤0.45 s across the boundary to the next one. One decode pass, no split/concat graph.

If no face is found at all, the clip falls back to a centred crop and says so in the log; a
looser second scan (confidence 0.17) runs first, because 720p/wide-shot faces often score
0.2–0.35 on BlazeFace.

### renderer.py
* `.ass` subtitles with `PlayResX/Y = 1080×1920`, Montserrat Bold 88, 4 px black outline,
  `MarginV = 560` (above the UI deck of Shorts/Reels/TikTok).
* Pages hold ≤3 words / ≤18 chars and break on sentence punctuation or a >0.7 s gap.
* One dialogue event **per word**: the page is redrawn with the active word in
  `{\c&H0000FFFF&}` (yellow) — true word-level highlighting, no `\k` sweep guesswork.
* Filter chain: `crop(w=H*9/16, h=H, x='<expr>') → scale=1080:1920:lanczos → setsar=1 → ass`.
* Encode: `h264_nvenc -preset p5 -tune hq -rc vbr -cq 19`, `-c:a aac 192k`.
  The argument list is built from `ffmpeg -h encoder=h264_nvenc` because NVENC's private
  options move between releases (FFmpeg 9 dropped `spatial_aq`/`temporal_aq`). NVENC is
  verified with a 0.1 s test encode, and any NVENC failure retries with libx264.

### main.py
argparse orchestrator with per-phase logging and timings, cached `transcript.json` /
`clips.json` for `--resume`, per-clip failure isolation (one bad clip does not kill the batch),
a `manifest.json`, and exit codes: `0` ok, `1` partial, `2` bad input, `3` ASR, `4` analysis,
`5` missing deps, `130` interrupted.

## 4. Performance on this machine (RTX 3060 Ti, 32 GB)

| phase | 45-minute source | notes |
|---|---|---|
| transcription | ~2–4 min | large-v2 int8_float16, ~14× realtime in testing |
| analysis | 5–20 s | one 15 k-token call to Qwen2.5-72B |
| face scan | 1–3 s / clip | 5 fps × clip length |
| render | 3–10 s / clip | 1080×1920 NVENC, 6.5 s test clip → 3.7 s |

VRAM stays under ~2 GB (whisper only; MediaPipe runs on CPU TFLite). If you add torch-based
models later, install the CUDA build explicitly — plain `pip install torch` gives the CPU wheel:

```powershell
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

## 5. Troubleshooting

| symptom | cause / fix |
|---|---|
| `Could not load library cudnn_ops64_9.dll` | `pip install nvidia-cudnn-cu12 nvidia-cublas-cu12`, or `--device cpu` |
| transcription takes 1× realtime | it fell back to CPU — check the log for the CUDA warning |
| `no modern FFmpeg with libass found` | `winget install Gyan.FFmpeg` or set `FFMPEG_BINARY` |
| `module 'mediapipe' has no attribute 'solutions'` | fixed: 0.10.30+ uses the Tasks API; the model auto-downloads to `models/` |
| `crop filter graph is N chars` | too many framing runs for one command line; lower `--clips-max-duration` |
| captions in the wrong font | drop `Montserrat-Bold.ttf` into `fonts/`, or pass `--font "Arial Black"` |
| `no speech detected` | wrong audio track / `--language en` / try `--no-vad` |
| `DEEPINFRA_API_KEY is not set` | see §1; also readable from `%LOCALAPPDATA%\hermes\.env` |
| clip starts mid-word | shouldn't happen — boundaries snap to word edges; check `clips.json` |

## 6. Files

```
main.py            orchestrator + CLI
transcriber.py     faster-whisper word-level ASR
analyzer.py        DeepInfra LLM moment detection + timestamp validation
cropper.py         face tracking, EMA smoothing, FFmpeg crop expression
renderer.py        .ass generation, FFmpeg/NVENC render, probing, font resolution
requirements.txt   pinned deps (torch/CUDA torch documented, not forced)
fonts/             Montserrat-Bold.ttf (OFL) — used for captions
models/            auto-downloaded BlazeFace .tflite (Tasks API builds only)
```
