#!/usr/bin/env python3
"""
renderer.py -- turn a crop plan + word timings into a finished 9:16 clip.

Responsibilities
----------------
* locate a modern FFmpeg (this machine has an ancient 2.x stub on PATH; it is
  detected and skipped) and report what it can do (libass, h264_nvenc).
* build a styled .ass subtitle file with word-accurate highlighting
  (one dialogue event per word -> the active word pops yellow).
* render with a single decode pass: dynamic crop expression + lanczos upscale to
  1080x1920 + burned-in subtitles, encoded with h264_nvenc and falling back to
  libx264 if NVENC is unavailable or fails mid-run.

Public API
----------
    probe_video(path) -> dict
    build_ass(words, start, end, path, ...) -> Path
    render_clip(video, out_path, track, words, start, end, ...) -> dict

CLI
---
    python renderer.py input.mp4 --start 124.5 --end 182.0 -o clip_1.mp4
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

LOG = logging.getLogger(__name__)

OUT_W, OUT_H = 1080, 1920          # 9:16 target
DEFAULT_FONT_SIZE = 88             # at PlayResY=1920 == 18 at the ASS default of 288
DEFAULT_MARGIN_V = 560             # distance from the bottom edge
MAX_WORDS_PER_PAGE = 3
MAX_CHARS_PER_PAGE = 18

_CAPS: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# FFmpeg discovery
# --------------------------------------------------------------------------- #
def _version_of(binary: str) -> tuple[int, int] | None:
    try:
        out = subprocess.run([binary, "-hide_banner", "-version"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"ffmpeg version (\d+)\.(\d+)", out or "")
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"ffmpeg version n?(\d+)\.(\d+)", out or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def _candidates() -> list[str]:
    cands: list[str] = []
    env_bin = os.environ.get("FFMPEG_BINARY")
    if env_bin:
        cands.append(env_bin)
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        cands += sorted(glob.glob(os.path.join(local, "Microsoft", "WinGet", "Packages",
                                               "Gyan.FFmpeg*", "ffmpeg-*", "bin", "ffmpeg.exe")),
                        reverse=True)
    which = shutil.which("ffmpeg")
    if which:
        cands.append(which)
    cands += [r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
              "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg"]
    seen, out = set(), []
    for c in cands:
        key = os.path.normcase(os.path.abspath(c))
        if key not in seen and os.path.isfile(c):
            seen.add(key)
            out.append(c)
    return out


def _has_filter(binary: str, name: str) -> bool:
    try:
        out = subprocess.run([binary, "-hide_banner", "-filters"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    # lines look like " .. ass    V->V" (flags field is 3 chars, may be blank/space)
    return re.search(rf"^\s*[^ ]{{0,3}}\s+{re.escape(name)}\s", out or "", re.M) is not None


def find_ffmpeg(require_ass: bool = True) -> str:
    """Return a usable ffmpeg path (>=4.4, with libass), raising if none exists."""
    key = f"ffmpeg|ass={require_ass}"
    if _CAPS.get(key):
        return _CAPS[key]
    rejected: list[str] = []
    for path in _candidates():
        ver = _version_of(path)
        if not ver or ver < (4, 4):
            rejected.append(f"{path} (version {ver or 'unknown'})")
            continue
        if require_ass and not _has_filter(path, "ass"):
            rejected.append(f"{path} (no libass 'ass' filter)")
            continue
        LOG.info("using ffmpeg %d.%d at %s", ver[0], ver[1], path)
        _CAPS[key] = path
        return path
    raise RuntimeError(
        "no modern FFmpeg with libass found. Install a full build (winget install Gyan.FFmpeg) "
        "or set FFMPEG_BINARY to ffmpeg.exe.\nRejected:\n  " + "\n  ".join(rejected or ["nothing found"])
    )


def find_ffprobe() -> str:
    exe = Path(find_ffmpeg())
    probe = exe.with_name("ffprobe.exe" if exe.suffix.lower() == ".exe" else "ffprobe")
    if probe.is_file():
        return str(probe)
    which = shutil.which("ffprobe")
    if which:
        return which
    raise RuntimeError("ffprobe not found next to ffmpeg; reinstall the FFmpeg full build")


def nvenc_available() -> bool:
    if "nvenc" in _CAPS:
        return bool(_CAPS["nvenc"])
    try:
        ff = find_ffmpeg(require_ass=False)
        out = subprocess.run([ff, "-hide_banner", "-h", "encoder=h264_nvenc"],
                             capture_output=True, text=True, timeout=30).stdout
        ok = "h264_nvenc" in (out or "") and "not found" not in (out or "").lower()
        if ok:
            # the encoder can still be listed on a machine with no usable GPU;
            # a quick 0.1s null encode is the honest test
            probe = subprocess.run(
                [ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "color=c=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                capture_output=True, text=True, timeout=60,
            )
            ok = probe.returncode == 0
            if not ok:
                LOG.info("h264_nvenc listed but unusable (%s) - falling back to libx264",
                         (probe.stderr or "").strip().splitlines()[-1:] or "unknown error")
    except Exception as exc:  # noqa: BLE001
        LOG.debug("nvenc probe failed: %s", exc)
        ok = False
    _CAPS["nvenc"] = ok
    return ok


# --------------------------------------------------------------------------- #
# probing
# --------------------------------------------------------------------------- #
def probe_video(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Return width/height/fps/duration/audio info, honouring rotation metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"video not found: {p}")
    probe_bin = find_ffprobe()
    data: dict[str, Any] | None = None
    try:  # ffmpeg-python wraps ffprobe for us
        import ffmpeg as ffmpeg_py

        data = ffmpeg_py.probe(str(p), cmd=probe_bin)
    except Exception as exc:  # noqa: BLE001 - fall back to a raw ffprobe call
        LOG.debug("ffmpeg-python probe failed (%s), using subprocess", exc)
        raw = subprocess.run([probe_bin, "-v", "error", "-print_format", "json",
                              "-show_format", "-show_streams", str(p)],
                             capture_output=True, text=True, timeout=120)
        if raw.returncode != 0:
            raise RuntimeError(f"ffprobe failed on {p}:\n{raw.stderr[-800:]}") from None
        data = json.loads(raw.stdout)

    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise RuntimeError(f"{p} has no video stream")

    width, height = int(video["width"]), int(video["height"])
    rotation = 0
    for sd in video.get("side_data_list") or []:
        if "rotation" in sd:
            rotation = int(float(sd["rotation"]))
    if abs(rotation) % 180 == 90:
        width, height = height, width

    fps = 30.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        val = video.get(key)
        if val and "/" in str(val):
            num, _, den = str(val).partition("/")
            try:
                if float(den) > 0:
                    fps = float(num) / float(den)
                    break
            except ValueError:
                continue
    duration = float((data.get("format") or {}).get("duration") or video.get("duration") or 0.0)

    info = {
        "path": str(p),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration": round(duration, 3),
        "video_codec": video.get("codec_name"),
        "audio_codec": (audio or {}).get("codec_name"),
        "has_audio": audio is not None,
        "rotation": rotation,
        "size_mb": round(p.stat().st_size / 1e6, 1),
    }
    LOG.info("source: %dx%d @ %.3f fps, %.1fs, %s%s", width, height, fps, duration,
             info["video_codec"] or "?", "/" + info["audio_codec"] if info["audio_codec"] else " (no audio)")
    return info


# --------------------------------------------------------------------------- #
# fonts
# --------------------------------------------------------------------------- #
_FONT_ALIASES = {
    "arial black": ["ariblk"],
    "impact": ["impact"],
    "segoe ui black": ["seguibl"],
    "segoe ui": ["segoeuib"],
    "verdana": ["verdanab"],
    "tahoma": ["tahomabd"],
}
_FONT_FALLBACKS = ["Montserrat", "Poppins", "Anton", "Impact", "Arial Black", "Segoe UI Black", "Verdana", "Arial"]


def _font_dirs() -> list[Path]:
    dirs = [Path(__file__).resolve().parent / "fonts"]
    if os.name == "nt":
        dirs.append(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts")
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    else:
        dirs += [Path("/usr/share/fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
    return [d for d in dirs if d.is_dir()]


def resolve_font(preferred: str | None = None) -> tuple[str, Path | None]:
    """Return (ASS family name, file path) for the best installed bold sans font."""
    order = ([preferred] if preferred else []) + [f for f in _FONT_FALLBACKS
                                                 if not preferred or f.lower() != preferred.lower()]
    dirs = _font_dirs()
    for family in order:
        needles = [family.lower().replace(" ", "")] + _FONT_ALIASES.get(family.lower(), [])
        for d in dirs:
            for pattern in ("*.ttf", "*.otf", "*.ttc"):
                for f in d.glob(pattern):
                    flat = f.stem.lower().replace(" ", "").replace("-", "")
                    if any(n in flat for n in needles) and "italic" not in flat and "light" not in flat:
                        if family != preferred:
                            LOG.info("font %r not installed, using %r (%s)", preferred, family, f.name)
                        return family, f
    LOG.warning("no preferred font found - letting libass use its default")
    return (preferred or order[0]), None


# --------------------------------------------------------------------------- #
# subtitles
# --------------------------------------------------------------------------- #
ASS_HEADER = """[Script Info]
; Generated by OpusClip Clone - AI
ScriptType: v4.00+
PlayResX: {play_w}
PlayResY: {play_h}
ScaledBorderAndShadow: yes
WrapStyle: 2
YCbCr Matrix: TV.709
Kerning: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{size},&H00FFFFFF,&H000000FF,&H00000000,&HA0000000,-1,0,0,0,100,100,0,0,1,{outline},{shadow},2,80,80,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

HIGHLIGHT = r"{\c&H0000FFFF&}"   # ASS is &HAABBGGRR -> pure yellow
RESET = r"{\c&H00FFFFFF&}"


def ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}").replace("\n", " ")


def paginate(
    words: Sequence[dict[str, Any]],
    max_words: int = MAX_WORDS_PER_PAGE,
    max_chars: int = MAX_CHARS_PER_PAGE,
    max_gap: float = 0.7,
) -> list[list[dict[str, Any]]]:
    """Group words into short caption pages (sentence/gap/width aware)."""
    pages: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for w in words:
        text = str(w.get("word", "")).strip()
        if not text:
            continue
        if cur:
            gap = float(w["start"]) - float(cur[-1]["end"])
            width = sum(len(str(x["word"]).strip()) for x in cur) + 1 + len(text)
            ends_sentence = str(cur[-1]["word"]).strip().endswith((".", "!", "?", "…", ":", ";"))
            if len(cur) >= max_words or width > max_chars or gap > max_gap or ends_sentence:
                pages.append(cur)
                cur = []
        cur.append(w)
    if cur:
        pages.append(cur)
    return pages


def build_ass(
    words: Sequence[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    out_path: str | os.PathLike[str],
    font: str = "Montserrat",
    font_size: int = DEFAULT_FONT_SIZE,
    margin_v: int = DEFAULT_MARGIN_V,
    uppercase: bool = False,
    max_words: int = MAX_WORDS_PER_PAGE,
    play_res: tuple[int, int] = (OUT_W, OUT_H),
) -> Path:
    """Write a word-highlighted .ass file for the clip window (times are 0-based).

    One event per word: the page text is redrawn with the active word in yellow,
    which is what gives the karaoke-style pop without relying on \\k sweeps.
    """
    clip_start = max(0.0, float(clip_start))
    clip_end = max(clip_start + 0.01, float(clip_end))

    local: list[dict[str, Any]] = []
    for w in words:
        start, end = float(w["start"]), float(w["end"])
        if end <= clip_start or start >= clip_end:
            continue
        local.append({"word": str(w["word"]).strip(), "start": max(0.0, start - clip_start),
                      "end": min(clip_end, end) - clip_start})
    local.sort(key=lambda w: w["start"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ASS_HEADER.format(play_w=play_res[0], play_h=play_res[1], font=font, size=int(font_size),
                               outline=4, shadow=2, margin_v=int(margin_v))
    lines: list[str] = [header]
    events = 0
    for page in paginate(local, max_words=max_words):
        if not page:
            continue
        page_start = page[0]["start"]
        page_end = max(page[-1]["end"], page_start + 0.05)
        for i, word in enumerate(page):
            ev_start = word["start"] if i > 0 else page_start
            ev_end = page[i + 1]["start"] if i + 1 < len(page) else page_end
            if ev_end - ev_start < 0.02:
                ev_end = ev_start + 0.02
            parts: list[str] = []
            for j, other in enumerate(page):
                text = _escape(other["word"].upper() if uppercase else other["word"])
                parts.append(f"{HIGHLIGHT}{text}{RESET}" if j == i else text)
            text = " ".join(parts)
            lines.append(
                f"Dialogue: 0,{ass_time(ev_start)},{ass_time(ev_end)},Default,,0,0,0,,{text}"
            )
            events += 1
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info("subtitles: %d words, %d events -> %s", len(local), events, out.name)
    return out


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _encoder_options(ff: str, encoder: str) -> set[str]:
    """Option names this exact FFmpeg build exposes for an encoder.

    NVENC's private options move around between releases (spatial_aq/temporal_aq
    were dropped by FFmpeg 9), so the argument list is built from the help output
    instead of being hard-coded.
    """
    key = f"opts|{encoder}"
    if key not in _CAPS:
        try:
            out = subprocess.run([ff, "-hide_banner", "-h", f"encoder={encoder}"],
                                 capture_output=True, text=True, timeout=30).stdout
            _CAPS[key] = set(re.findall(r"^\s+-([a-z0-9_-]+)\s", out or "", re.M))
        except (OSError, subprocess.SubprocessError):
            _CAPS[key] = set()
    return _CAPS[key]


def _encoder_args(ff: str, encoder: str, crf: int) -> list[str]:
    if encoder == "h264_nvenc":
        supported = _encoder_options(ff, encoder)
        args = ["-c:v", "h264_nvenc"]
        for opt, val in (("preset", "p5"), ("tune", "hq"), ("rc", "vbr"), ("cq", str(crf)),
                         ("spatial_aq", "1"), ("temporal_aq", "1")):
            if opt in supported:
                args += [f"-{opt}", val]
        args += ["-b:v", "0", "-maxrate", "45M", "-bufsize", "90M", "-pix_fmt", "yuv420p"]
        return args
    return ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]


def render_clip(
    video: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    track: Any,
    words: Sequence[dict[str, Any]],
    start: float,
    end: float,
    out_w: int = OUT_W,
    out_h: int = OUT_H,
    font: str | None = None,
    font_size: int = DEFAULT_FONT_SIZE,
    margin_v: int = DEFAULT_MARGIN_V,
    uppercase: bool = False,
    subtitles: bool = True,
    encoder: str = "auto",           # auto | nvenc | x264
    crf: int = 19,
    audio_bitrate: str = "192k",
    fps: float | None = None,
    keep_temp: bool = False,
) -> dict[str, Any]:
    """Render one clip: dynamic 9:16 crop + burned-in word-highlighted subtitles."""
    src = Path(video).resolve()
    dst = Path(out_path).resolve()
    duration = max(0.4, float(end) - float(start))
    ff = find_ffmpeg()

    work = dst.parent / f".work_{dst.stem}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        sub_filter = ""
        if subtitles:
            family, font_file = resolve_font(font)
            build_ass(words, start, end, work / "subs.ass", font=family,
                      font_size=font_size, margin_v=margin_v, uppercase=uppercase,
                      play_res=(out_w, out_h))
            if font_file is not None:
                shutil.copy2(font_file, work / font_file.name)
            sub_filter = "ass=filename=subs.ass:fontsdir=."
        else:
            LOG.info("subtitles disabled for this clip")

        graph = track.filter_graph(offset=float(start), out_w=out_w, out_h=out_h,
                                   subtitle_filter=sub_filter)
        (work / "graph.txt").write_text(graph + "\n", encoding="utf-8")
        if len(graph) > 30000:
            # FFmpeg 8+ dropped -filter_complex_script, so this must fit on the
            # command line; Windows caps it at 32767 characters.
            raise RuntimeError(f"crop filter graph is {len(graph)} chars - too long for one "
                               "command line; reduce --clips-max-duration or --sample-fps")

        encoder = encoder.lower()
        if encoder == "auto":
            encoder = "nvenc" if nvenc_available() else "x264"
        chosen = "h264_nvenc" if encoder == "nvenc" else "libx264"

        has_audio = track_has_audio(src)

        def run(enc: str) -> tuple[int, str]:
            args = [
                ff, "-hide_banner", "-nostdin", "-y",
                "-ss", f"{float(start):.3f}", "-i", str(src),
                "-filter_complex", graph,
                "-map", "[v]",
            ]
            if has_audio:
                args += ["-map", "0:a:0", "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000"]
            args += _encoder_args(ff, enc, crf)
            if fps:
                args += ["-r", str(fps)]
            args += ["-t", f"{duration:.3f}", "-movflags", "+faststart",
                     "-progress", "pipe:1", "-nostats", str(dst)]
            LOG.info("rendering %s (%s, %.1fs, %dx%d)", dst.name, enc, duration, out_w, out_h)
            try:
                return _run_with_progress(args, duration, work)
            except OSError as exc:  # command line too long / binary unusable
                return 1, f"{exc}"

        code, stderr = run(chosen)
        nvenc_error = re.search(r"nvenc|OpenEncodeSession|Cannot load|cuda", stderr or "", re.I) is not None
        if code != 0 and chosen == "h264_nvenc" and nvenc_error:
            LOG.warning("NVENC encode failed - retrying with libx264 (slower but safe)")
            chosen = "libx264"
            code, stderr = run(chosen)
        if code != 0:
            raise RuntimeError(f"ffmpeg failed (exit {code}): "
                               f"{(stderr or '').strip().splitlines()[-1:] or ['see log']}")

        size_mb = dst.stat().st_size / 1e6 if dst.is_file() else 0.0
        LOG.info("clip done: %s (%.1f MB, %.1fs)", dst.name, size_mb, duration)
        return {
            "path": str(dst),
            "size_mb": round(size_mb, 2),
            "duration": round(duration, 3),
            "encoder": chosen,
            "width": out_w,
            "height": out_h,
            "subtitles": bool(subtitles),
            "font": resolve_font(font)[0] if subtitles else None,
        }
    finally:
        if not keep_temp and work.is_dir():
            shutil.rmtree(work, ignore_errors=True)


_audio_cache: dict[str, bool] = {}


def track_has_audio(path: Path) -> bool:
    key = str(path)
    if key not in _audio_cache:
        try:
            _audio_cache[key] = bool(probe_video(path)["has_audio"])
        except Exception:  # noqa: BLE001
            _audio_cache[key] = False
    return _audio_cache[key]


def _run_with_progress(args: list[str], duration: float, work: Path) -> tuple[int, str]:
    """Run ffmpeg, translating -progress output into percent log lines."""
    log_file = work / "ffmpeg.log"
    last_logged = -1
    # cwd=work so the filter graph can reference "subs.ass" and "fontsdir=."
    # without drive-letter colons, which the filter parser would mangle
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1, cwd=str(work))
    assert proc.stdout is not None
    for line in proc.stdout:
        key, _, value = line.strip().partition("=")
        if key == "out_time_us" and value.isdigit() and duration > 0:
            pct = min(100, int(int(value) / 1e6 / duration * 100))
            if pct >= last_logged + 20:
                last_logged = pct
                LOG.info("  encode %3d%%", pct)
    stderr = proc.stderr.read() if proc.stderr else ""
    code = proc.wait()
    log_file.write_text(stderr or "", encoding="utf-8")
    if code != 0:
        tail = "\n".join((stderr or "").strip().splitlines()[-15:])
        LOG.error("ffmpeg stderr:\n%s", tail)
    return code, stderr or ""


# --------------------------------------------------------------------------- #
# CLI (single clip, no LLM)
# --------------------------------------------------------------------------- #
def main(argv: Iterable[str] | None = None) -> int:
    from cropper import plan_crop
    from transcriber import load_transcript

    ap = argparse.ArgumentParser(description="Render one 9:16 clip from a source video.")
    ap.add_argument("input", help="16:9 source video")
    ap.add_argument("--start", type=float, required=True, help="clip start (seconds)")
    ap.add_argument("--end", type=float, required=True, help="clip end (seconds)")
    ap.add_argument("-o", "--output", default="clip.mp4")
    ap.add_argument("--transcript", default=None, help="transcript JSON for subtitles")
    ap.add_argument("--no-subs", action="store_true")
    ap.add_argument("--framing", choices=["auto", "speaker", "center"], default="auto")
    ap.add_argument("--font", default="Montserrat")
    ap.add_argument("--uppercase", action="store_true")
    ap.add_argument("--encoder", choices=["auto", "nvenc", "x264"], default="auto")
    ap.add_argument("--crf", type=int, default=19)
    ap.add_argument("--subtitle-size", type=int, default=DEFAULT_FONT_SIZE)
    ap.add_argument("--subtitle-margin", type=int, default=DEFAULT_MARGIN_V)
    ap.add_argument("--keep-temp", action="store_true", help="keep .ass / filter graph / ffmpeg log")
    args = ap.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    words: list[dict[str, Any]] = []
    if args.transcript and not args.no_subs:
        words = load_transcript(args.transcript).get("words", [])
    elif not args.no_subs:
        LOG.warning("no --transcript given: rendering without subtitles")
    track = plan_crop(args.input, args.start, args.end, framing=args.framing)
    info = render_clip(args.input, args.output, track, words, args.start, args.end,
                       font=args.font, font_size=args.subtitle_size,
                       margin_v=args.subtitle_margin, uppercase=args.uppercase,
                       encoder=args.encoder, crf=args.crf, subtitles=bool(words),
                       keep_temp=args.keep_temp)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
