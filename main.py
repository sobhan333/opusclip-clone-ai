#!/usr/bin/env python3
"""
main.py -- orchestrator for the OpusClip-style local pipeline.

    transcribe -> analyze -> (crop + render) x N

Every phase caches its output inside the job directory, so a crash or a bad
render can be resumed without paying for transcription or LLM tokens again:
    <outdir>/transcript.json   word-level ASR
    <outdir>/clips.json        validated moment list from the LLM
Re-run with --resume to reuse both.

Examples
--------
    python main.py --input talk.mp4
    python main.py --input talk.mp4 --clips 3 --whisper-model medium --uppercase
    python main.py --input talk.mp4 --dry-run          # analyse only, no rendering
    python main.py --input talk.mp4 --resume           # reuse cached transcript+clips
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterable

LOG = logging.getLogger("opusclip")

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi", ".mpg", ".mpeg", ".ts", ".flv"}


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def setup_logging(verbose: bool = False) -> None:
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def banner(text: str) -> None:
    LOG.info("=" * 78)
    LOG.info(text)
    LOG.info("=" * 78)


class Phase:
    """Context manager that logs the duration of a pipeline phase."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> "Phase":
        LOG.info(">> %s", self.name)
        self.t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        dt = time.time() - self.t0
        if exc_type is None:
            LOG.info("<< %s done in %.1fs", self.name, dt)
        else:
            LOG.error("<< %s failed after %.1fs: %s", self.name, dt, exc)
        return False


# --------------------------------------------------------------------------- #
# args
# --------------------------------------------------------------------------- #
def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="opusclip-clone",
        description="Turn a long 16:9 video into N viral 9:16 clips with burned-in word-level subtitles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input", "-i", required=True, help="source 16:9 video (25-60 min)")
    ap.add_argument("--output-dir", "-o", default=None, help="default: <input folder>/clips_<name>")
    ap.add_argument("--clips", type=int, default=5, help="how many clips to cut")
    ap.add_argument("--clips-min-duration", type=float, default=20.0)
    ap.add_argument("--clips-max-duration", type=float, default=90.0)

    g = ap.add_argument_group("transcription")
    g.add_argument("--whisper-model", default="large-v2", help="large-v2 | medium | small | path")
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    g.add_argument("--language", default=None, help="ISO code, default auto-detect")
    g.add_argument("--no-vad", action="store_true", help="disable Silero VAD silence gating")

    g = ap.add_argument_group("analysis")
    g.add_argument("--analyzer-model", default=None, help="DeepInfra model id (default Qwen/Qwen2.5-72B-Instruct)")

    g = ap.add_argument_group("framing / subtitles")
    g.add_argument("--framing", default="auto", choices=["auto", "speaker", "center"],
                   help="auto = follow the speaker, or centre-crop everything")
    g.add_argument("--font", default="Montserrat")
    g.add_argument("--subtitle-size", type=int, default=88, help="ASS font size at 1920px height")
    g.add_argument("--subtitle-margin", type=int, default=560, help="caption distance from the bottom edge")
    g.add_argument("--uppercase", action="store_true", help="UPPERCASE captions")
    g.add_argument("--no-subs", action="store_true", help="render without subtitles")

    g = ap.add_argument_group("output / performance")
    g.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "x264"])
    g.add_argument("--crf", type=int, default=19, help="quality (lower = better/larger)")
    g.add_argument("--fps", type=float, default=None, help="force output fps, e.g. 30")
    g.add_argument("--resolution", default="1080x1920", help="WxH of the vertical output")
    g.add_argument("--sample-fps", type=float, default=5.0, help="face-tracking sample rate")
    g.add_argument("--keep-temp", action="store_true", help="keep per-clip .ass/filter/log files")
    g.add_argument("--resume", action="store_true", help="reuse cached transcript.json and clips.json")
    g.add_argument("--dry-run", action="store_true", help="analyse and stop before rendering")
    g.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        w, h = args.resolution.lower().split("x")
        args.out_w, args.out_h = int(w), int(h)
    except ValueError:
        ap.error("--resolution must look like 1080x1920")
    if args.out_w % 2 or args.out_h % 2:
        ap.error("--resolution values must be even numbers (yuv420p)")
    if args.clips < 1:
        ap.error("--clips must be >= 1")
    return args


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> int:
    from analyzer import AnalyzerError, analyze
    from cropper import plan_crop
    from renderer import OUT_H, OUT_W, probe_video, render_clip
    from transcriber import TranscriptionError, load_transcript, save_transcript, transcribe

    t_start = time.time()
    src = Path(args.input).expanduser().resolve()
    if not src.is_file():
        LOG.error("input not found: %s", src)
        return 2
    if src.suffix.lower() not in VIDEO_SUFFIXES:
        LOG.warning("%s is not a typical video extension - trying anyway", src.suffix)

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else \
        src.parent / f"clips_{src.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = out_dir / "transcript.json"
    clips_path = out_dir / "clips.json"

    banner(f"OpusClip Clone - AI  |  {src.name}")
    LOG.info("output folder: %s", out_dir)
    source = probe_video(src)
    if source["duration"] < 5:
        LOG.error("source is only %.1fs long - nothing to clip", source["duration"])
        return 2

    # ---------------- phase 1: transcription ---------------- #
    transcript: dict[str, Any] | None = None
    if args.resume and transcript_path.is_file():
        LOG.info("resume: reusing %s", transcript_path.name)
        transcript = load_transcript(transcript_path)
    if transcript is None:
        with Phase("PHASE 1/3  transcription (faster-whisper, word-level)"):
            banner(f"PHASE 1/3  transcribing {source['duration'] / 60:.1f} min of audio")
            try:
                transcript = transcribe(
                    src, model_size=args.whisper_model, device=args.device,
                    language=args.language, vad_filter=not args.no_vad,
                )
            except TranscriptionError as exc:
                LOG.error("transcription failed: %s", exc)
                return 3
            save_transcript(transcript, transcript_path)
            LOG.info("  device=%s compute=%s words=%d",
                     transcript.get("device"), transcript.get("compute_type"), len(transcript.get("words") or []))
    if not transcript.get("words"):
        LOG.error("no speech detected - cannot pick moments (check the audio track)")
        return 3

    # ---------------- phase 2: moment detection ---------------- #
    clips: list[dict[str, Any]] | None = None
    if args.resume and clips_path.is_file():
        LOG.info("resume: reusing %s", clips_path.name)
        clips = json.loads(clips_path.read_text(encoding="utf-8"))
    if clips is None:
        with Phase("PHASE 2/3  moment detection (LLM)"):
            banner(f"PHASE 2/3  asking {args.analyzer_model or 'Qwen/Qwen2.5-72B-Instruct'} for the top {args.clips} moments")
            try:
                clips = analyze(
                    transcript, top_n=args.clips,
                    min_duration=args.clips_min_duration,
                    max_duration=args.clips_max_duration,
                    model=args.analyzer_model,
                )
            except AnalyzerError as exc:
                LOG.error("analysis failed: %s", exc)
                return 4
            clips_path.write_text(json.dumps(clips, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("selected %d clip(s):", len(clips))
    for c in clips:
        LOG.info("  #%d %-40s %6.1fs -> %6.1fs (%4.1fs)  score=%d",
                 c.get("clip_id", 0), c["title"][:40], c["start_time"], c["end_time"],
                 c.get("duration", c["end_time"] - c["start_time"]), c["virality_score"])
        if c.get("reasoning"):
            LOG.info("      why: %s", c["reasoning"])

    if args.dry_run:
        banner(f"DRY RUN - clips.json written to {clips_path}, nothing rendered")
        return 0

    # ---------------- phase 3: framing + rendering ---------------- #
    banner("PHASE 3/3  framing + rendering")
    results: list[dict[str, Any]] = []
    failures = 0
    for c in clips:
        cid = int(c.get("clip_id") or len(results) + 1)
        start, end = float(c["start_time"]), float(c["end_time"])
        LOG.info("-" * 78)
        LOG.info("clip %d/%d  %s", cid, len(clips), c["title"])
        LOG.info("  window %.2fs -> %.2fs (%.1fs)", start, end, end - start)
        try:
            with Phase(f"framing clip {cid}"):
                track = plan_crop(src, start, end, framing=args.framing,
                                  sample_fps=args.sample_fps,
                                  src_size=(source["width"], source["height"]))
            with Phase(f"rendering clip {cid}"):
                info = render_clip(
                    src, out_dir / f"clip_{cid}.mp4", track, transcript.get("words") or [],
                    start, end,
                    out_w=args.out_w or OUT_W, out_h=args.out_h or OUT_H,
                    font=args.font, font_size=args.subtitle_size, margin_v=args.subtitle_margin,
                    uppercase=args.uppercase, subtitles=not args.no_subs,
                    encoder=args.encoder, crf=args.crf, fps=args.fps, keep_temp=args.keep_temp,
                )
            results.append({**c, "crop": {"segments": len(track.segments),
                                         "detection_ratio": round(track.detection_ratio, 3),
                                         "fallback_center": track.fallback_center},
                            "render": info})
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the batch
            failures += 1
            LOG.error("clip %d failed: %s", cid, exc)
            LOG.debug("traceback:", exc_info=True)

    # ---------------- manifest ---------------- #
    manifest = {
        "tool": "OpusClip Clone - AI",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "settings": {
            "whisper_model": transcript.get("model") or args.whisper_model,
            "device": transcript.get("device"),
            "compute_type": transcript.get("compute_type"),
            "language": transcript.get("language"),
            "analyzer_model": args.analyzer_model or "Qwen/Qwen2.5-72B-Instruct",
            "framing": args.framing,
            "resolution": f"{args.out_w}x{args.out_h}",
            "font": args.font,
            "encoder": results[0]["render"]["encoder"] if results else None,
        },
        "transcript": {"words": len(transcript.get("words") or []),
                       "duration": transcript.get("duration")},
        "clips": results,
        "failures": failures,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    banner(f"DONE - {len(results)} clip(s) in {time.time() - t_start:.0f}s, {failures} failure(s)")
    for r in results:
        LOG.info("  %-14s %6.1f MB  %s", Path(r["render"]["path"]).name,
                 r["render"]["size_mb"], Path(r["render"]["path"]).parent)
    LOG.info("  manifest: %s", out_dir / "manifest.json")
    if failures:
        LOG.warning("%d clip(s) failed - see the log above; the rest are usable", failures)
        return 1
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    missing = [m for m in ("faster_whisper", "cv2", "mediapipe", "openai", "ffmpeg")
               if not _module_available(m)]
    if missing:
        LOG.error("missing dependencies: %s", ", ".join(missing))
        LOG.error("activate the venv and run:  pip install -r requirements.txt")
        return 5
    try:
        return run(args)
    except KeyboardInterrupt:
        LOG.warning("interrupted by user - partial output stays in the job folder")
        return 130
    except Exception as exc:  # noqa: BLE001
        LOG.error("unhandled error: %s", exc)
        LOG.debug("traceback:", exc_info=True)
        return 1


def _module_available(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
