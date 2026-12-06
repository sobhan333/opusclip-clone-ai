#!/usr/bin/env python3
"""
transcriber.py -- word-level speech-to-text for long-form video.

Uses faster-whisper (CTranslate2 backend) so the model lives in ~1.5-2 GB of VRAM
instead of the ~10 GB a fp16 PyTorch build would need:

    large-v2 @ int8_float16  ~ 1.6 GB   <- default, fits the RTX 3060 Ti easily
    medium   @ int8_float16  ~ 0.9 GB   <- use for faster runs

CUDA needs cuBLAS + cuDNN 9 (see requirements.txt); if the CUDA runtime is
missing the module logs the reason and continues on CPU int8 rather than dying,
because finishing a 45-minute transcription slowly beats not finishing it.

Public API
----------
    transcribe(video_path, ...) -> dict      # {"text", "words", "segments", ...}
    load_transcript(path) -> dict
    save_transcript(data, path) -> Path

CLI
---
    python transcriber.py input.mp4 -o transcript.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable

LOG = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("WHISPER_MODEL", "large-v2")
DEFAULT_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")  # auto | cuda | cpu
DEFAULT_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8_float16")


class TranscriptionError(RuntimeError):
    """Raised when no model/device combination could produce a transcript."""


# --------------------------------------------------------------------------- #
# device / model selection
# --------------------------------------------------------------------------- #
def _device_candidates(device: str) -> list[tuple[str, str]]:
    """Return (device, compute_type) pairs to try, best first.

    int8_float16 keeps weights 8-bit and activations fp16: the sweet spot for an
    8 GB card. 'cuda'/cpu-downgrades are appended so a run degrades instead of
    crashing (e.g. a driver update that broke cuDNN).
    """
    device = (device or "auto").lower()
    if device == "cpu":
        return [("cpu", "int8")]
    cuda = [("cuda", DEFAULT_COMPUTE_TYPE), ("cuda", "int8"), ("cuda", "float16")]
    seen: list[tuple[str, str]] = []
    for pair in cuda:
        if pair not in seen:
            seen.append(pair)
    return seen + [("cpu", "int8")]


def _load_model(model_size: str, device: str, compute_type: str, download_root: str | None):
    from faster_whisper import WhisperModel

    kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
    if download_root:
        kwargs["download_root"] = download_root
    if device == "cpu":
        kwargs["cpu_threads"] = max(4, (os.cpu_count() or 8) - 2)
    t0 = time.time()
    LOG.info("loading whisper model %s (%s/%s)...", model_size, device, compute_type)
    model = WhisperModel(model_size, **kwargs)
    LOG.info("model ready in %.1fs (%s/%s)", time.time() - t0, device, compute_type)
    return model


def _cuda_hint(exc: BaseException) -> str:
    msg = str(exc).lower()
    if "cudnn" in msg or "cublas" in msg:
        return (
            "CUDA runtime libraries are missing. Install the CUDA 12 user-space libs:\n"
            "    pip install nvidia-cublas-cu12 nvidia-cudnn-cu12\n"
            "or run with --device cpu (much slower)."
        )
    if "out of memory" in msg or "insufficient memory" in msg:
        return (
            "GPU ran out of VRAM. Close other GPU apps (OBS, browsers with hardware "
            "acceleration, another Python process) or use --whisper-model medium."
        )
    if "cublas" in msg or "no kernel image" in msg:
        return "CTranslate2 build does not match your CUDA driver; reinstall ctranslate2>=4.4."
    return "See the traceback above."


# --------------------------------------------------------------------------- #
# transcription
# --------------------------------------------------------------------------- #
def transcribe(
    video_path: str | os.PathLike[str],
    model_size: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    language: str | None = None,
    beam_size: int = 5,
    vad_filter: bool = True,
    download_root: str | None = None,
    progress_cb: Callable[[float, float], None] | None = None,
) -> dict[str, Any]:
    """Transcribe ``video_path`` and return word-level timestamps.

    Parameters
    ----------
    video_path   : any container ffmpeg/av can decode (mp4, mov, mkv, ...).
    model_size   : 'large-v2' | 'medium' | 'small' | ... (CT2 name or local dir).
    device       : 'auto' (CUDA then CPU), 'cuda', or 'cpu'.
    language     : ISO code ('en') or None to auto-detect.
    vad_filter   : Silero VAD gating removes silence/music-only stretches, which
                   also stops whisper hallucinating text over background music.
    progress_cb  : called with (processed_seconds, total_seconds) while decoding.

    Returns
    -------
    dict with keys: text, words[], segments[], language, duration, model,
    device, compute_type, elapsed_s.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"input video not found: {path}")
    if path.stat().st_size == 0:
        raise TranscriptionError(f"input video is empty: {path}")

    errors: list[str] = []
    for dev, compute_type in _device_candidates(device):
        try:
            model = _load_model(model_size, dev, compute_type, download_root)
            return _run(model, path, model_size, dev, compute_type, language, beam_size, vad_filter, progress_cb)
        except (ImportError, ModuleNotFoundError):
            raise
        except Exception as exc:  # noqa: BLE001 - we deliberately degrade, then report
            errors.append(f"{dev}/{compute_type}: {exc}")
            LOG.warning("whisper failed on %s/%s -> %s", dev, compute_type, exc)
            LOG.info("hint: %s", _cuda_hint(exc))
            if dev == "cpu":
                break
    raise TranscriptionError("all whisper device/compute-type combinations failed:\n  " + "\n  ".join(errors))


def _run(
    model: Any,
    path: Path,
    model_size: str,
    device: str,
    compute_type: str,
    language: str | None,
    beam_size: int,
    vad_filter: bool,
    progress_cb: Callable[[float, float], None] | None,
) -> dict[str, Any]:
    t0 = time.time()
    kwargs: dict[str, Any] = {
        "word_timestamps": True,          # <- the whole point: per-word start/end
        "beam_size": beam_size,
        "language": language,
        "condition_on_previous_text": False,  # stops runaway repetition on long files
        "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": 2.4,
    }
    if vad_filter:
        kwargs["vad_filter"] = True
        kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}

    LOG.info("transcribing %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
    segments_iter, info = model.transcribe(str(path), **kwargs)

    total = float(getattr(info, "duration", 0.0) or 0.0)
    segments: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    next_report = 30.0  # seconds of audio between progress log lines

    for seg in segments_iter:  # generator: does the actual work
        text = (seg.text or "").strip()
        if text:
            segments.append(
                {
                    "id": int(getattr(seg, "id", len(segments))),
                    "start": round(float(seg.start or 0.0), 3),
                    "end": round(float(seg.end or 0.0), 3),
                    "text": text,
                }
            )
        for w in (seg.words or []):
            word = (w.word or "").strip()
            if not word or w.start is None or w.end is None:
                continue
            words.append(
                {
                    "word": word,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "probability": round(float(getattr(w, "probability", 0.0) or 0.0), 3),
                }
            )
        if progress_cb or (total and seg.end and seg.end >= next_report):
            done = float(getattr(seg, "end", 0.0) or 0.0)
            if progress_cb:
                progress_cb(done, total or done)
            if total and done >= next_report:
                LOG.info("  transcribed %5.1f%% (%.0fs / %.0fs audio)", 100 * done / total, done, total)
                next_report += 30.0

    words.sort(key=lambda w: (w["start"], w["end"]))
    words = _sanitize_words(words, total)
    duration = total or (words[-1]["end"] if words else 0.0)
    text = " ".join(s["text"] for s in segments).strip()

    elapsed = time.time() - t0
    speed = (duration / elapsed) if elapsed > 0 else 0.0
    LOG.info(
        "transcript done: %d words, %d segments, %.1fs audio in %.1fs (%.1fx realtime)",
        len(words), len(segments), duration, elapsed, speed,
    )
    if not words:
        LOG.warning("no speech detected - check audio track / language / VAD settings")

    return {
        "text": text,
        "words": words,
        "segments": segments,
        "language": getattr(info, "language", None) or language,
        "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 3),
        "duration": round(duration, 3),
        "model": model_size,
        "device": device,
        "compute_type": compute_type,
        "elapsed_s": round(elapsed, 2),
    }


def _sanitize_words(words: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """Drop zero-length/duplicate words and enforce monotonic, sane timings."""
    out: list[dict[str, Any]] = []
    for w in words:
        start, end = w["start"], w["end"]
        if end <= start:
            end = start + 0.04
        if duration and start >= duration:
            continue
        if out:
            prev = out[-1]
            if start < prev["start"]:
                start = prev["start"]
            if start < prev["end"] - 0.25:  # heavy overlap = duplicate emission
                continue
            if start < prev["end"]:
                start = prev["end"]
                if end <= start:
                    end = start + 0.04
        out.append({**w, "start": round(start, 3), "end": round(end, 3)})
    return out


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def save_transcript(data: dict[str, Any], path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("transcript written: %s", p)
    return p


def load_transcript(path: str | os.PathLike[str]) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if "words" not in data or not isinstance(data["words"], list):
        raise ValueError(f"{p} is not a transcript JSON (missing 'words' list)")
    return data


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Word-level transcription (faster-whisper).")
    ap.add_argument("input", help="video/audio file")
    ap.add_argument("-o", "--output", default=None, help="transcript JSON path")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="whisper model size (default: large-v2)")
    ap.add_argument("--device", default=DEFAULT_DEVICE, choices=["auto", "cuda", "cpu"])
    ap.add_argument("--language", default=None, help="ISO code, e.g. en (default: auto-detect)")
    ap.add_argument("--no-vad", action="store_true", help="disable Silero VAD gating")
    args = ap.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    data = transcribe(
        args.input, model_size=args.model, device=args.device,
        language=args.language, vad_filter=not args.no_vad,
    )
    out = Path(args.output) if args.output else Path(args.input).with_suffix(".transcript.json")
    save_transcript(data, out)
    print(f"\n--- {len(data['words'])} words, language={data['language']} ---\n{data['text'][:1200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
