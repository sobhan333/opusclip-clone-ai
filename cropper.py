#!/usr/bin/env python3
"""
cropper.py -- active-speaker framing for 9:16 output.

For a clip window it samples frames at a few Hz, runs MediaPipe Face Detection,
picks the subject (largest face, biased toward the previous position so the crop
does not flip-flop between two people), then produces a smoothed crop path.

Why smoothing is not optional
-----------------------------
Raw per-frame face centres move by 5-30 px even on a locked-off camera. Feeding
those straight into ffmpeg's crop produces violent shimmer. Three filters fix it:

  1. EMA with a frame-rate-independent alpha  -> alpha = 1 - exp(-dt / tau)
  2. a dead-band so sub-pixel wobble is ignored entirely
  3. a hard pan-speed limit so a cut to another speaker becomes a glide

The result is quantised into a handful of runs and emitted as a single FFmpeg
``crop`` x-expression (piecewise linear, so pans are continuous rather than
steppy). One decode pass, no split/concat graph, no jitter.

Public API
----------
    plan_crop(video, start, end, ...) -> CropTrack
    CropTrack.crop_expression(offset=0.0) -> str
    CropTrack.filter_graph(offset=0.0, out_w=1080, out_h=1920) -> str

CLI
---
    python cropper.py input.mp4 --start 124.5 --end 182.0 --json crop.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

LOG = logging.getLogger(__name__)

TARGET_ASPECT = 9 / 16            # 0.5625
DEFAULT_SAMPLE_FPS = 5.0
DEFAULT_TAU = 0.45                # seconds; time constant of the EMA
DEFAULT_DEADBAND_RATIO = 0.008    # of frame width (~15 px at 1920)
DEFAULT_MAX_PAN_RATIO = 0.22      # frame widths per second (~420 px/s at 1920)
DEFAULT_STEP_RATIO = 0.010        # quantisation grid (~19 px at 1920)
MAX_SEGMENTS = 400                # keeps the FFmpeg expression sane


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def even(n: float) -> int:
    """Round to the nearest even integer (yuv420p requires even dimensions)."""
    return int(round(n / 2.0)) * 2


def target_crop_size(src_w: int, src_h: int, aspect: float = TARGET_ASPECT) -> tuple[int, int]:
    """Largest ``aspect`` window that fits inside the source, full height preferred."""
    crop_h = even(src_h)
    crop_w = even(crop_h * aspect)
    if crop_w > src_w:
        crop_w = even(src_w)
        crop_h = even(src_w / aspect)
    return max(2, min(crop_w, even(src_w))), max(2, min(crop_h, even(src_h)))


@dataclass
class FrameCrop:
    t: float
    x: int
    detected: bool


@dataclass
class CropTrack:
    """Smoothed framing plan for one clip (times are absolute video seconds)."""

    start: float
    end: float
    src_w: int
    src_h: int
    crop_w: int
    crop_h: int
    y: int = 0
    frames: list[FrameCrop] = field(default_factory=list)
    segments: list[tuple[float, float, int]] = field(default_factory=list)
    detection_ratio: float = 0.0
    fallback_center: bool = False

    # -- FFmpeg side ------------------------------------------------------- #
    def crop_expression(self, offset: float = 0.0) -> str:
        """Piecewise-linear x(t) expression, time-shifted by ``offset`` seconds.

        ``offset`` is the clip start, because we seek the input with -ss: the
        filter's t then starts at 0 for the first frame of the clip.

        Each framing run holds its x, with a short (<=0.45s) glide centred on the
        boundary to the next run. Holding first and gliding late is what makes a
        switching speaker look deliberate instead of like a lagging crop.
        """
        if not self.segments:
            return str(self._center_x())
        segs = [(max(0.0, s - offset), max(0.0, e - offset), float(x))
                for s, e, x in self.segments]
        knots: list[tuple[float, float]] = [(segs[0][0], segs[0][2])]
        for i in range(1, len(segs)):
            s_prev, _e_prev, x_prev = segs[i - 1]
            s_cur, e_cur, x_cur = segs[i]
            boundary = s_cur
            if abs(x_prev - x_cur) < 0.5:
                knots.append((boundary, x_cur))
                continue
            span = min(0.45, max(0.12, boundary - s_prev))
            if e_cur > s_cur:
                span = min(span, e_cur - s_cur)
            t_in = max(boundary - span / 2.0, knots[-1][0] + 0.02)
            t_out = max(boundary + span / 2.0, t_in + 0.02)
            knots.append((t_in, x_prev))
            knots.append((t_out, x_cur))
        knots.append((max(segs[-1][1], knots[-1][0] + 0.02), segs[-1][2]))

        expr = str(int(round(knots[-1][1])))
        for i in range(len(knots) - 2, -1, -1):
            t0, x0 = knots[i]
            t1, x1 = knots[i + 1]
            if int(round(x0)) == int(round(x1)):
                branch = str(int(round(x0)))
            else:
                span = max(t1 - t0, 1e-3)
                # 2-decimal times keep the expression small; 10 ms of slack is
                # under half a pixel at any sane pan speed
                frac = f"clip((t-{t0:.2f})/{span:.2f},0,1)"
                branch = f"({x0:.1f}+({x1 - x0:.1f})*{frac})"
            expr = f"if(lt(t,{t1:.2f}),{branch},{expr})"
        return expr

    def filter_graph(self, offset: float = 0.0, out_w: int = 1080, out_h: int = 1920,
                     subtitle_filter: str = "") -> str:
        """[0:v]crop -> scale -> [optional ass] graph, ready for -filter_complex_script."""
        x_expr = self.crop_expression(offset)
        chain = (
            f"crop=w={self.crop_w}:h={self.crop_h}:x='{x_expr}':y={self.y},"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
        )
        if subtitle_filter:
            chain += f",{subtitle_filter}"
        return f"[0:v]{chain}[v]"

    def _center_x(self) -> int:
        return max(0, (self.src_w - self.crop_w) // 2)

    def coarsen(self, max_expr_chars: int = 16000) -> None:
        """Re-quantise with a wider grid until the crop expression is small enough.

        FFmpeg 8+ removed -filter_complex_script, so the graph goes on the command
        line and Windows caps that at 32767 characters.
        """
        if not self.frames:
            return
        samples = [(f.t, float(f.x)) for f in self.frames]
        step = 24.0
        while len(self.crop_expression()) > max_expr_chars and step < 400:
            step *= 1.5
            self.segments = quantize_segments(samples, step=step, min_run=0.8)
            LOG.debug("coarsened crop path to %.0f px grid -> %d runs", step, len(self.segments))

    def stats(self) -> str:
        xs = [f.x for f in self.frames] or [self._center_x()]
        return (
            f"{len(self.segments)} crop runs, x {min(xs)}..{max(xs)} px, "
            f"face detected in {self.detection_ratio * 100:.0f}% of samples"
        )


# --------------------------------------------------------------------------- #
# pure smoothing maths (no OpenCV needed -> unit testable)
# --------------------------------------------------------------------------- #
def ema_smooth(
    samples: Sequence[tuple[float, float]],
    x_min: float,
    x_max: float,
    tau: float = DEFAULT_TAU,
    deadband: float = 15.0,
    max_pan_per_s: float = 420.0,
) -> list[tuple[float, float]]:
    """Exponential moving average with dead-band and pan-speed clamp."""
    if not samples:
        return []
    out: list[tuple[float, float]] = []
    ema = min(max(samples[0][1], x_min), x_max)
    prev_t = samples[0][0]
    for t, x in samples:
        dt = max(0.0, min(t - prev_t, 0.5))  # cap dt so a seek gap can't cause a jump
        prev_t = t
        target = x if abs(x - ema) > deadband else ema
        alpha = 1.0 - math.exp(-dt / tau) if tau > 0 and dt > 0 else 1.0
        step = (target - ema) * alpha
        if max_pan_per_s > 0 and dt > 0:
            limit = max_pan_per_s * dt
            step = max(-limit, min(limit, step))
        ema = min(max(ema + step, x_min), x_max)
        out.append((t, ema))
    return out


def _median3(values: Sequence[float]) -> list[float]:
    """3-tap median: deletes single-sample detection spikes without lagging."""
    out: list[float] = []
    for i in range(len(values)):
        window = values[max(0, i - 1) : i + 2]
        out.append(sorted(window)[len(window) // 2])
    return out


def _merge_short_runs(
    runs: list[list[float]], min_run: float
) -> list[tuple[float, float, int]]:
    """Absorb runs shorter than ``min_run`` into the *closest* neighbour.

    Always merging into the previous run (the naive approach) degenerates into a
    single run pinned to the first value as soon as the path wiggles, which is
    exactly how a tracker silently stops tracking.
    """
    while len(runs) > 1:
        idx = min((i for i, r in enumerate(runs) if r[1] - r[0] < min_run),
                  key=lambda i: runs[i][1] - runs[i][0], default=None)
        if idx is None:
            break
        prev = runs[idx - 1] if idx > 0 else None
        nxt = runs[idx + 1] if idx + 1 < len(runs) else None
        if prev is None:
            nxt[0] = runs[idx][0]
        elif nxt is None:
            prev[1] = runs[idx][1]
        elif abs(prev[2] - runs[idx][2]) <= abs(nxt[2] - runs[idx][2]):
            prev[1] = runs[idx][1]
        else:
            nxt[0] = runs[idx][0]
        del runs[idx]
    return [(r[0], r[1], int(r[2])) for r in runs]


def quantize_segments(
    samples: Sequence[tuple[float, float]],
    step: float = 19.0,
    min_run: float = 0.6,
    max_segments: int = MAX_SEGMENTS,
) -> list[tuple[float, float, int]]:
    """Turn a continuous crop path into a few constant-x runs.

    Fewer runs = shorter FFmpeg expression and less encoder work. Hysteresis on
    the quantisation means the crop only moves when the subject really moved.
    If the video is pathologically busy we widen the grid until it fits.
    """
    if not samples:
        return []
    grid = max(2.0, float(step))
    merged: list[tuple[float, float, int]] = []
    for _ in range(7):
        values = _median3([x for _, x in samples])

        # hysteresis quantisation: keep the current column until the subject has
        # clearly left it, so 1-2 sample excursions never create a new run
        runs: list[list[float]] = []
        current = int(round(values[0] / grid)) * int(grid)
        run_start = samples[0][0]
        for (t, _), value in zip(samples, values):
            target = int(round(value / grid)) * int(grid)
            if abs(value - current) > grid * 1.5:
                if target != current:
                    runs.append([run_start, t, float(current)])
                    current = target
                    run_start = t
        runs.append([run_start, samples[-1][0], float(current)])

        merged = _merge_short_runs(runs, min_run)

        # collapse neighbours that ended up on the same column
        compact: list[list[float]] = []
        for run in merged:
            if compact and compact[-1][2] == run[2]:
                compact[-1][1] = run[1]
            else:
                compact.append([run[0], run[1], run[2]])
        merged = [(r[0], r[1], int(r[2])) for r in compact]

        if len(merged) <= max_segments:
            break
        grid *= 1.6
        LOG.info("crop path too busy (%d runs) - widening quantisation to %.0f px", len(merged), grid)
    return merged


# --------------------------------------------------------------------------- #
# face detection backends
# --------------------------------------------------------------------------- #
# MediaPipe 0.10.30+ dropped the legacy `mp.solutions` API, so we support both:
# Solutions where present, otherwise the Tasks API with a downloaded .tflite.
FACE_MODEL_URLS = {
    0: "https://storage.googleapis.com/mediapipe-models/face_detector/"
       "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
    1: "https://storage.googleapis.com/mediapipe-models/face_detector/"
       "blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
}
MODELS_DIR = Path(__file__).resolve().parent / "models"


def _ensure_face_model(model_selection: int) -> Path:
    """Return the Tasks-API model path, downloading it once (~230 KB) if needed."""
    import urllib.request

    env = os.environ.get("FACE_MODEL_PATH")
    if env and Path(env).is_file():
        return Path(env)
    name = "blaze_face_short_range.tflite" if model_selection == 0 else "blaze_face_full_range.tflite"
    dest = MODELS_DIR / name
    if dest.is_file() and dest.stat().st_size > 50_000:
        return dest
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    url = FACE_MODEL_URLS[0 if model_selection == 0 else 1]
    LOG.info("downloading face detector model -> %s", dest.name)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


class _FaceDetector:
    """Uniform face detector: legacy Solutions API or modern Tasks API."""

    def __init__(self, model_selection: int, min_confidence: float) -> None:
        import mediapipe as mp

        self._mp = mp
        self.kind = "tasks"
        solutions = getattr(mp, "solutions", None)
        legacy = getattr(solutions, "face_detection", None) if solutions else None
        if legacy is not None:
            self.kind = "solutions"
            self._det = legacy.FaceDetection(model_selection=model_selection,
                                             min_detection_confidence=min_confidence)
            LOG.info("face detector: mediapipe Solutions (model_selection=%d)", model_selection)
            return

        from mediapipe.tasks.python import vision

        model_path = _ensure_face_model(model_selection)
        self._vision = vision
        self._det = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=min_confidence,
            )
        )
        LOG.info("face detector: mediapipe Tasks (%s)", model_path.name)

    def detect(self, rgb: Any) -> list[tuple[float, float, float, float]]:
        """Return [(cx, cy, w, h)] in pixels of the frame that was passed in."""
        import numpy as np

        frame = np.ascontiguousarray(rgb)
        h, w = frame.shape[:2]
        boxes: list[tuple[float, float, float, float]] = []
        if self.kind == "solutions":
            result = self._det.process(frame)
            for det in (result.detections or []):
                rel = det.location_data.relative_bounding_box
                boxes.append(((rel.xmin + rel.width / 2) * w, (rel.ymin + rel.height / 2) * h,
                              rel.width * w, rel.height * h))
            return boxes
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame)
        result = self._det.detect(image)
        for det in (result.detections or []):
            bb = det.bounding_box
            boxes.append((bb.origin_x + bb.width / 2.0, bb.origin_y + bb.height / 2.0,
                          float(bb.width), float(bb.height)))
        return boxes

    def close(self) -> None:
        try:
            self._det.close()
        except Exception:  # noqa: BLE001 - best effort cleanup
            pass

    def __enter__(self) -> "_FaceDetector":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# face scanning
# --------------------------------------------------------------------------- #
def _scan_faces(
    video_path: Path,
    start: float,
    end: float,
    sample_fps: float,
    model_selection: int,
    min_confidence: float,
    framing: str,
) -> tuple[list[tuple[float, float]], int, int, int, int, float]:
    """Return (samples[(t, cx)], face_hits, sample_count, src_w, src_h)."""
    try:
        import cv2
        import numpy as np  # noqa: F401  (used by _FaceDetector)
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("cropper needs opencv-python and mediapipe: pip install -r requirements.txt") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0) or 30.0

    start_frame = int(max(0.0, start) * fps)
    end_frame = int(max(start, end) * fps)
    step = max(1, int(round(fps / max(0.5, sample_fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    samples: list[tuple[float, float]] = []
    hits = 0
    count = 0
    prev_cx: float | None = None
    last_cx = src_w / 2.0
    idx = start_frame
    detect_scale = min(1.0, 960.0 / max(src_w, 1))

    with _FaceDetector(model_selection, min_confidence) as detector:
        while idx <= end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - start_frame) % step == 0 and frame is not None:
                if detect_scale < 1.0:
                    frame = cv2.resize(frame, (int(src_w * detect_scale), int(src_h * detect_scale)),
                                       interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                boxes = [(cx / detect_scale, cy / detect_scale, bw / detect_scale, bh / detect_scale)
                         for cx, cy, bw, bh in detector.detect(rgb) if bw > 1 and bh > 1]

                cx_out: float | None = None
                if boxes:
                    hits += 1
                    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
                    biggest = boxes[0][2] * boxes[0][3]
                    # podcast / interview: two similar-sized faces -> frame between them
                    both = [b for b in boxes if b[2] * b[3] >= 0.45 * biggest]
                    if framing == "auto" and len(both) >= 2:
                        cx_out = (min(b[0] for b in both) + max(b[0] for b in both)) / 2.0
                    else:
                        def continuity(b: tuple[float, float, float, float]) -> float:
                            if prev_cx is None:
                                return b[2] * b[3]
                            return (b[2] * b[3]) / (1.0 + abs(b[0] - prev_cx) / max(0.30 * src_w, 1.0))

                        cx_out = max(both, key=continuity)[0]
                    prev_cx = cx_out
                    last_cx = cx_out
                else:
                    cx_out = last_cx if prev_cx is not None else src_w / 2.0  # hold last known
                samples.append((idx / fps, cx_out))
                count += 1
            idx += 1
    cap.release()
    LOG.info("face scan: %d samples (%d with a face) over %.1fs at %.1f fps",
             count, hits, max(0.0, end - start), sample_fps)
    return samples, hits, count, src_w, src_h


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def plan_crop(
    video_path: str | Path,
    start: float,
    end: float,
    framing: str = "auto",
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    model_selection: int = 0,   # 0 = short range (talking heads), 1 = full range
    min_confidence: float = 0.35,
    tau: float = DEFAULT_TAU,
    deadband_px: float | None = None,
    max_pan_px_s: float | None = None,
    step_px: float | None = None,
    src_size: tuple[int, int] | None = None,
) -> CropTrack:
    """Build a smoothed 9:16 framing plan for the [start, end] window."""
    video_path = Path(video_path)
    if end <= start:
        raise ValueError(f"invalid window: start={start} end={end}")

    samples: list[tuple[float, float]] = []
    hits, count = 0, 0
    if framing != "center":
        samples, hits, count, src_w, src_h = _scan_faces(
            video_path, start, end, sample_fps, model_selection, min_confidence, framing
        )
        # small/soft faces (wide shots, 720p, low light) often score 0.2-0.35.
        # Before giving up on tracking, retry once with a looser threshold.
        if count and hits / count < 0.35 and min_confidence > 0.16:
            LOG.info("only %d/%d frames had a face - retrying the scan at confidence %.2f",
                     hits, count, max(0.15, min_confidence * 0.5))
            alt = _scan_faces(video_path, start, end, sample_fps, model_selection,
                              max(0.15, min_confidence * 0.5), framing)
            if alt[1] > hits:
                samples, hits, count, src_w, src_h = alt
        if not samples:
            LOG.warning("no frames scanned (empty window?) - centring the crop")
    if framing == "center" or not samples:
        src_w, src_h = src_size or _probe_size(video_path)
        samples = [(start + i / max(sample_fps, 0.5), src_w / 2.0)
                   for i in range(max(1, int((end - start) * max(sample_fps, 0.5))))]

    crop_w, crop_h = target_crop_size(src_w, src_h)
    x_min, x_max = 0.0, float(src_w - crop_w)
    centre = (src_w - crop_w) / 2.0

    deadband = deadband_px if deadband_px is not None else max(2.0, DEFAULT_DEADBAND_RATIO * src_w)
    max_pan = max_pan_px_s if max_pan_px_s is not None else DEFAULT_MAX_PAN_RATIO * src_w
    step = step_px if step_px is not None else max(4.0, DEFAULT_STEP_RATIO * src_w)

    # raw face centre -> desired crop x (clamped), then smooth in crop-x space
    desired = [(t, min(max(cx - crop_w / 2.0, x_min), x_max)) for t, cx in samples]
    smoothed = ema_smooth(desired, x_min, x_max, tau=tau, deadband=deadband, max_pan_per_s=max_pan)
    segments = quantize_segments(smoothed, step=step, min_run=0.6)
    frames = [FrameCrop(t=t, x=int(round(x)), detected=False) for t, x in smoothed]

    track = CropTrack(
        start=float(start),
        end=float(end),
        src_w=int(src_w),
        src_h=int(src_h),
        crop_w=int(crop_w),
        crop_h=int(crop_h),
        y=int(max(0, (src_h - crop_h) // 2)),
        frames=frames,
        segments=segments,
        detection_ratio=(hits / count) if count else 0.0,
        fallback_center=(hits == 0),
    )
    if hits == 0 and framing != "center":
        LOG.warning("no face found in this window - falling back to a centred crop")
        track.segments = [(start, end, int(round(centre)))]
        track.frames = [FrameCrop(t=start, x=int(round(centre)), detected=False)]
    track.coarsen()
    LOG.info("crop plan: %dx%d from %dx%d - %s",
             crop_w, crop_h, src_w, src_h, track.stats())
    return track


def _probe_size(video_path: Path) -> tuple[int, int]:
    from renderer import probe_video  # local import avoids a circular module import

    info = probe_video(video_path)
    return int(info["width"]), int(info["height"])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plan a smoothed 9:16 crop for a clip window.")
    ap.add_argument("input", help="source video")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--framing", choices=["auto", "speaker", "center"], default="auto")
    ap.add_argument("--sample-fps", type=float, default=DEFAULT_SAMPLE_FPS)
    ap.add_argument("--json", default=None, help="dump the crop plan here")
    args = ap.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    track = plan_crop(args.input, args.start, args.end, framing=args.framing, sample_fps=args.sample_fps)
    print(track.stats())
    print("\nexpression:", track.crop_expression(offset=args.start)[:400], "...")
    print("\ngraph:", track.filter_graph(offset=args.start))
    if args.json:
        Path(args.json).write_text(json.dumps({
            "start": track.start, "end": track.end, "src_w": track.src_w, "src_h": track.src_h,
            "crop_w": track.crop_w, "crop_h": track.crop_h, "y": track.y,
            "segments": track.segments, "detection_ratio": track.detection_ratio,
            "fallback_center": track.fallback_center,
        }, indent=2), encoding="utf-8")
        print("written:", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
