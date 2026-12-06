#!/usr/bin/env python3
"""
analyzer.py -- find the most viral moments in a long transcript.

Sends a *compressed* view of the transcript (segment-level lines with timestamps,
not 10 000 word objects) to an OpenAI-compatible endpoint on DeepInfra
(default: Qwen/Qwen2.5-72B-Instruct) and asks for a strict JSON array of clips.

Two things matter here and both are handled defensively:
  1. LLMs drift off-schema -> we parse leniently, then repair once, then validate.
  2. LLMs invent timestamps -> every returned boundary is snapped to a real
     word boundary and re-checked for duration/overlap before it is rendered.

Public API
----------
    analyze(transcript, top_n=5, ...) -> list[dict]
    finalize_clips(raw, words, duration, ...) -> list[dict]   # pure, testable

CLI
---
    python analyzer.py transcript.json --clips 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable

LOG = logging.getLogger(__name__)

BASE_URL = os.environ.get("ANALYZER_BASE_URL", "https://api.deepinfra.com/v1/openai")
MODEL = os.environ.get("ANALYZER_MODEL", "Qwen/Qwen2.5-72B-Instruct")
API_KEY_ENV = "DEEPINFRA_API_KEY"

DEFAULT_MIN_DURATION = 20.0
DEFAULT_MAX_DURATION = 90.0
DIGEST_CHAR_BUDGET = 60_000   # ~15k tokens of transcript context per request

SYSTEM_PROMPT = """You are a short-form video editor who has produced hundreds of \
viral vertical clips from long podcasts and interviews. You find moments that make \
a stranger stop scrolling in the first two seconds.

You will receive a timestamped transcript of a long video. Timestamps look like \
[MM:SS] or [HH:MM:SS] and mark the START of that line; all times you output are \
floats in SECONDS from the beginning of the video.

WHAT MAKES A CLIP VIRAL
- Hook (first 1-3 seconds): a bold claim, a number, a confession, a contrarian take, \
a question the viewer needs answered, or a moment of real tension. No slow setup.
- Body: one coherent idea that develops. No topic hops.
- Payoff: a punchline, a resolution, a specific result, or an emotional landing.
- Stakes and specificity beat generalities. Personal stories and concrete numbers win.
- It must stand alone: someone who never saw the full video must follow it.
- Emotionally charged moments (surprise, disagreement, vulnerability, awe) outrank \
calm explanation.

HARD RULES
- Return exactly {n} clips.
- Each clip must be {min_dur}-{max_dur} seconds long.
- start_time and end_time must fall on real transcript lines, must not overlap \
each other, and must include the whole hook sentence (never clip the first word).
- Never invent content, speakers, or times that are not in the transcript.
- virality_score is an integer 0-100 reflecting your own ranking confidence.
- reasoning is one sentence, max 25 words, naming the concrete hook and payoff.

OUTPUT FORMAT -- reply with a single JSON array and nothing else. No prose, no \
markdown fences, no trailing commentary. Exactly these keys:

[
  {{
    "title": "Short catchy title",
    "start_time": 124.5,
    "end_time": 182.0,
    "virality_score": 95,
    "reasoning": "Strong hook about X, clear payoff at the end."
  }}
]"""


class AnalyzerError(RuntimeError):
    """Raised when the LLM cannot be reached or never returns usable JSON."""


# --------------------------------------------------------------------------- #
# credentials
# --------------------------------------------------------------------------- #
def _load_env_files() -> None:
    """Populate os.environ from .env files if the key is not already set.

    Looks next to this file, in the CWD, and in the Hermes profile env file
    (%LOCALAPPDATA%/hermes/.env on this machine) because that is where the
    DeepInfra key actually lives here.
    """
    if os.environ.get(API_KEY_ENV):
        return
    here = Path(__file__).resolve().parent
    candidates = [
        here / ".env",
        Path.cwd() / ".env",
        Path(os.environ.get("LOCALAPPDATA", "")) / "hermes" / ".env" if os.environ.get("LOCALAPPDATA") else None,
    ]
    for cand in candidates:
        if not cand or not cand.is_file():
            continue
        try:
            for raw in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip().lstrip("export ").strip()
                value = value.strip().strip('"').strip("'")
                if key and value and not os.environ.get(key):
                    os.environ[key] = value
        except OSError as exc:  # pragma: no cover
            LOG.debug("could not read %s: %s", cand, exc)
    if os.environ.get(API_KEY_ENV):
        LOG.info("using %s from an .env file", API_KEY_ENV)


def get_api_key() -> str:
    _load_env_files()
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise AnalyzerError(
            f"{API_KEY_ENV} is not set. Either\n"
            f"    set {API_KEY_ENV}=your_key_here        (Windows: setx {API_KEY_ENV} \"your_key\")\n"
            f"or put it in a .env file next to analyzer.py:\n"
            f"    {API_KEY_ENV}=your_key_here"
        )
    return key


# --------------------------------------------------------------------------- #
# transcript compression
# --------------------------------------------------------------------------- #
def _ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _lines_from_words(words: list[dict[str, Any]], words_per_line: int = 14) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for i in range(0, len(words), words_per_line):
        chunk = words[i : i + words_per_line]
        if not chunk:
            continue
        lines.append({"start": chunk[0]["start"], "text": " ".join(w["word"] for w in chunk)})
    return lines


def build_digest(transcript: dict[str, Any], max_chars: int = DIGEST_CHAR_BUDGET) -> str:
    """Render the transcript as timestamped lines, merging until it fits the budget.

    A 60-minute talk is ~9 000 words. Word-level JSON would be ~600 KB of prompt;
    segment lines are ~90 KB, and pairing lines down to the budget gets it to
    ~15k tokens without losing the narrative thread (only time resolution).
    """
    lines = [{"start": float(s["start"]), "text": (s.get("text") or "").strip()}
             for s in (transcript.get("segments") or []) if (s.get("text") or "").strip()]
    if not lines:
        lines = _lines_from_words(transcript.get("words") or [])
    if not lines:
        raise AnalyzerError("transcript has no segments and no words - nothing to analyze")

    rounded = 0
    while True:
        rendered = [f"[{_ts(l['start'])}] {l['text']}" for l in lines]
        body = "\n".join(rendered)
        if len(body) <= max_chars or len(lines) < 2:
            break
        merged: list[dict[str, Any]] = []
        for i in range(0, len(lines), 2):
            pair = lines[i : i + 2]
            merged.append({"start": pair[0]["start"], "text": " ".join(p["text"] for p in pair)})
        lines = merged
        rounded += 1

    # still too long after merging (very dense speech): trim each line equally so
    # the whole timeline stays represented instead of losing the final minutes
    if len(body) > max_chars:
        per_line = max(60, max_chars // max(1, len(lines)) - 12)
        for l in lines:
            if len(l["text"]) > per_line:
                l["text"] = l["text"][:per_line].rstrip() + "…"
        body = "\n".join(f"[{_ts(l['start'])}] {l['text']}" for l in lines)

    duration = float(transcript.get("duration") or 0.0)
    words = len(transcript.get("words") or [])
    header = (
        f"VIDEO: {duration:.0f} seconds total ({_ts(duration)}). "
        f"{words} words. Language: {transcript.get('language') or 'unknown'}.\n"
        f"Times below are line start offsets in MM:SS. "
        f"{'Lines were merged, so treat timestamps as +-10s approximate.' if rounded else ''}\n"
        f"TRANSCRIPT:\n"
    )
    LOG.info("digest: %d lines, %d chars, ~%d tokens", len(lines), len(body), len(body) // 4)
    return header + body


# --------------------------------------------------------------------------- #
# LLM call + JSON recovery
# --------------------------------------------------------------------------- #
def _chat(client: Any, user_content: str, temperature: float = 0.35) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(
                n=_N[0], min_dur=int(_MIN[0]), max_dur=int(_MAX[0]))},
            {"role": "user", "content": user_content},
        ],
        temperature=temperature,
        max_tokens=2500,
        timeout=180,
    )
    return (resp.choices[0].message.content or "").strip()


# Set by analyze() so the system prompt carries the real numbers.
_N: list[int] = [5]
_MIN: list[float] = [DEFAULT_MIN_DURATION]
_MAX: list[float] = [DEFAULT_MAX_DURATION]


def _strip_fences(text: str) -> str:
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return fence.group(1).strip() if fence else text.strip()


def parse_clip_json(text: str) -> list[dict[str, Any]]:
    """Best-effort extraction of a clip array from an LLM reply."""
    cleaned = _strip_fences(text)

    def _coerce(obj: Any) -> list[dict[str, Any]] | None:
        if isinstance(obj, list):
            return [o for o in obj if isinstance(o, dict)]
        if isinstance(obj, dict):
            for key in ("clips", "moments", "results", "data", "segments", "output"):
                if isinstance(obj.get(key), list):
                    return [o for o in obj[key] if isinstance(o, dict)]
            if {"start_time", "end_time"} <= set(obj):
                return [obj]
        return None

    for candidate in (cleaned, cleaned[cleaned.find("["): cleaned.rfind("]") + 1] if "[" in cleaned else ""):
        if not candidate:
            continue
        try:
            coerced = _coerce(json.loads(candidate))
        except json.JSONDecodeError:
            # tolerate trailing commas and stray control characters
            repaired = re.sub(r",\s*([\]}])", r"\1", candidate)
            repaired = re.sub(r"[\x00-\x1f]+", " ", repaired)
            try:
                coerced = _coerce(json.loads(repaired))
            except json.JSONDecodeError:
                continue
        if coerced:
            return [_normalise_keys(c) for c in coerced]
    raise AnalyzerError(f"model did not return a JSON array. First 300 chars:\n{text[:300]}")


_ALIASES = {
    "start_time": ("start_time", "start", "startTime", "start_seconds", "from", "begin"),
    "end_time": ("end_time", "end", "endTime", "end_seconds", "to", "finish"),
    "title": ("title", "name", "hook", "label", "summary_title"),
    "virality_score": ("virality_score", "score", "viral_score", "virality", "rating"),
    "reasoning": ("reasoning", "why", "explanation", "rationale", "reason"),
}


def _normalise_keys(clip: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    flat = {k.lower(): v for k, v in clip.items()}
    for target, aliases in _ALIASES.items():
        for alias in aliases:
            if alias.lower() in flat:
                out[target] = flat[alias.lower()]
                break
    if "title" not in out:
        out["title"] = "Untitled moment"
    if "virality_score" not in out:
        out["virality_score"] = 0
    if "reasoning" not in out:
        out["reasoning"] = ""
    return out


# --------------------------------------------------------------------------- #
# validation / snapping  (pure functions -> unit-testable without an API key)
# --------------------------------------------------------------------------- #
def _to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", "."))
        if m:
            return float(m.group())
    return None


def _snap_start(t: float, words: list[dict[str, Any]]) -> float:
    """Start of the word that contains ``t``; otherwise the next word's start.

    This never begins mid-word and never jumps forward past a whole word just
    because the model's guess landed in the gap before it.
    """
    for w in words:
        if w["start"] <= t < w["end"]:
            return w["start"]
    for w in words:
        if w["start"] > t:
            return w["start"]
    return words[-1]["start"] if words else t


def _snap_end(t: float, words: list[dict[str, Any]]) -> float:
    """Earliest word end >= t (so we never cut the last word)."""
    for w in words:
        if w["end"] >= t - 0.20:
            return w["end"]
    return words[-1]["end"] if words else t


def _overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a["start_time"] < b["end_time"] and a["end_time"] > b["start_time"]


def finalize_clips(
    raw_clips: list[dict[str, Any]],
    words: list[dict[str, Any]],
    duration: float,
    top_n: int = 5,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_duration: float = DEFAULT_MAX_DURATION,
    pad_start: float = 0.15,
    pad_end: float = 0.30,
) -> list[dict[str, Any]]:
    """Clamp, snap to word boundaries, enforce duration, drop overlaps, renumber."""
    if not words:
        raise ValueError("cannot finalize clips without word timestamps")
    duration = duration or (words[-1]["end"] + 0.001)

    cleaned: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_clips):
        start = _to_float(raw.get("start_time"))
        end = _to_float(raw.get("end_time"))
        score = _to_float(raw.get("virality_score")) or 0.0
        if start is None or end is None:
            LOG.warning("clip %d: missing/unparseable times %r - dropped", i + 1, raw)
            continue
        if end < start:
            start, end = end, start

        start = max(0.0, min(start, duration))
        end = max(0.0, min(end, duration))
        start = _snap_start(start, words)
        end = _snap_end(end, words)

        # duration repair: extend into free space first, then trim
        if end - start < min_duration:
            deficit = min_duration - (end - start)
            end = min(duration, end + deficit)
            if end - start < min_duration:
                start = max(0.0, end - min_duration)
                start = _snap_start(start, words)
        if end - start > max_duration:
            end = _snap_end(start + max_duration, words)
        if end - start < min_duration * 0.8:
            LOG.warning("clip %d: could not reach %.0fs (%.1fs) - dropped", i + 1, min_duration, end - start)
            continue

        cleaned.append(
            {
                "title": str(raw.get("title") or f"Moment {i + 1}")[:120],
                "start_time": round(max(0.0, start - pad_start), 3),
                "end_time": round(min(duration, end + pad_end), 3),
                "virality_score": int(max(0, min(100, round(score)))),
                "reasoning": str(raw.get("reasoning") or "")[:400],
            }
        )

    # highest score first; trim or reject overlapping candidates
    cleaned.sort(key=lambda c: c["virality_score"], reverse=True)
    accepted: list[dict[str, Any]] = []
    for clip in cleaned:
        dropped = False
        for _ in range(len(accepted) + 1):  # re-check after every trim
            clash = next((o for o in accepted if _overlaps(clip, o)), None)
            if clash is None:
                break
            new_start = _snap_start(clash["end_time"] + 0.20, words)
            if new_start < clash["end_time"] or clip["end_time"] - new_start < min_duration:
                LOG.info("clip '%s' dropped: overlaps '%s' and cannot be trimmed cleanly",
                         clip["title"][:40], clash["title"][:40])
                dropped = True
                break
            LOG.info("clip '%s' overlapped '%s' -> start trimmed to %.1fs",
                     clip["title"][:40], clash["title"][:40], new_start)
            clip["start_time"] = round(new_start, 3)
        if dropped:
            continue
        accepted.append(clip)
        if len(accepted) >= top_n:
            break

    accepted.sort(key=lambda c: c["start_time"])
    for i, clip in enumerate(accepted, 1):
        clip["clip_id"] = i
        clip["duration"] = round(clip["end_time"] - clip["start_time"], 3)
    return accepted


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def analyze(
    transcript: dict[str, Any],
    top_n: int = 5,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_duration: float = DEFAULT_MAX_DURATION,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Ask the LLM for the top ``top_n`` moments and return validated clips."""
    from openai import OpenAI

    global MODEL
    if model:
        MODEL = model
    _N[0], _MIN[0], _MAX[0] = top_n, min_duration, max_duration

    client = OpenAI(api_key=get_api_key(), base_url=BASE_URL, max_retries=3)
    digest = build_digest(transcript)
    user = (
        f"Find the {top_n} most viral standalone moments in this transcript.\n"
        f"Every clip must be {int(min_duration)}-{int(max_duration)} seconds long and "
        f"non-overlapping. Reply with the JSON array only.\n\n{digest}"
    )

    LOG.info("calling %s on %s (digest %d chars)...", MODEL, BASE_URL, len(digest))
    reply = _chat(client, user)
    try:
        raw = parse_clip_json(reply)
    except AnalyzerError as first_err:
        LOG.warning("first reply was not valid JSON (%s) - asking once for a repair", first_err)
        reply = _chat(
            client,
            "Your previous reply was not a valid JSON array. Reply again with ONLY the "
            "JSON array of clips, no prose, no code fences.\n\n"
            f"Invalid reply:\n{reply[:4000]}\n\nTranscript for reference:\n{digest}",
            temperature=0.1,
        )
        raw = parse_clip_json(reply)

    LOG.info("model returned %d candidate clips", len(raw))
    clips = finalize_clips(
        raw,
        transcript.get("words") or [],
        float(transcript.get("duration") or 0.0),
        top_n=top_n,
        min_duration=min_duration,
        max_duration=max_duration,
    )
    if not clips:
        raise AnalyzerError("no clip survived validation - try a larger --clips-min-duration")
    if len(clips) < top_n:
        LOG.warning("only %d of %d requested clips passed validation", len(clips), top_n)
    return clips


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Find viral moments in a transcript JSON.")
    ap.add_argument("transcript", help="*.transcript.json from transcriber.py")
    ap.add_argument("--clips", type=int, default=5)
    ap.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION)
    ap.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("-o", "--output", default=None, help="write clips JSON here")
    args = ap.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    from transcriber import load_transcript

    transcript = load_transcript(args.transcript)
    clips = analyze(transcript, args.clips, args.min_duration, args.max_duration, args.model)
    print(json.dumps(clips, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).write_text(json.dumps(clips, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwritten: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
