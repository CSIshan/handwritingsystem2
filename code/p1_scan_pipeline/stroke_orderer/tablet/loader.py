"""
Tablet loader -- data holders and record parser
================================================
Turns ONE raw tablet record (a dict read from a .jsonl line) into a
TabletWord: strokes as N x 4 arrays of (x_mm, y_mm, t_ms, pressure).

This file only converts and checks STRUCTURE (can the record be read at
all?). Checking CONTENT (sample rate, word size, glitches) is the job of
validate_word(), which comes later. Nothing here edits or drops data.

Conventions (must match the capture tool):
  - x, y: y grows DOWN, like scan images. No flipping here.
  - t_ms: counted from the first pen-down of the word, keeps counting
    while the pen is lifted.
  - pressure: 0..1
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SUPPORTED_SCHEMA_VERSION = 1

_REQUIRED_KEYS = (
    "schema_version", "word_id", "text", "session_id", "calibration", "strokes",
)
_OPTIONAL_META_KEYS = ("captured_at", "attempt", "device", "capture_stats")


class TabletFormatError(ValueError):
    """A raw record is structurally broken and cannot become a TabletWord."""


@dataclass(eq=False)
class Stroke:
    """One pen-down to pen-up. points: (N, 4) float64 = x_mm, y_mm, t_ms, pressure."""
    points: np.ndarray

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def is_tap(self) -> bool:
        # A single-point stroke is kept: it may be an i-dot.
        return self.n_points == 1


@dataclass(eq=False)
class TabletWord:
    word_id: str
    text: str
    session_id: str
    calibration_id: str
    strokes: list[Stroke]
    meta: dict = field(default_factory=dict)


def parse_record(raw: dict) -> TabletWord:
    """
    Convert one raw record into a TabletWord, px -> mm using the record's
    own calibration. Raises TabletFormatError if the record is broken.
    Never modifies `raw`.
    """
    if not isinstance(raw, dict):
        raise TabletFormatError(f"record must be a dict, got {type(raw).__name__}")

    wid = raw.get("word_id", "<unknown>")

    missing = [k for k in _REQUIRED_KEYS if k not in raw]
    if missing:
        raise TabletFormatError(f"{wid}: missing keys {missing}")

    if raw["schema_version"] != SUPPORTED_SCHEMA_VERSION:
        raise TabletFormatError(
            f"{wid}: unsupported schema_version {raw['schema_version']!r} "
            f"(expected {SUPPORTED_SCHEMA_VERSION})"
        )

    calibration_id, mm_x, mm_y = _read_calibration(raw["calibration"], wid)

    raw_strokes = raw["strokes"]
    if not isinstance(raw_strokes, (list, tuple)):
        raise TabletFormatError(f"{wid}: 'strokes' must be a list")

    strokes = [
        _parse_stroke(pts, mm_x, mm_y, wid, i)
        for i, pts in enumerate(raw_strokes)
    ]

    meta = {k: raw[k] for k in _OPTIONAL_META_KEYS if k in raw}
    meta["calibration"] = raw["calibration"]

    return TabletWord(
        word_id=str(raw["word_id"]),
        text=str(raw["text"]),
        session_id=str(raw["session_id"]),
        calibration_id=calibration_id,
        strokes=strokes,
        meta=meta,
    )


def _read_calibration(cal, wid: str) -> tuple[str, float, float]:
    """Returns (calibration_id, mm_per_px_x, mm_per_px_y), all checked."""
    if not isinstance(cal, dict):
        raise TabletFormatError(f"{wid}: 'calibration' must be a dict")

    for key in ("id", "mm_per_px_x", "mm_per_px_y"):
        if key not in cal:
            raise TabletFormatError(f"{wid}: calibration is missing '{key}'")

    try:
        mm_x = float(cal["mm_per_px_x"])
        mm_y = float(cal["mm_per_px_y"])
        size_scale = float(cal.get("size_scale", 1.0))
    except (TypeError, ValueError) as e:
        raise TabletFormatError(f"{wid}: calibration scale is not a number") from e

    if not (math.isfinite(mm_x) and mm_x > 0 and math.isfinite(mm_y) and mm_y > 0
            and math.isfinite(size_scale) and size_scale > 0):
        raise TabletFormatError(
            f"{wid}: calibration scale must be positive and finite "
            f"(got x={mm_x}, y={mm_y}, size_scale={size_scale})"
        )

    return str(cal["id"]), mm_x * size_scale, mm_y * size_scale


def _parse_stroke(points, mm_x: float, mm_y: float, wid: str, index: int) -> Stroke:
    """Raw point list -> Stroke with x, y converted to mm."""
    try:
        arr = np.array(points, dtype=np.float64)   # np.array copies: input stays untouched
    except (TypeError, ValueError) as e:
        raise TabletFormatError(f"{wid}: stroke {index} has non-numeric data") from e

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != 4:
        raise TabletFormatError(
            f"{wid}: stroke {index} must be N x 4 with N >= 1, got shape {arr.shape}"
        )

    if not np.all(np.isfinite(arr)):
        raise TabletFormatError(f"{wid}: stroke {index} contains NaN or infinity")

    arr[:, 0] *= mm_x
    arr[:, 1] *= mm_y
    return Stroke(points=arr)


# ── Loading whole files / folders ────────────────────────────────────────────

@dataclass
class LoadIssue:
    """Something wrong with one line (or a whole file). Never hidden."""
    file: str
    line: int          # 1-based; 0 = whole file
    message: str


def load_session(path) -> tuple[list[TabletWord], list[LoadIssue]]:
    """
    Read one .jsonl session file. One bad line never stops the rest:
    it becomes a LoadIssue with its line number.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return [], [LoadIssue(str(path), 0, f"cannot read file: {e}")]

    words: list[TabletWord] = []
    issues: list[LoadIssue] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            issues.append(LoadIssue(str(path), n, f"invalid JSON: {e.msg}"))
            continue
        try:
            words.append(parse_record(raw))
        except TabletFormatError as e:
            issues.append(LoadIssue(str(path), n, str(e)))
    return words, issues


def load_all(raw_dir) -> tuple[list[TabletWord], list[LoadIssue]]:
    """
    Load every session_*.jsonl in a folder (sorted by name = by time).
    If the same word_id appears twice, the LATER one is kept (a re-recording)
    and an issue is reported so it is never silent.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw tablet folder not found: {raw_dir}")
    files = sorted(raw_dir.glob("session_*.jsonl"))
    by_id: dict[str, TabletWord] = {}
    issues: list[LoadIssue] = []
    if not files:
        issues.append(LoadIssue(str(raw_dir), 0, "no session_*.jsonl files in this folder"))
    for f in files:
        words, file_issues = load_session(f)
        issues.extend(file_issues)
        for w in words:
            if w.word_id in by_id:
                issues.append(LoadIssue(
                    str(f), 0, f"duplicate word_id {w.word_id}: keeping the later one"))
            by_id[w.word_id] = w
    return list(by_id.values()), issues
