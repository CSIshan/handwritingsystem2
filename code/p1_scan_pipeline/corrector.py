"""
Corrector
=========
The one place where a human fixes what the automatic steps get wrong.
There are two kinds of fixes, and they live in different places on purpose.

1) PAINTING OUT A WORD (or a stray mark)       -> changes the page file
   You draw a box; the dark ink inside it is painted out with the paper colour
   and the page file is saved. The first time a page is touched, the untouched
   scan is copied to  originals/<page>.png  and that copy is never overwritten,
   so you can always go back. Only clearly dark pixels are painted, so the
   light-grey printed lines inside the box stay.

2) BASELINES                                    -> stored as data, page untouched
   A baseline is a MEASUREMENT (two points), not ink. If it were drawn into the
   page, the detector would read your line as handwriting and words would be cut
   or joined. So the page is never drawn on. Instead:

       baselines/<page>.json         the two points (this is what the pipeline reads)
       baselines/<page>.marked.png   the page with your lines drawn on, for YOUR eyes only

   The pipeline checks this folder first: if a page has a file, the rows you
   marked use your line and every other row is still found automatically; if
   there is no file, the algorithm runs on its own.

Rules kept here:
  * Nothing is ignored silently: every baseline gets a report entry ("applied",
    "superseded" or "unmatched", with the reason).
  * A hand-drawn line is matched to its row by geometry, not by row number.
  * Baseline files remember the image size they were made on; on a different
    size they are refused, not guessed.
  * A later line for the same row replaces an earlier one.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .baseline_estimator import RowBaseline, Word, word_extent

FORMAT_VERSION = 1
MAX_MANUAL_SLOPE = 0.10          # ~5.7 degrees; steeper is almost surely a mis-click
PAINT_MARGIN = 30                # paint pixels at least this much darker than the paper


class CorrectionError(ValueError):
    """A correction (or its file) is invalid. Raised, never swallowed."""


# ══════════════════════════════════════════════════════════════════════════════
# 2) Baselines (data in a separate folder)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BaselineCorrection:
    p1: tuple[float, float]          # left end of the row's true baseline (page pixels)
    p2: tuple[float, float]          # right end
    note: str = ""


def validate_item(item, image_size: tuple[int, int] | None = None) -> None:
    if not isinstance(item, BaselineCorrection):
        raise CorrectionError(f"unknown correction object {type(item).__name__}")
    if len(item.p1) != 2 or len(item.p2) != 2:
        raise CorrectionError("baseline: each point needs exactly (x, y)")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (*item.p1, *item.p2)):
        raise CorrectionError("baseline: points must be finite numbers")
    (x1, y1), (x2, y2) = item.p1, item.p2
    if x2 <= x1:
        raise CorrectionError("baseline: p1 must be LEFT of p2")
    min_span = 1.0
    if image_size:
        w, h = image_size
        if not (0 <= x1 < w and 0 <= x2 < w and 0 <= y1 < h and 0 <= y2 < h):
            raise CorrectionError("baseline: a point lies outside the image")
        min_span = 0.25 * w
    if x2 - x1 < min_span:
        raise CorrectionError(
            f"baseline: the two points are only {x2 - x1:.0f} px apart; click the two ENDS of "
            f"the row (at least {min_span:.0f} px) so the slope is reliable")
    slope = (y2 - y1) / (x2 - x1)
    if abs(slope) > MAX_MANUAL_SLOPE:
        raise CorrectionError(f"baseline: slope {slope:.3f} is steeper than {MAX_MANUAL_SLOPE} "
                              f"(a mis-click?)")


def baselines_dir_for(image_path) -> Path:
    """The separate folder: <folder of the page>/baselines/"""
    return Path(image_path).parent / "baselines"


def baselines_path_for(image_path) -> Path:
    return baselines_dir_for(image_path) / f"{Path(image_path).stem}.json"


def marked_path_for(image_path) -> Path:
    return baselines_dir_for(image_path) / f"{Path(image_path).stem}.marked.png"


def _line_y(c: BaselineCorrection, x: float) -> float:
    (x1, y1), (x2, y2) = c.p1, c.p2
    return y1 + (y2 - y1) / (x2 - x1) * (x - x1)


@dataclass
class BaselineSet:
    items: list[BaselineCorrection] = field(default_factory=list)
    image_size: tuple[int, int] | None = None      # (width, height) the points belong to

    def add(self, item: BaselineCorrection) -> None:
        validate_item(item, self.image_size)
        self.items.append(item)

    def undo(self) -> BaselineCorrection | None:
        return self.items.pop() if self.items else None

    # ── file ─────────────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "image_size_px": None if self.image_size is None else list(self.image_size),
            "baselines": [
                {"p1": [round(float(i.p1[0]), 1), round(float(i.p1[1]), 1)],
                 "p2": [round(float(i.p2[0]), 1), round(float(i.p2[1]), 1)],
                 **({"note": i.note} if i.note else {})}
                for i in self.items],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BaselineSet":
        if not isinstance(d, dict) or d.get("version") != FORMAT_VERSION:
            raise CorrectionError(f"unsupported baselines file (expected version {FORMAT_VERSION})")
        size = d.get("image_size_px")
        image_size = None if size is None else (int(size[0]), int(size[1]))
        items = []
        for i, entry in enumerate(d.get("baselines", [])):
            try:
                item = BaselineCorrection(tuple(float(v) for v in entry["p1"]),
                                          tuple(float(v) for v in entry["p2"]),
                                          str(entry.get("note", "")))
            except (KeyError, TypeError, ValueError) as e:
                raise CorrectionError(f"baseline #{i}: bad or missing field: {e!r}")
            try:
                validate_item(item, image_size)
            except CorrectionError as e:
                raise CorrectionError(f"baseline #{i}: {e}")
            items.append(item)
        return cls(items=items, image_size=image_size)

    @classmethod
    def load(cls, path) -> "BaselineSet":
        p = Path(path)
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise CorrectionError(f"{p}: not valid JSON ({e})")

    def save(self, path) -> Path | None:
        """
        Write the file. With NO baselines left the file is deleted instead, so
        "a file exists" always means "this page has hand-set baselines".
        """
        p = Path(path)
        if not self.items:
            if p.exists():
                p.unlink()
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, p)                           # never leaves a half-written file
        return p

    def check_image_size(self, width: int, height: int) -> None:
        if self.image_size is not None and tuple(self.image_size) != (width, height):
            raise CorrectionError(
                f"these baselines were marked on a {self.image_size[0]}x{self.image_size[1]} image "
                f"but this image is {width}x{height}; refusing to apply them")

    # ── apply ────────────────────────────────────────────────────────────────
    def apply_baselines(
        self,
        rows: list[RowBaseline],
        rows_of_words: list[list[Word]],
        px_per_mm: float,
    ) -> tuple[list[RowBaseline], list[dict]]:
        """
        Replace the baseline of the row each hand-drawn line belongs to.
        Returns (new rows list, report). Rows without a line are untouched.
        """
        entries: dict[int, dict] = {}
        winner: dict[int, int] = {}                  # row position -> index of its latest line

        for i, item in enumerate(self.items):
            x_mid = (item.p1[0] + item.p2[0]) / 2
            y_mid = _line_y(item, x_mid)

            refs: dict[int, float] = {}
            for pos, (row, words) in enumerate(zip(rows, rows_of_words)):
                y = _reference_y(row, words, x_mid)
                if y is not None:
                    refs[pos] = y
            entry = {"index": i, "type": "baseline", "status": "unmatched", "detail": ""}
            entries[i] = entry
            if not refs:
                entry["detail"] = "no rows were found on this page"
                continue

            ys = sorted(refs.values())
            tol = 0.4 * float(np.median(np.diff(ys))) if len(ys) >= 2 else 12.0 * px_per_mm
            best = min(refs, key=lambda p: abs(refs[p] - y_mid))
            dist = abs(refs[best] - y_mid)
            if dist > tol:
                entry["detail"] = (f"no row within {tol / px_per_mm:.1f} mm of the line (closest is "
                                   f"row {rows[best].row_index}, {dist / px_per_mm:.1f} mm away)")
                continue

            if best in winner:                        # an earlier line for the same row loses
                entries[winner[best]]["status"] = "superseded"
                entries[winner[best]]["detail"] = f"replaced by line #{i}"
            winner[best] = i
            entry["status"] = "applied"
            entry["detail"] = f"row {rows[best].row_index} now follows your line"

        new_rows = list(rows)
        for pos, i in winner.items():
            item, row = self.items[i], rows[pos]
            x_mid = (item.p1[0] + item.p2[0]) / 2
            slope = (item.p2[1] - item.p1[1]) / (item.p2[0] - item.p1[0])
            new_rows[pos] = RowBaseline(
                row_index=row.row_index, line_y=row.line_y,
                baseline_y=float(_line_y(item, x_mid)), n_words=row.n_words,
                n_words_skipped=row.n_words_skipped,
                spread_px=0.0,                        # drawn by hand: no fitting spread
                low_confidence=False, word_points=[], slope=float(slope), x_ref=float(x_mid),
                fit_method="manual", n_points=0, lower_points=list(row.lower_points),
                top_points=list(row.top_points),
            )
        return new_rows, [entries[i] for i in sorted(entries)]


def _reference_y(row: RowBaseline, words: list[Word], x: float) -> float | None:
    """Where this row is at column x: its baseline, or (no baseline) the middle of its words."""
    if row.baseline_y is not None:
        return row.y_at(x)
    if words:
        return float(np.mean([word_extent(w).middle for w in words]))
    return None


def load_baselines_for_image(image_path) -> BaselineSet | None:
    """The page's baselines file, or None when the page has no hand-set baselines."""
    p = baselines_path_for(image_path)
    return BaselineSet.load(p) if p.exists() else None


def suspect_rows(
    rows: list[RowBaseline],
    px_per_mm: float,
    x_probe: float,
    max_dev_mm: float = 2.5,
    min_rows: int = 3,
) -> dict[int, list[str]]:
    """
    Rows whose baseline is probably wrong, so a human can look at them.

    Rows are evenly spaced down the page, so their baselines (measured at one
    column) should lie on a straight line against the row number. We fit that
    line robustly (median of the slopes between every pair of rows, so one or
    two bad rows cannot pull it) and list the rows that sit more than
    max_dev_mm off it. This isolates the bad row itself: comparing with the two
    neighbours would also blame the good rows next to a bad one.

    A typical bad row: almost every word has a g/y/p tail, so the fit locks onto
    the tail ends instead of the baseline. Rows already set by hand are trusted
    and used as references.
    """
    pts = [(r.row_index, r.y_at(x_probe)) for r in rows if r.baseline_y is not None]
    suspects: dict[int, list[str]] = {
        r.row_index: ["no baseline could be fitted"] for r in rows if r.baseline_y is None}
    if len(pts) >= min_rows:
        idx = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        i_idx, j_idx = np.triu_indices(len(idx), k=1)
        pitch = float(np.median((ys[j_idx] - ys[i_idx]) / (idx[j_idx] - idx[i_idx])))
        intercept = float(np.median(ys - pitch * idx))
        for r, i, y in zip([r for r in rows if r.baseline_y is not None], idx, ys):
            dev = abs(y - (intercept + pitch * i))
            if r.fit_method != "manual" and dev > max_dev_mm * px_per_mm:
                suspects[r.row_index] = [f"baseline is {dev / px_per_mm:.1f} mm off the straight line "
                                         f"that the other rows follow"]
    return dict(sorted(suspects.items()))


# ══════════════════════════════════════════════════════════════════════════════
# 1) Painting out a word (changes the page file, keeps the original)
# ══════════════════════════════════════════════════════════════════════════════

def originals_dir_for(image_path) -> Path:
    return Path(image_path).parent / "originals"


def original_copy_path(image_path) -> Path:
    return originals_dir_for(image_path) / Path(image_path).name


def _erase_log_path(image_path) -> Path:
    return originals_dir_for(image_path) / f"{Path(image_path).stem}.erased.json"


def _read_erase_log(image_path) -> list[list[int]]:
    p = _erase_log_path(image_path)
    return json.loads(p.read_text(encoding="utf-8"))["boxes"] if p.exists() else []


def _write_erase_log(image_path, boxes: list[list[int]]) -> None:
    p = _erase_log_path(image_path)
    if not boxes:
        if p.exists():
            p.unlink()
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"boxes": boxes}, indent=2), encoding="utf-8")


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def _paint_box(img: np.ndarray, box, paper_gray: float, paper_colour) -> int:
    """Paint dark pixels inside box with the paper colour, in place. Returns how many."""
    h, w = img.shape[:2]
    x, y, bw, bh = (int(v) for v in box)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
    if x1 <= x0 or y1 <= y0:
        return 0
    region = img[y0:y1, x0:x1]
    dark = _gray(region) < paper_gray - PAINT_MARGIN
    region[dark] = paper_colour
    return int(np.count_nonzero(dark))


def _paper(img: np.ndarray):
    flat = img.reshape(-1) if img.ndim == 2 else img.reshape(-1, img.shape[2])
    colour = np.median(flat, axis=0).astype(img.dtype)
    return float(np.median(_gray(img))), colour


def _write_image_atomic(path: Path, img: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    if not cv2.imwrite(str(tmp), img):
        raise CorrectionError(f"could not write {path}")
    os.replace(tmp, path)


def _load_page_for_painting(image_path) -> tuple[Path, np.ndarray]:
    p = Path(image_path)
    if p.suffix.lower() in {".jpg", ".jpeg"}:
        raise CorrectionError("painting into a JPEG would re-compress the whole page; "
                              "convert the scan to PNG first")
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    if img.dtype != np.uint8:
        raise CorrectionError("only 8-bit images can be painted")
    return p, img


def erase_into_page(image_path, boxes) -> list[dict]:
    """
    Paint the dark ink inside each box (x, y, w, h) out of the page FILE.
    The untouched scan is copied to originals/ the first time and never overwritten.
    Returns one report entry per box ("applied" / "no effect").
    """
    p, img = _load_page_for_painting(image_path)
    h, w = img.shape[:2]
    for box in boxes:
        x, y, bw, bh = box
        if bw < 1 or bh < 1 or x >= w or y >= h or x + bw <= 0 or y + bh <= 0:
            raise CorrectionError(f"erase box {tuple(box)} is empty or outside the {w}x{h} image")

    original = original_copy_path(p)
    original.parent.mkdir(parents=True, exist_ok=True)
    if not original.exists():
        shutil.copy2(p, original)                   # made once, never overwritten

    paper_gray, paper_colour = _paper(img)
    log = _read_erase_log(p)
    report = []
    for box in boxes:
        painted = _paint_box(img, box, paper_gray, paper_colour)
        if painted:
            log.append([int(v) for v in box])
        report.append({"type": "erase", "box": [int(v) for v in box],
                       "status": "applied" if painted else "no effect",
                       "detail": f"{painted} ink pixels painted out"})
    _write_image_atomic(p, img)
    _write_erase_log(p, log)
    return report


def undo_last_erase(image_path) -> list[int] | None:
    """
    Take back the most recent painted-out box: restore the original scan and
    paint the remaining boxes again. Returns the undone box, or None.
    """
    p = Path(image_path)
    log = _read_erase_log(p)
    if not log:
        return None
    undone = log.pop()
    original = original_copy_path(p)
    if not original.exists():
        raise CorrectionError(f"cannot undo: {original} is missing")
    img = cv2.imread(str(original), cv2.IMREAD_UNCHANGED)
    paper_gray, paper_colour = _paper(img)
    for box in log:
        _paint_box(img, box, paper_gray, paper_colour)
    _write_image_atomic(p, img)
    _write_erase_log(p, log)
    return undone


# ══════════════════════════════════════════════════════════════════════════════
# 3) Digital markers on scans (blue exclusion boxes, red/green dots)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(eq=False)
class PageMarkers:
    """Digital markers drawn on an otherwise grayscale scan."""
    exclusion_mask: np.ndarray                      # bool (H, W): True = inside a blue box
    start_points: list[tuple[int, int]] = field(default_factory=list)   # (y, x) red dots
    end_points: list[tuple[int, int]] = field(default_factory=list)     # (y, x) green dots


def _fill_blue_outlines(blue_mask: np.ndarray) -> np.ndarray:
    """Fill hollow blue exclusion boxes so the entire enclosed mistake word is excluded."""
    blue_u8 = blue_mask.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(blue_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(blue_mask.shape, dtype=np.uint8)
    for contour in contours:
        cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    return filled > 0


def _find_dot_centroids(mask: np.ndarray, min_area: int, max_area: int) -> list[tuple[int, int]]:
    mask_u8 = mask.astype(np.uint8) * 255
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, 8)
    points: list[tuple[int, int]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            cx, cy = centroids[label]
            points.append((int(round(cy)), int(round(cx))))
    return points


def detect_markers(
    color_img: np.ndarray,
    channel_diff_threshold: int = 40,
    min_dot_area: int = 4,
    max_dot_area: int = 400,
) -> PageMarkers:
    """Detect blue exclusion boxes, red start dots, and green end dots on a BGR scan."""
    if color_img.ndim != 3 or color_img.shape[2] < 3:
        raise ValueError("color_img must be a 3-channel BGR image")

    b = color_img[:, :, 0].astype(np.int16)
    g = color_img[:, :, 1].astype(np.int16)
    r = color_img[:, :, 2].astype(np.int16)

    blue_mask = (b - r) > channel_diff_threshold
    red_mask = (r - b) > channel_diff_threshold
    green_mask = ((g - r) > channel_diff_threshold) & ((g - b) > channel_diff_threshold)

    exclusion_mask = _fill_blue_outlines(blue_mask) if np.any(blue_mask) else np.zeros(color_img.shape[:2], dtype=bool)
    start_points = _find_dot_centroids(red_mask, min_dot_area, max_dot_area) if np.any(red_mask) else []
    end_points = _find_dot_centroids(green_mask, min_dot_area, max_dot_area) if np.any(green_mask) else []

    return PageMarkers(exclusion_mask=exclusion_mask, start_points=start_points, end_points=end_points)


def remove_markers_from_image(
    color_img: np.ndarray,
    markers: PageMarkers,
    channel_diff_threshold: int = 40,
) -> np.ndarray:
    """Return a copy of `color_img` with blue boxes (and their interiors) and red/green dots blanked white."""
    working = color_img[:, :, :3].copy()
    if np.any(markers.exclusion_mask):
        working[markers.exclusion_mask] = (255, 255, 255)

    b = working[:, :, 0].astype(np.int16)
    g = working[:, :, 1].astype(np.int16)
    r = working[:, :, 2].astype(np.int16)
    dot_mask = ((r - b) > channel_diff_threshold) | (
        ((g - r) > channel_diff_threshold) & ((g - b) > channel_diff_threshold)
    )
    if np.any(dot_mask):
        dot_u8 = dot_mask.astype(np.uint8) * 255
        dot_dilated = cv2.dilate(dot_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        working[dot_dilated > 0] = (255, 255, 255)
    return working


def load_clean_grayscale(image_path, strip_markers: bool = True) -> tuple[np.ndarray, PageMarkers | None]:
    """Load a scan as 2D uint8 grayscale, blanking digital blue boxes and red/green dots if present."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    if img.ndim == 2:
        return img, None
    bgr = img[:, :, :3]
    if not strip_markers:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None
    markers = detect_markers(bgr)
    if np.any(markers.exclusion_mask) or markers.start_points or markers.end_points:
        bgr = remove_markers_from_image(bgr, markers)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), markers
