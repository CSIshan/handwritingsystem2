"""
P1 Scan Pipeline — Configuration
=================================
Measurements and thresholds used by binarization and PagePipeline.
"""
from dataclasses import dataclass


@dataclass
class ScanConfig:
    # ── Scan properties ───────────────────────────────────────────────────────
    dpi:                  int   = 240

    # ── Template geometry (used by binarize.py to isolate printed grey lines) ─
    n_pairs:              int   = 10
    pair_gap_mm:          float = 8.0    # bottom to top line within pair
    inter_pair_mm:        float = 16.7   # bottom line of pair N to top line of pair N+1
    top_offset_mm:        float = 10.0   # from usable top to first line
    margin_top_mm:        float = 20.0

    # ── Binarization ──────────────────────────────────────────────────────────
    ink_threshold:        int   = 80     # grey value below which a pixel is dark gel ink
    faint_ink_threshold:  int   = 135    # grey value for healing 1-4px faint cracks inside strokes
    line_threshold:       int   = 180    # grey value below which a pixel is printed line or ink

    # ── Word sanity bounds (flagging in PagePipeline) ─────────────────────────
    min_word_width_mm:    float = 3.0
    max_word_width_mm:    float = 60.0
    max_word_height_mm:   float = 18.0

    # ── Derived: pixels per mm ────────────────────────────────────────────────
    @property
    def px_per_mm(self) -> float:
        return self.dpi / 25.4

    def mm_to_px(self, mm: float) -> int:
        return int(round(mm * self.px_per_mm))

    def px_to_mm(self, px: float) -> float:
        return px / self.px_per_mm
