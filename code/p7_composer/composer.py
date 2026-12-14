"""
P7 Page Composer & Lightweight Humanizer
=========================================
End-to-end document bridge:
    raw text (with optional P5 tags: /p, /o, [PEN:blue], [STYLE:neat],
              ~~wrong~~right, [GHOST: ...], [MARGIN: ...])
      -> P5 Tokenizer
      -> P4 InferenceEngine (Best-of-N clean stroke generation)
      -> P6 LayoutEngine (using exact per-token generated bboxes -> zero overlap)
      -> P8 Humanizer (subtle line wave, margin/spacing jitter, strikethroughs)
      -> ComposedDocument (list of ComposedPage with page-space mm polylines)

Coordinate convention on ComposedPage:
    (x_mm, y_mm) in top-down page coordinates:
        x = 0 at left paper edge, increasing right  (0 .. page_width)
        y = 0 at top paper edge,  increasing down   (0 .. page_height)
    Word baseline placement:
        page_x = placed.x + stroke.x
        page_y = placed.baseline_y - stroke.y   (because P4 stroke.y > 0 = UP)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from p4_inference.engine import StrokePoint
from p5_tokenizer.token_types import Token, TokenType
from p5_tokenizer.tokenizer import Tokenizer
from p6_layout.bbox_provider import BBoxProvider, MockBBoxProvider
from p6_layout.data_structures import BBox, Document, LayoutConfig, PlacedToken
from p6_layout.layout_engine import LayoutEngine


STYLE_TEMPERATURES: Dict[str, float] = {
    "neat":   0.20,
    "casual": 0.35,
    "tired":  0.48,
}

# Clean hand-styled vector punctuation glyphs in baseline-relative mm
# (x starts near 0, y > 0 is ABOVE baseline, y < 0 is BELOW baseline).
# Each glyph is a list of pen-down polylines: list[list[(x, y)]].
_PUNCT_GLYPHS: Dict[str, Tuple[float, List[List[Tuple[float, float]]]]] = {
    ".": (1.2, [[(0.3, 0.25), (0.6, 0.10), (0.4, 0.00), (0.3, 0.25)]]),
    ",": (1.4, [[(0.45, 0.35), (0.55, 0.05), (0.25, -0.75), (0.05, -1.05)]]),
    "!": (1.4, [[(0.75, 5.4), (0.55, 2.8), (0.40, 1.3)],
                [(0.32, 0.25), (0.52, 0.08), (0.34, 0.00)]]),
    "?": (2.6, [[(0.35, 4.3), (0.85, 5.2), (1.75, 5.25), (2.15, 4.55),
                 (1.90, 3.65), (1.15, 2.95), (0.95, 2.05), (0.90, 1.45)],
                [(0.82, 0.28), (1.02, 0.10), (0.84, 0.00)]]),
    ":": (1.3, [[(0.55, 2.55), (0.75, 2.38), (0.55, 2.28)],
                [(0.35, 0.30), (0.55, 0.12), (0.35, 0.02)]]),
    ";": (1.4, [[(0.58, 2.55), (0.78, 2.38), (0.58, 2.28)],
                [(0.45, 0.35), (0.52, 0.00), (0.20, -0.85)]]),
    "-": (2.4, [[(0.30, 1.85), (1.15, 1.92), (2.05, 1.95)]]),
    "'": (1.1, [[(0.65, 5.10), (0.55, 4.35), (0.35, 3.85)]]),
    '"': (2.0, [[(0.55, 5.10), (0.40, 4.05)],
                [(1.35, 5.15), (1.18, 4.05)]]),
    "(": (1.8, [[(1.45, 5.4), (0.85, 3.9), (0.55, 2.1), (0.65, 0.4), (1.15, -0.8)]]),
    ")": (1.8, [[(0.65, 5.4), (1.15, 3.9), (1.25, 2.1), (0.95, 0.4), (0.35, -0.8)]]),
}

_LEAD_PUNCT = set('("\'')
_TRAIL_PUNCT = set('.,!?;:)"\'-')


@dataclass
class PageStroke:
    """One continuous pen-down polyline on a page, in mm (top-down coordinates)."""
    points: List[Tuple[float, float]]
    pen:    str = "black"
    word:   str = ""


@dataclass
class ComposedPage:
    index:         int
    width_mm:      float
    height_mm:     float
    strokes:       List[PageStroke] = field(default_factory=list)
    baseline_ys:   List[float] = field(default_factory=list)
    word_count:    int = 0

    @property
    def pens_used(self) -> List[str]:
        return list(dict.fromkeys(s.pen for s in self.strokes))


@dataclass
class ComposedDocument:
    pages:      List[ComposedPage]
    layout_doc: Document
    config:     LayoutConfig


@dataclass
class HumanizerConfig:
    """Subtle natural handwriting imperfections so plotted pages feel human."""
    enabled:             bool  = True
    temperature:         float = 0.35     # default model temperature
    n_candidates:        int   = 4        # Best-of-N rejection sampling per word
    lowercase_fallback:  bool  = False    # force lowercase if capital letters wobble
    scale:               float = 1.0      # optional global handwriting size multiplier
    seat_baseline:       bool  = True     # re-anchor generated word bottoms onto y=0
    level_drift:         bool  = True     # remove runaway uphill/downhill drift inside long words
    ruled:               bool  = False    # ruled paper mode (reduces line tilt/wave off the line)
    baseline_wave_mm:    float = 0.30     # gentle sine/drift wave along a line
    word_y_jitter_mm:    float = 0.18     # tiny per-word baseline offset
    word_x_jitter_mm:    float = 0.35     # tiny horizontal spacing jitter
    margin_x_jitter_mm:  float = 0.60     # slight left-margin wander per line
    line_tilt_deg:       float = 0.25     # subtle natural line slant (+- deg)
    seed:                int   = 42


def _split_punctuation(text: str) -> Tuple[str, str, str]:
    """Split 'Hello,' -> ('', 'Hello', ','), '\"hi!\"' -> ('\"', 'hi', '!\"')."""
    lead = ""
    trail = ""
    core = text
    while core and core[0] in _LEAD_PUNCT:
        lead += core[0]
        core = core[1:]
    while core and core[-1] in _TRAIL_PUNCT:
        trail = core[-1] + trail
        core = core[:-1]
    return lead, core, trail


def _stroke_points_to_polylines(pts: List[StrokePoint], scale: float = 1.0) -> List[List[Tuple[float, float]]]:
    """Split flat StrokePoint sequence on pen_up=1 into clean pen-down polylines (baseline-relative mm)."""
    polylines: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    for p in pts:
        cur.append((p.x * scale, p.y * scale))
        if p.pen_up:
            if len(cur) == 1:
                x, y = cur[0]
                cur.append((x + 0.18 * scale, y))
            polylines.append(cur)
            cur = []
    if cur:
        if len(cur) == 1:
            x, y = cur[0]
            cur.append((x + 0.18 * scale, y))
        polylines.append(cur)
    return polylines


def _median(vals: List[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if (n % 2 == 1) else 0.5 * (s[mid - 1] + s[mid])


def _seat_and_level_word(
    polylines: List[List[Tuple[float, float]]],
    word: str,
    scale: float = 1.0,
    seat: bool = True,
    level: bool = True,
) -> List[List[Tuple[float, float]]]:
    """
    Re-anchor a generated word's real letter bottoms onto y=0 and gently remove
    excessive linear uphill/downhill vertical drift across long words.

    Polylines are in baseline-relative mm (y > 0 = UP, y < 0 = DOWN).
    """
    if not polylines or (not seat and not level):
        return polylines

    # Collect local bottom turning points (local minima of y) on main strokes
    bots: List[Tuple[float, float]] = []
    for pl in polylines:
        if len(pl) < 5:
            continue
        for i in range(1, len(pl) - 1):
            y_cur = pl[i][1]
            if y_cur <= pl[i - 1][1] and y_cur < pl[i + 1][1]:
                # Ignore high interior dips (e.g. top of 'v'/'w' or t-crossbar)
                if y_cur <= 2.4 * scale:
                    bots.append(pl[i])

    # Fallback for very short 1-2 letter words without interior turning points
    if not bots:
        for pl in polylines:
            if len(pl) >= 4:
                p_min = min(pl, key=lambda p: p[1])
                if p_min[1] <= 2.4 * scale:
                    bots.append(p_min)
    if not bots:
        return polylines

    ys = sorted(p[1] for p in bots)
    has_descender = any(ch in "gjpqyf" for ch in word.lower())
    if has_descender and len(ys) >= 3:
        # Upper-quartile bottom sits on the baseline band (above deep g/y/p tails)
        y_ref = ys[int(0.75 * (len(ys) - 1))]
        band = [p for p in bots if p[1] >= y_ref - 2.0 * scale]
    else:
        y_med = _median(ys)
        band = [p for p in bots if abs(p[1] - y_med) <= 2.2 * scale]

    if not band:
        band = bots

    y_base = _median([p[1] for p in band])
    dy_shift = max(-2.8 * scale, min(2.8 * scale, y_base)) if seat else 0.0

    # Gentle Theil-Sen slope de-drifting across wide words
    fix_slope = 0.0
    xs_band = [p[0] for p in band]
    x_mid = 0.5 * (min(xs_band) + max(xs_band))
    if level and len(band) >= 3 and (max(xs_band) - min(xs_band)) >= 9.0 * scale:
        slopes: List[float] = []
        for i in range(len(band)):
            for j in range(i + 1, len(band)):
                dx = band[j][0] - band[i][0]
                if abs(dx) >= 3.0 * scale:
                    slopes.append((band[j][1] - band[i][1]) / dx)
        if slopes:
            raw_slope = _median(slopes)
            if abs(raw_slope) > 0.015:
                # Remove 85% of excess drift, capped safely
                fix_slope = max(-0.15, min(0.15, raw_slope * 0.85))

    if abs(dy_shift) < 1e-4 and abs(fix_slope) < 1e-4:
        return polylines

    return [
        [(x, y - dy_shift - fix_slope * (x - x_mid)) for x, y in pl]
        for pl in polylines
    ]


def _polylines_bbox(polylines: List[List[Tuple[float, float]]]) -> BBox:
    xs = [x for pl in polylines for x, _ in pl]
    ys = [y for pl in polylines for _, y in pl]
    if not xs:
        return BBox(0.0, 0.0, 0.0)
    return BBox(
        width=max(0.0, max(xs) - min(xs)),
        ascent=max(0.0, max(ys)),
        descent=max(0.0, -min(ys)),
    )


def _append_glyphs(
    base_polylines: List[List[Tuple[float, float]]],
    chars: str,
    x_cursor: float,
    scale: float,
    rng: random.Random,
) -> float:
    for ch in chars:
        spec = _PUNCT_GLYPHS.get(ch)
        if spec is None:
            x_cursor += 1.5 * scale
            continue
        w_adv, strokes = spec
        dy_j = rng.uniform(-0.08, 0.08) * scale
        for st in strokes:
            base_polylines.append([
                (x_cursor + px * scale, py * scale + dy_j) for px, py in st
            ])
        x_cursor += w_adv * scale
    return x_cursor


class _PreGeneratedBBoxProvider(BBoxProvider):
    """
    Holds the exact pre-generated strokes for every content Token instance so
    LayoutEngine uses each word's EXACT actual width/ascent/descent (zero overlaps!).
    """

    def __init__(self, token_bboxes: Dict[int, BBox], fallback: MockBBoxProvider):
        self._bboxes = token_bboxes
        self._fallback = fallback

    def get_bbox(self, token: Token) -> BBox:
        bb = self._bboxes.get(id(token))
        if bb is not None:
            return bb
        return self._fallback.get_bbox(token)


class PageComposer:
    """Composes raw text into full A4 handwritten pages ready for SVG and G-code."""

    def __init__(
        self,
        engine,
        layout_cfg: Optional[LayoutConfig] = None,
        humanizer:  Optional[HumanizerConfig] = None,
    ):
        self.engine = engine
        self.layout_cfg = layout_cfg or LayoutConfig(
            default_ascent=7.0,
            default_descent=2.5,
            leading=4.5,
            inter_word_gap=4.0,
        )
        self.hum = humanizer or HumanizerConfig()
        self.tokenizer = Tokenizer()

    def _gen_word_polylines(
        self,
        raw_word: str,
        style: str,
        rng: random.Random,
    ) -> List[List[Tuple[float, float]]]:
        """Generate clean baseline-relative mm polylines for one word (including attached punctuation)."""
        lead, core, trail = _split_punctuation(raw_word)
        scale = self.hum.scale
        base_temp = STYLE_TEMPERATURES.get(style, self.hum.temperature)
        # Respect explicit humanizer temperature override when style is default "casual"
        temp = self.hum.temperature if style == "casual" else base_temp

        polylines: List[List[Tuple[float, float]]] = []
        x_cur = 0.0

        if lead:
            x_cur = _append_glyphs(polylines, lead, x_cur, scale, rng) + 0.3 * scale

        if core:
            # Handle hyphenated words like "self-made" cleanly piece by piece
            parts = core.split("-")
            for p_idx, part in enumerate(parts):
                if p_idx > 0:
                    x_cur = _append_glyphs(polylines, "-", x_cur + 0.3 * scale, scale, rng) + 0.3 * scale
                if not part:
                    continue
                query = part.lower() if self.hum.lowercase_fallback else part
                # Use generate_best if available, else plain generate (for mock engines in tests)
                if hasattr(self.engine, "generate_best"):
                    pts = self.engine.generate_best(
                        query, temperature=temp, n_candidates=self.hum.n_candidates
                    )
                else:
                    pts = self.engine.generate(query, temperature=temp)
                part_pls = _stroke_points_to_polylines(pts, scale=scale)
                if part_pls and (self.hum.seat_baseline or self.hum.level_drift):
                    part_pls = _seat_and_level_word(
                        part_pls,
                        word=part,
                        scale=scale,
                        seat=self.hum.seat_baseline,
                        level=self.hum.level_drift,
                    )
                if part_pls:
                    xs = [x for pl in part_pls for x, _ in pl]
                    x0 = min(xs)
                    for pl in part_pls:
                        polylines.append([(x - x0 + x_cur, y) for x, y in pl])
                    x_cur += (max(xs) - x0)

        if trail:
            x_cur = _append_glyphs(polylines, trail, x_cur + 0.4 * scale, scale, rng)

        return polylines

    def _make_strikethrough(self, bbox: BBox, rng: random.Random) -> List[Tuple[float, float]]:
        """Natural slightly wavy hand-drawn strikethrough across a crossed-out word."""
        y_mid = max(1.2, bbox.ascent * 0.42)
        n = 6
        pts = []
        for i in range(n + 1):
            t = i / n
            x = -0.6 + t * (bbox.width + 1.2)
            y = y_mid + math.sin(t * math.pi) * rng.uniform(-0.3, 0.3) + rng.uniform(-0.12, 0.12)
            pts.append((x, y))
        return pts

    def compose(self, text: str) -> ComposedDocument:
        """Tokenize, generate strokes, lay out onto A4 pages, and apply subtle humanization."""
        rng = random.Random(self.hum.seed)
        tokens = self.tokenizer.parse(text)

        # Pass 1: Pre-generate exact strokes & exact bboxes for every drawable token
        token_strokes: Dict[int, List[List[Tuple[float, float]]]] = {}
        token_bboxes: Dict[int, BBox] = {}
        cur_style = "casual"

        for tok in tokens:
            if tok.type == TokenType.STYLE:
                cur_style = tok.value or "casual"
                continue
            if tok.type in (TokenType.WORD, TokenType.DIGIT, TokenType.SYMBOL):
                pls = self._gen_word_polylines(tok.value or "", cur_style, rng)
                token_strokes[id(tok)] = pls
                token_bboxes[id(tok)] = _polylines_bbox(pls)
            elif tok.type == TokenType.CORRECTION:
                struck_pls = self._gen_word_polylines(tok.value or "", cur_style, rng)
                struck_bb = _polylines_bbox(struck_pls)
                # Add natural strikethrough stroke over the crossed word
                if struck_pls:
                    struck_pls.append(self._make_strikethrough(struck_bb, rng))
                rewrite_txt = tok.metadata.get("rewrite")
                if rewrite_txt:
                    rew_pls = self._gen_word_polylines(rewrite_txt, cur_style, rng)
                    shift_x = struck_bb.width + 2.5 * self.hum.scale
                    for pl in rew_pls:
                        struck_pls.append([(x + shift_x, y) for x, y in pl])
                token_strokes[id(tok)] = struck_pls
                token_bboxes[id(tok)] = _polylines_bbox(struck_pls)

        # Pass 2: Run P6 LayoutEngine with exact per-token bboxes
        fallback_mock = MockBBoxProvider(self.layout_cfg)
        provider = _PreGeneratedBBoxProvider(token_bboxes, fallback_mock)
        layout_doc = LayoutEngine(self.layout_cfg, provider).layout(tokens)

        # Pass 3: Place strokes into top-down A4 mm coordinates + subtle humanization
        composed_pages: List[ComposedPage] = []
        for page in layout_doc.pages:
            cp = ComposedPage(
                index=page.index,
                width_mm=page.width,
                height_mm=page.height,
            )
            for line in page.lines:
                cp.baseline_ys.append(line.baseline_y)
                if self.hum.enabled:
                    line_x_off = rng.uniform(-self.hum.margin_x_jitter_mm, self.hum.margin_x_jitter_mm)
                    if self.hum.ruled:
                        # Follow the printed blue line naturally on ruled paper
                        tilt_rad = 0.0
                        wave_amp = rng.uniform(0.2, 0.5) * min(0.20, self.hum.baseline_wave_mm)
                        wy_scale = 0.45
                    else:
                        tilt_rad = math.radians(rng.uniform(-self.hum.line_tilt_deg, self.hum.line_tilt_deg))
                        wave_amp = rng.uniform(0.3, 1.0) * self.hum.baseline_wave_mm
                        wy_scale = 1.0
                    wave_phase = rng.uniform(0.0, 2.0 * math.pi)
                else:
                    line_x_off = 0.0
                    tilt_rad = 0.0
                    wave_phase = 0.0
                    wave_amp = 0.0
                    wy_scale = 0.0

                x_ref = self.layout_cfg.margin_left
                for pt in line.tokens:
                    if pt.is_ghost:
                        continue
                    pls = token_strokes.get(id(pt.token))
                    if not pls:
                        continue

                    if self.hum.enabled:
                        tired_mult = 1.5 if pt.style == "tired" else (0.5 if pt.style == "neat" else 1.0)
                        wx = pt.x + line_x_off + rng.uniform(-self.hum.word_x_jitter_mm, self.hum.word_x_jitter_mm) * tired_mult
                        wy_j = rng.uniform(-self.hum.word_y_jitter_mm, self.hum.word_y_jitter_mm) * tired_mult * wy_scale
                    else:
                        wx = pt.x
                        wy_j = 0.0

                    for pl in pls:
                        page_pts: List[Tuple[float, float]] = []
                        for sx, sy in pl:
                            px = wx + sx
                            # Subtle line tilt + smooth low-frequency baseline wave across the page width
                            dx_from_left = px - x_ref
                            wave = wave_amp * math.sin(wave_phase + dx_from_left / 35.0)
                            tilt_dy = dx_from_left * math.tan(tilt_rad)
                            # Top-down page Y: baseline_y minus positive-upward stroke Y
                            py = pt.baseline_y + wy_j + wave + tilt_dy - sy
                            page_pts.append((round(px, 3), round(py, 3)))
                        cp.strokes.append(PageStroke(
                            points=page_pts,
                            pen=pt.pen,
                            word=pt.token.value or "",
                        ))
                    cp.word_count += 1

            # Optional margin notes (rendered at 0.72x scale in the right margin)
            for note in page.margin_notes:
                note_words = (note.token.value or "").split()
                nx = note.x
                ny = note.baseline_y
                for nw in note_words:
                    pls = self._gen_word_polylines(nw, "neat", rng)
                    if not pls:
                        continue
                    bb = _polylines_bbox(pls)
                    sc = 0.72
                    if nx + bb.width * sc > page.width - 4.0 and nx > note.x:
                        nx = note.x
                        ny += 7.5
                    for pl in pls:
                        cp.strokes.append(PageStroke(
                            points=[(round(nx + x * sc, 3), round(ny - y * sc, 3)) for x, y in pl],
                            pen="black",
                            word=nw,
                        ))
                    nx += bb.width * sc + 2.2

            composed_pages.append(cp)

        return ComposedDocument(pages=composed_pages, layout_doc=layout_doc, config=self.layout_cfg)
