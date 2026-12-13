"""
Pieces: the branch-free curve segments the stroke orderer puts in order.

The SAME extractor must be used for tablet words (training) and scan
components (inference). Otherwise tablet pieces would not contain the same
kinds of mess as real pieces, which is the whole point of the design.

The default extractor reuses the validated pieces of curve_fitter.py:
  Zhang-Suen skeleton -> prune_spurs -> _find_branch_and_endpoints ->
  _split_into_segments.
Anything with the same `extract(mask) -> (pieces, report)` shape can replace
it later (for example the full CurveFitter once it exists).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from p1_scan_pipeline.curve_fitter import (
    HybridExtractor,
    ZhangSuenExtractor,
    _find_branch_and_endpoints,
    _split_into_segments,
    prune_spurs,
)

TIP, JUNCTION, OPEN = "tip", "junction", "open"


@dataclass(eq=False)
class Piece:
    points: np.ndarray        # (N, 2) x, y in the frame of whatever produced it, ordered along the piece
    start_kind: str           # "tip" | "junction" | "open"
    end_kind: str
    closed: bool = False      # a loop whose end meets its start

    @property
    def length(self) -> float:
        if len(self.points) < 2:
            return 0.0
        d = np.diff(self.points, axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())

    def transformed(self, scale: float = 1.0, offset=(0.0, 0.0)) -> "Piece":
        return Piece(self.points * scale + np.asarray(offset, dtype=float),
                     self.start_kind, self.end_kind, self.closed)


class PieceExtractor(Protocol):
    def extract(self, mask: np.ndarray) -> tuple[list[Piece], dict]:
        """mask: uint8 0/255 ink -> (pieces in pixel coords, report dict)."""
        ...


class SkeletonPieceExtractor:
    """
    connector_mm: a segment shorter than this that joins two junction pixels
    is an 8-connectivity artefact (one real crossing shows up as several
    adjacent junction pixels), not a real piece. It is dropped, and COUNTED
    in the report. Dropping is safe for ordering because the connector is
    shorter than any sensible pen-connection tolerance.

    spur_mm: a tip-to-junction stub shorter than this is a skeleton artefact
    (also counted in the report). Isolated short pieces (dots) are kept.
    """

    def __init__(self, px_per_mm: float = 9.6, prune_mm: float = 0.2,
                 connector_mm: float = 0.50, spur_mm: float = 0.5,
                 extractor: str = "hybrid"):
        if px_per_mm <= 0:
            raise ValueError("px_per_mm must be positive")
        if extractor not in ("hybrid", "zhangsuen"):
            raise ValueError(f"extractor must be 'hybrid' or 'zhangsuen', got {extractor!r}")
        self.px_per_mm = px_per_mm
        self.prune_len = max(1, int(round(prune_mm * px_per_mm)))
        self.connector_px = connector_mm * px_per_mm
        self.spur_px = spur_mm * px_per_mm
        self.extractor_name = extractor
        self._zs = ZhangSuenExtractor()
        self._hyb = HybridExtractor() if extractor == "hybrid" else None

    def extract(self, mask: np.ndarray) -> tuple[list[Piece], dict]:
        report = {"segments": 0, "dropped_connectors": 0, "dropped_spurs": 0}
        if mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError("mask must be a 2D uint8 array (0/255)")
        if not np.any(mask):
            return [], report

        if self._hyb is not None:
            skel = self._hyb.extract(mask)
            if not np.any(skel):
                skel = self._zs.extract(mask)
        else:
            skel = self._zs.extract(mask)
        if self.prune_len > 0:
            skel = prune_spurs(skel, max_spur_length=self.prune_len)
        branch_pts, end_pts = _find_branch_and_endpoints(skel)
        segments = _split_into_segments(skel, branch_pts, end_pts)
        report["segments"] = len(segments)

        pieces: list[Piece] = []
        for seg in segments:
            seg = np.asarray(seg)
            first, last = tuple(int(v) for v in seg[0]), tuple(int(v) for v in seg[-1])
            xy = seg[:, ::-1].astype(float)                    # (y, x) -> (x, y)

            def kind(p):
                if p in end_pts:
                    return TIP
                if p in branch_pts:
                    return JUNCTION
                return OPEN

            sk, ek = kind(first), kind(last)
            closed = len(seg) > 3 and first == last
            piece = Piece(xy, sk, ek, closed)
            if sk == JUNCTION and ek == JUNCTION and not closed and piece.length <= self.connector_px:
                report["dropped_connectors"] += 1
                continue
            ends = {sk, ek}
            if ends == {TIP, JUNCTION} and not closed and piece.length < self.spur_px:
                report["dropped_spurs"] += 1       # skeleton stub, not a real stroke
                continue
            pieces.append(piece)

        # fixed order so results are repeatable: top-left first
        pieces.sort(key=lambda p: (float(p.points[:, 0].min()), float(p.points[:, 1].min())))
        return pieces, report
