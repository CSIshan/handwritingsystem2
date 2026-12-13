"""
Scan-time use of the orderer, and saving/loading trained models.

    model = load_model("orderer.pt", device="cpu")
    result = order_pieces(model, pieces_baseline_frame, start_kinds, end_kinds, closed)
    if result is None:  ... report failure, do not invent an order ...
    strokes = visits_to_strokes(pieces_baseline_frame, result.visits, tol_mm=0.8)

`pieces_baseline_frame` must be framed exactly like the training pieces:
x = mm from the word's left edge, y = mm above the baseline, each piece an
(N, 2) array ordered along the piece, produced by the SAME piece extractor.
"""
from __future__ import annotations

import numpy as np
import torch

from .beam import DecodeResult, beam_decode, bridge_split_decode
from .pieces import SkeletonPieceExtractor
from .features import prepare_pieces
from .model import OrderingModel


def save_model(model: OrderingModel, path, extra: dict | None = None) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_model(path, device: str = "cpu") -> OrderingModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = OrderingModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def order_pieces(model: OrderingModel, pieces, start_kinds, end_kinds, closed,
                 beam: int = 10, device: str = "cpu", text: str = "",
                 decode_mode: str = "standard") -> DecodeResult | None:
    """Returns None if no valid complete order could be found.

    decode_mode:
      - "standard"     : whole-word beam search
      - "bridge-guard" : whole-word beam search with inter-letter bridge completion guard
      - "bridge-split" : literally splits long words at clean bridges and stitches chunks
    """
    if decode_mode == "bridge-split":
        return bridge_split_decode(
            model, pieces, start_kinds, end_kinds, closed,
            text=text, beam=beam, max_visits=model.max_visits, device=device,
        )
    if decode_mode not in ("standard", "bridge-guard"):
        raise ValueError(f"unknown decode_mode {decode_mode!r}")
    prep = prepare_pieces(pieces, start_kinds, end_kinds, closed, text=text)
    return beam_decode(
        model, prep, beam=beam, max_visits=model.max_visits,
        device=device, bridge_guard=(decode_mode == "bridge-guard"),
    )


def visits_to_strokes(pieces, visits, tol_mm: float = 1.0, drop_retraces: bool = False):
    """
    Turn visits into pen strokes: a list of (M, 2) polylines. A new stroke
    starts (pen lift) where the next visit begins more than tol_mm from where
    the last one ended.

    drop_retraces=True skips a visit that is an immediate turn-around of the
    one before it AND moves the pen back over ink already drawn (useful for
    plotting, where drawing the same line twice adds nothing). The default
    keeps everything, because geometry must never be dropped silently.
    """
    strokes: list[list[np.ndarray]] = []
    last_end = None
    prev = None
    for piece, direction in visits:
        if drop_retraces and prev is not None and prev[0] == piece and prev[1] == -direction:
            prev = (piece, direction)
            continue
        pts = pieces[piece] if direction > 0 else pieces[piece][::-1]
        if last_end is None or float(np.hypot(*(pts[0] - last_end))) > tol_mm:
            strokes.append([pts])
        else:
            strokes[-1].append(pts[1:] if len(pts) > 1 else pts)
        last_end = pts[-1]
        prev = (piece, direction)
    return [np.vstack(s) for s in strokes]


def pieces_to_baseline_frame(pieces, px_per_mm: float, baseline_y_px: float,
                             x_left_px: float | None = None):
    """
    Pieces from the extractor (pixel coordinates of the mask it saw) -> the
    frame the model was trained in: x = mm from the word's left edge,
    y = mm ABOVE the baseline. baseline_y_px must be in the same pixel frame as
    the pieces. x_left_px defaults to the leftmost piece point (as in training).
    """
    arrays = [np.asarray(p.points if hasattr(p, "points") else p, dtype=float) for p in pieces]
    if not arrays:
        return []
    if x_left_px is None:
        x_left_px = min(float(a[:, 0].min()) for a in arrays)
    return [np.column_stack([(a[:, 0] - x_left_px) / px_per_mm, (baseline_y_px - a[:, 1]) / px_per_mm])
            for a in arrays]


def order_mask(model: OrderingModel, mask: np.ndarray, px_per_mm: float, baseline_y_px: float,
               x_left_px: float | None = None, extractor=None, beam: int = 10, device: str = "cpu",
               text: str = ""):
    """
    One call for a scanned word: ink mask (uint8 0/255) -> pieces -> baseline frame -> order.
    Returns dict(pieces, start_kind, end_kind, closed, result) where result is None if no valid
    order was found (report it; never invent one). The extractor must use the SAME px_per_mm.
    """
    extractor = extractor or SkeletonPieceExtractor(px_per_mm)
    raw, report = extractor.extract(mask)
    frame = pieces_to_baseline_frame(raw, px_per_mm, baseline_y_px, x_left_px)
    start = [p.start_kind for p in raw]
    end = [p.end_kind for p in raw]
    closed = [p.closed for p in raw]
    result = order_pieces(model, frame, start, end, closed, beam=beam, device=device, text=text) if frame else None
    return {"pieces": frame, "start_kind": start, "end_kind": end, "closed": closed,
            "result": result, "extraction_report": report}
