"""
Word Finder
===========
Finds words straight from the INK of the whole page. No printed lines, no
strips, no DPI-dependent line detector: ink in, words out.

Two small steps:

  find_words             ink mask  -> words
      Smear the ink sideways (and a little vertically). Letters of one word
      melt into one blob; the wider gap between two words stays open. Each blob
      is one word. The small vertical smear lets an i-dot or a t-bar join its
      letter, while rows (which have 10+ mm of empty paper between them) stay
      separate.

  group_words_into_rows  words     -> rows
      Sort words by the middle of the word (halfway between its highest and
      lowest ink). Start a new row wherever there is a big jump.

All coordinates are PAGE pixels (y grows downward).
"""
from __future__ import annotations

import cv2
import numpy as np

from .component_extractor import Component
from .baseline_estimator import Word, word_extent


def find_words(
    ink: np.ndarray,
    smear_w_px: float,
    smear_h_px: float,
    min_ink_px: int = 15,
    min_height_px: float = 0.0,
    border_margin_px: int = 2,
) -> tuple[list[Word], int]:
    """
    ink: uint8 page image, 255 = ink, 0 = paper.
    smear_w_px: horizontal gaps up to about this wide are bridged (letters of
                one word). Words are separated by gaps wider than this.
    smear_h_px: vertical gaps up to about this tall are bridged (i-dots).
    min_ink_px: blobs with less ink than this are specks, not words.
    min_height_px: blobs whose ink is shorter than this are not words either
                (e.g. a dark scan border or a ruled-line fragment: wide but paper-thin).
    border_margin_px: blobs touching within this many pixels of the image's outer
                edge are dropped as scanner-border shadows (0 disables).

    Returns (words, n_blobs_dropped) -- dropped = too little ink, too short, or
    touching the scan edge. Each word holds ONE Component whose mask is cropped
    tightly to the ink (the smear is only used to decide which ink belongs
    together; it is never part of the result).
    """
    if ink.ndim != 2 or ink.dtype != np.uint8:
        raise ValueError("ink must be a 2D uint8 array (0/255)")

    img_h, img_w = ink.shape
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(1, int(round(smear_w_px))), max(1, int(round(smear_h_px)))),
    )
    smeared = cv2.dilate(ink, kernel)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(smeared, connectivity=8)

    words: list[Word] = []
    dropped = 0
    for label in range(1, n_labels):
        x, y, w, h = (int(v) for v in stats[label, :4])
        belongs = labels[y:y + h, x:x + w] == label
        mask = np.where(belongs & (ink[y:y + h, x:x + w] > 0), 255, 0).astype(np.uint8)

        ys, xs = np.nonzero(mask)
        if len(ys) < min_ink_px:
            dropped += 1
            continue

        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        if (y1 - y0 + 1) < min_height_px:
            dropped += 1
            continue
        if border_margin_px > 0:
            px0, py0 = x + x0, y + y0
            px1, py1 = x + x1, y + y1
            if (px0 < border_margin_px or py0 < border_margin_px or
                    px1 >= img_w - border_margin_px or py1 >= img_h - border_margin_px):
                dropped += 1
                continue
        tight = mask[y0:y1 + 1, x0:x1 + 1]
        origin = (x + x0, y + y0)
        words.append(Word([Component(
            mask=tight,
            bbox=(origin[0], origin[1], tight.shape[1], tight.shape[0]),
            origin_offset=origin,
            area=int(len(ys)),
        )]))

    return words, dropped


def group_words_into_rows(words: list[Word], min_row_gap_px: float) -> list[list[Word]]:
    """
    Rows, top to bottom; the words of each row are sorted left to right.

    A new row starts when the next word's middle is more than min_row_gap_px
    below the previous word's middle (words are visited top to bottom). Pick a
    gap bigger than the height difference you see WITHIN one row (word heights,
    page tilt) and smaller than the distance BETWEEN rows (~8 mm works for a
    24 mm row pitch).
    """
    if not words:
        return []

    def middle(word: Word) -> float:
        return word_extent(word).middle

    ordered = sorted(words, key=middle)
    rows = [[ordered[0]]]
    previous = middle(ordered[0])
    for word in ordered[1:]:
        m = middle(word)
        if m - previous > min_row_gap_px:
            rows.append([word])
        else:
            rows[-1].append(word)
        previous = m

    for row in rows:
        row.sort(key=lambda w: min(c.origin_offset[0] for c in w.components))
    return rows
