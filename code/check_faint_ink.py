"""
Is there faint handwriting that our ink detector misses?

Our ink rule: a pixel is ink only if it is darker than 80 (0 = black, 255 = white).
Faint handwriting (light pen pressure, dry pen) scans as medium grey, so it would
NOT count. This script looks for exactly that: medium-grey pieces (80-170) that
are NOT touching any dark ink. Stroke edges always touch dark ink, so they are
ignored; printed template lines are lighter than 170, so they are ignored too.

Usage:
    python check_faint_ink.py ../dataset/scans/session1          # a whole folder
    python check_faint_ink.py ../dataset/scans/session1/page6.png --save

--save writes debug_faint_<page>.png with every piece found circled in red, so
you can look at them. Expect a few false alarms (scan shadows at the page edge,
stamps). A page with real faint handwriting shows many pieces in the text rows.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

DARK, MID_MAX = 80, 170
MIN_PIECE_PX = 15


def faint_pieces(grey):
    dark = (grey < DARK).astype(np.uint8)
    mid = ((grey >= DARK) & (grey < MID_MAX)).astype(np.uint8)
    near_dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    orphan = mid & (1 - near_dark)
    n, _, stats, _ = cv2.connectedComponentsWithStats(orphan, connectivity=8)
    return [tuple(int(v) for v in stats[i, :5]) for i in range(1, n) if stats[i, 4] >= MIN_PIECE_PX]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="an image or a folder of images")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    p = Path(args.path)
    images = sorted(q for q in p.iterdir() if q.suffix.lower() in {".png", ".jpg", ".jpeg"}) if p.is_dir() else [p]

    print("page | pieces | total_px | largest (w x h)")
    for img_path in images:
        grey = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if grey is None:
            print(f"{img_path.name:>14} | could not read")
            continue
        pieces = faint_pieces(grey)
        total = sum(s[4] for s in pieces)
        big = max(pieces, key=lambda s: s[4]) if pieces else None
        print(f"{img_path.name:>14} | {len(pieces):>6} | {total:>8} | "
              f"{'-' if big is None else f'{big[2]} x {big[3]} at ({big[0]}, {big[1]})'}")
        if args.save and pieces:
            canvas = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
            for x, y, w, h, _ in pieces:
                cv2.rectangle(canvas, (x - 6, y - 6), (x + w + 6, y + h + 6), (0, 0, 255), 2)
            cv2.imwrite(f"debug_faint_{img_path.stem}.png", canvas)


if __name__ == "__main__":
    main()
