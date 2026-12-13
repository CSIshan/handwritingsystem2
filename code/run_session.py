"""
Run the page pipeline on EVERY page in a folder and summarise the whole session.

Usage (from the folder that holds this script):
    python run_session.py ../dataset/scans/session1
    python run_session.py ../dataset/scans/session1 --row-pitch-mm 23.5 --out-dir output_session

For each page (page1.png, page2.png ... in natural order) it uses page1.txt etc.
as the word list if that file exists, and prints one line:

    page | size | px/mm | pitch_mm | rows | words | list | labels | flagged | weak rows | dropped

How to read it:
  rows      should be 10 (the template has 10 rows).
  words/list  words FOUND on the page vs words in your .txt. A page where they
            differ is the interesting one: fewer found = words missed (faint ink?
            a word split or merged?), more found = a stray mark counted as a word.
  labels    ok / MISMATCH (nobody labelled) / no list
  weak rows rows whose baseline had too few points to be trusted
  by hand   rows using a line you marked (baselines/<page>.json); every other row is automatic
  suspect   rows whose baseline is far off the straight line the other rows follow (typically
            rows where almost every word has a g/y/p tail). Those pages are the ones to fix by hand.
  pitch_mm  the row spacing the chosen scale implies. It should be the SAME on
            every page; if it wanders, the page images are cropped differently.

Pages with a problem (suspect rows, rows != 10, label mismatch) also get a debug overlay image
saved in the output folder, so you can open and look at them.
Every page gets its JSON (<page>_geometry.json) in the output folder.
"""
import argparse
import re
import statistics
import traceback
from pathlib import Path

import cv2

from p1_scan_pipeline.config import ScanConfig
from p1_scan_pipeline.corrector import load_baselines_for_image
from p1_scan_pipeline.page_pipeline import PagePipeline, load_word_list
from p1_scan_pipeline.baseline_estimator import draw_baseline_overlay


def natural_key(path):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", path.stem)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--dpi", type=float, default=None)
    parser.add_argument("--row-pitch-mm", type=float, default=None)
    parser.add_argument("--source", choices=["mask", "skeleton"], default="mask")
    parser.add_argument("--out-dir", default="../dataset/session_output")
    args = parser.parse_args()

    folder = Path(args.folder)
    pages = sorted((p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}),
                   key=natural_key)
    expected_rows = ScanConfig().n_pairs
    pipeline = PagePipeline(source=args.source)
    out = Path(args.out_dir)

    print("page | size | px/mm | pitch_mm | rows | words | list | labels | flagged | weak rows | dropped | by hand | suspect")
    problems, sizes, pitches, errors = [], {}, [], []
    ok_pages = match_pages = 0

    for page in pages:
        try:
            txt = page.with_suffix(".txt")
            word_list = load_word_list(str(txt)) if txt.exists() else None
            baselines = load_baselines_for_image(page)          # baselines/<page>.json, if it exists
            res = pipeline.process(str(page), word_list, args.dpi, args.row_pitch_mm, baselines)
        except Exception as e:                       # one bad page must not stop the session
            errors.append((page.name, repr(e)))
            print(f"{page.name:>10} | ERROR: {e!r}")
            continue

        n_words = len(res.records)
        n_flagged = sum(r.flagged for r in res.records)
        weak = sum(1 for r in res.rows if r.low_confidence)
        if word_list is None:
            labels = "no list"
        elif len(word_list) == n_words:
            labels = "ok"; match_pages += 1
        else:
            labels = f"MISMATCH ({n_words - len(word_list):+d})"
        size = f"{res.image_size[0]}x{res.image_size[1]}"
        sizes[size] = sizes.get(size, 0) + 1
        if res.scale.row_pitch_mm:
            pitches.append(res.scale.row_pitch_mm)

        by_hand = sum(1 for r in res.rows if r.fit_method == "manual")
        flag = ""
        if res.suspects:
            flag += " <-SUSPECT rows " + ",".join(str(k) for k in res.suspects)
        if len(res.rows) != expected_rows:
            flag += " <-ROWS"
        if labels.startswith("MISMATCH"):
            flag += " <-COUNT"
        if flag:
            problems.append(page.name)
        else:
            ok_pages += 1

        pitch = "-" if not res.scale.row_pitch_mm else f"{res.scale.row_pitch_mm:.2f}"
        print(f"{page.name:>10} | {size:>9} | {res.scale.px_per_mm:>5.2f} | {pitch:>8} | "
              f"{len(res.rows):>4} | {n_words:>5} | "
              f"{'-' if word_list is None else len(word_list):>4} | {labels:<14} | "
              f"{n_flagged:>7} | {weak:>9} | {res.dropped:>7} | {by_hand:>7} | {len(res.suspects):>7}{flag}", flush=True)

        res.save_json(str(out))
        if flag:
            grey = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE)
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"debug_{page.stem}.png"),
                        draw_baseline_overlay(grey, res.rows, words=[r.word for r in res.records]))

    print(f"\n{len(pages)} pages | clean (10 rows, labels ok or no list): {ok_pages} | "
          f"label matches: {match_pages} | errors: {len(errors)}")
    if problems:
        print("Check these (overlay saved in the output folder):", ", ".join(problems))
    print("Image sizes seen:", ", ".join(f"{k} x{v}" for k, v in sorted(sizes.items(), key=lambda kv: -kv[1])))
    if pitches:
        print(f"Implied row pitch: median {statistics.median(pitches):.2f} mm, "
              f"min {min(pitches):.2f}, max {max(pitches):.2f}")


if __name__ == "__main__":
    main()
