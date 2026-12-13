"""
Run the whole page pipeline on one scan.

Usage (from the folder that holds this script):
    python run_page.py ../dataset/scans/session1/page6.png
    python run_page.py ../dataset/scans/session1/page6.png --row-pitch-mm 24.3
    python run_page.py ../dataset/scans/session1/page6.png --wordlist my_words.txt
    python run_page.py ../dataset/scans/session1/page6.png --dpi 240

Word list: with no --wordlist it looks for page6.txt next to the image (one word
per line, in reading order). Labels are all-or-nothing: if the number of words
found differs from the list, nobody is labelled and every word is flagged.

Scale: by default from the image width (A4 assumed). If you measure the real
distance between two neighbouring rows on the paper, pass it as --row-pitch-mm
(measure first row to last row with a ruler and divide, it is much more exact
than measuring one gap).

Writes:  <out-dir>/<page>_geometry.json  and  <out-dir>/debug_<page>.png
"""
import argparse
import statistics
from pathlib import Path

import cv2

from p1_scan_pipeline.page_pipeline import PagePipeline, draw_curves_overlay
from p1_scan_pipeline.baseline_estimator import draw_baseline_overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("page")
    parser.add_argument("--wordlist", default=None)
    parser.add_argument("--dpi", type=float, default=None)
    parser.add_argument("--row-pitch-mm", type=float, default=None)
    parser.add_argument("--source", choices=["mask", "skeleton"], default="mask")
    parser.add_argument("--curves", action="store_true",
                        help="fit smooth curves for every word in baseline-relative mm")
    parser.add_argument("--out-dir", default="../dataset/page_output")
    args = parser.parse_args()

    result = PagePipeline(source=args.source, fit_curves=args.curves).process_with_wordlist(
        args.page, args.wordlist, dpi=args.dpi, row_pitch_mm=args.row_pitch_mm,
    )

    s = result.scale
    pitch = "unknown" if s.row_pitch_mm is None else f"{s.row_pitch_mm:.2f} mm"
    print(f"Scale: {s.px_per_mm:.3f} px/mm = {s.dpi:.0f} DPI (from {s.source}); "
          f"this implies a row pitch of {pitch}")
    print(f"Rows: {len(result.rows)} | words: {len(result.records)} "
          f"({sum(not r.flagged for r in result.records)} clean, "
          f"{sum(r.flagged for r in result.records)} flagged) | "
          f"specks ignored: {result.dropped}\n")

    print("row | words | tilt_deg | baseline_y | spread_px | ascent_mm (median) | descent_mm (median) | note")
    for row in result.rows:
        recs = [r for r in result.records if r.row_index == row.row_index and r.measure]
        if row.baseline_y is None or not recs:
            print(f"{row.row_index:>3} | {row.n_words:>5} | no baseline")
            continue
        asc = statistics.median(r.measure.ascent_mm for r in recs)
        desc = statistics.median(r.measure.descent_mm for r in recs)
        note = "LOW CONFIDENCE" if row.low_confidence else ""
        print(f"{row.row_index:>3} | {row.n_words:>5} | {row.angle_deg:>8.2f} | {row.baseline_y:>10.1f} | "
              f"{row.spread_px:>9.1f} | {asc:>18.2f} | {desc:>19.2f} | {note}")

    if result.suspects:
        print("\nSUSPECT ROWS (fix these by hand in baselines/):")
        for k, why in result.suspects.items():
            print(f"  row {k}: {'; '.join(why)}")
    for entry in result.corrections:
        print(f"hand-set baseline #{entry['index']}: {entry['status']} - {entry['detail']}")

    reasons = {}
    for rec in result.records:
        for why in rec.flag_reasons:
            key = why.split("(")[0].strip()
            reasons[key] = reasons.get(key, 0) + 1
    if reasons:
        print("\nFlags:", ", ".join(f"{k} x{v}" for k, v in sorted(reasons.items())))

    out = Path(args.out_dir)
    json_path = result.save_json(str(out))
    grey = cv2.imread(args.page, cv2.IMREAD_GRAYSCALE)
    overlay_path = out / f"debug_{Path(args.page).stem}.png"
    cv2.imwrite(str(overlay_path),
                draw_baseline_overlay(grey, result.rows, words=[r.word for r in result.records]))
    print(f"\nSaved {json_path}\nSaved {overlay_path}")
    if args.curves:
        total_curves = sum(len(r.curves) for r in result.records)
        curves_path = out / f"debug_{Path(args.page).stem}_curves.png"
        cv2.imwrite(str(curves_path), draw_curves_overlay(grey, result))
        print(f"Fitted {total_curves} curves across {len(result.records)} words")
        print(f"Saved {curves_path}")


if __name__ == "__main__":
    main()
