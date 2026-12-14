"""
Write a Full Handwritten Document -> A4 SVG Pages + CoreXY GRBL G-code
=======================================================================
End-to-end runner connecting P4 (trained P3 model) + P5 (Tokenizer) +
P6 (A4 Layout) + P7/P8/P9 (Composer, Humanizer, SVG) + P12/P13 (GRBL G-code).

Supports all P5 markup tags inside your text:
  /p               paragraph break
  /o               force new page
  [PEN:blue]...[/PEN]  switch pen color (adds M0 pen-swap pause in G-code)
  [STYLE:neat]     or casual / tired
  ~~wrong~~right   natural hand-drawn strikethrough + rewrite
  [MARGIN: note]   right-margin note
  [GHOST: phrase]  reserve empty space

Usage (from handwriting_work/code/):
  uv run python write_document.py --text "the quick brown fox jumps over the lazy dog." --ruled --gcode --out ../dataset/output_demo
  uv run python write_document.py --input essay.txt --model ../dataset/model/checkpoint_best.pt --temp 0.35 --ruled --gcode --out ../dataset/output_essay
"""
from __future__ import annotations

import argparse
from pathlib import Path

from p4_inference.engine import InferenceEngine
from p6_layout.data_structures import LayoutConfig
from p7_composer import (
    GCodeConfig,
    HumanizerConfig,
    PageComposer,
    write_document_gcodes,
    write_document_svgs,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="inline text to write")
    src.add_argument("--input", help="path to a UTF-8 .txt file to write")

    ap.add_argument("--model", default="../dataset/model/checkpoint_best.pt", help="trained P3 checkpoint")
    ap.add_argument("--verifier", default="auto", help="CTC verifier checkpoint ('auto', path, or 'none')")
    ap.add_argument("--device", default="auto", help="auto (CUDA->MPS->CPU), cuda, mps, or cpu")
    ap.add_argument("--out", default="../dataset/output_doc", help="output directory for SVGs & G-code")
    ap.add_argument("--prefix", default="page", help="output filename prefix (default: page -> page_01.svg)")

    # Generation & humanizer
    ap.add_argument("--temp", type=float, default=0.35, help="sampling temperature (0.2 neat, 0.35 natural)")
    ap.add_argument("--candidates", type=int, default=4, help="Best-of-N draws per word (default: 4)")
    ap.add_argument("--lowercase", action="store_true", help="lowercase words before generation")
    ap.add_argument("--scale", type=float, default=1.0, help="global handwriting size multiplier")
    ap.add_argument("--no-humanize", action="store_true", help="disable subtle baseline wave & jitter")
    ap.add_argument("--no-seat", action="store_true", help="disable per-word baseline seating & drift leveling")
    ap.add_argument("--seed", type=int, default=42)

    # Page layout (mm)
    ap.add_argument("--page-width", type=float, default=210.0)
    ap.add_argument("--page-height", type=float, default=297.0)
    ap.add_argument("--margin", type=float, default=20.0)
    ap.add_argument("--line-pitch", type=float, default=14.0,
                    help="uniform baseline-to-baseline line pitch in mm (0 = dynamic)")
    ap.add_argument("--leading", type=float, default=3.5, help="extra vertical gap when --line-pitch 0 (mm)")
    ap.add_argument("--word-gap", type=float, default=4.0, help="gap between words (mm)")
    ap.add_argument("--ruled", action="store_true", help="draw faint notebook guide lines in SVG preview")

    # CoreXY GRBL G-code options
    ap.add_argument("--gcode", action="store_true", help="also emit GRBL .gcode files for CoreXY plotter")
    ap.add_argument("--pen-mode", choices=["servo", "z"], default="servo")
    ap.add_argument("--origin", choices=["bottom-left", "top-left"], default="bottom-left")
    ap.add_argument("--draw-feed", type=float, default=1800.0, help="drawing speed mm/min")
    ap.add_argument("--travel-feed", type=float, default=4000.0, help="pen-up travel speed mm/min")
    ap.add_argument("--servo-up", type=int, default=0)
    ap.add_argument("--servo-down", type=int, default=90)
    ap.add_argument("--z-up", type=float, default=4.0)
    ap.add_argument("--z-down", type=float, default=0.0)
    ap.add_argument("--home", action="store_true", help="emit $H homing before plotting")
    args = ap.parse_args()

    text = args.text if args.text is not None else Path(args.input).read_text(encoding="utf-8")

    print(f"Loading model: {args.model} (device={args.device}) ...")
    engine = InferenceEngine.load(args.model, device_str=args.device, verifier_path=args.verifier)
    if getattr(engine, "_verifier", None) is not None:
        print("CTC verifier active for Best-of-N quality filtering.")

    pitch = (args.line_pitch * args.scale) if args.line_pitch > 0 else None
    layout_cfg = LayoutConfig(
        page_width=args.page_width,
        page_height=args.page_height,
        margin_top=args.margin,
        margin_bottom=args.margin,
        margin_left=args.margin,
        margin_right=args.margin,
        default_ascent=7.0 * args.scale,
        default_descent=2.5 * args.scale,
        leading=args.leading,
        line_pitch=pitch,
        inter_word_gap=args.word_gap,
    )
    hum_cfg = HumanizerConfig(
        enabled=not args.no_humanize,
        temperature=args.temp,
        n_candidates=args.candidates,
        lowercase_fallback=args.lowercase,
        scale=args.scale,
        seat_baseline=not args.no_seat,
        level_drift=not args.no_seat,
        ruled=args.ruled,
        seed=args.seed,
    )

    composer = PageComposer(engine, layout_cfg=layout_cfg, humanizer=hum_cfg)
    print("Composing document ...")
    doc = composer.compose(text)

    out_dir = Path(args.out)
    svg_paths = write_document_svgs(doc, out_dir, prefix=args.prefix, ruled=args.ruled)
    print(f"\nRendered {len(svg_paths)} SVG page(s) -> {out_dir}")
    for p, cp in zip(svg_paths, doc.pages):
        print(f"  {p.name}: {cp.word_count} words, {len(cp.strokes)} strokes, pens={cp.pens_used}")

    if args.gcode:
        gcfg = GCodeConfig(
            bed_width_mm=args.page_width,
            bed_height_mm=args.page_height,
            origin=args.origin,
            draw_feed=args.draw_feed,
            travel_feed=args.travel_feed,
            pen_mode=args.pen_mode,
            servo_up=args.servo_up,
            servo_down=args.servo_down,
            z_up_mm=args.z_up,
            z_down_mm=args.z_down,
            home_on_start=args.home,
        )
        gc_results = write_document_gcodes(doc, out_dir, prefix=args.prefix, cfg=gcfg)
        print(f"\nEmitted {len(gc_results)} GRBL G-code file(s):")
        for path, st in gc_results:
            clip_note = f"  WARNING: {st.clipped_points} pts clipped to bed!" if st.clipped_points else ""
            print(
                f"  {path.name}: {st.n_strokes} strokes, {st.n_points} pts | "
                f"draw={st.draw_mm:.0f}mm, travel={st.travel_mm:.0f}mm | "
                f"est={st.est_minutes:.1f} min{clip_note}"
            )


if __name__ == "__main__":
    main()
