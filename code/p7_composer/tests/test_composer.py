"""
P7 Composer, SVG Writer & CoreXY GRBL G-code Emitter Tests (zero torch needed).
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from p4_inference.engine import StrokePoint
from p6_layout.data_structures import LayoutConfig
from p7_composer.composer import HumanizerConfig, PageComposer, _seat_and_level_word, _split_punctuation
from p7_composer.gcode_writer import GCodeConfig, generate_page_gcode
from p7_composer.svg_writer import render_page_svg, write_document_svgs


class _MockEngine:
    """Deterministic fake handwriting engine for fast structural tests."""

    def generate(self, word: str, temperature: float = 0.35, max_steps: int = 500):
        pts = []
        x = 0.0
        for i, ch in enumerate(word):
            w = 3.0
            h = 6.0 if ch in "bdfhklt" else 2.5
            pts.append(StrokePoint(x, 0.0, 0))
            pts.append(StrokePoint(x + w * 0.5, h, 0))
            pts.append(StrokePoint(x + w, 0.0, 1 if i == len(word) - 1 else 0))
            x += w
        return pts

    def generate_best(self, word: str, temperature: float = 0.35, n_candidates: int = 4, max_steps: int = 500):
        return self.generate(word, temperature=temperature, max_steps=max_steps)


class TestPunctuation(unittest.TestCase):

    def test_split_lead_and_trail(self):
        self.assertEqual(_split_punctuation('"hello!"'), ('"', "hello", '!"'))
        self.assertEqual(_split_punctuation("world,"), ("", "world", ","))
        self.assertEqual(_split_punctuation("plain"), ("", "plain", ""))


class TestComposerAndWriters(unittest.TestCase):

    def _compose_sample(self, text: str, humanize: bool = True):
        composer = PageComposer(
            _MockEngine(),
            layout_cfg=LayoutConfig(page_width=210.0, page_height=297.0),
            humanizer=HumanizerConfig(enabled=humanize, seed=7),
        )
        return composer.compose(text)

    def test_basic_paragraph_and_svg(self):
        doc = self._compose_sample("hello, world! /p this is [PEN:blue]blue ink[/PEN] and ~~bad~~good.")
        self.assertEqual(len(doc.pages), 1)
        page = doc.pages[0]
        self.assertGreater(page.word_count, 5)
        self.assertIn("black", page.pens_used)
        self.assertIn("blue", page.pens_used)

        svg = render_page_svg(page, ruled=True)
        self.assertIn('width="210.0mm" height="297.0mm"', svg)
        self.assertIn('id="ruled-guides"', svg)
        self.assertIn('id="pen-black"', svg)
        self.assertIn('id="pen-blue"', svg)

    def test_deterministic_with_seed(self):
        d1 = self._compose_sample("the quick brown fox", humanize=True)
        d2 = self._compose_sample("the quick brown fox", humanize=True)
        self.assertEqual(d1.pages[0].strokes[0].points, d2.pages[0].strokes[0].points)

    def test_gcode_servo_and_pen_change(self):
        doc = self._compose_sample("hello [PEN:red]world[/PEN]")
        gcode, stats = generate_page_gcode(doc.pages[0], GCodeConfig(pen_mode="servo", origin="bottom-left"))
        self.assertIn("G21", gcode)
        self.assertIn("G90", gcode)
        self.assertIn("M3 S90", gcode)
        self.assertIn("M3 S0", gcode)
        self.assertIn("M0 ; pause for pen swap", gcode)
        self.assertIn("M2 ; end of program", gcode)
        self.assertEqual(stats.clipped_points, 0)
        self.assertGreater(stats.draw_mm, 0.0)
        self.assertGreater(stats.est_minutes, 0.0)

    def test_gcode_z_axis_mode(self):
        doc = self._compose_sample("simple test")
        gcode, _ = generate_page_gcode(doc.pages[0], GCodeConfig(pen_mode="z", z_up_mm=5.0, z_down_mm=0.0))
        self.assertIn("G0 Z5.00", gcode)
        self.assertIn("G1 Z0.00", gcode)
        self.assertNotIn("M3 S", gcode)

    def test_write_document_svgs_creates_files(self):
        doc = self._compose_sample("page one /o page two")
        self.assertEqual(len(doc.pages), 2)
        with tempfile.TemporaryDirectory() as td:
            paths = write_document_svgs(doc, td, ruled=False)
            self.assertEqual(len(paths), 2)
            for p in paths:
                self.assertTrue(Path(p).exists())

    def test_seat_and_level_word_fixes_float_and_drift(self):
        # Floating word (+1.4mm too high) sloping uphill (+0.08 slope across 20mm)
        pl = []
        for i in range(6):
            x = i * 4.0
            base = 1.4 + 0.08 * x
            pl.append((x, base + 3.0))
            pl.append((x + 1.5, base))       # local bottom turning point
            pl.append((x + 3.0, base + 3.0))
        fixed = _seat_and_level_word([pl], word="over", scale=1.0, seat=True, level=True)[0]
        bots = [fixed[i][1] for i in range(1, len(fixed) - 1) if fixed[i][1] <= fixed[i - 1][1] and fixed[i][1] < fixed[i + 1][1]]
        self.assertGreaterEqual(len(bots), 4)
        # Bottoms should now sit right near y=0 with almost zero drift
        for b in bots:
            self.assertLess(abs(b), 0.35)

    def test_seat_preserves_descender_tails(self):
        # Word 'dog': 3 baseline bottoms at y=+1.0, plus 1 deep 'g' tail at y=-5.0
        pl = [
            (0.0, 3.5), (1.5, 1.0), (3.0, 3.5),
            (4.5, 1.0), (6.0, 3.5), (7.5, 1.0),
            (9.0, 3.5), (10.5, -5.0), (12.0, 1.5),
        ]
        fixed = _seat_and_level_word([pl], word="dog", scale=1.0, seat=True, level=False)[0]
        # Baseline bottoms shift from +1.0 -> ~0.0, while 'g' tail shifts from -5.0 -> ~-6.0
        self.assertAlmostEqual(fixed[1][1], 0.0, places=2)
        self.assertAlmostEqual(fixed[7][1], -6.0, places=2)

    def test_uniform_line_pitch(self):
        composer = PageComposer(
            _MockEngine(),
            layout_cfg=LayoutConfig(page_width=210.0, page_height=297.0, line_pitch=14.0),
            humanizer=HumanizerConfig(enabled=True, ruled=True, seed=1),
        )
        # Force 3+ wrapped lines
        doc = composer.compose(" ".join(["handwriting"] * 18))
        ys = doc.pages[0].baseline_ys
        self.assertGreaterEqual(len(ys), 3)
        for i in range(1, len(ys)):
            self.assertAlmostEqual(ys[i] - ys[i - 1], 14.0, places=3)
        svg = render_page_svg(doc.pages[0], ruled=True, line_pitch=14.0)
        self.assertGreater(svg.count("<line "), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
