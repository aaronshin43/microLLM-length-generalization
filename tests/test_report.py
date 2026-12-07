"""Compare report tables at printed precision and render both figures in isolation."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from reproduce import figure1, figure2, table1, table2


EXPECTED = Path(__file__).with_name("expected")


class ReportTests(unittest.TestCase):
    def test_report_tables(self):
        for name, render in (("table1", table1.main), ("table2", table2.print_table)):
            with self.subTest(table=name):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    render()
                expected = (EXPECTED / f"{name}.md").read_text(encoding="utf-8")
                self.assertEqual(output.getvalue().strip(), expected.strip())

    def check_render(self, folder, name):
        with Image.open(folder / f"{name}.png") as image:
            self.assertEqual(image.format, "PNG")
            image.load()
            self.assertTrue(any(lo != hi for lo, hi in image.convert("RGB").getextrema()))
        pdf = (folder / f"{name}.pdf").read_bytes()
        self.assertTrue(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF"))

    def test_figure1(self):
        data = figure1.load_measurements()
        lengths, means, _ = figure1.series(data["constant_e50"], "mean_empirical_target_attention")
        self.assertEqual(lengths, [10**i for i in range(1, 8)])
        self.assertAlmostEqual(means[-1], 0.001, places=3)
        with tempfile.TemporaryDirectory() as folder, patch.object(figure1, "RESULTS", Path(folder)):
            figure1.plot_combined(data)
            self.check_render(Path(folder), "figure1")

    def test_figure2_and_appendix_margin(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(figure2, "RESULTS", Path(folder)):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                figure2.reproduce()
            # Table 1, learned-log, 200 epochs, seed 1.
            self.assertIn("delta = 9.036", output.getvalue())
            self.check_render(Path(folder), "figure2")
