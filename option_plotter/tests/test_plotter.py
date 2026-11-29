"""Unit tests for dual-chart SVG and matplotlib rendering."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from option_plotter.data_fetcher import OptionQuotePoint, OptionTermStructure
from option_plotter.plotter import emit_option_charts


def _sample_term(single_date: bool = False) -> OptionTermStructure:
    pts = [
        OptionQuotePoint("2026-12-04", "-10%", 90.0, 90.0, 12.0, (12.0 / 90.0) * 100.0, 11.8, 12.2, 12.0, 0.30, "C1"),
        OptionQuotePoint("2026-12-04", "strike", 100.0, 100.0, 5.0, 5.0, 4.8, 5.2, 5.0, 0.25, "C2"),
        OptionQuotePoint("2026-12-04", "+10%", 110.0, 110.0, 1.5, (1.5 / 110.0) * 100.0, 1.4, 1.6, 1.5, 0.24, "C3"),
    ]
    exps = ("2026-12-04",)
    if not single_date:
        pts.extend(
            [
                OptionQuotePoint("2026-12-18", "-10%", 90.0, 90.0, 13.5, 15.0, 13.3, 13.7, 13.5, 0.31, "C4"),
                OptionQuotePoint("2026-12-18", "strike", 100.0, 100.0, 6.8, 6.8, 6.7, 6.9, 6.8, 0.26, "C5"),
                OptionQuotePoint("2026-12-18", "+10%", 110.0, 110.0, 2.2, 2.0, 2.1, 2.3, 2.2, 0.25, "C6"),
            ]
        )
        exps = ("2026-12-04", "2026-12-18")

    return OptionTermStructure(
        symbol="GOOG",
        option_type="call",
        input_strike=100.0,
        days_ahead=30,
        as_of_date="2026-11-28",
        price_field="mid",
        underlying_price=101.0,
        expirations=exps,
        points=tuple(pts),
    )


class TestPlotter(unittest.TestCase):
    def test_emit_two_svg_charts(self) -> None:
        term = _sample_term(single_date=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            price_path, pct_path = emit_option_charts(term, output_dir=tmpdir, chart_format="svg")

            self.assertTrue(price_path.exists())
            self.assertTrue(pct_path.exists())
            self.assertNotEqual(price_path, pct_path)
            self.assertEqual(price_path.name, "GOOG_call_k100_price.svg")
            self.assertEqual(pct_path.name, "GOOG_call_k100_pct.svg")

            price_svg = price_path.read_text(encoding="utf-8")
            pct_svg = pct_path.read_text(encoding="utf-8")

            for svg in (price_svg, pct_svg):
                self.assertIn("<svg", svg)
                self.assertIn("Expiration Date", svg)
                self.assertIn("2026-12-04", svg)
                self.assertIn("2026-12-18", svg)
                self.assertIn("-10% ($90.00)", svg)
                self.assertIn("strike ($100.00)", svg)
                self.assertIn("+10% ($110.00)", svg)
                self.assertEqual(svg.count("<polyline"), 3)

            self.assertIn("Option Price ($)", price_svg)
            self.assertIn("Option Price / Strike Price (%)", pct_svg)

    def test_emit_single_date_svg_edge_case(self) -> None:
        term = _sample_term(single_date=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            price_path, pct_path = emit_option_charts(term, output_dir=tmpdir, chart_format="svg")
            self.assertTrue(price_path.exists())
            self.assertTrue(pct_path.exists())

    def test_emit_matplotlib_png_path(self) -> None:
        term = _sample_term(single_date=False)
        fake_plt = MagicMock()
        fake_fig = MagicMock()
        fake_ax = MagicMock()
        fake_plt.subplots.return_value = (fake_fig, fake_ax)
        fake_mdates = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            price_path, pct_path = emit_option_charts(
                term,
                output_dir=tmpdir,
                chart_format="png",
                pyplot_module=fake_plt,
                dates_module=fake_mdates,
            )

            self.assertEqual(price_path, Path(tmpdir) / "GOOG_call_k100_price.png")
            self.assertEqual(pct_path, Path(tmpdir) / "GOOG_call_k100_pct.png")
            self.assertEqual(fake_plt.subplots.call_count, 2)
            # 3 buckets * 2 charts = 6 plot() calls
            self.assertEqual(fake_ax.plot.call_count, 6)
            self.assertEqual(fake_fig.savefig.call_count, 2)
            y_labels = [call.args[0] for call in fake_ax.set_ylabel.call_args_list]
            self.assertEqual(y_labels, ["Option Price ($)", "Option Price / Strike Price (%)"])


if __name__ == "__main__":
    unittest.main()
