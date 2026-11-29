"""Unit tests for option_plotter CLI argument parsing and execution."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from option_plotter.cli import build_parser, main
from option_plotter.data_fetcher import OptionQuotePoint, OptionTermStructure


class TestCli(unittest.TestCase):
    def test_parser_defaults_and_forms(self) -> None:
        parser = build_parser()
        args_pos = parser.parse_args(["GOOG", "180"])
        self.assertEqual(args_pos.symbol_pos, "GOOG")
        self.assertEqual(args_pos.strike_pos, 180.0)
        self.assertEqual(args_pos.days, 30)
        self.assertEqual(args_pos.option_type, "call")

        args_flags = parser.parse_args(
            ["--symbol", "META", "--strike", "550", "--days", "45", "--type", "PUT"]
        )
        self.assertEqual(args_flags.symbol_opt, "META")
        self.assertEqual(args_flags.strike_opt, 550.0)
        self.assertEqual(args_flags.days, 45)
        self.assertEqual(args_flags.option_type, "put")

    @patch("option_plotter.cli.fetch_option_term_structure")
    def test_main_emits_two_charts_csv_and_json(self, mock_fetch) -> None:
        mock_fetch.return_value = OptionTermStructure(
            symbol="GOOG",
            option_type="call",
            input_strike=180.0,
            days_ahead=30,
            as_of_date="2026-11-28",
            price_field="mid",
            underlying_price=182.0,
            expirations=("2026-12-04", "2026-12-18"),
            points=(
                OptionQuotePoint("2026-12-04", "-10%", 162.0, 162.5, 21.0, 12.92, 20.8, 21.2, 21.0, 0.30, "G1"),
                OptionQuotePoint("2026-12-04", "strike", 180.0, 180.0, 6.5, 3.61, 6.4, 6.6, 6.5, 0.26, "G2"),
                OptionQuotePoint("2026-12-04", "+10%", 198.0, 197.5, 1.2, 0.61, 1.1, 1.3, 1.2, 0.25, "G3"),
                OptionQuotePoint("2026-12-18", "-10%", 162.0, 162.5, 22.5, 13.85, 22.3, 22.7, 22.5, 0.31, "G4"),
                OptionQuotePoint("2026-12-18", "strike", 180.0, 180.0, 8.2, 4.56, 8.1, 8.3, 8.2, 0.27, "G5"),
                OptionQuotePoint("2026-12-18", "+10%", 198.0, 197.5, 2.0, 1.01, 1.9, 2.1, 2.0, 0.26, "G6"),
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(
                    [
                        "--symbol",
                        "GOOG",
                        "--strike",
                        "180",
                        "--output-dir",
                        tmpdir,
                        "--format",
                        "svg",
                        "--csv",
                        "--json",
                    ]
                )

            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["symbol"], "GOOG")
            self.assertEqual(payload["days_ahead"], 30)
            self.assertEqual(payload["option_type"], "call")
            self.assertTrue(Path(payload["charts"]["option_price"]).exists())
            self.assertTrue(Path(payload["charts"]["pct_of_strike"]).exists())
            self.assertTrue(Path(payload["csv"]).exists())


if __name__ == "__main__":
    unittest.main()
