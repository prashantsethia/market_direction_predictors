"""Unit tests for option chain fetching and strike/expiration filtering."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
import unittest

import pandas as pd

from option_plotter.data_fetcher import (
    extract_option_price,
    fetch_option_term_structure,
    filter_expirations,
)


class _FakeTicker:
    def __init__(self, expirations: tuple[str, ...], chains: dict[str, SimpleNamespace]) -> None:
        self.options = expirations
        self._chains = chains

    def option_chain(self, expiration: str) -> SimpleNamespace:
        return self._chains[expiration]


def _make_chain_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestDataFetcher(unittest.TestCase):
    def test_filter_expirations_window(self) -> None:
        expirations = [
            "2026-11-27",  # before as_of
            "2026-11-28",  # on as_of
            "2026-12-12",  # inside 30d
            "2026-12-28",  # exactly +30d
            "2026-12-29",  # outside 30d
        ]
        filtered = filter_expirations(expirations, days_ahead=30, as_of_date=date(2026, 11, 28))
        self.assertEqual(filtered, ["2026-11-28", "2026-12-12", "2026-12-28"])

    def test_extract_option_price_mid_and_fallbacks(self) -> None:
        row_mid = pd.Series({"bid": 4.0, "ask": 4.4, "lastPrice": 3.8})
        self.assertAlmostEqual(extract_option_price(row_mid, "mid"), 4.2)
        self.assertAlmostEqual(extract_option_price(row_mid, "last"), 3.8)
        self.assertAlmostEqual(extract_option_price(row_mid, "bid"), 4.0)
        self.assertAlmostEqual(extract_option_price(row_mid, "ask"), 4.4)

        row_after_hours = pd.Series({"bid": 0.0, "ask": 0.0, "lastPrice": 5.25})
        self.assertAlmostEqual(extract_option_price(row_after_hours, "mid"), 5.25)

    def test_fetch_option_term_structure_calls_with_plus_minus_10_pct(self) -> None:
        # Input strike 100 -> targets 90 (-10%), 100 (strike), 110 (+10%)
        calls_exp1 = _make_chain_df(
            [
                {"contractSymbol": "G1_89", "strike": 89.0, "bid": 11.8, "ask": 12.2, "lastPrice": 11.9, "impliedVolatility": 0.30},
                {"contractSymbol": "G1_100", "strike": 100.0, "bid": 4.8, "ask": 5.2, "lastPrice": 5.0, "impliedVolatility": 0.25},
                {"contractSymbol": "G1_111", "strike": 111.0, "bid": 1.1, "ask": 1.3, "lastPrice": 1.2, "impliedVolatility": 0.24},
            ]
        )
        calls_exp2 = _make_chain_df(
            [
                {"contractSymbol": "G2_90", "strike": 90.0, "bid": 13.8, "ask": 14.2, "lastPrice": 14.0, "impliedVolatility": 0.31},
                {"contractSymbol": "G2_100", "strike": 100.0, "bid": 6.8, "ask": 7.2, "lastPrice": 7.0, "impliedVolatility": 0.26},
                {"contractSymbol": "G2_110", "strike": 110.0, "bid": 2.4, "ask": 2.6, "lastPrice": 2.5, "impliedVolatility": 0.25},
            ]
        )
        empty_puts = _make_chain_df([])
        ticker = _FakeTicker(
            expirations=("2026-12-04", "2026-12-18", "2027-01-15"),
            chains={
                "2026-12-04": SimpleNamespace(calls=calls_exp1, puts=empty_puts, underlying={"regularMarketPrice": 101.5}),
                "2026-12-18": SimpleNamespace(calls=calls_exp2, puts=empty_puts, underlying={"regularMarketPrice": 101.5}),
            },
        )

        term = fetch_option_term_structure(
            symbol="goog",
            strike=100.0,
            days_ahead=30,
            option_type="call",
            as_of_date=date(2026, 11, 28),
            ticker=ticker,
        )

        self.assertEqual(term.symbol, "GOOG")
        self.assertEqual(term.option_type, "call")
        self.assertEqual(term.expirations, ("2026-12-04", "2026-12-18"))
        self.assertAlmostEqual(term.underlying_price, 101.5)
        self.assertEqual(len(term.points), 6)

        minus_pts = term.points_for_bucket("-10%")
        self.assertEqual([p.actual_strike for p in minus_pts], [89.0, 90.0])
        self.assertAlmostEqual(minus_pts[0].option_price, 12.0)
        self.assertAlmostEqual(minus_pts[0].pct_of_strike, (12.0 / 89.0) * 100.0)

        base_pts = term.points_for_bucket("strike")
        self.assertAlmostEqual(base_pts[1].option_price, 7.0)
        self.assertAlmostEqual(base_pts[1].pct_of_strike, 7.0)

    def test_fetch_option_term_structure_puts_and_validation(self) -> None:
        puts_exp = _make_chain_df(
            [
                {"contractSymbol": "P_90", "strike": 90.0, "bid": 1.0, "ask": 1.2, "lastPrice": 1.1},
                {"contractSymbol": "P_100", "strike": 100.0, "bid": 3.9, "ask": 4.1, "lastPrice": 4.0},
                {"contractSymbol": "P_110", "strike": 110.0, "bid": 10.4, "ask": 10.6, "lastPrice": 10.5},
            ]
        )
        ticker = _FakeTicker(
            expirations=("2026-12-11",),
            chains={"2026-12-11": SimpleNamespace(calls=_make_chain_df([]), puts=puts_exp, underlying={})},
        )

        term = fetch_option_term_structure(
            symbol="AAPL",
            strike=100.0,
            days_ahead=30,
            option_type="put",
            as_of_date=date(2026, 11, 28),
            ticker=ticker,
        )
        self.assertEqual(term.option_type, "put")
        self.assertEqual(len(term.points), 3)
        self.assertAlmostEqual(term.points_for_bucket("+10%")[0].option_price, 10.5)

        with self.assertRaises(ValueError):
            fetch_option_term_structure("AAPL", strike=-10.0, ticker=ticker)
        with self.assertRaises(ValueError):
            fetch_option_term_structure("AAPL", strike=100.0, days_ahead=0, ticker=ticker)
        with self.assertRaises(RuntimeError):
            fetch_option_term_structure("AAPL", strike=100.0, days_ahead=5, as_of_date=date(2026, 11, 28), ticker=ticker)

    def test_skips_distant_truncated_strikes(self) -> None:
        # Mini-expiration only lists strikes up to 780, so +10% (880) is >5% away and must be skipped.
        calls_mini = _make_chain_df(
            [
                {"contractSymbol": "M_720", "strike": 720.0, "bid": 1.0, "ask": 1.2, "lastPrice": 1.1},
                {"contractSymbol": "M_780", "strike": 780.0, "bid": 0.05, "ask": 0.15, "lastPrice": 0.1},
            ]
        )
        ticker = _FakeTicker(
            expirations=("2026-12-07",),
            chains={"2026-12-07": SimpleNamespace(calls=calls_mini, puts=_make_chain_df([]), underlying={})},
        )
        term = fetch_option_term_structure(
            symbol="META",
            strike=800.0,
            days_ahead=30,
            option_type="call",
            as_of_date=date(2026, 11, 28),
            ticker=ticker,
        )
        self.assertEqual(len(term.points_for_bucket("-10%")), 1)
        self.assertEqual(len(term.points_for_bucket("strike")), 1)
        self.assertEqual(len(term.points_for_bucket("+10%")), 0)


if __name__ == "__main__":
    unittest.main()
