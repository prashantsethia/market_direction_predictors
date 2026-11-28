"""Unit tests for live BTC data fetcher using mocked exchange responses."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from btc_predictor.data_fetcher import fetch_btc_minute_history


class TestDataFetcher(unittest.TestCase):
    @patch("btc_predictor.data_fetcher.requests.get")
    def test_kraken_fetch_and_ticker(self, mock_get: MagicMock) -> None:
        ohlc_resp = MagicMock()
        ohlc_resp.json.return_value = {
            "error": [],
            "result": {
                "XXBTZUSD": [
                    [1700000000 + i * 60, "90000", "90050", "89950", str(90000 + i), "90000", "1.5", 10]
                    for i in range(40)
                ],
                "last": 1700002400,
            },
        }
        ticker_resp = MagicMock()
        ticker_resp.json.return_value = {
            "error": [],
            "result": {"XXBTZUSD": {"c": ["90123.45", "0.1"]}},
        }
        mock_get.side_effect = [ohlc_resp, ticker_resp]

        data = fetch_btc_minute_history(limit=35, source="kraken")
        self.assertEqual(data.source, "kraken")
        self.assertEqual(len(data.df), 35)
        self.assertAlmostEqual(data.current_price, 90123.45)
        self.assertTrue(data.df["timestamp"].is_monotonic_increasing)

    @patch("btc_predictor.data_fetcher.requests.get")
    def test_auto_fallback_to_coinbase_and_binance(self, mock_get: MagicMock) -> None:
        coinbase_candles = MagicMock()
        coinbase_candles.json.return_value = [
            [1700000000 + i * 60, 89900, 90100, 89950, 90000 + i, 2.0]
            for i in range(40, 0, -1)
        ]
        coinbase_ticker = MagicMock()
        coinbase_ticker.json.return_value = {"price": "90088.00"}

        mock_get.side_effect = [
            ConnectionError("Kraken down"),
            coinbase_candles,
            coinbase_ticker,
        ]

        data = fetch_btc_minute_history(limit=35, source="auto")
        self.assertEqual(data.source, "coinbase")
        self.assertEqual(len(data.df), 35)
        self.assertAlmostEqual(data.current_price, 90088.00)


if __name__ == "__main__":
    unittest.main()
