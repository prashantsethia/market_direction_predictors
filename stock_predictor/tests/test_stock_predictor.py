"""Unit tests for model-agnostic 5-day stock predictor and Yahoo Finance HTTP fallback."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from stock_predictor.data_fetcher import LiveStockData, fetch_stock_yahoo_http
from stock_predictor.models import ForecastOutput
from stock_predictor.predictor import StockDirectionPredictor


class _FakeForecaster:
    name = "mock-forecaster"

    def __init__(self, forecast: np.ndarray, quantiles: np.ndarray) -> None:
        self._forecast = forecast
        self._quantiles = quantiles
        self.last_context_len: int | None = None
        self.last_cov_shape: tuple[int, ...] | None = None

    def predict(self, context, horizon, past_only_covariates=None) -> ForecastOutput:
        self.last_context_len = len(context)
        if past_only_covariates is not None:
            self.last_cov_shape = past_only_covariates.shape
        return ForecastOutput(forecast=self._forecast, quantiles=self._quantiles)


class TestStockPredictor(unittest.TestCase):
    @patch("stock_predictor.data_fetcher.requests.get")
    def test_yahoo_http_fallback(self, mock_get: MagicMock) -> None:
        n = 40
        base_ts = 1700000000
        resp = MagicMock()
        resp.json.return_value = {
            "chart": {
                "result": [
                    {
                        "meta": {"regularMarketPrice": 185.5},
                        "timestamp": [base_ts + i * 86400 for i in range(n)],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [180.0 + i * 0.1 for i in range(n)],
                                    "high": [181.0 + i * 0.1 for i in range(n)],
                                    "low": [179.0 + i * 0.1 for i in range(n)],
                                    "close": [180.5 + i * 0.1 for i in range(n)],
                                    "volume": [1_000_000.0 for _ in range(n)],
                                }
                            ]
                        },
                    }
                ]
            }
        }
        mock_get.return_value = resp

        data = fetch_stock_yahoo_http("GOOG", calendar_days=60)
        self.assertEqual(data.symbol, "GOOG")
        self.assertEqual(len(data.df), n)
        self.assertAlmostEqual(data.current_price, 185.5)

    def test_predict_next_5_days_directions(self) -> None:
        n = 60
        dates = pd.bdate_range("2026-09-01", periods=n)
        closes = np.linspace(170.0, 180.0, n)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": closes - 0.5,
                "high": closes + 1.0,
                "low": closes - 1.0,
                "close": closes,
                "volume": np.full(n, 2_000_000.0),
            }
        )
        stock_data = LiveStockData(
            symbol="GOOG",
            df=df,
            current_price=180.0,
            current_timestamp=pd.Timestamp("2026-11-23T20:00:00Z"),
            source="mock",
        )
        forecast = np.array([181.0, 182.5, 179.5, 179.0, 183.0], dtype=np.float32)
        quantiles = forecast[:, None] + np.linspace(-3.0, 3.0, 9, dtype=np.float32)[None, :]

        predictor = StockDirectionPredictor(forecaster=_FakeForecaster(forecast, quantiles))
        result = predictor.predict_next_5_days(stock_data, context_length=50, target="price")

        self.assertEqual(result.model, "mock-forecaster")
        self.assertEqual(result.target_mode, "price")
        self.assertEqual(len(result.days), 5)
        self.assertEqual(result.overall_direction, "UP")
        self.assertEqual([d.direction_vs_current for d in result.days], ["UP", "UP", "DOWN", "DOWN", "UP"])

    def test_predict_next_5_days_returns_mode_with_covariates(self) -> None:
        n = 60
        dates = pd.bdate_range("2026-09-01", periods=n)
        closes = np.linspace(170.0, 180.0, n)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": closes - 0.5,
                "high": closes + 1.0,
                "low": closes - 1.0,
                "close": closes,
                "volume": np.full(n, 2_000_000.0),
            }
        )
        stock_data = LiveStockData(
            symbol="COIN",
            df=df,
            current_price=180.0,
            current_timestamp=pd.Timestamp("2026-11-23T20:00:00Z"),
            source="mock",
        )
        ret_forecast = np.array([0.01, 0.01, -0.03, -0.01, 0.03], dtype=np.float32)
        ret_quantiles = ret_forecast[:, None] + np.linspace(-0.02, 0.02, 9, dtype=np.float32)[None, :]

        fake_model = _FakeForecaster(ret_forecast, ret_quantiles)
        predictor = StockDirectionPredictor(forecaster=fake_model)
        result = predictor.predict_next_5_days(
            stock_data, context_length=50, use_covariates=True, target="returns"
        )

        self.assertEqual(result.target_mode, "returns")
        self.assertEqual(fake_model.last_context_len, 49)
        self.assertEqual(fake_model.last_cov_shape, (3, 49))
        self.assertEqual([d.direction_vs_current for d in result.days], ["UP", "UP", "DOWN", "DOWN", "UP"])
        self.assertAlmostEqual(result.days[0].predicted_price, 180.0 * np.exp(0.01), places=4)


if __name__ == "__main__":
    unittest.main()
