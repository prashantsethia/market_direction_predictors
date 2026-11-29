"""Unit tests for model-agnostic BTC direction predictor and CLI defaults."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from btc_predictor.cli import build_parser, format_forecast_table
from btc_predictor.data_fetcher import LiveMarketData
from btc_predictor.models import ForecastOutput
from btc_predictor.predictor import BtcDirectionPredictor, estimate_up_probability


class _FakeForecaster:
    name = "mock-forecaster"

    def __init__(self, forecast: np.ndarray, quantiles: np.ndarray) -> None:
        self._forecast = forecast
        self._quantiles = quantiles
        self.last_horizon: int | None = None

    def predict(self, context, horizon, past_only_covariates=None) -> ForecastOutput:
        self.last_horizon = horizon
        return ForecastOutput(forecast=self._forecast[:horizon], quantiles=self._quantiles[:horizon])


class TestPredictor(unittest.TestCase):
    def _sample_market_data(self, n: int = 64, current_price: float = 95000.0) -> LiveMarketData:
        ts = pd.date_range("2026-11-23T12:00:00Z", periods=n, freq="1min")
        closes = np.linspace(94900.0, current_price, n)
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "open": closes - 10.0,
                "high": closes + 25.0,
                "low": closes - 25.0,
                "close": closes,
                "volume": np.full(n, 3.5),
            }
        )
        return LiveMarketData(
            df=df,
            current_price=current_price,
            current_timestamp=ts[-1],
            source="mock",
        )

    def test_estimate_up_probability(self) -> None:
        deciles = np.array([94910, 94930, 94950, 94970, 95000, 95030, 95050, 95070, 95090], dtype=float)
        self.assertAlmostEqual(estimate_up_probability(deciles, 95000.0), 0.50, places=2)
        self.assertGreater(estimate_up_probability(deciles, 94900.0), 0.90)
        self.assertLess(estimate_up_probability(deciles, 95150.0), 0.10)

    def test_predict_next_minutes_default_15_minutes(self) -> None:
        current_price = 95000.0
        forecast = np.array(
            [
                95010, 95025, 94990, 94980, 95005,
                95040, 94995, 95015, 95030, 95050,
                95060, 94970, 95020, 95035, 95055,
            ],
            dtype=np.float32,
        )
        offsets = np.linspace(-80, 80, 9, dtype=np.float32)
        quantiles = forecast[:, None] + offsets[None, :]

        fake_model = _FakeForecaster(forecast, quantiles)
        predictor = BtcDirectionPredictor(forecaster=fake_model)
        result = predictor.predict_next_minutes(self._sample_market_data(current_price=current_price))

        self.assertEqual(result.model, "mock-forecaster")
        self.assertEqual(fake_model.last_horizon, 15)
        self.assertEqual(result.horizon_minutes, 15)
        self.assertEqual(len(result.minutes), 15)
        self.assertEqual(result.overall_direction, "UP")
        self.assertEqual(result.up_minutes_count, 11)
        self.assertEqual(result.down_minutes_count, 4)

        formatted = format_forecast_table(result)
        self.assertIn("Live 15-Minute Forecast", formatted)
        self.assertIn("15-Min Outlook:", formatted)
        self.assertIn("UP minutes: 11/15, DOWN minutes: 4/15", formatted)

    def test_predict_next_10_minutes_directions(self) -> None:
        current_price = 95000.0
        forecast = np.array(
            [95010, 95025, 94990, 94980, 95005, 95040, 94995, 95015, 95030, 95050],
            dtype=np.float32,
        )
        offsets = np.linspace(-80, 80, 9, dtype=np.float32)
        quantiles = forecast[:, None] + offsets[None, :]

        predictor = BtcDirectionPredictor(forecaster=_FakeForecaster(forecast, quantiles))
        result = predictor.predict_next_10_minutes(self._sample_market_data(current_price=current_price))

        self.assertEqual(result.model, "mock-forecaster")
        self.assertEqual(result.horizon_minutes, 10)
        self.assertEqual(len(result.minutes), 10)
        self.assertEqual(result.overall_direction, "UP")
        self.assertEqual(result.up_minutes_count, 7)
        self.assertEqual(result.down_minutes_count, 3)

    def test_invalid_horizon_raises(self) -> None:
        forecast = np.zeros(15, dtype=np.float32)
        quantiles = np.zeros((15, 9), dtype=np.float32)
        predictor = BtcDirectionPredictor(forecaster=_FakeForecaster(forecast, quantiles))
        with self.assertRaises(ValueError):
            predictor.predict_next_minutes(self._sample_market_data(), horizon=0)

    def test_cli_horizon_defaults(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.parse_args(["predict"]).horizon, 15)
        self.assertEqual(parser.parse_args(["watch"]).horizon, 15)
        self.assertEqual(parser.parse_args(["backtest"]).horizon, 15)
        self.assertEqual(parser.parse_args(["sweep"]).horizon, 15)
        self.assertEqual(parser.parse_args(["predict", "--horizon", "10"]).horizon, 10)


if __name__ == "__main__":
    unittest.main()
