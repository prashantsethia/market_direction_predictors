"""Unit tests for rolling-window backtest, confidence filtering, and score histogram."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from btc_predictor.backtest import format_histogram, run_context_length_sweep, run_rolling_backtest
from btc_predictor.data_fetcher import load_history_csv
from btc_predictor.models import ForecastOutput
from btc_predictor.predictor import BtcDirectionPredictor


class _MixedConfidenceForecaster:
    name = "mock-mixed"

    def __init__(self) -> None:
        self.call_idx = 0

    def predict(self, context, horizon, past_only_covariates=None) -> ForecastOutput:
        last = float(context[-1])
        self.call_idx += 1
        if self.call_idx % 2 == 1:
            forecast = last + np.arange(1, horizon + 1, dtype=np.float32) * 5.0
            quantiles = forecast[:, None] + np.linspace(2.0, 10.0, 9, dtype=np.float32)[None, :]
        else:
            forecast = last - np.arange(1, horizon + 1, dtype=np.float32) * 0.5
            quantiles = np.broadcast_to(
                last + np.linspace(-10.0, 10.0, 9, dtype=np.float32)[None, :],
                (horizon, 9),
            ).copy()
        return ForecastOutput(forecast=forecast, quantiles=quantiles)


class TestBacktest(unittest.TestCase):
    def _uptrend_df(self, n: int = 300) -> pd.DataFrame:
        ts = pd.date_range("2026-11-23T00:00:00Z", periods=n, freq="1min")
        closes = 90000.0 + np.arange(n, dtype=float) * 10.0
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": closes - 2.0,
                "high": closes + 5.0,
                "low": closes - 5.0,
                "close": closes,
                "volume": np.ones(n),
            }
        )

    def test_filtered_accuracy_discard_pct_and_histogram(self) -> None:
        df = self._uptrend_df(120)
        predictor = BtcDirectionPredictor(forecaster=_MixedConfidenceForecaster())
        summary = run_rolling_backtest(
            df,
            predictor,
            context_length=40,
            num_windows=4,
            stride=5,
            score_by="confidence",
            min_score=0.70,
        )

        self.assertEqual(summary.horizon_minutes, 15)
        self.assertEqual(summary.windows_evaluated, 4)
        self.assertEqual(summary.total_minute_predictions, 60)
        self.assertEqual(summary.selected_minute_predictions, 30)
        self.assertAlmostEqual(summary.minute_discarded_pct, 50.0)
        self.assertAlmostEqual(summary.minute_directional_accuracy, 1.0)
        self.assertAlmostEqual(summary.horizon_discarded_pct, 50.0)
        self.assertAlmostEqual(summary.horizon_directional_accuracy, 1.0)

        self.assertEqual(sum(b.count for b in summary.histogram), 60)
        hist_text = format_histogram(summary.histogram, score_by="confidence", min_score=0.70)
        self.assertIn("Prediction Value Distribution", hist_text)

    def test_custom_horizon_backtest(self) -> None:
        df = self._uptrend_df(120)
        predictor = BtcDirectionPredictor(forecaster=_MixedConfidenceForecaster())
        summary = run_rolling_backtest(
            df,
            predictor,
            context_length=40,
            num_windows=4,
            stride=5,
            score_by="confidence",
            min_score=0.70,
            horizon=10,
        )

        self.assertEqual(summary.horizon_minutes, 10)
        self.assertEqual(summary.total_minute_predictions, 40)
        self.assertEqual(summary.selected_minute_predictions, 20)
        self.assertAlmostEqual(summary.horizon_discarded_pct, 50.0)
        self.assertAlmostEqual(summary.horizon_directional_accuracy, 1.0)

    def test_all_discarded_returns_nan_without_error(self) -> None:
        df = self._uptrend_df(120)
        predictor = BtcDirectionPredictor(forecaster=_MixedConfidenceForecaster())
        summary = run_rolling_backtest(
            df,
            predictor,
            context_length=40,
            num_windows=2,
            stride=5,
            score_by="confidence",
            min_score=0.99,
        )
        self.assertEqual(summary.selected_minute_predictions, 0)
        self.assertAlmostEqual(summary.minute_discarded_pct, 100.0)
        self.assertTrue(math.isnan(summary.minute_directional_accuracy))

    def test_context_length_sweep_and_csv_roundtrip(self) -> None:
        df = self._uptrend_df(300)
        predictor = BtcDirectionPredictor(forecaster=_MixedConfidenceForecaster())

        with tempfile.TemporaryDirectory() as tmpdir:
            hist_csv = Path(tmpdir) / "btc_1m.csv"
            results_csv = Path(tmpdir) / "sweep_results.csv"
            df.to_csv(hist_csv, index=False)

            loaded = load_history_csv(hist_csv)
            results = run_context_length_sweep(
                df=loaded,
                predictor=predictor,
                context_lengths=[50, 100, 200],
                num_windows=4,
                stride=10,
                score_by="confidence",
                min_score=0.70,
                output_csv=results_csv,
            )

            self.assertEqual([r.context_length for r in results], [50, 100, 200])
            self.assertTrue(all(r.horizon_minutes == 15 for r in results))
            self.assertTrue(results_csv.exists())
            saved = pd.read_csv(results_csv)
            self.assertEqual(len(saved), 3)
            self.assertIn("minute_discarded_pct", saved.columns)
            self.assertIn("horizon_minutes", saved.columns)
            self.assertIn("horizon_directional_accuracy", saved.columns)


if __name__ == "__main__":
    unittest.main()
