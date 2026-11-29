"""Unit tests for multi-symbol sweep, confidence filtering, and score histogram."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock_predictor.backtest import format_histogram, run_multi_symbol_sweep, run_symbol_backtest
from stock_predictor.models import ForecastOutput
from stock_predictor.predictor import StockDirectionPredictor


class _MixedConfidenceForecaster:
    name = "mock-mixed"

    def __init__(self) -> None:
        self.call_idx = 0

    def predict(self, context, horizon, past_only_covariates=None) -> ForecastOutput:
        last = float(context[-1])
        self.call_idx += 1
        if self.call_idx % 2 == 1:
            forecast = last + np.arange(1, horizon + 1, dtype=np.float32) * 0.5
            quantiles = forecast[:, None] + np.linspace(0.2, 1.0, 9, dtype=np.float32)[None, :]
        else:
            forecast = last - np.arange(1, horizon + 1, dtype=np.float32) * 0.05
            quantiles = np.broadcast_to(
                last + np.linspace(-1.0, 1.0, 9, dtype=np.float32)[None, :],
                (horizon, 9),
            ).copy()
        return ForecastOutput(forecast=forecast, quantiles=quantiles)


class TestStockBacktestSweep(unittest.TestCase):
    def _uptrend_df(self, n: int = 530, offset: float = 0.0) -> pd.DataFrame:
        dates = pd.bdate_range("2024-11-01", periods=n)
        closes = 100.0 + offset + np.arange(n, dtype=float) * 0.2
        return pd.DataFrame(
            {
                "date": dates,
                "open": closes - 0.3,
                "high": closes + 0.8,
                "low": closes - 0.8,
                "close": closes,
                "volume": np.full(n, 1_500_000.0),
            }
        )

    def test_filtered_accuracy_discard_pct_and_histogram(self) -> None:
        df = self._uptrend_df(200)
        predictor = StockDirectionPredictor(forecaster=_MixedConfidenceForecaster())

        res = run_symbol_backtest(
            symbol="GOOG",
            df=df,
            predictor=predictor,
            context_length=50,
            num_windows=4,
            stride=1,
            score_by="confidence",
            min_score=0.70,
        )

        self.assertEqual(res.horizon_days, 10)
        self.assertEqual(res.total_day_predictions, 40)
        self.assertEqual(res.selected_day_predictions, 20)
        self.assertAlmostEqual(res.day_discarded_pct, 50.0)
        self.assertAlmostEqual(res.day_directional_accuracy, 1.0)
        self.assertAlmostEqual(res.horizon_discarded_pct, 50.0)
        self.assertAlmostEqual(res.horizon_directional_accuracy, 1.0)

        self.assertEqual(sum(b.count for b in res.histogram), 40)
        hist_text = format_histogram(res.histogram, score_by="confidence", min_score=0.70)
        self.assertIn("Prediction Value Distribution", hist_text)

    def test_custom_horizon_backtest(self) -> None:
        df = self._uptrend_df(200)
        predictor = StockDirectionPredictor(forecaster=_MixedConfidenceForecaster())

        res = run_symbol_backtest(
            symbol="GOOG",
            df=df,
            predictor=predictor,
            context_length=50,
            num_windows=4,
            stride=1,
            score_by="confidence",
            min_score=0.70,
            horizon=5,
        )

        self.assertEqual(res.horizon_days, 5)
        self.assertEqual(res.total_day_predictions, 20)
        self.assertEqual(res.selected_day_predictions, 10)
        self.assertAlmostEqual(res.horizon_discarded_pct, 50.0)
        self.assertAlmostEqual(res.horizon_directional_accuracy, 1.0)

    def test_all_discarded_returns_nan_without_error(self) -> None:
        df = self._uptrend_df(120)
        predictor = StockDirectionPredictor(forecaster=_MixedConfidenceForecaster())

        res = run_symbol_backtest(
            symbol="COIN",
            df=df,
            predictor=predictor,
            context_length=50,
            num_windows=2,
            stride=1,
            score_by="confidence",
            min_score=0.99,
        )
        self.assertEqual(res.selected_day_predictions, 0)
        self.assertAlmostEqual(res.day_discarded_pct, 100.0)
        self.assertTrue(math.isnan(res.day_directional_accuracy))

    def test_multi_symbol_sweep_50_to_500(self) -> None:
        symbols = ["GOOG", "META", "AWK", "WM", "COIN"]
        predictor = StockDirectionPredictor(forecaster=_MixedConfidenceForecaster())

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_dir = Path(tmpdir)
            for idx, sym in enumerate(symbols):
                df = self._uptrend_df(530, offset=idx * 20.0)
                df.insert(0, "symbol", sym)
                df.to_csv(csv_dir / f"{sym}_2y.csv", index=False)

            out_csv = csv_dir / "stock_sweep_results.csv"
            ctx_lengths = [50, 100, 250, 500]
            results = run_multi_symbol_sweep(
                symbols=symbols,
                csv_dir=csv_dir,
                predictor=predictor,
                context_lengths=ctx_lengths,
                num_windows=4,
                stride=1,
                score_by="confidence",
                min_score=0.70,
                output_csv=out_csv,
            )

            self.assertEqual(len(results), len(symbols) * len(ctx_lengths))
            self.assertTrue(all(r.horizon_days == 10 for r in results))
            self.assertTrue(out_csv.exists())
            saved = pd.read_csv(out_csv)
            self.assertIn("day_discarded_pct", saved.columns)
            self.assertIn("horizon_days", saved.columns)
            self.assertIn("horizon_directional_accuracy", saved.columns)


if __name__ == "__main__":
    unittest.main()
