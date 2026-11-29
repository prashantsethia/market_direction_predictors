"""Rolling-window directional accuracy backtester, confidence filtering, and distribution reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from btc_predictor.data_fetcher import LiveMarketData
from btc_predictor.predictor import (
    DEFAULT_HORIZON_MINUTES,
    BtcDirectionPredictor,
    MinutePrediction,
    classify_direction,
)

DEFAULT_CONTEXT_LENGTHS = (100, 250, 500, 1000, 2000, 5000, 10000)
ScoreMetric = Literal["confidence", "magnitude"]


@dataclass(frozen=True)
class HistogramBin:
    bin_start: float
    bin_end: float
    count: int
    pct: float


@dataclass(frozen=True)
class BacktestSummary:
    context_length: int
    horizon_minutes: int
    score_by: ScoreMetric
    min_score: float
    windows_evaluated: int
    total_minute_predictions: int
    selected_minute_predictions: int
    minute_discarded_pct: float
    minute_directional_accuracy: float
    selected_horizon_predictions: int
    horizon_discarded_pct: float
    horizon_directional_accuracy: float
    mean_absolute_error_usd: float
    mean_absolute_pct_error: float
    all_minute_scores: tuple[float, ...]
    histogram: tuple[HistogramBin, ...]


def compute_prediction_score(pred: MinutePrediction, score_by: ScoreMetric = "confidence") -> float:
    if score_by == "confidence":
        return float(max(pred.up_probability, 1.0 - pred.up_probability))
    if score_by == "magnitude":
        return float(abs(pred.pct_change_vs_current))
    raise ValueError(f"Unsupported score_by '{score_by}'. Choose 'confidence' or 'magnitude'.")


def build_score_histogram(
    scores: Sequence[float],
    score_by: ScoreMetric = "confidence",
    bins: int = 9,
) -> tuple[HistogramBin, ...]:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return ()
    if score_by == "confidence":
        edges = np.linspace(0.50, 0.95, bins + 1)
    else:
        hi = float(np.max(arr))
        edges = np.linspace(0.0, hi if hi > 0 else 1.0, bins + 1)
    counts, bin_edges = np.histogram(arr, bins=edges)
    total = int(arr.size)
    return tuple(
        HistogramBin(
            bin_start=float(bin_edges[i]),
            bin_end=float(bin_edges[i + 1]),
            count=int(counts[i]),
            pct=(int(counts[i]) / total) * 100.0,
        )
        for i in range(len(counts))
    )


def format_histogram(histogram: Sequence[HistogramBin], score_by: ScoreMetric, min_score: float) -> str:
    if not histogram:
        return "No prediction scores recorded."
    max_count = max(b.count for b in histogram) or 1
    bar_width = 28
    unit = "" if score_by == "confidence" else "%"
    lines = [
        f"Prediction Value Distribution (metric={score_by}, threshold>={min_score:.2f}{unit}, all samples):",
    ]
    for b in histogram:
        bar_len = int(round((b.count / max_count) * bar_width))
        bar = "#" * bar_len
        marker = " *" if b.bin_end > min_score else "  "
        lines.append(
            f"  [{b.bin_start:5.2f}{unit}, {b.bin_end:5.2f}{unit}){marker} "
            f"{b.count:>5d} ({b.pct:5.1f}%) | {bar}"
        )
    lines.append("  (* indicates bins overlapping selected threshold)")
    return "\n".join(lines)


def run_rolling_backtest(
    df: pd.DataFrame,
    predictor: BtcDirectionPredictor,
    context_length: int = 256,
    num_windows: int = 10,
    stride: int = 5,
    use_covariates: bool = False,
    min_start_index: int | None = None,
    score_by: ScoreMetric = "confidence",
    min_score: float = 0.60,
    horizon: int = DEFAULT_HORIZON_MINUTES,
) -> BacktestSummary:
    if horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon}.")
    effective_start = max(context_length, min_start_index or context_length)
    min_required = effective_start + horizon
    if len(df) < min_required:
        raise ValueError(f"Need at least {min_required} candles for backtest, got {len(df)}.")

    max_end = len(df) - horizon
    start_indices = list(range(effective_start, max_end + 1, stride))
    if not start_indices:
        raise ValueError("No valid evaluation windows found.")

    selected = start_indices[-num_windows:]
    all_minute_scores: list[float] = []
    selected_minutes = 0
    correct_minutes = 0
    total_minutes = 0
    selected_horizon = 0
    correct_horizon = 0
    abs_errors: list[float] = []
    pct_errors: list[float] = []

    for split_idx in selected:
        hist_df = df.iloc[split_idx - context_length : split_idx].reset_index(drop=True)
        future_df = df.iloc[split_idx : split_idx + horizon].reset_index(drop=True)
        current_price = float(hist_df["close"].iloc[-1])

        market_data = LiveMarketData(
            df=hist_df,
            current_price=current_price,
            current_timestamp=pd.Timestamp(hist_df["timestamp"].iloc[-1]),
            source="backtest",
        )
        result = predictor.predict_next_minutes(
            market_data=market_data,
            horizon=horizon,
            context_length=context_length,
            use_covariates=use_covariates,
        )

        actual_closes = future_df["close"].to_numpy(dtype=np.float64)
        for idx, pred_min in enumerate(result.minutes):
            score = compute_prediction_score(pred_min, score_by=score_by)
            all_minute_scores.append(score)
            total_minutes += 1

            actual_price = float(actual_closes[idx])
            if score >= min_score:
                selected_minutes += 1
                actual_dir = classify_direction(actual_price, current_price)
                if pred_min.direction_vs_current == actual_dir:
                    correct_minutes += 1
                err = abs(pred_min.predicted_price - actual_price)
                abs_errors.append(err)
                pct_errors.append((err / actual_price) * 100.0)

        horizon_score = compute_prediction_score(result.minutes[-1], score_by=score_by)
        if horizon_score >= min_score:
            selected_horizon += 1
            if result.overall_direction == classify_direction(float(actual_closes[-1]), current_price):
                correct_horizon += 1

    total_windows = len(selected)
    minute_discarded_pct = ((total_minutes - selected_minutes) / total_minutes) * 100.0 if total_minutes else 0.0
    horizon_discarded_pct = ((total_windows - selected_horizon) / total_windows) * 100.0 if total_windows else 0.0

    minute_acc = (correct_minutes / selected_minutes) if selected_minutes > 0 else float("nan")
    horizon_acc = (correct_horizon / selected_horizon) if selected_horizon > 0 else float("nan")
    mae = float(np.mean(abs_errors)) if abs_errors else float("nan")
    mape = float(np.mean(pct_errors)) if pct_errors else float("nan")

    return BacktestSummary(
        context_length=context_length,
        horizon_minutes=horizon,
        score_by=score_by,
        min_score=min_score,
        windows_evaluated=total_windows,
        total_minute_predictions=total_minutes,
        selected_minute_predictions=selected_minutes,
        minute_discarded_pct=minute_discarded_pct,
        minute_directional_accuracy=minute_acc,
        selected_horizon_predictions=selected_horizon,
        horizon_discarded_pct=horizon_discarded_pct,
        horizon_directional_accuracy=horizon_acc,
        mean_absolute_error_usd=mae,
        mean_absolute_pct_error=mape,
        all_minute_scores=tuple(all_minute_scores),
        histogram=build_score_histogram(all_minute_scores, score_by=score_by),
    )


def run_context_length_sweep(
    df: pd.DataFrame,
    predictor: BtcDirectionPredictor,
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_LENGTHS,
    num_windows: int = 100,
    stride: int = 60,
    use_covariates: bool = False,
    score_by: ScoreMetric = "confidence",
    min_score: float = 0.60,
    output_csv: str | Path | None = None,
    horizon: int = DEFAULT_HORIZON_MINUTES,
) -> list[BacktestSummary]:
    if horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon}.")
    ordered_lengths = sorted(set(int(c) for c in context_lengths))
    if not ordered_lengths or ordered_lengths[0] < 32:
        raise ValueError("All context lengths must be >= 32.")

    max_ctx = ordered_lengths[-1]
    results: list[BacktestSummary] = []

    for ctx_len in ordered_lengths:
        summary = run_rolling_backtest(
            df=df,
            predictor=predictor,
            context_length=ctx_len,
            num_windows=num_windows,
            stride=stride,
            use_covariates=use_covariates,
            min_start_index=max_ctx,
            score_by=score_by,
            min_score=min_score,
            horizon=horizon,
        )
        results.append(summary)

    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {k: v for k, v in asdict(r).items() if k not in ("all_minute_scores", "histogram")}
            for r in results
        ]
        pd.DataFrame(rows).to_csv(out, index=False)

    return results
