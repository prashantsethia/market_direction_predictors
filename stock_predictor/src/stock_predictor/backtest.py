"""Rolling-window backtester, confidence filtering, and distribution reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from stock_predictor.data_fetcher import LiveStockData, load_stock_csv
from stock_predictor.predictor import (
    DEFAULT_HORIZON_DAYS,
    DayPrediction,
    StockDirectionPredictor,
    TargetMode,
    classify_direction,
)

DEFAULT_CONTEXT_LENGTHS = (50, 100, 150, 200, 300, 400, 500)
ScoreMetric = Literal["confidence", "magnitude"]


@dataclass(frozen=True)
class HistogramBin:
    bin_start: float
    bin_end: float
    count: int
    pct: float


@dataclass(frozen=True)
class SymbolBacktestResult:
    symbol: str
    target_mode: TargetMode
    context_length: int
    horizon_days: int
    score_by: ScoreMetric
    min_score: float
    windows_evaluated: int
    total_day_predictions: int
    selected_day_predictions: int
    day_discarded_pct: float
    day_directional_accuracy: float
    selected_horizon_predictions: int
    horizon_discarded_pct: float
    horizon_directional_accuracy: float
    mean_absolute_error_usd: float
    mean_absolute_pct_error: float
    all_day_scores: tuple[float, ...]
    histogram: tuple[HistogramBin, ...]


def compute_prediction_score(pred: DayPrediction, score_by: ScoreMetric = "confidence") -> float:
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


def run_symbol_backtest(
    symbol: str,
    df: pd.DataFrame,
    predictor: StockDirectionPredictor,
    context_length: int = 200,
    num_windows: int = 25,
    stride: int = 5,
    use_covariates: bool = False,
    target: TargetMode = "price",
    min_start_index: int | None = None,
    score_by: ScoreMetric = "confidence",
    min_score: float = 0.60,
    horizon: int = DEFAULT_HORIZON_DAYS,
) -> SymbolBacktestResult:
    if horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon}.")
    effective_start = max(context_length, min_start_index or context_length)
    min_required = effective_start + horizon
    if len(df) < min_required:
        raise ValueError(
            f"{symbol}: need at least {min_required} daily rows for context={context_length}, got {len(df)}."
        )

    max_end = len(df) - horizon
    start_indices = list(range(effective_start, max_end + 1, stride))
    if not start_indices:
        raise ValueError(f"{symbol}: no valid evaluation windows found.")

    selected = start_indices[-num_windows:]
    all_day_scores: list[float] = []
    selected_days = 0
    correct_days = 0
    total_days = 0
    selected_horizon = 0
    correct_horizon = 0
    abs_errors: list[float] = []
    pct_errors: list[float] = []

    for split_idx in selected:
        hist_df = df.iloc[split_idx - context_length : split_idx].reset_index(drop=True)
        future_df = df.iloc[split_idx : split_idx + horizon].reset_index(drop=True)
        current_price = float(hist_df["close"].iloc[-1])

        stock_data = LiveStockData(
            symbol=symbol,
            df=hist_df,
            current_price=current_price,
            current_timestamp=pd.Timestamp(hist_df["date"].iloc[-1]),
            source="backtest",
        )
        result = predictor.predict_next_days(
            stock_data=stock_data,
            horizon=horizon,
            context_length=context_length,
            use_covariates=use_covariates,
            target=target,
        )

        actual_closes = future_df["close"].to_numpy(dtype=np.float64)
        for idx, pred_day in enumerate(result.days):
            score = compute_prediction_score(pred_day, score_by=score_by)
            all_day_scores.append(score)
            total_days += 1

            actual_price = float(actual_closes[idx])
            if score >= min_score:
                selected_days += 1
                actual_dir = classify_direction(actual_price, current_price)
                if pred_day.direction_vs_current == actual_dir:
                    correct_days += 1
                err = abs(pred_day.predicted_price - actual_price)
                abs_errors.append(err)
                pct_errors.append((err / actual_price) * 100.0)

        horizon_score = compute_prediction_score(result.days[-1], score_by=score_by)
        if horizon_score >= min_score:
            selected_horizon += 1
            if result.overall_direction == classify_direction(float(actual_closes[-1]), current_price):
                correct_horizon += 1

    total_windows = len(selected)
    day_discarded_pct = ((total_days - selected_days) / total_days) * 100.0 if total_days else 0.0
    horizon_discarded_pct = ((total_windows - selected_horizon) / total_windows) * 100.0 if total_windows else 0.0

    day_acc = (correct_days / selected_days) if selected_days > 0 else float("nan")
    horizon_acc = (correct_horizon / selected_horizon) if selected_horizon > 0 else float("nan")
    mae = float(np.mean(abs_errors)) if abs_errors else float("nan")
    mape = float(np.mean(pct_errors)) if pct_errors else float("nan")

    return SymbolBacktestResult(
        symbol=symbol,
        target_mode=target,
        context_length=context_length,
        horizon_days=horizon,
        score_by=score_by,
        min_score=min_score,
        windows_evaluated=total_windows,
        total_day_predictions=total_days,
        selected_day_predictions=selected_days,
        day_discarded_pct=day_discarded_pct,
        day_directional_accuracy=day_acc,
        selected_horizon_predictions=selected_horizon,
        horizon_discarded_pct=horizon_discarded_pct,
        horizon_directional_accuracy=horizon_acc,
        mean_absolute_error_usd=mae,
        mean_absolute_pct_error=mape,
        all_day_scores=tuple(all_day_scores),
        histogram=build_score_histogram(all_day_scores, score_by=score_by),
    )


def run_multi_symbol_sweep(
    symbols: Sequence[str],
    csv_dir: str | Path,
    predictor: StockDirectionPredictor,
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_LENGTHS,
    num_windows: int = 20,
    stride: int = 1,
    use_covariates: bool = False,
    target: TargetMode = "price",
    score_by: ScoreMetric = "confidence",
    min_score: float = 0.60,
    output_csv: str | Path | None = None,
    horizon: int = DEFAULT_HORIZON_DAYS,
) -> list[SymbolBacktestResult]:
    if horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon}.")
    ordered_lengths = sorted(set(int(c) for c in context_lengths))
    if not ordered_lengths or ordered_lengths[0] < 32:
        raise ValueError("All context lengths must be >= 32.")

    base_dir = Path(csv_dir)
    combined_csv = base_dir / "stocks_2y.csv"
    all_results: list[SymbolBacktestResult] = []

    for sym in symbols:
        sym_upper = sym.upper().strip()
        sym_csv = base_dir / f"{sym_upper}_2y.csv"
        if sym_csv.exists():
            df = load_stock_csv(sym_csv)
        elif combined_csv.exists():
            df = load_stock_csv(combined_csv, symbol=sym_upper)
        else:
            raise FileNotFoundError(
                f"No static CSV found for {sym_upper} in {base_dir} "
                f"(expected {sym_csv.name} or {combined_csv.name})."
            )

        max_ctx = ordered_lengths[-1]
        aligned_start = max_ctx if len(df) >= max_ctx + horizon else None

        for ctx_len in ordered_lengths:
            if len(df) < ctx_len + horizon:
                continue
            res = run_symbol_backtest(
                symbol=sym_upper,
                df=df,
                predictor=predictor,
                context_length=ctx_len,
                num_windows=num_windows,
                stride=stride,
                use_covariates=use_covariates,
                target=target,
                min_start_index=aligned_start,
                score_by=score_by,
                min_score=min_score,
                horizon=horizon,
            )
            all_results.append(res)

    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {k: v for k, v in asdict(r).items() if k not in ("all_day_scores", "histogram")}
            for r in all_results
        ]
        pd.DataFrame(rows).to_csv(out, index=False)

    return all_results
