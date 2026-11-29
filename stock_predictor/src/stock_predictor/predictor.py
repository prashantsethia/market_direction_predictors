"""Model-agnostic day-by-day stock direction predictor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from stock_predictor.data_fetcher import LiveStockData
from stock_predictor.models import BaseForecaster, create_forecaster

DEFAULT_HORIZON_DAYS = 10
Direction = Literal["UP", "DOWN", "FLAT"]
TargetMode = Literal["price", "returns"]

QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)


@dataclass(frozen=True)
class DayPrediction:
    day_offset: int
    target_date: str
    predicted_price: float
    quantile_10: float
    quantile_50: float
    quantile_90: float
    direction_vs_current: Direction
    step_direction: Direction
    pct_change_vs_current: float
    up_probability: float


@dataclass(frozen=True)
class StockForecastResult:
    symbol: str
    model: str
    source: str
    target_mode: TargetMode
    current_timestamp: str
    current_price: float
    context_length: int
    horizon_days: int
    overall_direction: Direction
    overall_pct_change: float
    up_days_count: int
    down_days_count: int
    days: list[DayPrediction]

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "days"},
            "days": [asdict(d) for d in self.days],
        }


def classify_direction(target: float, reference: float, tol: float = 1e-8) -> Direction:
    diff = target - reference
    if diff > tol:
        return "UP"
    if diff < -tol:
        return "DOWN"
    return "FLAT"


def estimate_up_probability(quantiles_9: np.ndarray, threshold: float) -> float:
    qs = np.asarray(quantiles_9, dtype=np.float64)
    if qs.shape != (9,):
        raise ValueError(f"Expected 9 quantile values (0.1..0.9), got shape {qs.shape}")
    qs = np.maximum.accumulate(qs)
    if threshold <= qs[0]:
        return 0.95
    if threshold >= qs[-1]:
        return 0.05
    cdf_at_threshold = float(np.interp(threshold, qs, QUANTILE_LEVELS))
    return float(np.clip(1.0 - cdf_at_threshold, 0.01, 0.99))


def build_past_only_covariates(df: pd.DataFrame, include_log_price: bool = False) -> np.ndarray:
    log_vol = np.log1p(np.maximum(df["volume"].to_numpy(dtype=np.float32), 0.0))
    close = np.maximum(df["close"].to_numpy(dtype=np.float32), 1e-6)
    rel_range = (df["high"].to_numpy(dtype=np.float32) - df["low"].to_numpy(dtype=np.float32)) / close
    channels = [log_vol, rel_range]
    if include_log_price:
        channels.append(np.log(close))
    return np.stack(channels, axis=0).astype(np.float32)


class StockDirectionPredictor:
    """Predicts stock UP/DOWN direction for each of the next N trading days (default: 10)."""

    def __init__(self, forecaster: BaseForecaster | None = None) -> None:
        self.forecaster = forecaster or create_forecaster("timesfm3")

    def predict_next_days(
        self,
        stock_data: LiveStockData,
        horizon: int = DEFAULT_HORIZON_DAYS,
        context_length: int = 250,
        use_covariates: bool = False,
        target: TargetMode = "price",
    ) -> StockForecastResult:
        """Forecast daily prices and UP/DOWN directions for the next `horizon` trading days."""
        if horizon <= 0:
            raise ValueError(f"horizon must be a positive integer, got {horizon}.")
        df = stock_data.df.tail(context_length).copy()
        if len(df) < 32:
            raise ValueError(f"Need at least 32 daily points for reliable context, got {len(df)}.")

        closes = df["close"].to_numpy(dtype=np.float64).copy()
        current_price = float(stock_data.current_price)
        closes[-1] = current_price

        if target == "price":
            model_context = closes.astype(np.float32)
            past_cov = build_past_only_covariates(df) if use_covariates else None
        elif target == "returns":
            safe_closes = np.maximum(closes, 1e-6)
            model_context = np.diff(np.log(safe_closes)).astype(np.float32)
            past_cov = (
                build_past_only_covariates(df.iloc[1:].reset_index(drop=True), include_log_price=True)
                if use_covariates
                else None
            )
        else:
            raise ValueError(f"Unsupported target mode '{target}'. Choose 'price' or 'returns'.")

        out = self.forecaster.predict(
            context=model_context,
            horizon=horizon,
            past_only_covariates=past_cov,
        )

        if target == "returns":
            cum_forecast = np.cumsum(out.forecast)
            cum_quantiles = np.cumsum(out.quantiles, axis=0)
            price_forecast = current_price * np.exp(cum_forecast)
            price_quantiles = current_price * np.exp(cum_quantiles)
            prob_inputs = cum_quantiles
            prob_threshold = 0.0
        else:
            price_forecast = out.forecast
            price_quantiles = out.quantiles
            prob_inputs = out.quantiles
            prob_threshold = current_price

        last_date = pd.Timestamp(df["date"].iloc[-1])
        future_bdays = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=horizon)

        days: list[DayPrediction] = []
        prev_price = current_price

        for step in range(horizon):
            pred_price = float(price_forecast[step])
            q_row = price_quantiles[step]
            dir_vs_curr = classify_direction(pred_price, current_price)
            step_dir = classify_direction(pred_price, prev_price)
            pct_chg = ((pred_price - current_price) / current_price) * 100.0
            up_prob = estimate_up_probability(prob_inputs[step], prob_threshold)

            days.append(
                DayPrediction(
                    day_offset=step + 1,
                    target_date=future_bdays[step].strftime("%Y-%m-%d"),
                    predicted_price=pred_price,
                    quantile_10=float(q_row[0]),
                    quantile_50=float(q_row[4]),
                    quantile_90=float(q_row[8]),
                    direction_vs_current=dir_vs_curr,
                    step_direction=step_dir,
                    pct_change_vs_current=pct_chg,
                    up_probability=up_prob,
                )
            )
            prev_price = pred_price

        up_count = sum(1 for d in days if d.direction_vs_current == "UP")
        down_count = sum(1 for d in days if d.direction_vs_current == "DOWN")

        return StockForecastResult(
            symbol=stock_data.symbol,
            model=self.forecaster.name,
            source=stock_data.source,
            target_mode=target,
            current_timestamp=stock_data.current_timestamp.isoformat(),
            current_price=current_price,
            context_length=len(closes),
            horizon_days=horizon,
            overall_direction=days[-1].direction_vs_current,
            overall_pct_change=days[-1].pct_change_vs_current,
            up_days_count=up_count,
            down_days_count=down_count,
            days=days,
        )

    def predict_next_5_days(
        self,
        stock_data: LiveStockData,
        context_length: int = 250,
        use_covariates: bool = False,
        target: TargetMode = "price",
    ) -> StockForecastResult:
        """Backward-compatible helper for a fixed 5-day forecast."""
        return self.predict_next_days(
            stock_data=stock_data,
            horizon=5,
            context_length=context_length,
            use_covariates=use_covariates,
            target=target,
        )
