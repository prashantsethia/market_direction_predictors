"""Model-agnostic minute-by-minute Bitcoin direction predictor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from btc_predictor.data_fetcher import LiveMarketData
from btc_predictor.models import BaseForecaster, create_forecaster

DEFAULT_HORIZON_MINUTES = 15
Direction = Literal["UP", "DOWN", "FLAT"]

QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)


@dataclass(frozen=True)
class MinutePrediction:
    """Prediction for a single future minute (t + 1 .. t + horizon)."""

    minute_offset: int
    timestamp: str
    predicted_price: float
    quantile_10: float
    quantile_50: float
    quantile_90: float
    direction_vs_current: Direction
    step_direction: Direction
    pct_change_vs_current: float
    up_probability: float


@dataclass(frozen=True)
class ForecastResult:
    """Complete Bitcoin directional forecast."""

    model: str
    source: str
    current_timestamp: str
    current_price: float
    context_length: int
    horizon_minutes: int
    overall_direction: Direction
    overall_pct_change: float
    up_minutes_count: int
    down_minutes_count: int
    minutes: list[MinutePrediction]

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "minutes"},
            "minutes": [asdict(m) for m in self.minutes],
        }


def classify_direction(target: float, reference: float, tol: float = 1e-8) -> Direction:
    diff = target - reference
    if diff > tol:
        return "UP"
    if diff < -tol:
        return "DOWN"
    return "FLAT"


def estimate_up_probability(quantiles_9: np.ndarray, current_price: float) -> float:
    """Estimate P(future_price > current_price) from 9 deciles (0.1..0.9)."""
    qs = np.asarray(quantiles_9, dtype=np.float64)
    if qs.shape != (9,):
        raise ValueError(f"Expected 9 quantile values (0.1..0.9), got shape {qs.shape}")
    qs = np.maximum.accumulate(qs)
    if current_price <= qs[0]:
        return 0.95
    if current_price >= qs[-1]:
        return 0.05
    cdf_at_current = float(np.interp(current_price, qs, QUANTILE_LEVELS))
    return float(np.clip(1.0 - cdf_at_current, 0.01, 0.99))


def build_past_only_covariates(df: pd.DataFrame) -> np.ndarray:
    """Build 2-channel past-only covariates: log1p(volume) and relative candle range."""
    log_vol = np.log1p(np.maximum(df["volume"].to_numpy(dtype=np.float32), 0.0))
    close = np.maximum(df["close"].to_numpy(dtype=np.float32), 1e-6)
    rel_range = (df["high"].to_numpy(dtype=np.float32) - df["low"].to_numpy(dtype=np.float32)) / close
    return np.stack([log_vol, rel_range], axis=0).astype(np.float32)


class BtcDirectionPredictor:
    """Predicts Bitcoin UP/DOWN direction for each of the next N minutes (default: 15)."""

    def __init__(self, forecaster: BaseForecaster | None = None) -> None:
        self.forecaster = forecaster or create_forecaster("timesfm3")

    def predict_next_minutes(
        self,
        market_data: LiveMarketData,
        horizon: int = DEFAULT_HORIZON_MINUTES,
        context_length: int = 512,
        use_covariates: bool = False,
    ) -> ForecastResult:
        """Forecast minute prices and UP/DOWN directions for the next `horizon` minutes."""
        if horizon <= 0:
            raise ValueError(f"horizon must be a positive integer, got {horizon}.")
        df = market_data.df.tail(context_length).copy()
        if len(df) < 32:
            raise ValueError(f"Need at least 32 1-minute points for reliable context, got {len(df)}.")

        closes = df["close"].to_numpy(dtype=np.float32).copy()
        closes[-1] = np.float32(market_data.current_price)

        past_cov = build_past_only_covariates(df) if use_covariates else None
        out = self.forecaster.predict(
            context=closes,
            horizon=horizon,
            past_only_covariates=past_cov,
        )

        last_candle_ts = pd.Timestamp(df["timestamp"].iloc[-1])
        current_price = float(market_data.current_price)
        minutes: list[MinutePrediction] = []
        prev_price = current_price

        for step in range(horizon):
            pred_price = float(out.forecast[step])
            q_row = out.quantiles[step]
            dir_vs_curr = classify_direction(pred_price, current_price)
            step_dir = classify_direction(pred_price, prev_price)
            pct_chg = ((pred_price - current_price) / current_price) * 100.0
            up_prob = estimate_up_probability(q_row, current_price)
            target_ts = (last_candle_ts + pd.Timedelta(minutes=step + 1)).isoformat()

            minutes.append(
                MinutePrediction(
                    minute_offset=step + 1,
                    timestamp=target_ts,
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

        up_count = sum(1 for m in minutes if m.direction_vs_current == "UP")
        down_count = sum(1 for m in minutes if m.direction_vs_current == "DOWN")

        return ForecastResult(
            model=self.forecaster.name,
            source=market_data.source,
            current_timestamp=market_data.current_timestamp.isoformat(),
            current_price=current_price,
            context_length=len(closes),
            horizon_minutes=horizon,
            overall_direction=minutes[-1].direction_vs_current,
            overall_pct_change=minutes[-1].pct_change_vs_current,
            up_minutes_count=up_count,
            down_minutes_count=down_count,
            minutes=minutes,
        )

    def predict_next_10_minutes(
        self,
        market_data: LiveMarketData,
        context_length: int = 512,
        use_covariates: bool = False,
    ) -> ForecastResult:
        """Backward-compatible helper for a fixed 10-minute forecast."""
        return self.predict_next_minutes(
            market_data=market_data,
            horizon=10,
            context_length=context_length,
            use_covariates=use_covariates,
        )
