"""Pluggable forecasting model interface and backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

BackendType = Literal["pytorch", "mlx"]


@dataclass(frozen=True)
class ForecastOutput:
    """Standardized forecast output returned by any BaseForecaster backend."""

    forecast: np.ndarray   # shape (horizon,)
    quantiles: np.ndarray  # shape (horizon, 9) for deciles 0.1..0.9


class BaseForecaster(Protocol):
    """Model-agnostic protocol for time-series forecasting backends."""

    @property
    def name(self) -> str: ...

    def predict(
        self,
        context: np.ndarray,
        horizon: int,
        past_only_covariates: np.ndarray | None = None,
    ) -> ForecastOutput: ...


class TimesFM3Forecaster:
    """TimesFM 3.0 backend implementing BaseForecaster."""

    def __init__(
        self,
        checkpoint_path: str = "google/timesfm-3.0-pytorch",
        backend: BackendType = "pytorch",
        device: str = "auto",
        per_core_batch_size: int = 32,
        evaluator: Any | None = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.backend = backend
        self.device = device
        self.per_core_batch_size = per_core_batch_size
        self._evaluator = evaluator

    @property
    def name(self) -> str:
        return f"timesfm3 ({self.backend})"

    def load(self) -> None:
        if self._evaluator is not None:
            return

        if self.backend == "mlx":
            from timesfm3.mlx import TimesFM3Forecaster as _MLXForecaster

            self._evaluator = _MLXForecaster.from_pretrained(self.checkpoint_path)
            return

        if self.backend == "pytorch":
            import torch
            from timesfm3 import ModelConfig, TimesFM3Evaluator

            resolved_device = self.device
            if resolved_device == "auto":
                resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

            config = ModelConfig(
                checkpoint_path=self.checkpoint_path,
                per_core_batch_size=self.per_core_batch_size,
                device=resolved_device,
            )
            self._evaluator = TimesFM3Evaluator(config)
            return

        raise ValueError(f"Unsupported backend: {self.backend}")

    def predict(
        self,
        context: np.ndarray,
        horizon: int,
        past_only_covariates: np.ndarray | None = None,
    ) -> ForecastOutput:
        self.load()

        if self.backend == "mlx":
            out = self._evaluator.predict(
                context,
                horizon=horizon,
                past_only_covariates=past_only_covariates,
                return_quantiles=True,
            )
            return ForecastOutput(
                forecast=np.asarray(out.forecast, dtype=np.float64),
                quantiles=np.asarray(out.quantiles, dtype=np.float64),
            )

        kwargs: dict[str, Any] = {
            "horizon": horizon,
            "return_quantiles": True,
            "use_symmetric_averaging": False,
        }
        if past_only_covariates is not None:
            kwargs["past_only_covariates"] = [past_only_covariates]

        outputs = list(self._evaluator.predict_batch([context], **kwargs))
        out = outputs[0]
        return ForecastOutput(
            forecast=np.asarray(out.forecast, dtype=np.float64),
            quantiles=np.asarray(out.quantiles, dtype=np.float64),
        )


def create_forecaster(
    model_name: str = "timesfm3",
    checkpoint_path: str | None = None,
    backend: BackendType = "pytorch",
    device: str = "auto",
) -> BaseForecaster:
    """Factory to instantiate a forecasting backend by name."""
    key = model_name.lower().strip()
    if key == "timesfm3":
        return TimesFM3Forecaster(
            checkpoint_path=checkpoint_path or "google/timesfm-3.0-pytorch",
            backend=backend,
            device=device,
        )
    raise ValueError(f"Unknown model '{model_name}'. Available: ['timesfm3']")
