# Project Context for Antigravity / Gemini Coding Agent

This repository contains two separate Python 3.11+ forecasting projects with a model-agnostic `BaseForecaster` interface (currently defaulting to `timesfm3` in `models.py`):

1. `btc_predictor/` — Live 10-minute Bitcoin (`BTC-USD`) minute-by-minute UP/DOWN direction predictor and 90-day context-length sweep backtester (`btc-predict`).
2. `stock_predictor/` — Live 5-day stock (`GOOG`, `META`, `AWK`, `WM`, `COIN`, etc.) day-by-day UP/DOWN direction predictor and multi-symbol context-length sweep backtester (`stock-predict`, `--target price|returns`).

## Environment & Testing Rules

- Always use Python **3.10+** (recommended **3.11** via `uv`).
- Keep `btc_predictor` and `stock_predictor` as **two separate installable packages** (`pyproject.toml` in each folder).
- Keep predictors and backtesters model-agnostic: add new forecasting models by implementing `BaseForecaster` in `models.py` and registering them in `create_forecaster()`.
- After editing `btc_predictor/`, run:
  ```bash
  cd btc_predictor && PYTHONPATH=src python -m unittest discover -s tests -v
  ```
- After editing `stock_predictor/`, run:
  ```bash
  cd stock_predictor && PYTHONPATH=src python -m unittest discover -s tests -v
  ```
- Never commit `.env` files, API keys, or Neon database connection strings (`DATABASE_URL`).

## Planned Roadmap (Next Steps)

1. **Neon Postgres Integration**: Store live predictions, historical OHLCV snapshots, and backtest/sweep accuracy metrics in Neon DB (`psycopg` / `sqlalchemy` via `DATABASE_URL` secret).
2. **GitHub Actions Periodic Runs**: Add `.github/workflows/` cron jobs to run daily stock forecasts and periodic BTC forecasts, writing outputs to Neon DB.
3. **Modeling Improvements**: Add new `BaseForecaster` backends, covariate combinations, and calibration/confidence thresholds.
