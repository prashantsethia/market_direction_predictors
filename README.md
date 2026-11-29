# Market Direction Predictors

Private monorepo housing two independent, model-agnostic directional forecasting projects (currently configured with a TimesFM 3.0 backend in `models.py`, and extensible to any `BaseForecaster`):

- [`btc_predictor/`](./btc_predictor/README.md) — 15-minute minute-by-minute BTC-USD predictor & 90-day backtester (`btc-predict`)
- [`stock_predictor/`](./stock_predictor/README.md) — 10-day (configurable via `--horizon`/`--days`) day-by-day stock predictor & multi-symbol backtester (`stock-predict`)

## Quick Setup (per project)

```bash
# Bitcoin predictor
cd btc_predictor
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[timesfm]"
python -m unittest discover -s tests -v

# Stock predictor
cd ../stock_predictor
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[timesfm]"
python -m unittest discover -s tests -v
```
