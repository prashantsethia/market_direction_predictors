# Market Direction Predictors

Private monorepo housing independent market analysis and forecasting projects:

- [`btc_predictor/`](./btc_predictor/README.md) — 15-minute minute-by-minute BTC-USD predictor & 90-day backtester (`btc-predict`)
- [`stock_predictor/`](./stock_predictor/README.md) — 10-day (configurable via `--horizon`/`--days`) day-by-day stock predictor & multi-symbol backtester (`stock-predict`)
- [`option_plotter/`](./option_plotter/README.md) — Option price & price-to-strike-percentage term-structure plotter (`option-plot`)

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

# Option plotter
cd ../option_plotter
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e .
python -m unittest discover -s tests -v
```
