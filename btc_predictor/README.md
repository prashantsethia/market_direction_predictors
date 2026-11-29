# BTC 15-Minute Direction Predictor

Predicts whether Bitcoin (BTC-USD) will go **UP** or **DOWN** for every minute in the next 15 minutes by default (`+1m` through `+15m`, configurable via `--horizon`) using live 1-minute market data and a pluggable forecasting model (`BaseForecaster` in `models.py`, defaulting to `timesfm3`).

## Installation

Python 3.10+ is required:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[timesfm]"
```

## Usage

```bash
btc-predict predict
btc-predict fetch-history --days 90 --output data/btc_1m_90d.csv
btc-predict sweep --csv data/btc_1m_90d.csv --score-by confidence --min-score 0.65 --windows 100 --stride 60
```

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
