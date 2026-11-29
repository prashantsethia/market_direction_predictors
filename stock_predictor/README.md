# Stock Direction Predictor

Predicts whether a stock symbol (`GOOG`, `META`, `AWK`, `WM`, `COIN`, etc.) will go **UP** or **DOWN** for every trading day in the next 10 days by default (`+1d` through `+10d`, configurable via `--horizon` / `--days`) using a pluggable forecasting model (`BaseForecaster` in `models.py`, defaulting to `timesfm3`).

## Installation

Python 3.10+ is required:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[timesfm]"
```

## Usage

```bash
stock-predict fetch-history --symbols GOOG META AWK WM COIN --years 3 --output-dir data
stock-predict sweep --symbols GOOG META AWK WM COIN --csv-dir data --target returns --use-covariates --score-by confidence --min-score 0.65 --windows 50 --stride 5
stock-predict predict GOOG --target returns --use-covariates
stock-predict predict GOOG --horizon 5 --target returns --use-covariates
```

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
