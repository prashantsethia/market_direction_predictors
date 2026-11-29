# Option Price Term-Structure Plotter

Fetches live option chains across future expiration dates for a given stock symbol, strike price, lookahead window (default: 30 days), and option type (`call` or `put`, default: `call`), for three strike targets: `-10%`, `strike`, and `+10%`.

Emits two separate charts with **Expiration Date** on the X-axis:
1. **Option Price (`$`)** vs. Expiration Date
2. **Option Price / Strike Price × 100 (`%`)** vs. Expiration Date

## Installation

Python 3.10+ is required:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

## Usage

```bash
# Positional symbol and strike (30-day call by default)
option-plot GOOG 180

# Explicit flags, 60-day puts, CSV export
option-plot --symbol GOOG --strike 180 --days 60 --type put --output-dir outputs --csv
```

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
