uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[timesfm]"

btc-predict predict
btc-predict fetch-history --days 90 --output data/btc_1m_90d.csv
btc-predict sweep --csv data/btc_1m_90d.csv --score-by confidence --min-score 0.65 --windows 100 --stride 60
