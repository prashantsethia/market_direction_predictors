uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[timesfm]"

stock-predict fetch-history --symbols GOOG META AWK WM COIN --years 3 --output-dir data
stock-predict sweep --symbols GOOG META AWK WM COIN --csv-dir data --target returns --use-covariates --score-by confidence --min-score 0.65 --windows 50 --stride 5

stock-predict predict GOOG --target returns --use-covariates
stock-predict predict GOOG --horizon 5 --target returns --use-covariates

