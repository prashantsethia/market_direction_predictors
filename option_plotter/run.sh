uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
option-plot META 600
option-plot --symbol GOOG --strike 180 --days 60 --type put --output-dir outputs --csv
