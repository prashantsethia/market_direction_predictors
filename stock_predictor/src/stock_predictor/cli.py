"""Command-line interface for stock UP/DOWN direction prediction."""

from __future__ import annotations

import argparse
import json
import math

from stock_predictor.backtest import (
    DEFAULT_CONTEXT_LENGTHS,
    build_score_histogram,
    format_histogram,
    run_multi_symbol_sweep,
    run_symbol_backtest,
)
from stock_predictor.data_fetcher import (
    DEFAULT_SYMBOLS,
    fetch_and_save_stocks,
    fetch_stock_history,
    load_stock_csv,
)
from stock_predictor.models import create_forecaster
from stock_predictor.predictor import DEFAULT_HORIZON_DAYS, StockDirectionPredictor, StockForecastResult


def _fmt_pct(val: float) -> str:
    return "N/A" if math.isnan(val) else f"{val * 100:.2f}%"


def _fmt_usd(val: float) -> str:
    return "N/A" if math.isnan(val) else f"${val:,.2f}"


def _fmt_mape(val: float) -> str:
    return "N/A" if math.isnan(val) else f"{val:.3f}%"


def format_stock_forecast(result: StockForecastResult) -> str:
    lines = [
        f"{result.symbol} Live {result.horizon_days}-Day Forecast (Model: {result.model} | Target: {result.target_mode} | Source: {result.source})",
        f"Current Time : {result.current_timestamp}",
        f"Current Price: ${result.current_price:,.2f} (Context: {result.context_length} trading days)",
        "-" * 82,
        f"{'Day':<5} {'Target Date':<14} {'Pred Price':>12} {'vs Curr':>9} "
        f"{'Step':>6} {'Chg %':>8} {'P(Up)':>7} {'80% Band (Q10-Q90)':>20}",
        "-" * 82,
    ]
    for d in result.days:
        band = f"${d.quantile_10:,.2f}-${d.quantile_90:,.2f}"
        lines.append(
            f"+{d.day_offset:<4d} {d.target_date:<14} ${d.predicted_price:>11,.2f} "
            f"{d.direction_vs_current:>9} {d.step_direction:>6} "
            f"{d.pct_change_vs_current:>+7.2f}% {d.up_probability * 100:>6.1f}% {band:>20}"
        )
    lines.append("-" * 82)
    lines.append(
        f"{result.horizon_days}-Day Outlook: {result.overall_direction} ({result.overall_pct_change:+.2f}%) | "
        f"UP days: {result.up_days_count}/{result.horizon_days}, DOWN days: {result.down_days_count}/{result.horizon_days}"
    )
    lines.append("Note: Research/educational use only — not financial advice.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stock-predict",
        description=f"Predict stock UP/DOWN direction for each of the next N days (default: {DEFAULT_HORIZON_DAYS}).",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    def add_model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="timesfm3", help="Forecasting model backend name (default: timesfm3).")
        p.add_argument("--backend", choices=["pytorch", "mlx"], default="pytorch")
        p.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda.")
        p.add_argument("--checkpoint", default=None, help="Optional model checkpoint ID or local path.")
        p.add_argument("--use-covariates", action="store_true")
        p.add_argument("--target", choices=["price", "returns"], default="price")
        p.add_argument(
            "--horizon",
            "--days",
            type=int,
            default=DEFAULT_HORIZON_DAYS,
            dest="horizon",
            help=f"Number of forward trading days to predict (default: {DEFAULT_HORIZON_DAYS}).",
        )

    def add_filter_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--score-by", choices=["confidence", "magnitude"], default="confidence")
        p.add_argument("--min-score", type=float, default=0.60)

    p_pred = sub.add_parser(
        "predict",
        help=f"Fetch live stock data and predict the next N days (default: {DEFAULT_HORIZON_DAYS}).",
    )
    p_pred.add_argument("symbol", nargs="?", default="GOOG")
    p_pred.add_argument("--context-length", type=int, default=250)
    p_pred.add_argument("--json", action="store_true")
    add_model_args(p_pred)

    p_fetch = sub.add_parser("fetch-history", help="Fetch 2+ years of daily stock data to CSV.")
    p_fetch.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    p_fetch.add_argument("--years", type=float, default=2.0)
    p_fetch.add_argument("--output-dir", default="data")

    p_bt = sub.add_parser("backtest", help="Backtest a single symbol from a static CSV.")
    p_bt.add_argument("symbol")
    p_bt.add_argument("--csv", required=True)
    p_bt.add_argument("--context-length", type=int, default=200)
    p_bt.add_argument("--windows", type=int, default=20)
    p_bt.add_argument("--stride", type=int, default=1)
    add_model_args(p_bt)
    add_filter_args(p_bt)

    p_sweep = sub.add_parser("sweep", help="Backtest all (symbol, context_length) pairs (50..500).")
    p_sweep.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    p_sweep.add_argument("--csv-dir", default="data")
    p_sweep.add_argument("--context-lengths", type=int, nargs="+", default=list(DEFAULT_CONTEXT_LENGTHS))
    p_sweep.add_argument("--windows", type=int, default=20)
    p_sweep.add_argument("--stride", type=int, default=1)
    p_sweep.add_argument("--results-csv", default="data/stock_sweep_results.csv")
    add_model_args(p_sweep)
    add_filter_args(p_sweep)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command

    if command is None:
        parser.print_help()
        return 0

    if command == "fetch-history":
        saved, combined = fetch_and_save_stocks(
            symbols=args.symbols,
            output_dir=args.output_dir,
            years=args.years,
        )
        for sym, path in saved.items():
            print(f"Saved {sym} -> {path}")
        print(f"Saved combined dataset -> {combined}")
        return 0

    if hasattr(args, "horizon") and args.horizon <= 0:
        parser.error("--horizon must be a positive integer.")

    forecaster = create_forecaster(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        backend=args.backend,
        device=args.device,
    )
    predictor = StockDirectionPredictor(forecaster=forecaster)

    if command == "predict":
        stock_data = fetch_stock_history(args.symbol, years=2.0)
        result = predictor.predict_next_days(
            stock_data=stock_data,
            horizon=args.horizon,
            context_length=args.context_length,
            use_covariates=args.use_covariates,
            target=args.target,
        )
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(format_stock_forecast(result))
        return 0

    if command == "backtest":
        df = load_stock_csv(args.csv, symbol=args.symbol)
        res = run_symbol_backtest(
            symbol=args.symbol.upper(),
            df=df,
            predictor=predictor,
            context_length=args.context_length,
            num_windows=args.windows,
            stride=args.stride,
            use_covariates=args.use_covariates,
            target=args.target,
            score_by=args.score_by,
            min_score=args.min_score,
            horizon=args.horizon,
        )
        print(
            f"Backtest: {res.symbol} | Model: {forecaster.name} | Target: {res.target_mode} | "
            f"Horizon: {res.horizon_days}d | Context: {res.context_length}d | Filter: {res.score_by}>={res.min_score:.2f}"
        )
        print(
            f"Selected Day Acc     : {_fmt_pct(res.day_directional_accuracy)} "
            f"({res.selected_day_predictions}/{res.total_day_predictions} kept, "
            f"{res.day_discarded_pct:.1f}% discarded)"
        )
        horizon_label = f"Selected D+{res.horizon_days} Acc"
        print(
            f"{horizon_label:<21}: {_fmt_pct(res.horizon_directional_accuracy)} "
            f"({res.selected_horizon_predictions}/{res.windows_evaluated} kept, "
            f"{res.horizon_discarded_pct:.1f}% discarded)"
        )
        print(f"MAE (Selected USD)   : {_fmt_usd(res.mean_absolute_error_usd)}")
        print(f"MAPE (Selected)      : {_fmt_mape(res.mean_absolute_pct_error)}")
        print()
        print(format_histogram(res.histogram, score_by=res.score_by, min_score=res.min_score))
        return 0

    if command == "sweep":
        results = run_multi_symbol_sweep(
            symbols=args.symbols,
            csv_dir=args.csv_dir,
            predictor=predictor,
            context_lengths=args.context_lengths,
            num_windows=args.windows,
            stride=args.stride,
            use_covariates=args.use_covariates,
            target=args.target,
            score_by=args.score_by,
            min_score=args.min_score,
            output_csv=args.results_csv,
            horizon=args.horizon,
        )
        print(
            f"Stock Context-Length Sweep Results (Model: {forecaster.name} | Target: {args.target} | "
            f"Horizon: {args.horizon}d | Filter: {args.score_by}>={args.min_score:.2f} | {len(results)} pairs)"
        )
        print("-" * 106)
        h_acc_col = f"D+{args.horizon} Acc"
        h_disc_col = f"D+{args.horizon} Disc%"
        print(
            f"{'Symbol':<7} {'Ctx':>5} {'Day Acc':>9} {'Day Disc%':>10} "
            f"{h_acc_col:>9} {h_disc_col:>10} {'MAE (USD)':>11} {'MAPE':>8}"
        )
        print("-" * 106)
        all_scores: list[float] = []
        for r in results:
            all_scores.extend(r.all_day_scores)
            print(
                f"{r.symbol:<7} {r.context_length:>5d} "
                f"{_fmt_pct(r.day_directional_accuracy):>9} {r.day_discarded_pct:>9.1f}% "
                f"{_fmt_pct(r.horizon_directional_accuracy):>9} {r.horizon_discarded_pct:>9.1f}% "
                f"{_fmt_usd(r.mean_absolute_error_usd):>11} {_fmt_mape(r.mean_absolute_pct_error):>8}"
            )
        print("-" * 106)
        overall_hist = build_score_histogram(all_scores, score_by=args.score_by)
        print()
        print(format_histogram(overall_hist, score_by=args.score_by, min_score=args.min_score))
        print(f"\nSaved sweep results to {args.results_csv}")
        return 0

    parser.print_help()
    return 1
