"""Command-line interface for live 10-minute Bitcoin direction prediction."""

from __future__ import annotations

import argparse
import json
import math
import time

from btc_predictor.backtest import (
    DEFAULT_CONTEXT_LENGTHS,
    build_score_histogram,
    format_histogram,
    run_context_length_sweep,
    run_rolling_backtest,
)
from btc_predictor.data_fetcher import (
    fetch_and_save_history,
    fetch_btc_minute_history,
    load_history_csv,
)
from btc_predictor.models import create_forecaster
from btc_predictor.predictor import BtcDirectionPredictor, ForecastResult


def _fmt_pct(val: float) -> str:
    return "N/A" if math.isnan(val) else f"{val * 100:.2f}%"


def _fmt_usd(val: float) -> str:
    return "N/A" if math.isnan(val) else f"${val:,.2f}"


def _fmt_mape(val: float) -> str:
    return "N/A" if math.isnan(val) else f"{val:.3f}%"


def format_forecast_table(result: ForecastResult) -> str:
    lines = [
        f"BTC-USD Live 10-Minute Forecast (Model: {result.model} | Source: {result.source})",
        f"Current Time : {result.current_timestamp}",
        f"Current Price: ${result.current_price:,.2f} (Context: {result.context_length}m)",
        "-" * 88,
        f"{'Min':<5} {'Target Time (UTC)':<22} {'Pred Price':>12} {'vs Curr':>9} "
        f"{'Step':>6} {'Chg %':>8} {'P(Up)':>7} {'80% Band (Q10-Q90)':>22}",
        "-" * 88,
    ]
    for m in result.minutes:
        short_ts = m.timestamp[:19].replace("T", " ")
        band = f"${m.quantile_10:,.0f}-${m.quantile_90:,.0f}"
        lines.append(
            f"+{m.minute_offset:<4d} {short_ts:<22} ${m.predicted_price:>11,.2f} "
            f"{m.direction_vs_current:>9} {m.step_direction:>6} "
            f"{m.pct_change_vs_current:>+7.3f}% {m.up_probability * 100:>6.1f}% {band:>22}"
        )
    lines.append("-" * 88)
    lines.append(
        f"10-Min Outlook: {result.overall_direction} ({result.overall_pct_change:+.3f}%) | "
        f"UP minutes: {result.up_minutes_count}/10, DOWN minutes: {result.down_minutes_count}/10"
    )
    lines.append("Note: Research/educational use only — not financial advice.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="btc-predict",
        description="Predict Bitcoin UP/DOWN direction for each of the next 10 minutes.",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    def add_common_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--source",
            choices=["auto", "kraken", "coinbase", "binance"],
            default="auto",
            help="Live 1m BTC data source (default: auto with fallback).",
        )
        p.add_argument(
            "--context-length",
            type=int,
            default=512,
            help="Number of historical 1m candles to feed the model (default: 512).",
        )
        p.add_argument(
            "--model",
            default="timesfm3",
            help="Forecasting model backend name (default: timesfm3).",
        )
        p.add_argument(
            "--backend",
            choices=["pytorch", "mlx"],
            default="pytorch",
            help="Model runtime backend (default: pytorch).",
        )
        p.add_argument(
            "--device",
            default="auto",
            help="Compute device: auto, cpu, or cuda (default: auto).",
        )
        p.add_argument(
            "--checkpoint",
            default=None,
            help="Optional model checkpoint ID or local path.",
        )
        p.add_argument(
            "--use-covariates",
            action="store_true",
            help="Include past-only volume and high-low spread covariates.",
        )

    def add_filter_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--score-by",
            choices=["confidence", "magnitude"],
            default="confidence",
            help="Prediction value metric for filtering: 'confidence' or 'magnitude'.",
        )
        p.add_argument(
            "--min-score",
            type=float,
            default=0.60,
            help="Minimum prediction score to include in accuracy (default: 0.60).",
        )

    p_pred = sub.add_parser("predict", help="Fetch live BTC data and predict the next 10 minutes.")
    add_common_args(p_pred)
    p_pred.add_argument("--json", action="store_true", help="Output JSON instead of a table.")

    p_watch = sub.add_parser("watch", help="Continuously refresh live 10-minute predictions.")
    add_common_args(p_watch)
    p_watch.add_argument("--interval", type=int, default=60, help="Refresh interval in seconds (default: 60).")

    p_fetch = sub.add_parser("fetch-history", help="Fetch multi-day 1m BTC ticks and save to CSV.")
    p_fetch.add_argument("--days", type=int, default=90, help="Number of days to fetch (default: 90).")
    p_fetch.add_argument("--output", default="data/btc_1m_90d.csv", help="Output CSV path.")
    p_fetch.add_argument("--source", choices=["auto", "binance", "coinbase"], default="auto")

    p_bt = sub.add_parser("backtest", help="Run rolling-window directional backtest.")
    add_common_args(p_bt)
    add_filter_args(p_bt)
    p_bt.add_argument("--csv", default=None, help="Path to static 1m BTC CSV (if omitted, fetches live).")
    p_bt.add_argument("--windows", type=int, default=10, help="Number of rolling windows (default: 10).")
    p_bt.add_argument("--stride", type=int, default=5, help="Minutes between windows (default: 5).")

    p_sweep = sub.add_parser("sweep", help="Backtest across varying context lengths (100..10000).")
    add_common_args(p_sweep)
    add_filter_args(p_sweep)
    p_sweep.add_argument("--csv", default="data/btc_1m_90d.csv", help="Input static 1m BTC CSV.")
    p_sweep.add_argument("--context-lengths", type=int, nargs="+", default=list(DEFAULT_CONTEXT_LENGTHS))
    p_sweep.add_argument("--windows", type=int, default=100, help="Evaluation windows per length (default: 100).")
    p_sweep.add_argument("--stride", type=int, default=60, help="Minutes between windows (default: 60).")
    p_sweep.add_argument("--results-csv", default="data/context_sweep_results.csv")

    add_common_args(parser)
    parser.add_argument("--json", action="store_true", help="Output JSON instead of a table.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "predict"

    if command == "fetch-history":
        out_path, df, used_source = fetch_and_save_history(
            output_path=args.output,
            days=args.days,
            source=args.source,
        )
        print(
            f"Saved {len(df):,} 1-minute candles ({df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}) "
            f"from {used_source} to {out_path}"
        )
        return 0

    forecaster = create_forecaster(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        backend=args.backend,
        device=args.device,
    )
    predictor = BtcDirectionPredictor(forecaster=forecaster)

    if command == "predict":
        market_data = fetch_btc_minute_history(limit=args.context_length, source=args.source)
        result = predictor.predict_next_10_minutes(
            market_data=market_data,
            context_length=args.context_length,
            use_covariates=args.use_covariates,
        )
        if getattr(args, "json", False):
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(format_forecast_table(result))
        return 0

    if command == "watch":
        try:
            while True:
                market_data = fetch_btc_minute_history(limit=args.context_length, source=args.source)
                result = predictor.predict_next_10_minutes(
                    market_data=market_data,
                    context_length=args.context_length,
                    use_covariates=args.use_covariates,
                )
                print(format_forecast_table(result))
                print(f"\nRefreshing in {args.interval}s... (Ctrl+C to stop)\n")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped live watch.")
            return 0

    if command == "backtest":
        if args.csv:
            df = load_history_csv(args.csv)
            src_label = args.csv
            ctx_len = args.context_length
        else:
            fetch_limit = max(args.context_length + 10 + args.windows * args.stride, 512)
            market_data = fetch_btc_minute_history(limit=min(fetch_limit, 720), source=args.source)
            df = market_data.df
            src_label = market_data.source
            ctx_len = min(args.context_length, 256)

        summary = run_rolling_backtest(
            df=df,
            predictor=predictor,
            context_length=ctx_len,
            num_windows=args.windows,
            stride=args.stride,
            use_covariates=args.use_covariates,
            score_by=args.score_by,
            min_score=args.min_score,
        )
        print(
            f"Rolling Backtest Summary (Model: {forecaster.name} | Source: {src_label} | "
            f"Context: {summary.context_length}m | Filter: {summary.score_by}>={summary.min_score:.2f})"
        )
        print(
            f"Selected Min Acc     : {_fmt_pct(summary.minute_directional_accuracy)} "
            f"({summary.selected_minute_predictions}/{summary.total_minute_predictions} kept, "
            f"{summary.minute_discarded_pct:.1f}% discarded)"
        )
        print(
            f"Selected T+10m Acc   : {_fmt_pct(summary.t10_directional_accuracy)} "
            f"({summary.selected_t10_predictions}/{summary.windows_evaluated} kept, "
            f"{summary.t10_discarded_pct:.1f}% discarded)"
        )
        print(f"MAE (Selected USD)   : {_fmt_usd(summary.mean_absolute_error_usd)}")
        print(f"MAPE (Selected)      : {_fmt_mape(summary.mean_absolute_pct_error)}")
        print()
        print(format_histogram(summary.histogram, score_by=summary.score_by, min_score=summary.min_score))
        return 0

    if command == "sweep":
        df = load_history_csv(args.csv)
        results = run_context_length_sweep(
            df=df,
            predictor=predictor,
            context_lengths=args.context_lengths,
            num_windows=args.windows,
            stride=args.stride,
            use_covariates=args.use_covariates,
            score_by=args.score_by,
            min_score=args.min_score,
            output_csv=args.results_csv,
        )
        print(
            f"Context-Length Sweep Summary (Model: {forecaster.name} | CSV: {args.csv} | "
            f"Filter: {args.score_by}>={args.min_score:.2f})"
        )
        print("-" * 102)
        print(
            f"{'Ctx':>7} {'Win':>6} {'Min Acc':>9} {'Min Disc%':>10} "
            f"{'T+10 Acc':>9} {'T+10 Disc%':>11} {'MAE (USD)':>12} {'MAPE':>8}"
        )
        print("-" * 102)
        all_scores: list[float] = []
        for r in results:
            all_scores.extend(r.all_minute_scores)
            print(
                f"{r.context_length:>7d} {r.windows_evaluated:>6d} "
                f"{_fmt_pct(r.minute_directional_accuracy):>9} {r.minute_discarded_pct:>9.1f}% "
                f"{_fmt_pct(r.t10_directional_accuracy):>9} {r.t10_discarded_pct:>10.1f}% "
                f"{_fmt_usd(r.mean_absolute_error_usd):>12} {_fmt_mape(r.mean_absolute_pct_error):>8}"
            )
        print("-" * 102)
        overall_hist = build_score_histogram(all_scores, score_by=args.score_by)
        print()
        print(format_histogram(overall_hist, score_by=args.score_by, min_score=args.min_score))
        print(f"\nSaved sweep results to {args.results_csv}")
        return 0

    parser.print_help()
    return 1
