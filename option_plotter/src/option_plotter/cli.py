"""Command-line interface for plotting option prices across future expirations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from option_plotter.data_fetcher import OptionTermStructure, fetch_option_term_structure
from option_plotter.plotter import emit_option_charts


def format_term_summary(term: OptionTermStructure) -> str:
    """Format a readable table of fetched option quotes by expiration and strike bucket."""
    spot = f"${term.underlying_price:,.2f}" if term.underlying_price is not None else "N/A"
    lines = [
        f"{term.symbol} {term.option_type.upper()} Option Term Structure "
        f"(Input Strike: ${term.input_strike:,.2f} | Window: {term.days_ahead}d | "
        f"Quote: {term.price_field} | Spot: {spot})",
        "-" * 86,
        f"{'Expiration':<12} {'Bucket':<8} {'Target K':>10} {'Matched K':>11} {'Opt Price':>11} {'Price/K %':>11}",
        "-" * 86,
    ]
    for p in sorted(term.points, key=lambda pt: (pt.expiration_date, pt.target_strike)):
        lines.append(
            f"{p.expiration_date:<12} {p.bucket:<8} ${p.target_strike:>9,.2f} "
            f"${p.actual_strike:>10,.2f} ${p.option_price:>10,.2f} {p.pct_of_strike:>10.2f}%"
        )
    lines.append("-" * 86)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="option-plot",
        description=(
            "Fetch option prices across future expirations for -10%, strike, and +10% "
            "and emit two charts: option price vs. date, and (option price / strike * 100) vs. date."
        ),
    )
    parser.add_argument("symbol_pos", nargs="?", metavar="SYMBOL", help="Stock ticker symbol (e.g. GOOG).")
    parser.add_argument("strike_pos", nargs="?", type=float, metavar="STRIKE", help="Target strike price (e.g. 180).")
    parser.add_argument("--symbol", "-s", dest="symbol_opt", help="Stock ticker symbol (e.g. GOOG).")
    parser.add_argument("--strike", "-k", type=float, dest="strike_opt", help="Target strike price (e.g. 180).")
    parser.add_argument(
        "--days",
        "-d",
        type=int,
        default=30,
        help="Number of days in the future to fetch expirations for (default: 30).",
    )
    parser.add_argument(
        "--type",
        "-t",
        "--option-type",
        dest="option_type",
        type=str.lower,
        choices=["call", "put"],
        default="call",
        help="Option type: call or put (default: call).",
    )
    parser.add_argument(
        "--price-field",
        choices=["mid", "last", "bid", "ask"],
        default="mid",
        help="Quote field to plot (default: mid with automatic fallback to lastPrice).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default="outputs",
        help="Directory where the two charts will be saved (default: outputs).",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "png", "svg"],
        default="auto",
        help="Output chart format (default: auto -> png with matplotlib, else svg).",
    )
    parser.add_argument("--csv", action="store_true", help="Also save the fetched quotes to CSV.")
    parser.add_argument("--json", action="store_true", help="Print fetched data and chart paths as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    symbol = args.symbol_opt or args.symbol_pos
    strike = args.strike_opt if args.strike_opt is not None else args.strike_pos

    if not symbol or strike is None:
        parser.error("Both stock symbol and strike price are required (positional or via --symbol / --strike).")
    if strike <= 0:
        parser.error("--strike must be a positive number.")
    if args.days <= 0:
        parser.error("--days must be a positive integer.")

    term = fetch_option_term_structure(
        symbol=symbol,
        strike=strike,
        days_ahead=args.days,
        option_type=args.option_type,
        price_field=args.price_field,
    )
    price_chart, pct_chart = emit_option_charts(
        term=term,
        output_dir=args.output_dir,
        chart_format=args.format,
    )

    csv_path: Path | None = None
    if args.csv:
        strike_str = str(int(strike)) if float(strike).is_integer() else f"{strike:.2f}".rstrip("0").rstrip(".")
        csv_path = Path(args.output_dir) / f"{term.symbol}_{term.option_type}_k{strike_str}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        term.to_dataframe().to_csv(csv_path, index=False)

    if args.json:
        payload = {
            **term.to_dict(),
            "charts": {
                "option_price": str(price_chart),
                "pct_of_strike": str(pct_chart),
            },
            **({"csv": str(csv_path)} if csv_path is not None else {}),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_term_summary(term))
        print(f"Chart 1 (Option Price)        : {price_chart}")
        print(f"Chart 2 (Option/Strike * 100) : {pct_chart}")
        if csv_path is not None:
            print(f"CSV Export                    : {csv_path}")

    return 0
