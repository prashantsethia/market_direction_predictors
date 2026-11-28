"""Live and historical daily stock price fetcher via Yahoo Finance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

DEFAULT_SYMBOLS = ("GOOG", "META", "AWK", "WM", "COIN")


@dataclass(frozen=True)
class LiveStockData:
    """Container for daily OHLCV history and the latest live price for a stock symbol."""

    symbol: str
    df: pd.DataFrame
    current_price: float
    current_timestamp: pd.Timestamp
    source: str


def _normalize_stock_df(df: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"]).sort_values("date")
    return out.reset_index(drop=True)[["date", "open", "high", "low", "close", "volume"]]


def fetch_stock_yfinance(symbol: str, calendar_days: int = 760) -> LiveStockData:
    """Fetch daily OHLCV history and live price using yfinance."""
    import yfinance as yf

    sym = symbol.upper().strip()
    end_dt = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)
    start_dt = end_dt - pd.Timedelta(days=calendar_days)

    ticker = yf.Ticker(sym)
    hist = ticker.history(
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
    )
    if hist.empty:
        raise RuntimeError(f"yfinance returned empty history for {sym}")

    hist = hist.reset_index()
    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
    df = _normalize_stock_df(
        pd.DataFrame(
            {
                "date": hist[date_col],
                "open": hist["Open"],
                "high": hist["High"],
                "low": hist["Low"],
                "close": hist["Close"],
                "volume": hist["Volume"],
            }
        )
    )

    current_price = float(df["close"].iloc[-1])
    try:
        fast = ticker.fast_info
        last_px = fast.get("lastPrice") or fast.get("regularMarketPrice")
        if last_px is not None and float(last_px) > 0:
            current_price = float(last_px)
    except Exception:
        pass

    return LiveStockData(
        symbol=sym,
        df=df,
        current_price=current_price,
        current_timestamp=pd.Timestamp.now(tz="UTC"),
        source="yfinance",
    )


def fetch_stock_yahoo_http(symbol: str, calendar_days: int = 760, timeout: float = 15.0) -> LiveStockData:
    """Fallback fetcher using Yahoo Finance v8 chart endpoint directly via requests."""
    sym = symbol.upper().strip()
    now_ts = int(pd.Timestamp.now(tz="UTC").timestamp())
    start_ts = now_ts - calendar_days * 86400

    resp = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
        params={"period1": start_ts, "period2": now_ts, "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    result = payload["chart"]["result"][0]
    meta = result.get("meta", {})
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]

    df = _normalize_stock_df(
        pd.DataFrame(
            {
                "date": pd.to_datetime(timestamps, unit="s", utc=True),
                "open": quote["open"],
                "high": quote["high"],
                "low": quote["low"],
                "close": quote["close"],
                "volume": quote["volume"],
            }
        )
    )
    current_price = float(meta.get("regularMarketPrice") or df["close"].iloc[-1])

    return LiveStockData(
        symbol=sym,
        df=df,
        current_price=current_price,
        current_timestamp=pd.Timestamp.now(tz="UTC"),
        source="yahoo_http",
    )


def fetch_stock_history(symbol: str, years: float = 2.0, buffer_days: int = 45) -> LiveStockData:
    """Fetch daily historical stock prices + live current price with automatic fallback."""
    calendar_days = int(round(years * 365)) + buffer_days
    errors: list[str] = []
    for name, fn in (("yfinance", fetch_stock_yfinance), ("yahoo_http", fetch_stock_yahoo_http)):
        try:
            return fn(symbol, calendar_days=calendar_days)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError(f"Failed to fetch {symbol}: " + "; ".join(errors))


def fetch_and_save_stocks(
    symbols: Iterable[str] = DEFAULT_SYMBOLS,
    output_dir: str | Path = "data",
    years: float = 2.0,
) -> tuple[dict[str, Path], Path]:
    """Fetch 2+ years of daily data for each symbol and save per-symbol + combined static CSVs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}
    combined_frames: list[pd.DataFrame] = []

    for sym in symbols:
        sym_upper = sym.upper().strip()
        stock_data = fetch_stock_history(sym_upper, years=years)
        csv_path = out_dir / f"{sym_upper}_2y.csv"
        df_with_sym = stock_data.df.copy()
        df_with_sym.insert(0, "symbol", sym_upper)
        df_with_sym.to_csv(csv_path, index=False)
        saved_paths[sym_upper] = csv_path
        combined_frames.append(df_with_sym)

    combined_path = out_dir / "stocks_2y.csv"
    pd.concat(combined_frames, ignore_index=True).to_csv(combined_path, index=False)
    return saved_paths, combined_path


def load_stock_csv(csv_path: str | Path, symbol: str | None = None) -> pd.DataFrame:
    """Load a static stock OHLCV CSV file (single-symbol or combined)."""
    df = pd.read_csv(csv_path)
    if symbol is not None and "symbol" in df.columns:
        df = df[df["symbol"].str.upper() == symbol.upper().strip()]
    return _normalize_stock_df(df)
