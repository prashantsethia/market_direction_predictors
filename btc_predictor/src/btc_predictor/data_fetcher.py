"""Live and historical 1-minute Bitcoin price fetcher using public exchange APIs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import requests

SourceName = Literal["auto", "kraken", "coinbase", "binance"]
HistorySourceName = Literal["auto", "binance", "coinbase"]


@dataclass(frozen=True)
class LiveMarketData:
    """Container for historical 1-minute OHLCV candles and the latest live price."""

    df: pd.DataFrame
    current_price: float
    current_timestamp: pd.Timestamp
    source: str


def _normalize_dataframe(rows: list[dict], limit: int | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("Received empty candle dataset.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    if limit is not None:
        df = df.tail(limit)
    return df.reset_index(drop=True)[["timestamp", "open", "high", "low", "close", "volume"]]


def fetch_kraken_1m(limit: int = 512, timeout: float = 10.0) -> LiveMarketData:
    """Fetch up to 720 recent 1-minute BTC/USD candles from Kraken public REST API."""
    resp = requests.get(
        "https://api.kraken.com/0/public/OHLC",
        params={"pair": "XBTUSD", "interval": 1},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise RuntimeError(f"Kraken API error: {payload['error']}")

    result = payload["result"]
    pair_key = next(k for k in result.keys() if k != "last")
    candles = result[pair_key]
    rows = [
        {
            "timestamp": pd.to_datetime(int(c[0]), unit="s", utc=True),
            "open": float(c[1]),
            "high": float(c[2]),
            "low": float(c[3]),
            "close": float(c[4]),
            "volume": float(c[6]),
        }
        for c in candles
    ]
    df = _normalize_dataframe(rows, limit=min(limit, 720))

    current_price = float(df["close"].iloc[-1])
    try:
        ticker_resp = requests.get(
            "https://api.kraken.com/0/public/Ticker",
            params={"pair": "XBTUSD"},
            timeout=timeout,
        )
        ticker_resp.raise_for_status()
        ticker_payload = ticker_resp.json()
        if not ticker_payload.get("error"):
            t_key = next(iter(ticker_payload["result"].keys()))
            current_price = float(ticker_payload["result"][t_key]["c"][0])
    except Exception:
        pass

    return LiveMarketData(
        df=df,
        current_price=current_price,
        current_timestamp=pd.Timestamp.now(tz="UTC"),
        source="kraken",
    )


def fetch_coinbase_1m(limit: int = 512, timeout: float = 10.0, delay_s: float = 0.12) -> LiveMarketData:
    """Fetch recent 1-minute BTC-USD candles from Coinbase Exchange public API (paginated)."""
    all_rows: list[dict] = []
    end_dt = pd.Timestamp.now(tz="UTC").floor("min")
    remaining = limit

    while remaining > 0:
        batch_size = min(remaining, 300)
        start_dt = end_dt - pd.Timedelta(minutes=batch_size)
        resp = requests.get(
            "https://api.exchange.coinbase.com/products/BTC-USD/candles",
            params={
                "granularity": 60,
                "start": start_dt.isoformat(),
                "end": end_dt.isoformat(),
            },
            timeout=timeout,
        )
        if resp.status_code == 429:
            time.sleep(1.5)
            continue
        resp.raise_for_status()
        candles = resp.json()
        if not candles:
            break
        for c in candles:
            all_rows.append(
                {
                    "timestamp": pd.to_datetime(int(c[0]), unit="s", utc=True),
                    "low": float(c[1]),
                    "high": float(c[2]),
                    "open": float(c[3]),
                    "close": float(c[4]),
                    "volume": float(c[5]),
                }
            )
        end_dt = start_dt
        remaining -= batch_size
        if remaining > 0 and delay_s > 0:
            time.sleep(delay_s)

    df = _normalize_dataframe(all_rows, limit=limit)

    current_price = float(df["close"].iloc[-1])
    try:
        ticker_resp = requests.get(
            "https://api.exchange.coinbase.com/products/BTC-USD/ticker",
            timeout=timeout,
        )
        ticker_resp.raise_for_status()
        ticker_data = ticker_resp.json()
        if "price" in ticker_data:
            current_price = float(ticker_data["price"])
    except Exception:
        pass

    return LiveMarketData(
        df=df,
        current_price=current_price,
        current_timestamp=pd.Timestamp.now(tz="UTC"),
        source="coinbase",
    )


def fetch_binance_1m(limit: int = 512, timeout: float = 10.0, delay_s: float = 0.05) -> LiveMarketData:
    """Fetch 1-minute BTCUSDT candles from Binance public API (supports deep pagination)."""
    all_rows: list[dict] = []
    end_ms = int(pd.Timestamp.now(tz="UTC").floor("min").timestamp() * 1000)
    remaining = limit

    while remaining > 0:
        batch_size = min(remaining, 1000)
        resp = requests.get(
            "https://api.binance.com/api/v3/klines",
            params={
                "symbol": "BTCUSDT",
                "interval": "1m",
                "limit": batch_size,
                "endTime": end_ms,
            },
            timeout=timeout,
        )
        if resp.status_code == 429:
            time.sleep(2.0)
            continue
        resp.raise_for_status()
        candles = resp.json()
        if not candles:
            break
        for c in candles:
            all_rows.append(
                {
                    "timestamp": pd.to_datetime(int(c[0]), unit="ms", utc=True),
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": float(c[5]),
                }
            )
        earliest_open_ms = int(candles[0][0])
        end_ms = earliest_open_ms - 60_000
        remaining -= len(candles)
        if len(candles) < batch_size:
            break
        if remaining > 0 and delay_s > 0:
            time.sleep(delay_s)

    df = _normalize_dataframe(all_rows, limit=limit)
    current_price = float(df["close"].iloc[-1])

    return LiveMarketData(
        df=df,
        current_price=current_price,
        current_timestamp=pd.Timestamp.now(tz="UTC"),
        source="binance",
    )


_FETCHERS = {
    "kraken": fetch_kraken_1m,
    "coinbase": fetch_coinbase_1m,
    "binance": fetch_binance_1m,
}

_HISTORY_FETCHERS = {
    "binance": fetch_binance_1m,
    "coinbase": fetch_coinbase_1m,
}


def fetch_btc_minute_history(
    limit: int = 512,
    source: SourceName = "auto",
    timeout: float = 10.0,
) -> LiveMarketData:
    """Fetch live and historical 1-minute BTC prices with automatic exchange fallback."""
    if source != "auto":
        if source not in _FETCHERS:
            raise ValueError(f"Unsupported source '{source}'. Choose from {list(_FETCHERS)}.")
        return _FETCHERS[source](limit=limit, timeout=timeout)

    errors: list[str] = []
    for name, fn in _FETCHERS.items():
        try:
            return fn(limit=limit, timeout=timeout)
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    raise RuntimeError("All live BTC data sources failed: " + "; ".join(errors))


def fetch_and_save_history(
    output_path: str | Path,
    days: int = 90,
    source: HistorySourceName = "auto",
    timeout: float = 15.0,
) -> tuple[Path, pd.DataFrame, str]:
    """Fetch `days` days of 1-minute BTC candles and write them to a static CSV file."""
    if days <= 0:
        raise ValueError("days must be positive.")

    target_candles = days * 1440
    if source != "auto":
        if source not in _HISTORY_FETCHERS:
            raise ValueError(f"Unsupported history source '{source}'. Choose from {list(_HISTORY_FETCHERS)}.")
        market_data = _HISTORY_FETCHERS[source](limit=target_candles, timeout=timeout)
    else:
        errors: list[str] = []
        market_data = None
        for name, fn in _HISTORY_FETCHERS.items():
            try:
                market_data = fn(limit=target_candles, timeout=timeout)
                break
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        if market_data is None:
            raise RuntimeError("All historical BTC data sources failed: " + "; ".join(errors))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    market_data.df.to_csv(out, index=False)
    return out, market_data.df, market_data.source


def load_history_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a static 1-minute BTC OHLCV CSV file."""
    df = pd.read_csv(csv_path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV {csv_path} is missing required columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    return df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
