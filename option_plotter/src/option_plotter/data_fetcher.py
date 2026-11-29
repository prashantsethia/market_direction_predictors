"""Option chain fetcher for plotting option price curves across future expirations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any, Literal

import pandas as pd

OptionType = Literal["call", "put"]
PriceField = Literal["mid", "last", "bid", "ask"]
StrikeBucket = Literal["-10%", "strike", "+10%"]

STRIKE_OFFSETS: tuple[tuple[StrikeBucket, float], ...] = (
    ("-10%", 0.90),
    ("strike", 1.00),
    ("+10%", 1.10),
)


@dataclass(frozen=True)
class OptionQuotePoint:
    """Single option quote observed for one expiration date and strike bucket."""

    expiration_date: str
    bucket: StrikeBucket
    target_strike: float
    actual_strike: float
    option_price: float
    pct_of_strike: float
    bid: float | None
    ask: float | None
    last_price: float | None
    implied_volatility: float | None
    contract_symbol: str


@dataclass(frozen=True)
class OptionTermStructure:
    """Fetched option quotes across future expirations for -10%, strike, and +10%."""

    symbol: str
    option_type: OptionType
    input_strike: float
    days_ahead: int
    as_of_date: str
    price_field: PriceField
    underlying_price: float | None
    expirations: tuple[str, ...]
    points: tuple[OptionQuotePoint, ...]

    def points_for_bucket(self, bucket: StrikeBucket) -> list[OptionQuotePoint]:
        """Return chronologically sorted quote points for a given strike bucket."""
        return sorted(
            (p for p in self.points if p.bucket == bucket),
            key=lambda p: p.expiration_date,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all fetched points into a flat DataFrame."""
        return pd.DataFrame([asdict(p) for p in self.points])

    def to_dict(self) -> dict[str, Any]:
        """Serialize the term structure to JSON-compatible dictionary."""
        return {
            "symbol": self.symbol,
            "option_type": self.option_type,
            "input_strike": self.input_strike,
            "days_ahead": self.days_ahead,
            "as_of_date": self.as_of_date,
            "price_field": self.price_field,
            "underlying_price": self.underlying_price,
            "expirations": list(self.expirations),
            "points": [asdict(p) for p in self.points],
        }


def _to_optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    val = float(value)
    return val if pd.notna(val) else None


def extract_option_price(row: pd.Series, price_field: PriceField = "mid") -> float | None:
    """Extract an option price from a chain row according to `price_field` with safe fallbacks."""
    bid = _to_optional_float(row.get("bid"))
    ask = _to_optional_float(row.get("ask"))
    last = _to_optional_float(row.get("lastPrice"))

    if price_field == "mid":
        if bid is not None and ask is not None and bid > 0 and ask > 0 and ask >= bid:
            return (bid + ask) / 2.0
        if last is not None and last > 0:
            return last
        if ask is not None and ask > 0:
            return ask
        if bid is not None and bid > 0:
            return bid
        return last

    if price_field == "last":
        return last
    if price_field == "bid":
        return bid
    if price_field == "ask":
        return ask

    raise ValueError(f"Unsupported price_field '{price_field}'. Choose mid, last, bid, or ask.")


def filter_expirations(
    expirations: tuple[str, ...] | list[str],
    days_ahead: int,
    as_of_date: date | None = None,
) -> list[str]:
    """Return expiration date strings falling within [as_of_date, as_of_date + days_ahead]."""
    if days_ahead <= 0:
        raise ValueError(f"days_ahead must be positive, got {days_ahead}.")
    start = as_of_date or pd.Timestamp.now(tz="UTC").date()
    end = start + timedelta(days=days_ahead)

    selected: list[tuple[date, str]] = []
    for exp in expirations:
        exp_dt = pd.Timestamp(exp).date()
        if start <= exp_dt <= end:
            selected.append((exp_dt, exp_dt.isoformat()))
    selected.sort(key=lambda item: item[0])
    return [exp_str for _, exp_str in selected]


def select_nearest_contract(
    chain_df: pd.DataFrame,
    target_strike: float,
    max_strike_diff_pct: float | None = 0.05,
) -> pd.Series | None:
    """Return the option chain row closest to `target_strike` within `max_strike_diff_pct`."""
    if chain_df is None or chain_df.empty or "strike" not in chain_df.columns:
        return None
    valid = chain_df.dropna(subset=["strike"]).copy()
    if valid.empty:
        return None
    valid["_strike_num"] = pd.to_numeric(valid["strike"], errors="coerce")
    valid = valid.dropna(subset=["_strike_num"])
    if valid.empty:
        return None
    distances = (valid["_strike_num"] - float(target_strike)).abs()
    nearest_idx = distances.idxmin()
    row = valid.loc[nearest_idx]
    if max_strike_diff_pct is not None and target_strike > 0:
        rel_diff = abs(float(row["_strike_num"]) - float(target_strike)) / float(target_strike)
        if rel_diff > max_strike_diff_pct:
            return None
    return row


def fetch_option_term_structure(
    symbol: str,
    strike: float,
    days_ahead: int = 30,
    option_type: OptionType = "call",
    price_field: PriceField = "mid",
    as_of_date: date | None = None,
    ticker: Any | None = None,
    max_strike_diff_pct: float | None = 0.05,
) -> OptionTermStructure:
    """Fetch option prices for -10%, strike, and +10% across expirations within `days_ahead` days."""
    sym = symbol.upper().strip()
    if not sym:
        raise ValueError("symbol must be a non-empty ticker string.")
    if strike <= 0:
        raise ValueError(f"strike must be positive, got {strike}.")
    if days_ahead <= 0:
        raise ValueError(f"days_ahead must be positive, got {days_ahead}.")
    opt_type = option_type.lower().strip()
    if opt_type not in ("call", "put"):
        raise ValueError(f"Unsupported option_type '{option_type}'. Choose 'call' or 'put'.")

    if ticker is None:
        import yfinance as yf

        ticker = yf.Ticker(sym)

    available_expirations = list(getattr(ticker, "options", ()) or ())
    if not available_expirations:
        raise RuntimeError(f"No option expirations available for symbol '{sym}'.")

    ref_date = as_of_date or pd.Timestamp.now(tz="UTC").date()
    target_expirations = filter_expirations(
        available_expirations,
        days_ahead=days_ahead,
        as_of_date=ref_date,
    )
    if not target_expirations:
        raise RuntimeError(
            f"No option expirations found for {sym} within the next {days_ahead} days "
            f"(from {ref_date.isoformat()}). Nearest available: {available_expirations[0]}"
        )

    underlying_price: float | None = None
    points: list[OptionQuotePoint] = []
    used_expirations: list[str] = []

    for exp in target_expirations:
        chain = ticker.option_chain(exp)
        if underlying_price is None and getattr(chain, "underlying", None):
            u = chain.underlying
            underlying_price = _to_optional_float(u.get("regularMarketPrice") or u.get("lastPrice"))

        side_df = chain.calls if opt_type == "call" else chain.puts
        exp_had_point = False

        for bucket, mult in STRIKE_OFFSETS:
            target_strike = float(strike) * mult
            row = select_nearest_contract(
                side_df,
                target_strike=target_strike,
                max_strike_diff_pct=max_strike_diff_pct,
            )
            if row is None:
                continue

            actual_strike = _to_optional_float(row.get("_strike_num") or row.get("strike"))
            option_price = extract_option_price(row, price_field=price_field)
            if actual_strike is None or actual_strike <= 0 or option_price is None:
                continue

            points.append(
                OptionQuotePoint(
                    expiration_date=exp,
                    bucket=bucket,
                    target_strike=target_strike,
                    actual_strike=actual_strike,
                    option_price=float(option_price),
                    pct_of_strike=(float(option_price) / actual_strike) * 100.0,
                    bid=_to_optional_float(row.get("bid")),
                    ask=_to_optional_float(row.get("ask")),
                    last_price=_to_optional_float(row.get("lastPrice")),
                    implied_volatility=_to_optional_float(row.get("impliedVolatility")),
                    contract_symbol=str(row.get("contractSymbol") or ""),
                )
            )
            exp_had_point = True

        if exp_had_point:
            used_expirations.append(exp)

    if not points:
        raise RuntimeError(
            f"Found expirations {target_expirations} for {sym}, but no valid {opt_type} quotes "
            f"around strike ${strike:.2f}."
        )

    return OptionTermStructure(
        symbol=sym,
        option_type=opt_type,  # type: ignore[arg-type]
        input_strike=float(strike),
        days_ahead=days_ahead,
        as_of_date=ref_date.isoformat(),
        price_field=price_field,
        underlying_price=underlying_price,
        expirations=tuple(used_expirations),
        points=tuple(points),
    )
