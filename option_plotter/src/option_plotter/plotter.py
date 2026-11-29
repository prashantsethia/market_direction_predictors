"""Dual-chart rendering for option prices and option-price-to-strike percentages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from html import escape
import math
from pathlib import Path
from typing import Any, Literal

from option_plotter.data_fetcher import OptionQuotePoint, OptionTermStructure, STRIKE_OFFSETS, StrikeBucket

ChartFormat = Literal["auto", "png", "svg"]

BUCKET_COLORS: dict[StrikeBucket, str] = {
    "-10%": "#1f77b4",
    "strike": "#d95f02",
    "+10%": "#2ca02c",
}


@dataclass(frozen=True)
class ChartSpec:
    """Configuration describing one of the two emitted charts."""

    metric: Literal["option_price", "pct_of_strike"]
    title: str
    y_label: str
    file_suffix: str
    y_prefix: str = ""
    y_suffix: str = ""


def _build_series_label(bucket: StrikeBucket, target_strike: float, pts: list[OptionQuotePoint]) -> str:
    actuals = sorted({round(p.actual_strike, 4) for p in pts})
    if not actuals:
        return f"{bucket} (${target_strike:.2f})"
    if len(actuals) == 1:
        matched = actuals[0]
        if abs(matched - target_strike) < 1e-4:
            return f"{bucket} (${target_strike:.2f})"
        return f"{bucket} (target ${target_strike:.2f}, matched ${matched:.2f})"
    return f"{bucket} (target ${target_strike:.2f})"


def _prepare_series(
    term: OptionTermStructure,
    metric: Literal["option_price", "pct_of_strike"],
) -> list[tuple[StrikeBucket, str, list[date], list[float]]]:
    series: list[tuple[StrikeBucket, str, list[date], list[float]]] = []
    for bucket, mult in STRIKE_OFFSETS:
        pts = term.points_for_bucket(bucket)
        if not pts:
            continue
        target_strike = term.input_strike * mult
        label = _build_series_label(bucket, target_strike, pts)
        xs = [date.fromisoformat(p.expiration_date) for p in pts]
        ys = [getattr(p, metric) for p in pts]
        series.append((bucket, label, xs, ys))
    return series


def _chart_specs(term: OptionTermStructure) -> tuple[ChartSpec, ChartSpec]:
    spot_note = f" | Spot: ${term.underlying_price:,.2f}" if term.underlying_price is not None else ""
    subtitle = f"{term.symbol} {term.option_type.upper()} (Strike ${term.input_strike:,.2f}, {term.days_ahead}d window{spot_note})"
    return (
        ChartSpec(
            metric="option_price",
            title=f"Option Price vs. Expiration Date\n{subtitle}",
            y_label="Option Price ($)",
            file_suffix="price",
            y_prefix="$",
        ),
        ChartSpec(
            metric="pct_of_strike",
            title=f"Option Price / Strike Price (%) vs. Expiration Date\n{subtitle}",
            y_label="Option Price / Strike Price (%)",
            file_suffix="pct",
            y_suffix="%",
        ),
    )


def _format_strike_tag(strike: float) -> str:
    if float(strike).is_integer():
        return str(int(strike))
    return f"{strike:.2f}".rstrip("0").rstrip(".")


def resolve_format(requested: ChartFormat) -> Literal["png", "svg"]:
    """Resolve 'auto' to 'png' when matplotlib is installed, otherwise 'svg'."""
    if requested in ("png", "svg"):
        return requested
    if requested != "auto":
        raise ValueError(f"Unsupported chart format '{requested}'. Choose auto, png, or svg.")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return "svg"
    return "png"


def _render_matplotlib_chart(
    spec: ChartSpec,
    series: list[tuple[StrikeBucket, str, list[date], list[float]]],
    output_path: Path,
    pyplot_module: Any | None = None,
    dates_module: Any | None = None,
) -> Path:
    if pyplot_module is None or dates_module is None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
    else:
        plt = pyplot_module
        mdates = dates_module

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for bucket, label, xs, ys in series:
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            color=BUCKET_COLORS[bucket],
            label=label,
        )

    ax.set_title(spec.title, fontsize=12, pad=12)
    ax.set_xlabel("Expiration Date", fontsize=10)
    ax.set_ylabel(spec.y_label, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True)

    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _nice_range(values: list[float]) -> tuple[float, float]:
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi, abs_tol=1e-9):
        pad = max(abs(lo) * 0.15, 0.5)
        return max(0.0, lo - pad) if lo >= 0 else lo - pad, hi + pad
    pad = (hi - lo) * 0.10
    ymin = max(0.0, lo - pad) if lo >= 0 else lo - pad
    return ymin, hi + pad


def _render_svg_chart(
    spec: ChartSpec,
    series: list[tuple[StrikeBucket, str, list[date], list[float]]],
    output_path: Path,
) -> Path:
    width, height = 960, 540
    pad_left, pad_right, pad_top, pad_bottom = 86, 40, 74, 92
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    all_dates = sorted({d for _, _, xs, _ in series for d in xs})
    all_ys = [y for _, _, _, ys in series for y in ys]
    if not all_dates or not all_ys:
        raise ValueError("Cannot render chart with empty option data.")

    x_ordinals = [d.toordinal() for d in all_dates]
    x_min, x_max = x_ordinals[0], x_ordinals[-1]
    y_min, y_max = _nice_range(all_ys)

    def map_x(d: date) -> float:
        if x_max == x_min:
            return pad_left + plot_w / 2.0
        return pad_left + ((d.toordinal() - x_min) / (x_max - x_min)) * plot_w

    def map_y(val: float) -> float:
        return pad_top + plot_h - ((val - y_min) / (y_max - y_min)) * plot_h

    title_lines = spec.title.split("\n")
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{escape(title_lines[0])}</text>',
    ]
    if len(title_lines) > 1:
        parts.append(
            f'<text x="{width / 2:.1f}" y="48" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#4b5563">{escape(title_lines[1])}</text>'
        )

    # Y gridlines & ticks
    num_y_ticks = 5
    for i in range(num_y_ticks + 1):
        val = y_min + (y_max - y_min) * (i / num_y_ticks)
        py = map_y(val)
        parts.append(
            f'<line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" stroke="#e5e7eb" stroke-dasharray="4,4"/>'
        )
        label = f"{spec.y_prefix}{val:.2f}{spec.y_suffix}"
        parts.append(
            f'<text x="{pad_left - 10}" y="{py + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#374151">{escape(label)}</text>'
        )

    # X gridlines & date ticks (at most 8 evenly spaced labels to avoid overlap)
    step = max(1, math.ceil(len(all_dates) / 8))
    tick_dates = all_dates[::step]
    if all_dates[-1] not in tick_dates:
        tick_dates.append(all_dates[-1])
    for d in tick_dates:
        px = map_x(d)
        parts.append(
            f'<line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{pad_top + plot_h}" stroke="#f3f4f6"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{pad_top + plot_h + 22}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#374151">{d.isoformat()}</text>'
        )

    # Axes border and axis labels
    parts.append(
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#9ca3af" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{height - 20}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#111827">Expiration Date</text>'
    )
    y_mid = pad_top + plot_h / 2.0
    parts.append(
        f'<text x="22" y="{y_mid:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#111827" transform="rotate(-90 22 {y_mid:.1f})">{escape(spec.y_label)}</text>'
    )

    # Series lines and markers
    for bucket, _label, xs, ys in series:
        color = BUCKET_COLORS[bucket]
        coords = [(map_x(x), map_y(y)) for x, y in zip(xs, ys)]
        pts_attr = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts_attr}"/>')
        for cx, cy in coords:
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="1"/>')

    # Legend box (top-right inside plot)
    legend_x = pad_left + 14
    legend_y = pad_top + 12
    legend_h = 18 + 20 * len(series)
    legend_w = 270
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="{legend_w}" height="{legend_h}" rx="4" fill="#ffffff" fill-opacity="0.9" stroke="#d1d5db"/>'
    )
    for idx, (bucket, label, _xs, _ys) in enumerate(series):
        ly = legend_y + 18 + idx * 20
        color = BUCKET_COLORS[bucket]
        parts.append(f'<line x1="{legend_x + 10}" y1="{ly - 4}" x2="{legend_x + 28}" y2="{ly - 4}" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{legend_x + 19}" cy="{ly - 4}" r="3.5" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 36}" y="{ly}" font-family="sans-serif" font-size="11" fill="#111827">{escape(label)}</text>'
        )

    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path


def emit_option_charts(
    term: OptionTermStructure,
    output_dir: str | Path = "outputs",
    chart_format: ChartFormat = "auto",
    pyplot_module: Any | None = None,
    dates_module: Any | None = None,
) -> tuple[Path, Path]:
    """Generate both option charts (price and price/strike*100) and return their paths."""
    resolved_fmt = resolve_format(chart_format)
    out_dir = Path(output_dir)
    strike_tag = _format_strike_tag(term.input_strike)
    stem = f"{term.symbol}_{term.option_type}_k{strike_tag}"

    emitted: list[Path] = []
    for spec in _chart_specs(term):
        series = _prepare_series(term, spec.metric)
        if not series:
            raise ValueError(f"No data points available to plot {spec.metric}.")
        out_path = out_dir / f"{stem}_{spec.file_suffix}.{resolved_fmt}"
        if resolved_fmt == "png":
            emitted.append(
                _render_matplotlib_chart(
                    spec,
                    series,
                    out_path,
                    pyplot_module=pyplot_module,
                    dates_module=dates_module,
                )
            )
        else:
            emitted.append(_render_svg_chart(spec, series, out_path))

    return emitted[0], emitted[1]
