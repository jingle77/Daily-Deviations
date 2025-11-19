from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd
import plotly.graph_objects as go


def build_price_and_events_chart(
    symbol: str,
    as_of_date: date,
    stock_prices: pd.DataFrame,
    sp500_prices: pd.DataFrame,
    *,
    company_name: Optional[str] = None,  # kept for future flexibility, not used in title
    earnings_events: Optional[pd.DataFrame] = None,
    dividend_events: Optional[pd.DataFrame] = None,
    **_: dict,
) -> go.Figure:
    """
    Dual-axis price chart: stock vs S&P 500.

    - Left y-axis: stock adjusted close (symbol).
    - Right y-axis: S&P 500 adjusted close.
    - Earnings markers: EPS estimate / actual / difference (Δ) shown as
      labels near the price line. Difference is color-coded:
        * green if actual > estimate
        * red if actual < estimate
        * neutral if equal or estimates missing
    - Dividend markers: '$<amount>' labels, larger, dark text.
    """
    # --- Prep price data ---
    stock = stock_prices.copy()
    stock["date"] = pd.to_datetime(stock["date"])
    stock = stock.sort_values("date")

    spx = sp500_prices.copy()
    spx["date"] = pd.to_datetime(spx["date"])
    spx = spx.sort_values("date")

    # Ensure columns exist
    if "adjClose" not in stock.columns or "adjClose" not in spx.columns:
        raise ValueError(
            "Expected 'adjClose' column in both stock and sp500 dataframes."
        )

    fig = go.Figure()

    # --- Stock trace (left axis) ---
    fig.add_trace(
        go.Scatter(
            x=stock["date"],
            y=stock["adjClose"],
            mode="lines",
            name=symbol,
            hovertemplate=f"{symbol}: %{{y:.2f}}<extra></extra>",
            yaxis="y",  # primary
        )
    )

    # --- S&P 500 trace (right axis) ---
    fig.add_trace(
        go.Scatter(
            x=spx["date"],
            y=spx["adjClose"],
            mode="lines",
            name="S&P 500",
            line=dict(dash="dot"),
            hovertemplate="S&P 500: %{y:.2f}<extra></extra>",
            yaxis="y2",  # secondary axis
        )
    )

    # --- Vertical analysis-date line as a shape (does NOT affect y-scale) ---
    as_of_ts = pd.to_datetime(as_of_date)

    fig.add_shape(
        type="line",
        x0=as_of_ts,
        x1=as_of_ts,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",  # spans full height of the plotting area
        line=dict(color="gray", dash="dash", width=1),
    )

    # ------------------------------------------------------------------
    # Earnings & dividends markers (if data is provided)
    # ------------------------------------------------------------------
    # Attach events to the stock price series so labels sit on/near price line.
    stock_for_merge = stock[["date", "adjClose"]].rename(
        columns={"adjClose": "price"}
    )
    stock_for_merge = stock_for_merge.sort_values("date")

    # Colors
    pos_color = "#006400"   # dark green for positive Δ
    neg_color = "#8B0000"   # dark red for negative Δ
    neu_color = "#222222"   # dark neutral for flat / missing
    earnings_marker_color = "#1f77b4"  # distinct blue
    dividends_marker_color = "#ff7f0e"  # distinct orange

    # --- Earnings markers ---
    if earnings_events is not None and not earnings_events.empty:
        ed = earnings_events.copy()
        ed["date"] = pd.to_datetime(ed["date"])
        ed = ed.sort_values("date")

        merged_ed = pd.merge_asof(
            ed,
            stock_for_merge,
            on="date",
            direction="backward",
        )

        # Scatter markers (visible in legend)
        fig.add_trace(
            go.Scatter(
                x=merged_ed["date"],
                y=merged_ed["price"],
                mode="markers",
                name="Earnings",
                marker=dict(symbol="diamond", size=12, color=earnings_marker_color),
                hovertemplate=(
                    "Earnings<br>"
                    "Date: %{x|%Y-%m-%d}<br>"
                    "Price: %{y:.2f}<extra></extra>"
                ),
                yaxis="y",
            )
        )

        # Annotations for each earnings event: Est / Act / Δ
        for _, row in merged_ed.iterrows():
            event_date = row["date"]
            price_at_event = row["price"]

            est = row.get("epsEstimated")
            act = row.get("epsActual")

            lines = []
            if pd.notna(est):
                lines.append(f"Est {est:.2f}")
            if pd.notna(act):
                lines.append(f"Act {act:.2f}")

            # Difference if we have both
            color = neu_color
            if pd.notna(est) and pd.notna(act):
                diff = act - est
                if diff > 0:
                    color = pos_color
                elif diff < 0:
                    color = neg_color
                else:
                    color = neu_color
                lines.append(f"Δ {diff:+.2f}")
            elif not lines:
                # No usable data at all; fall back on generic label
                lines.append("Earnings")

            text = "<br>".join(lines)

            fig.add_annotation(
                x=event_date,
                y=price_at_event,
                xanchor="center",
                yanchor="bottom",
                yshift=10,  # pixels above the price point
                showarrow=False,
                text=text,
                font=dict(size=12, color=color),
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor=color,
                borderwidth=0.5,
                borderpad=2,
            )

    # --- Dividend markers ---
    if dividend_events is not None and not dividend_events.empty:
        dd = dividend_events.copy()
        dd["date"] = pd.to_datetime(dd["date"])
        dd = dd.sort_values("date")

        merged_dd = pd.merge_asof(
            dd,
            stock_for_merge,
            on="date",
            direction="backward",
        )

        labels = []
        for _, row in merged_dd.iterrows():
            # Prefer adjDividend, fallback to dividend
            val = row.get("adjDividend")
            if pd.isna(val):
                val = row.get("dividend")
            if pd.notna(val):
                label = f"${val:.2f}"
            else:
                label = "$?"
            labels.append(label)

        fig.add_trace(
            go.Scatter(
                x=merged_dd["date"],
                y=merged_dd["price"],
                mode="markers+text",
                name="Dividends",
                marker=dict(symbol="triangle-down", size=12, color=dividends_marker_color),
                text=labels,
                textposition="top center",
                textfont=dict(size=12, color="#111111"),
                hovertemplate=(
                    "Dividend<br>"
                    "Date: %{x|%Y-%m-%d}<br>"
                    "Price: %{y:.2f}<extra></extra>"
                ),
                yaxis="y",
            )
        )

    # ------------------------------------------------------------------
    # Layout: dual y-axes, NO title, bigger legend
    # ------------------------------------------------------------------
    fig.update_layout(
        xaxis=dict(title="Date"),
        yaxis=dict(title=symbol),  # left axis = stock
        yaxis2=dict(
            title="S&P 500",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="center",
            x=0.5,
            font=dict(size=16),  # slightly bigger legend font
        ),
        margin=dict(l=40, r=40, t=40, b=40),
        hovermode="x unified",
    )

    # Intentionally no chart title; Streamlit heading provides the context.
    return fig
