from __future__ import annotations

# ---------------------------------------------------------------------------
# Make sure we can import the local `src` package when run via Streamlit
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Standard imports
# ---------------------------------------------------------------------------
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from src.charts import build_price_and_events_chart
from src.config import settings
from src.data_access import (
    SP500_INDEX_SYMBOL,
    get_duckdb_connection,
    get_latest_trading_date,
    get_most_recent_trading_date_on_or_before,
    get_price_history,
    refresh_prices_for_universe,
)
from src.events_service import get_earnings_for_window, get_dividends_for_window
from src.volatility import rank_sp500_by_abnormal_volatility

# Try to import a news refresh helper if it exists
try:  # pragma: no cover - optional helper
    from src.data_access import refresh_news_for_universe  # type: ignore
except Exception:  # noqa: BLE001
    refresh_news_for_universe = None


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Daily Deviations",
    layout="wide",
)

st.title("Daily Deviations")
st.caption(
    "S&P 500 abnormal volatility scanner — with price charts and news context."
)

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.header("Data & Settings")

# Refresh button
if st.sidebar.button("🔁 Refresh data (prices + news)", use_container_width=True):
    with st.spinner("Refreshing prices from FMP…"):
        _price_results = refresh_prices_for_universe()
    if refresh_news_for_universe is not None:
        with st.spinner("Refreshing news from FMP…"):
            _news_results = refresh_news_for_universe()
    st.sidebar.success("Refresh complete. Reload the page if needed.")

# Determine latest trading date
latest_trading_date = get_latest_trading_date()

if latest_trading_date is None:
    st.warning(
        "No price data found yet. Please click **'Refresh data (prices + news)'** "
        "in the sidebar to fetch initial S&P 500 prices and news."
    )
    st.stop()

# Analysis date input (in sidebar)
selected_date = st.sidebar.date_input(
    "Analysis date",
    value=latest_trading_date,
    max_value=latest_trading_date,
)

# Map to the most recent trading date on/before the selected date
effective_date = get_most_recent_trading_date_on_or_before(selected_date)
if effective_date is None:
    st.error(
        "Could not find any trading day on or before the selected date. "
        "Try choosing a later date or refreshing data."
    )
    st.stop()

st.sidebar.markdown(f"**Effective trading date:** `{effective_date}`")

# ---------------------------------------------------------------------------
# Volatility ranking + price columns
# ---------------------------------------------------------------------------

st.subheader(f"Top {settings.top_n_volatile} S&P 500 abnormal movers on {effective_date}")

vol_df = rank_sp500_by_abnormal_volatility(effective_date)

if vol_df.empty:
    st.warning(
        "No eligible stocks found for the selected date "
        "(insufficient history or no data)."
    )
    st.stop()

con = get_duckdb_connection()

# Previous trading day (global) – may be None if this is the first day
prev_row = con.execute(
    """
    SELECT max(CAST(date AS DATE))
    FROM prices
    WHERE CAST(date AS DATE) < ?
    """,
    [effective_date],
).fetchone()
prev_trading_date = prev_row[0] if prev_row is not None else None

# Fetch prev/close prices for all symbols (excluding index)
if prev_trading_date is not None:
    price_summary = con.execute(
        """
        SELECT
            symbol,
            MAX(CASE WHEN CAST(date AS DATE) = ? THEN adjClose END) AS close_today,
            MAX(CASE WHEN CAST(date AS DATE) = ? THEN adjClose END) AS close_prev
        FROM prices
        WHERE CAST(date AS DATE) IN (?, ?)
          AND symbol <> ?
        GROUP BY symbol
        """,
        [effective_date, prev_trading_date, effective_date, prev_trading_date, SP500_INDEX_SYMBOL],
    ).df()
else:
    # Only today's close is available (no prior day)
    price_summary = con.execute(
        """
        SELECT
            symbol,
            MAX(CASE WHEN CAST(date AS DATE) = ? THEN adjClose END) AS close_today
        FROM prices
        WHERE CAST(date AS DATE) = ?
          AND symbol <> ?
        GROUP BY symbol
        """,
        [effective_date, effective_date, SP500_INDEX_SYMBOL],
    ).df()
    price_summary["close_prev"] = pd.NA

vol_df = vol_df.merge(price_summary, on="symbol", how="left")

# Display the ranking table (with new price columns)
display_cols = [
    "symbol",
    "company_name",
    "close_prev",
    "close_today",
    "z_D",
    "vol_score",
    "r_D",
    "mu",
    "sigma",
    "n_history_days",
]
display_cols = [c for c in display_cols if c in vol_df.columns]

table_df = vol_df[display_cols].rename(
    columns={
        "symbol": "Symbol",
        "company_name": "Company",
        "close_prev": "Prev close",
        "close_today": "Close",
        "z_D": "z-score (today)",
        "vol_score": "|z| score",
        "r_D": "Return today",
        "mu": "Avg daily return",
        "sigma": "Daily vol (σ)",
        "n_history_days": "# history days",
    }
)

st.dataframe(
    table_df,
    use_container_width=True,
    hide_index=True,
)

# ---------------------------------------------------------------------------
# Stock selector + full-width chart
# ---------------------------------------------------------------------------

st.subheader("Focus view: chart & news")

symbols = vol_df["symbol"].tolist()


def _fmt_symbol(sym: str) -> str:
    if "company_name" in vol_df.columns:
        match = vol_df.loc[vol_df["symbol"] == sym]
        if not match.empty:
            name = match["company_name"].iloc[0]
            if pd.notna(name) and str(name).strip():
                return f"{sym} – {name}"
    return sym


selected_symbol = st.selectbox(
    "Select a stock to view details",
    options=symbols,
    index=0,
    format_func=_fmt_symbol,
)

selected_row = vol_df.loc[vol_df["symbol"] == selected_symbol].iloc[0]

# Basic metrics just above the chart
st.markdown(
    f"**{selected_symbol}**"
    + (
        f" – {selected_row['company_name']}"
        if "company_name" in selected_row
        and pd.notna(selected_row["company_name"])
        else ""
    )
)

st.markdown(
    f"- **Today’s z-score:** `{selected_row['z_D']:.2f}`  "
    f"(vol score = `{abs(selected_row['z_D']):.2f}`)"
)
st.markdown(
    f"- **Today’s return:** `{selected_row['r_D']:.2%}`  "
    f"vs avg `{selected_row['mu']:.2%}` (σ = `{selected_row['sigma']:.2%}`)"
)

# 1-year window for chart
window_days = 365
chart_start = effective_date - timedelta(days=window_days)

stock_prices = get_price_history(
    symbol=selected_symbol,
    start_date=chart_start,
    end_date=effective_date,
)
sp500_prices = get_price_history(
    symbol=SP500_INDEX_SYMBOL,
    start_date=chart_start,
    end_date=effective_date,
)

if stock_prices.empty or sp500_prices.empty:
    st.info(
        "Insufficient price history to render the chart for this stock. "
        "Try refreshing data or choosing another date."
    )
else:
    # Fetch earnings & dividend events for the same 1-year window
    earnings_events = get_earnings_for_window(
        selected_symbol, chart_start, effective_date
    )
    dividend_events = get_dividends_for_window(
        selected_symbol, chart_start, effective_date
    )

    fig = build_price_and_events_chart(
        symbol=selected_symbol,
        as_of_date=effective_date,
        stock_prices=stock_prices,
        sp500_prices=sp500_prices,
        company_name=(
            selected_row["company_name"]
            if "company_name" in selected_row
            else None
        ),
        earnings_events=earnings_events if not earnings_events.empty else None,
        dividend_events=dividend_events if not dividend_events.empty else None,
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# News section UNDER the chart
# ---------------------------------------------------------------------------

st.subheader("News & external summary prompt")

NEWS_LOOKBACK_DAYS = 7
news_start = effective_date - timedelta(days=NEWS_LOOKBACK_DAYS)

news_df = con.execute(
    """
    SELECT symbol, publishedDate, title, site, text, url
    FROM news
    WHERE symbol = ?
      AND CAST(publishedDate AS DATE) BETWEEN ? AND ?
    ORDER BY publishedDate DESC
    """,
    [selected_symbol, news_start, effective_date],
).df()

if news_df.empty:
    st.info(
        f"No news found for {selected_symbol} in the last "
        f"{NEWS_LOOKBACK_DAYS} days."
    )
else:
    # --- Build downloadable GenAI prompt with ALL recent articles (FIRST) ---
    lines: list[str] = []
    lines.append(
        f"You are a financial analyst. Using the following news articles "
        f"about {selected_symbol} as of {effective_date.isoformat()}, "
        "write a concise explanation (3–5 bullet points) of why the stock "
        "moved today and what risks or opportunities investors should monitor.\n"
    )

    for i, row in news_df.iterrows():
        pub_i = row["publishedDate"]
        if isinstance(pub_i, (pd.Timestamp, datetime)):
            pub_i_str = pub_i.strftime("%Y-%m-%d %H:%M")
        else:
            pub_i_str = str(pub_i)

        lines.append(f"Article {i + 1}:")
        lines.append(f"Title: {row.get('title', '')}")
        site_i = row.get("site", "")
        url_i = row.get("url", "")
        meta = []
        if site_i:
            meta.append(str(site_i))
        if pub_i_str:
            meta.append(pub_i_str)
        if url_i:
            meta.append(str(url_i))
        if meta:
            lines.append("Source/date/url: " + " | ".join(meta))
        lines.append("Content:")
        lines.append(str(row.get("text", "") or "").strip())
        lines.append("")  # blank line between articles

    prompt_text = "\n".join(lines)

    st.download_button(
        label="⬇️ Download news prompt for GenAI summary",
        data=prompt_text,
        file_name=f"{selected_symbol}_news_prompt_{effective_date.isoformat()}.txt",
        mime="text/plain",
    )

    # --- Show the 10 most recent articles ---
    TOP_N = 10
    st.markdown("#### Latest news")

    def _render_article(row: pd.Series) -> None:
        pub = row["publishedDate"]
        if isinstance(pub, (pd.Timestamp, datetime)):
            pub_str = pub.strftime("%Y-%m-%d %H:%M")
        else:
            pub_str = str(pub)

        st.markdown(f"**{row.get('title', '(no title)')}**")
        meta_bits = []
        site = row.get("site", None)
        if pd.notna(site) and str(site).strip():
            meta_bits.append(str(site))
        if pub_str:
            meta_bits.append(pub_str)
        if meta_bits:
            st.caption(" • ".join(meta_bits))

        text = str(row.get("text", "") or "").strip()
        if text:
            preview = text[:600] + ("…" if len(text) > 600 else "")
            st.write(preview)
        url = row.get("url", None)
        if isinstance(url, str) and url.strip():
            st.markdown(f"[Read full article]({url})")
        st.markdown("---")

    # First 10
    for _, row in news_df.head(TOP_N).iterrows():
        _render_article(row)

    # Remaining in an expander
    if len(news_df) > TOP_N:
        with st.expander(f"Show remaining {len(news_df) - TOP_N} articles"):
            for _, row in news_df.iloc[TOP_N:].iterrows():
                _render_article(row)

st.caption(
    "Tip: upload the downloaded prompt to your GenAI tool of choice "
    "to generate a custom narrative summary."
)
