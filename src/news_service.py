# src/news_service.py
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .config import settings
from .data_access import (
    ensure_data_dirs,
    get_duckdb_connection,
    load_sp500_constituents,
)
from .fmp_client import FMPClient, default_client

logger = logging.getLogger(__name__)

SP500_INDEX_SYMBOL = "^GSPC"


@dataclass
class NewsRefreshResult:
    symbol: str
    new_rows: int
    total_rows: int


def _news_parquet_path(symbol: str) -> Path:
    return settings.news_dir / f"{symbol.replace('/', '_')}_news.parquet"


def _load_news_parquet_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _deduplicate_news(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate news rows.

    FMP news items typically have stable URLs and titles.
    We dedupe by ['symbol', 'publishedDate', 'title', 'url'] when present.
    """
    if df.empty:
        return df

    key_cols = [col for col in ["symbol", "publishedDate", "title", "url"] if col in df.columns]
    if not key_cols:
        # fall back to dropping exact duplicates
        return df.drop_duplicates().reset_index(drop=True)

    return df.drop_duplicates(subset=key_cols).reset_index(drop=True)


def refresh_news_for_symbol(
    symbol: str,
    client: FMPClient = default_client,
    limit: int = 200,
) -> NewsRefreshResult:
    """
    Refresh news cache for a single symbol.

    Strategy
    --------
    - Fetch the latest `limit` articles from FMP (typically sorted descending by publishedDate).
    - Merge with any existing Parquet for this symbol.
    - Deduplicate and persist back to Parquet.

    This is "incremental" in the sense that:
    - We avoid re-downloading *all* historical news on every run.
    - We keep any older cached news that has already been stored.
    """
    ensure_data_dirs()
    path = _news_parquet_path(symbol)

    df_existing = _load_news_parquet_if_exists(path)
    df_new = client.get_news(symbol=symbol, limit=limit)

    if df_new.empty and df_existing.empty:
        logger.info("No news data for %s", symbol)
        return NewsRefreshResult(symbol=symbol, new_rows=0, total_rows=0)

    combined = pd.concat([df_existing, df_new], ignore_index=True)
    combined = _deduplicate_news(combined)

    # Normalize publishedDate to datetime[UTC]
    if "publishedDate" in combined.columns:
        combined["publishedDate"] = pd.to_datetime(combined["publishedDate"], utc=True)

    combined = combined.sort_values("publishedDate", ascending=False).reset_index(drop=True)

    total_rows_before = len(df_existing)
    total_rows_after = len(combined)
    new_rows = max(0, total_rows_after - total_rows_before)

    combined.to_parquet(path, index=False)

    logger.info(
        "Refreshed news for %s: +%d rows (total=%d)",
        symbol,
        new_rows,
        total_rows_after,
    )

    # Ensure DuckDB sees the file (view is defined over a glob in data_access.get_duckdb_connection)
    get_duckdb_connection()  # side effect: ensures 'news' view exists

    return NewsRefreshResult(symbol=symbol, new_rows=new_rows, total_rows=total_rows_after)


def refresh_news_for_universe(
    client: FMPClient = default_client,
    limit_per_symbol: int = 200,
) -> List[NewsRefreshResult]:
    """
    Refresh news for all S&P 500 constituents (and optionally the index).

    This is intended to be called from the Streamlit sidebar "Refresh data" button.
    """
    df_const = load_sp500_constituents(client=client, force_refresh=False)
    symbols = sorted(df_const["symbol"].unique().tolist())

    # Optionally also fetch index-level news; if it errors, we log and move on.
    symbols_with_index = symbols + [SP500_INDEX_SYMBOL]

    results: List[NewsRefreshResult] = []
    for sym in symbols_with_index:
        try:
            res = refresh_news_for_symbol(sym, client=client, limit=limit_per_symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to refresh news for %s: %s", sym, exc)
            continue
        results.append(res)

    return results


def get_news_for_symbol_window(
    symbol: str,
    center_date: date,
    window_days: Optional[int] = None,
    ensure_cached: bool = True,
    client: FMPClient = default_client,
) -> pd.DataFrame:
    """
    Get news for a symbol in a date window around `center_date`.

    Parameters
    ----------
    symbol : str
        Stock ticker.
    center_date : date
        Analysis date D.
    window_days : int, optional
        Half-window in days (e.g., 3 -> [D-3, D+3]).
        Defaults to settings.news_window_days.
    ensure_cached : bool
        If True and no local Parquet exists, we will fetch news for this symbol
        on-demand before querying.
    client : FMPClient
        FMP client for any on-demand fetches.

    Returns
    -------
    pd.DataFrame
        Subset of cached news for the requested window, sorted by publishedDate
        descending. Columns typically include:
        ['symbol', 'publishedDate', 'title', 'site', 'text', 'url', ...]
    """
    if window_days is None:
        window_days = settings.news_window_days

    ensure_data_dirs()
    path = _news_parquet_path(symbol)

    if not path.exists() and ensure_cached:
        # Lazy initial fetch for this symbol
        refresh_news_for_symbol(symbol, client=client)

    if not path.exists():
        return pd.DataFrame(columns=["symbol", "publishedDate", "title", "site", "text", "url"])

    df = pd.read_parquet(path)
    if df.empty or "publishedDate" not in df.columns:
        return pd.DataFrame(columns=["symbol", "publishedDate", "title", "site", "text", "url"])

    df["publishedDate"] = pd.to_datetime(df["publishedDate"], utc=True)
    # Compare on the date component for a clean ±N day window
    df["pub_date"] = df["publishedDate"].dt.date

    start_date = center_date - timedelta(days=window_days)
    end_date = center_date + timedelta(days=window_days)

    mask = (df["pub_date"] >= start_date) & (df["pub_date"] <= end_date)
    sub = df.loc[mask].copy()

    sub = sub.sort_values("publishedDate", ascending=False).reset_index(drop=True)
    return sub
