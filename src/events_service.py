from __future__ import annotations

from datetime import date
from functools import lru_cache

import pandas as pd

from .fmp_client import FMPClient

_client = FMPClient()


@lru_cache(maxsize=512)
def _fetch_earnings_full(symbol: str) -> pd.DataFrame:
    """
    Fetch full earnings history for a symbol from FMP and cache in-memory.

    Returns a DataFrame with at least:
      - 'date'
      - 'epsActual', 'epsEstimated'
      - 'revenueActual', 'revenueEstimated'
    """
    try:
        df = _client.get_earnings(symbol)
    except Exception:
        return pd.DataFrame()
    if df is None:
        return pd.DataFrame()
    return df


@lru_cache(maxsize=512)
def _fetch_dividends_full(symbol: str) -> pd.DataFrame:
    """
    Fetch full dividend history for a symbol from FMP and cache in-memory.

    Returns a DataFrame with at least:
      - 'date'
      - 'adjDividend', 'dividend'
    """
    try:
        df = _client.get_dividends(symbol)
    except Exception:
        return pd.DataFrame()
    if df is None:
        return pd.DataFrame()
    return df


def get_earnings_for_window(
    symbol: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """
    Return earnings events for `symbol` between start_date and end_date (inclusive).
    """
    df = _fetch_earnings_full(symbol)
    if df.empty:
        return df

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    return df.loc[mask].sort_values("date")


def get_dividends_for_window(
    symbol: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """
    Return dividend events for `symbol` between start_date and end_date (inclusive).
    """
    df = _fetch_dividends_full(symbol)
    if df.empty:
        return df

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    return df.loc[mask].sort_values("date")
