from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import settings
from .data_access import (
    get_sp500_price_history_up_to,
    get_sp500_constituents_local,
)

# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------


@dataclass
class VolatilityMetrics:
    symbol: str
    as_of_date: date
    r_D: float        # return on the analysis date
    z_D: float        # abnormality z-score
    mu: float         # historical mean daily return
    sigma: float      # historical daily volatility (std dev)
    n_history_days: int


# ---------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------


def compute_daily_returns(
    prices: pd.DataFrame,
    price_col: str = "adjClose",
) -> pd.DataFrame:
    """
    Compute simple daily returns per symbol:

        r_t = (P_t - P_{t-1}) / P_{t-1}

    Parameters
    ----------
    prices : pd.DataFrame
        Must contain at least ['symbol', 'date', price_col].
        'date' can be string, datetime, or date; we normalize it.
    price_col : str
        Column to use as price (default 'adjClose').

    Returns
    -------
    pd.DataFrame
        Original columns + a 'return' column.
    """
    if prices.empty:
        out = prices.copy()
        out["return"] = pd.Series(dtype="float64")
        return out

    required = {"symbol", "date", price_col}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"compute_daily_returns: missing required columns {missing}")

    df = prices.copy()

    # Normalize date to Python date objects so we know exactly what we're comparing
    df["date"] = pd.to_datetime(df["date"]).dt.date

    # Ensure price is numeric
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    # Sort for pct_change to make sense
    df.sort_values(["symbol", "date"], inplace=True)

    # Compute returns per symbol
    df["return"] = (
        df.groupby("symbol")[price_col]
        .apply(lambda s: s.pct_change())
        .reset_index(level=0, drop=True)
    )

    return df


def compute_volatility_for_symbol(
    returns_df: pd.DataFrame,
    symbol: str,
    as_of_date: date,
    min_history_days: Optional[int] = None,
) -> Optional[VolatilityMetrics]:
    """
    Compute abnormal volatility metrics for a single symbol on as_of_date.

    Conditions for returning metrics:
    - We have a return on as_of_date (r_D is not NaN).
    - We have at least `min_history_days` prior daily returns.
    - Historical volatility sigma > 0 and not NaN.

    Otherwise, return None to signal "not eligible".
    """
    if min_history_days is None:
        min_history_days = settings.min_history_days

    sub = returns_df[returns_df["symbol"] == symbol].copy()
    if sub.empty:
        return None

    # Normalize date again just in case the caller didn't
    sub["date"] = pd.to_datetime(sub["date"]).dt.date
    sub.sort_values("date", inplace=True)

    # Ensure we actually have a row on as_of_date
    mask_asof = sub["date"] == as_of_date
    if not mask_asof.any():
        return None

    r_series = sub.loc[mask_asof, "return"].dropna()
    if r_series.empty:
        return None

    r_D = float(r_series.iloc[0])

    # Historical series: strictly before as_of_date
    hist = sub.loc[sub["date"] < as_of_date, "return"].dropna()
    n_hist = int(hist.shape[0])
    if n_hist < min_history_days:
        return None

    mu = float(hist.mean())
    sigma = float(hist.std(ddof=1))

    if sigma == 0.0 or np.isnan(sigma):
        return None

    z_D = (r_D - mu) / sigma

    return VolatilityMetrics(
        symbol=symbol,
        as_of_date=as_of_date,
        r_D=r_D,
        z_D=z_D,
        mu=mu,
        sigma=sigma,
        n_history_days=n_hist,
    )


# ---------------------------------------------------------------------
# Ranking across the S&P 500 universe
# ---------------------------------------------------------------------


def rank_sp500_by_abnormal_volatility(as_of_date: date) -> pd.DataFrame:
    """
    Compute abnormal volatility metrics for all S&P 500 names and return
    a DataFrame ranked by |z_D| descending.

    Returns
    -------
    pd.DataFrame
        Columns:
            - symbol
            - as_of_date
            - r_D
            - z_D
            - mu
            - sigma
            - n_history_days
            - vol_score (|z_D|)
            - company_name (if available)
    """
    # 1) Load price history for the S&P 500 universe up to as_of_date
    prices = get_sp500_price_history_up_to(as_of_date)
    if prices.empty:
        # This will trigger the "No eligible stocks" message in the app.
        return pd.DataFrame()

    # 2) Compute daily returns
    rets = compute_daily_returns(prices)

    # 3) Compute metrics per symbol
    symbols = sorted(rets["symbol"].unique())
    metrics: List[VolatilityMetrics] = []

    for sym in symbols:
        m = compute_volatility_for_symbol(
            returns_df=rets,
            symbol=sym,
            as_of_date=as_of_date,
            min_history_days=settings.min_history_days,
        )
        if m is not None:
            metrics.append(m)

    if not metrics:
        # No symbol met the eligibility criteria
        return pd.DataFrame()

    # 4) Convert to DataFrame
    df = pd.DataFrame(
        {
            "symbol": [m.symbol for m in metrics],
            "as_of_date": [m.as_of_date for m in metrics],
            "r_D": [m.r_D for m in metrics],
            "z_D": [m.z_D for m in metrics],
            "mu": [m.mu for m in metrics],
            "sigma": [m.sigma for m in metrics],
            "n_history_days": [m.n_history_days for m in metrics],
        }
    )

    # 5) Volatility score: |z_D|
    df["vol_score"] = df["z_D"].abs()

    # 6) Attach company names if available
    try:
        const = get_sp500_constituents_local()
    except FileNotFoundError:
        const = pd.DataFrame(columns=["symbol"])

    name_col = None
    for candidate in ["name", "companyName", "company_name"]:
        if candidate in const.columns:
            name_col = candidate
            break

    if name_col is not None:
        df = df.merge(
            const[["symbol", name_col]],
            on="symbol",
            how="left",
        ).rename(columns={name_col: "company_name"})
    else:
        df["company_name"] = None

    # 7) Sort and truncate to top N
    df = df.sort_values("vol_score", ascending=False).reset_index(drop=True)

    top_n = settings.top_n_volatile
    if top_n is not None and top_n > 0:
        df = df.head(top_n)

    return df
