# tests/test_volatility.py
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.volatility import (
    compute_daily_returns,
    compute_volatility_for_symbol,
    rank_sp500_by_abnormal_volatility,
)
from src.config import settings


def _make_price_series(symbol: str, start: date, n_days: int, base_price: float = 100.0):
    dates = [start + timedelta(days=i) for i in range(n_days)]
    # Simple deterministic ramp: +1 per day
    prices = [base_price + i for i in range(n_days)]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "date": dates,
            "adjClose": prices,
        }
    )


def test_compute_daily_returns_simple_case():
    start = date(2024, 1, 1)
    df = _make_price_series("TEST", start, 3, base_price=100.0)
    # Prices: 100, 101, 102 -> returns: NaN, 0.01, ~0.00990099
    out = compute_daily_returns(df, price_col="adjClose")

    assert out.loc[0, "return"] != out.loc[0, "return"]  # NaN
    assert np.isclose(out.loc[1, "return"], 0.01, atol=1e-6)
    assert np.isclose(out.loc[2, "return"], (102 - 101) / 101, atol=1e-6)


def test_compute_volatility_for_symbol_insufficient_history():
    # Only 5 days of history, less than MIN_HISTORY_DAYS, so we should get None
    start = date(2024, 1, 1)
    df = _make_price_series("TEST", start, 5, base_price=100.0)
    rets = compute_daily_returns(df)

    as_of = start + timedelta(days=4)
    m = compute_volatility_for_symbol(
        returns_df=rets,
        symbol="TEST",
        as_of_date=as_of,
        min_history_days=10,  # require more than we have
    )
    assert m is None


def test_compute_volatility_for_symbol_basic_z_score():
    # Construct a series where we know the z-score exactly:
    # Suppose returns before D are all 0, and on D we have +10%.
    start = date(2024, 1, 1)
    days = 65
    df = _make_price_series("TEST", start, days, base_price=100.0)

    # Override prices so that:
    # - day 0..62: flat at 100
    # - day 63: still 100
    # - day 64 (D): 110 (10% jump)
    df["adjClose"] = 100.0
    df.loc[64, "adjClose"] = 110.0

    rets = compute_daily_returns(df)
    as_of = df.loc[64, "date"]

    m = compute_volatility_for_symbol(
        returns_df=rets,
        symbol="TEST",
        as_of_date=as_of,
        min_history_days=60,
    )

    # All pre-D returns are 0 -> mu = 0, sigma = 0 -> should be filtered out (None).
    # Our function is designed to drop zero-variance series.
    assert m is None


def test_rank_sp500_by_abnormal_volatility_empty_prices(monkeypatch):
    # Rank function defers to data_access.get_sp500_price_history_up_to.
    # We monkeypatch it to return empty df and ensure we get an empty result.
    import src.volatility as vol_module

    def fake_get_prices(_as_of):
        return pd.DataFrame()

    monkeypatch.setattr(vol_module, "get_sp500_price_history_up_to", fake_get_prices)
    result = rank_sp500_by_abnormal_volatility(as_of_date=date(2024, 1, 10))
    assert result.empty

# tests/test_volatility_sanity.py

from datetime import date

from src.data_access import get_latest_trading_date
from src.volatility import rank_sp500_by_abnormal_volatility


def test_volatility_eligibility_sanity():
    """
    Sanity check: how many stocks get a volatility z-score on a given date?

    Prints:
      - as_of_date used,
      - number of eligible stocks (with z-scores),
      - top 5 symbols by |z_D|.
    """
    as_of = get_latest_trading_date()
    assert as_of is not None, "No latest trading date found in prices; refresh data first."

    df = rank_sp500_by_abnormal_volatility(as_of)

    print(f"\nVolatility eligibility sanity check for as_of_date = {as_of}:")
    print(f"  Number of eligible stocks: {len(df)}")

    if not df.empty:
        print("  Top 5 by |z_D|:")
        print(df[["symbol", "company_name", "z_D", "vol_score"]].head(5).to_string(index=False))

from datetime import date
from src.volatility import rank_sp500_by_abnormal_volatility

def test_volatility_for_specific_date():
    as_of = date(2025, 11, 17)
    df = rank_sp500_by_abnormal_volatility(as_of)
    print(f"\nEligible stocks for {as_of}: {len(df)}")
    if not df.empty:
        print(df[["symbol", "company_name", "z_D", "vol_score"]].head(10).to_string(index=False))
