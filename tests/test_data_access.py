# tests/test_data_access.py
from datetime import date

import duckdb
import pandas as pd

import src.data_access as da


class FakeFMPClient:
    def __init__(self, df):
        self._df = df

    def get_daily_prices(self, symbol, from_date=None, to_date=None):
        # ignore dates for this simple test
        df = self._df.copy()
        df["symbol"] = symbol
        return df


def test_refresh_prices_for_symbol_writes_parquet(tmp_path, monkeypatch):
    # Patch price path to tmp_path
    monkeypatch.setattr(da, "_price_parquet_path", lambda sym: tmp_path / f"{sym}.parquet")

    # Fake price data
    df_prices = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).date,
            "adjClose": [100.0, 101.0],
        }
    )
    client = FakeFMPClient(df_prices)

    res = da.refresh_prices_for_symbol("TEST", client=client, full_refresh=True)
    assert res.new_rows == 2
    assert (tmp_path / "TEST.parquet").exists()

    # Second refresh with same data should append 0 new rows (deduped)
    res2 = da.refresh_prices_for_symbol("TEST", client=client, full_refresh=False)
    assert res2.new_rows == 0


def test_get_latest_trading_date_uses_duckdb(monkeypatch, tmp_path):
    # Build a small in-memory DuckDB connection and patch get_duckdb_connection
    con = duckdb.connect(":memory:")
    df = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB"],
            "date": [date(2024, 1, 2), date(2024, 1, 3)],
            "adjClose": [100.0, 200.0],
        }
    )
    con.register("prices", df)

    monkeypatch.setattr(da, "get_duckdb_connection", lambda: con)

    latest = da.get_latest_trading_date()
    assert latest == date(2024, 1, 3)
