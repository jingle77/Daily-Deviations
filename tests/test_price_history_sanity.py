# tests/test_price_history_sanity.py

import pytest

from src.data_access import get_duckdb_connection, SP500_INDEX_SYMBOL


def test_price_history_coverage_sanity():
    """
    Sanity check: how much price history do we actually have per symbol?

    This is not a "real" test with assertions – it's an informational check that
    prints:
      - number of symbols in 'prices' (excluding the index symbol),
      - symbol with the least history (and number of days),
      - symbol with the most history (and number of days),
      - average history length across all symbols.
    """
    con = get_duckdb_connection()

    # Count distinct trading days per symbol, excluding the index (^GSPC)
    df = con.execute(
        """
        SELECT
            symbol,
            COUNT(DISTINCT CAST(date AS DATE)) AS n_days
        FROM prices
        WHERE symbol IS NOT NULL
          AND symbol <> ?
        GROUP BY symbol
        ORDER BY n_days ASC
        """,
        [SP500_INDEX_SYMBOL],
    ).df()

    if df.empty:
        pytest.skip(
            "No price data found in 'prices' view. "
            "Run the app's 'Refresh data (prices + news)' first."
        )

    n_symbols = df.shape[0]
    min_row = df.iloc[0]
    max_row = df.iloc[-1]
    avg_days = float(df["n_days"].mean())

    # Print summary so you can inspect it with `pytest -s`
    print("\nPrice history coverage sanity check:")
    print(f"  Number of symbols (excluding index): {n_symbols}")
    print(
        f"  Min history: {int(min_row['n_days'])} days "
        f"for symbol {min_row['symbol']}"
    )
    print(
        f"  Max history: {int(max_row['n_days'])} days "
        f"for symbol {max_row['symbol']}"
    )
    print(f"  Average history length: {avg_days:.1f} days")

    # No assertions on purpose – this is purely informational.
