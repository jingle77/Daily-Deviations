from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

import duckdb
import pandas as pd

from .config import settings
from .fmp_client import FMPClient, default_client

logger = logging.getLogger(__name__)

SP500_CONSTITUENTS_PARQUET = settings.data_dir / "sp500_constituents.parquet"
SP500_INDEX_SYMBOL = "^GSPC"

# module-level cache for DuckDB connection
_DUCKDB_CON: Optional[duckdb.DuckDBPyConnection] = None


def ensure_data_dirs() -> None:
    """
    Ensure that all required data directories exist.
    """
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.prices_dir.mkdir(parents=True, exist_ok=True)
    settings.news_dir.mkdir(parents=True, exist_ok=True)


def get_duckdb_connection() -> duckdb.DuckDBPyConnection:
    """
    Get (and lazily initialize) the DuckDB connection and logical schema.

    We define views over Parquet files rather than duplicating data into
    DuckDB tables. This keeps storage simple and incrementally updatable.

    On first run (no Parquet files yet), we create EMPTY views with the
    expected schema so that queries like `SELECT max(date) FROM prices`
    return NULL instead of raising IO errors.

    IMPORTANT: we (re)create the views on every call so that newly written
    Parquet files are immediately visible without restarting the app.
    """
    global _DUCKDB_CON

    ensure_data_dirs()

    # Create the connection once and cache it
    if _DUCKDB_CON is None:
        _DUCKDB_CON = duckdb.connect(str(settings.duckdb_path))

    con = _DUCKDB_CON

    prices_glob = (settings.prices_dir / "*.parquet").as_posix()
    news_glob = (settings.news_dir / "*.parquet").as_posix()

    # --- prices view ---
    if list(settings.prices_dir.glob("*.parquet")):
        # Normal case: at least one price parquet file exists
        con.execute(
            f"""
            CREATE OR REPLACE VIEW prices AS
            SELECT * FROM read_parquet('{prices_glob}')
            """
        )
    else:
        # First run: no price data yet -> create an empty view with expected schema
        con.execute(
            """
            CREATE OR REPLACE VIEW prices AS
            SELECT
                CAST(NULL AS VARCHAR) AS symbol,
                CAST(NULL AS VARCHAR) AS date,
                CAST(NULL AS DOUBLE)  AS adjClose
            WHERE 1=0
            """
        )

    # --- news view ---
    if list(settings.news_dir.glob("*.parquet")):
        con.execute(
            f"""
            CREATE OR REPLACE VIEW news AS
            SELECT * FROM read_parquet('{news_glob}')
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE VIEW news AS
            SELECT
                CAST(NULL AS VARCHAR)   AS symbol,
                CAST(NULL AS TIMESTAMP) AS publishedDate,
                CAST(NULL AS VARCHAR)   AS title,
                CAST(NULL AS VARCHAR)   AS site,
                CAST(NULL AS VARCHAR)   AS text,
                CAST(NULL AS VARCHAR)   AS url
            WHERE 1=0
            """
        )

    # --- constituents view ---
    if SP500_CONSTITUENTS_PARQUET.exists():
        con.execute(
            f"""
            CREATE OR REPLACE VIEW sp500_constituents AS
            SELECT * FROM read_parquet('{SP500_CONSTITUENTS_PARQUET.as_posix()}')
            """
        )
    else:
        # Empty view so any joins just yield empty results instead of errors
        con.execute(
            """
            CREATE OR REPLACE VIEW sp500_constituents AS
            SELECT
                CAST(NULL AS VARCHAR) AS symbol,
                CAST(NULL AS VARCHAR) AS name
            WHERE 1=0
            """
        )

    return con


# ---------- S&P 500 constituents ----------


def load_sp500_constituents(
    client: FMPClient = default_client,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load S&P 500 constituents, using local Parquet cache if available.

    Parameters
    ----------
    client : FMPClient
        FMP client to use for network fetches.
    force_refresh : bool
        If True, always re-fetch from FMP and overwrite local cache.

    Returns
    -------
    pd.DataFrame
        Columns include at least ['symbol', 'name', ...].
    """
    ensure_data_dirs()

    if SP500_CONSTITUENTS_PARQUET.exists() and not force_refresh:
        df = pd.read_parquet(SP500_CONSTITUENTS_PARQUET)
    else:
        df = client.get_sp500_constituents()
        df.to_parquet(SP500_CONSTITUENTS_PARQUET, index=False)

    # Ensure DuckDB view is up-to-date
    con = get_duckdb_connection()
    con.execute(
        f"""
        CREATE OR REPLACE VIEW sp500_constituents AS
        SELECT * FROM read_parquet('{SP500_CONSTITUENTS_PARQUET.as_posix()}')
        """
    )

    return df


def get_sp500_constituents_local() -> pd.DataFrame:
    """
    Load S&P 500 constituents from the local Parquet cache.

    This does *not* hit the FMP API.
    """
    if not SP500_CONSTITUENTS_PARQUET.exists():
        raise FileNotFoundError(
            "S&P 500 constituents cache not found. "
            "Run a refresh to fetch them from FMP first."
        )
    return pd.read_parquet(SP500_CONSTITUENTS_PARQUET)


# ---------- Price data: refresh & storage ----------


@dataclass
class PriceRefreshResult:
    symbol: str
    new_rows: int
    had_existing: bool


def _price_parquet_path(symbol: str) -> Path:
    return settings.prices_dir / f"{symbol.replace('/', '_')}.parquet"


def _get_latest_price_date_from_parquet(path: Path) -> Optional[date]:
    """
    Read the max(date) from an existing price parquet file.

    We load only the 'date' column for efficiency.
    """
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=["date"])
    if df.empty:
        return None
    # df['date'] may be string or date-like; normalize to date
    return pd.to_datetime(df["date"]).dt.date.max()


def refresh_prices_for_symbol(
    symbol: str,
    client: FMPClient = default_client,
    full_refresh: bool = False,
) -> PriceRefreshResult:
    """
    Refresh historical prices for a single symbol into Parquet.

    - If `full_refresh` is False (default), we:
      - Read the latest stored date from the existing Parquet (if any).
      - Request only new data from FMP starting from last_date + 1 day.
    - If no Parquet exists or `full_refresh` is True, we request full history.

    Returns
    -------
    PriceRefreshResult
        Metadata about how many new rows were appended.
    """
    ensure_data_dirs()
    path = _price_parquet_path(symbol)
    had_existing = path.exists() and not full_refresh

    from_date: Optional[date] = None
    if had_existing:
        last_date = _get_latest_price_date_from_parquet(path)
        if last_date is not None:
            from_date = last_date + timedelta(days=1)

    df_new = client.get_daily_prices(symbol, from_date=from_date)

    if df_new.empty:
        logger.info("No new price data for %s", symbol)
        return PriceRefreshResult(symbol=symbol, new_rows=0, had_existing=had_existing)

    if not had_existing or not path.exists():
        # First time: just write
        df_new.to_parquet(path, index=False)
        new_rows = len(df_new)
    else:
        # Append and de-duplicate
        df_existing = pd.read_parquet(path)
        combined = (
            pd.concat([df_existing, df_new], ignore_index=True)
            .drop_duplicates(subset=["symbol", "date"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        new_rows = len(combined) - len(df_existing)
        combined.to_parquet(path, index=False)

    logger.info(
        "Refreshed prices for %s: +%d rows (full_refresh=%s)",
        symbol,
        new_rows,
        full_refresh,
    )
    return PriceRefreshResult(symbol=symbol, new_rows=new_rows, had_existing=had_existing)


def refresh_prices_for_universe(
    client: FMPClient = default_client,
    force_full_refresh: bool = False,
) -> List[PriceRefreshResult]:
    """
    Refresh prices for all S&P 500 constituents + the S&P 500 index (^GSPC).

    This is intended to be called from the Streamlit sidebar's "Refresh data"
    button. It makes one API call per symbol, which stays under the
    750 req/min FMP premium limit.

    Parameters
    ----------
    client : FMPClient
        Client used to hit FMP.
    force_full_refresh : bool
        If True, re-download full history for every symbol. This will be slow
        and should rarely be needed in normal use.

    Returns
    -------
    List[PriceRefreshResult]
        One entry per symbol, including the index.
    """
    df_const = load_sp500_constituents(client=client, force_refresh=False)
    symbols = sorted(df_const["symbol"].unique().tolist())
    symbols.append(SP500_INDEX_SYMBOL)

    results: List[PriceRefreshResult] = []
    for sym in symbols:
        res = refresh_prices_for_symbol(sym, client=client, full_refresh=force_full_refresh)
        results.append(res)
    return results


# ---------- Price data: queries ----------


def get_latest_trading_date() -> Optional[date]:
    """
    Return the maximum trading date present in the 'prices' view.

    We cast the date column to DATE in case it's stored as VARCHAR
    in the underlying Parquet files.
    """
    con = get_duckdb_connection()
    row = con.execute("SELECT max(CAST(date AS DATE)) FROM prices").fetchone()
    if row is None or row[0] is None:
        return None
    return row[0]


def get_most_recent_trading_date_on_or_before(target: date) -> Optional[date]:
    """
    Return the most recent trading date <= target, or None if no data.

    We cast the date column to DATE to avoid VARCHAR/DATE comparison errors.
    """
    con = get_duckdb_connection()
    row = con.execute(
        """
        SELECT max(CAST(date AS DATE))
        FROM prices
        WHERE CAST(date AS DATE) <= ?
        """,
        [target],
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return row[0]


def get_sp500_price_history_up_to(as_of_date: date) -> pd.DataFrame:
    """
    Get full price history (symbol, date, adjClose) for all S&P 500
    constituents up to and including `as_of_date`.

    Since we only store S&P 500 + ^GSPC in `prices`, we can simply
    read from `prices` and exclude the index symbol.
    """
    con = get_duckdb_connection()

    query = """
        SELECT *
        FROM prices
        WHERE symbol <> ?
          AND CAST(date AS DATE) <= ?
        ORDER BY symbol, CAST(date AS DATE)
    """
    df = con.execute(query, [SP500_INDEX_SYMBOL, as_of_date]).df()
    return df


def get_price_history(
    symbol: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """
    Get price history for a single symbol between start_date and end_date (inclusive).

    This is used for building the 1-year chart around the analysis date.
    """
    con = get_duckdb_connection()
    query = """
        SELECT *
        FROM prices
        WHERE symbol = ?
          AND CAST(date AS DATE) BETWEEN ? AND ?
        ORDER BY CAST(date AS DATE)
    """
    df = con.execute(query, [symbol, start_date, end_date]).df()
    return df
