# src/fmp_client.py
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Protocol, Union

import pandas as pd
import requests

from .config import settings


class RateLimiter(Protocol):
    """
    Minimal protocol for rate limiting.

    Any implementation only needs to provide `acquire()`, which should
    block until it's safe to perform another request (or no-op if under limit).
    """

    def acquire(self) -> None:  # pragma: no cover - protocol/interface
        ...


Json = Union[Dict[str, Any], List[Dict[str, Any]]]


@dataclass
class FMPClient:
    """
    Thin wrapper around the Financial Modeling Prep (FMP) HTTP API.

    Responsibilities:
    - Build correct URLs and query params (including API key).
    - Apply rate limiting (via injected RateLimiter).
    - Handle basic retries for transient HTTP errors.
    - Normalize common FMP responses into pandas DataFrames.

    This client is intentionally dumb about *business logic*:
    it does not know about DuckDB, volatility, or Streamlit.
    """

    api_key: str = settings.fmp_api_key
    base_url: str = settings.fmp_base_url
    session: requests.Session = field(default_factory=requests.Session)
    rate_limiter: Optional[RateLimiter] = None

    timeout_seconds: int = settings.http_timeout_seconds
    max_retries: int = settings.http_max_retries
    backoff_base_seconds: float = settings.http_backoff_base_seconds

    # ---------- Core HTTP helpers ----------

    def _build_url(self, path: str) -> str:
        """Join base_url with a relative path."""
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def _request_json(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Json:
        """
        Perform a GET request against the FMP API with basic retries.

        - Attaches the API key automatically.
        - Uses the injected rate limiter (if provided).
        - Retries on 429 and 5xx with exponential backoff.
        """
        if not self.api_key:
            raise RuntimeError(
                "FMP_API_KEY is not set. Please configure it in your .env file."
            )

        url = self._build_url(path)
        params = dict(params or {})
        params["apikey"] = self.api_key

        attempt = 0
        while True:
            attempt += 1

            if self.rate_limiter is not None:
                self.rate_limiter.acquire()

            response = self.session.get(url, params=params, timeout=self.timeout_seconds)

            if response.status_code == 200:
                return response.json()

            # Retry on typical transient errors
            if response.status_code in (429, 500, 502, 503, 504) and attempt <= self.max_retries:
                sleep_seconds = self.backoff_base_seconds * (2 ** (attempt - 1))
                time.sleep(sleep_seconds)
                continue

            # For anything else (or exhausted retries), raise a helpful error
            try:
                payload = response.json()
            except Exception:
                payload = response.text

            raise RuntimeError(
                f"FMP API request failed ({response.status_code}) for {url} "
                f"with params={params}. Response: {payload}"
            )

    # ---------- Public API methods ----------

    def get_sp500_constituents(self) -> pd.DataFrame:
        """
        Fetch the current S&P 500 constituents.

        Returns
        -------
        pd.DataFrame
            Columns as provided by FMP, typically including:
            ['symbol', 'name', 'sector', 'subSector', ...]
        """
        data = self._request_json("sp500-constituent")

        df = pd.DataFrame(data)
        if "symbol" not in df.columns:
            raise ValueError("Unexpected response format from sp500-constituent")
        return df

    def get_daily_prices(
        self,
        symbol: str,
        from_date: date | None = None,
        to_date: date | None = None,
    ) -> pd.DataFrame:
        """
        Fetch daily EOD prices for a symbol.

        This is intentionally tolerant to different FMP response shapes:
        - Newer format: a list of OHLCV dicts:
          [
            {"symbol": "A", "date": "2025-11-18", "open": ..., "close": ...},
            ...
          ]
        - Older format: a dict with a "historical" key:
          {
            "symbol": "A",
            "historical": [
              {"date": "...", "close": ...},
              ...
            ]
          }

        We normalize the output to a DataFrame with at least:
        ['symbol', 'date', 'adjClose', ...]
        """
        from datetime import date as _date_type

        params: dict[str, str] = {"symbol": symbol}
        if from_date is not None:
            if not isinstance(from_date, _date_type):
                raise TypeError("from_date must be a datetime.date")
            params["from"] = from_date.isoformat()
        if to_date is not None:
            if not isinstance(to_date, _date_type):
                raise TypeError("to_date must be a datetime.date")
            params["to"] = to_date.isoformat()

        data = self._request_json(
            "historical-price-eod/full",
            params=params,
        )

        # --- Normalize response shapes ---
        rows: list[dict] = []

        if isinstance(data, dict):
            # Older shape: {'symbol': 'A', 'historical': [ ... ]}
            if "historical" in data and isinstance(data["historical"], list):
                rows = data["historical"]
            else:
                # Some odd single-object dict – treat as one row if it looks bar-like
                if "date" in data and ("close" in data or "adjClose" in data):
                    rows = [data]
                else:
                    raise ValueError(
                        f"Unexpected response format from historical-price-eod for {symbol}: {data!r}"
                    )
        elif isinstance(data, list):
            # Newer shape: [ {bar1}, {bar2}, ... ]
            rows = data
        else:
            raise ValueError(
                f"Unexpected response type from historical-price-eod for {symbol}: {type(data)}"
            )

        if not rows:
            return pd.DataFrame(columns=["symbol", "date", "adjClose"])

        df = pd.DataFrame(rows)

        # Ensure symbol column present
        if "symbol" not in df.columns:
            df["symbol"] = symbol

        # Normalize 'close' -> 'adjClose' if adjClose missing
        if "adjClose" not in df.columns and "close" in df.columns:
            df["adjClose"] = df["close"]

        # Ensure date column exists
        if "date" not in df.columns:
            raise ValueError(
                f"historical-price-eod response for {symbol} is missing 'date' column: {data!r}"
            )

        # Optional: enforce date range locally in case the API ignored from/to
        if from_date is not None or to_date is not None:
            date_series = pd.to_datetime(df["date"]).dt.date
            mask = pd.Series(True, index=df.index)
            if from_date is not None:
                mask &= date_series >= from_date
            if to_date is not None:
                mask &= date_series <= to_date
            df = df.loc[mask].reset_index(drop=True)

        # Sort ascending by date for consistency
        df = df.sort_values("date").reset_index(drop=True)
        return df

    def get_news(
        self,
        symbol: str,
        limit: int = 100,
    ) -> pd.DataFrame:
        """
        Fetch news articles for a given symbol.

        Parameters
        ----------
        symbol : str
            Stock ticker symbol.
        limit : int
            Max number of articles to return (FMP supports a 'limit' query param).

        Returns
        -------
        pd.DataFrame
            Columns typically include:
            ['symbol', 'publishedDate', 'title', 'site', 'text', 'url', ...]
        """
        params = {
            "symbols": symbol,
            "limit": limit,
        }
        raw = self._request_json("news/stock", params=params)

        if not isinstance(raw, list):
            raise ValueError(f"Unexpected response format from news/stock for {symbol}: {raw}")

        df = pd.DataFrame(raw)
        if df.empty:
            return pd.DataFrame(
                columns=["symbol", "publishedDate", "title", "site", "text", "url"]
            )

        # Normalize date
        if "publishedDate" in df.columns:
            df["publishedDate"] = pd.to_datetime(df["publishedDate"], utc=True)

        # Ensure symbol column exists (FMP may already provide it; if not, set manually)
        if "symbol" not in df.columns:
            df["symbol"] = symbol

        df = df.sort_values("publishedDate", ascending=False).reset_index(drop=True)
        return df

    def get_earnings(self, symbol: str) -> pd.DataFrame:
        """
        Fetch earnings data for a symbol.

        Returns
        -------
        pd.DataFrame
            Expected to include:
            - reportDate / date
            - epsActual / eps
            - epsEstimate
            - revenueActual
            - revenueEstimate
            etc.
        """
        raw = self._request_json("earnings", params={"symbol": symbol})

        if not isinstance(raw, list):
            raise ValueError(f"Unexpected response format from earnings for {symbol}: {raw}")

        df = pd.DataFrame(raw)
        if df.empty:
            return pd.DataFrame()

        # Normalize date column to 'date'
        if "date" in df.columns:
            date_col = "date"
        elif "reportDate" in df.columns:
            date_col = "reportDate"
        else:
            # Keep as-is if FMP changes the schema; downstream code will adapt
            return df

        df["date"] = pd.to_datetime(df[date_col], utc=True).dt.date

        df = df.sort_values("date").reset_index(drop=True)
        return df

    def get_dividends(self, symbol: str) -> pd.DataFrame:
        """
        Fetch dividend events for a symbol.

        Returns
        -------
        pd.DataFrame
            Expected to include:
            - date (or paymentDate)
            - adjusted / raw dividend amounts
            etc.
        """
        raw = self._request_json("dividends", params={"symbol": symbol})

        if not isinstance(raw, list):
            raise ValueError(f"Unexpected response format from dividends for {symbol}: {raw}")

        df = pd.DataFrame(raw)
        if df.empty:
            return pd.DataFrame()

        # Normalize date column to 'date'
        if "date" in df.columns:
            date_col = "date"
        elif "paymentDate" in df.columns:
            date_col = "paymentDate"
        else:
            return df

        df["date"] = pd.to_datetime(df[date_col], utc=True).dt.date
        df = df.sort_values("date").reset_index(drop=True)
        return df


# Convenience singleton for most of the app to import
default_client = FMPClient()
