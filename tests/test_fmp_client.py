# tests/test_fmp_client.py
from datetime import date

import pandas as pd
import pytest

from src.fmp_client import FMPClient


class FakeResponse:
    def __init__(self, status_code=200, json_data=None, text=""):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text

    def json(self):
        if isinstance(self._json_data, Exception):
            raise self._json_data
        return self._json_data


class DummySession:
    def __init__(self):
        self.last_url = None
        self.last_params = None
        self.next_response = FakeResponse(200, {})

    def get(self, url, params=None, timeout=None):
        self.last_url = url
        self.last_params = params
        return self.next_response


def test_get_sp500_constituents_builds_correct_path_and_params(monkeypatch):
    sess = DummySession()
    sess.next_response = FakeResponse(
        200,
        json_data=[{"symbol": "AAPL", "name": "Apple Inc."}],
    )

    client = FMPClient(
        api_key="TESTKEY",
        base_url="https://example.com/stable",
        session=sess,
        rate_limiter=None,
    )

    df = client.get_sp500_constituents()
    assert not df.empty
    assert df.loc[0, "symbol"] == "AAPL"

    assert sess.last_url == "https://example.com/stable/sp500-constituent"
    assert sess.last_params["apikey"] == "TESTKEY"


def test_get_daily_prices_attaches_symbol_and_dates(monkeypatch):
    sess = DummySession()
    sess.next_response = FakeResponse(
        200,
        json_data={
            "symbol": "AAPL",
            "historical": [
                {"date": "2024-01-01", "close": 100.0},
                {"date": "2024-01-02", "close": 101.0},
            ],
        },
    )

    client = FMPClient(
        api_key="TESTKEY",
        base_url="https://example.com/stable",
        session=sess,
        rate_limiter=None,
    )

    from_date = date(2024, 1, 1)
    to_date = date(2024, 1, 31)
    df = client.get_daily_prices("AAPL", from_date=from_date, to_date=to_date)

    assert (df["symbol"] == "AAPL").all()
    assert pd.api.types.is_datetime64_any_dtype(pd.to_datetime(df["date"]))
    assert sess.last_params["symbol"] == "AAPL"
    assert sess.last_params["from"] == from_date.isoformat()
    assert sess.last_params["to"] == to_date.isoformat()


def test_request_json_raises_on_error_status(monkeypatch):
    sess = DummySession()
    sess.next_response = FakeResponse(
        400,
        json_data={"error": "bad request"},
    )

    client = FMPClient(
        api_key="TESTKEY",
        base_url="https://example.com/stable",
        session=sess,
        rate_limiter=None,
        max_retries=0,  # don't retry
    )

    with pytest.raises(RuntimeError) as excinfo:
        # trigger the low-level helper via a simple public call
        client.get_sp500_constituents()

    assert "FMP API request failed" in str(excinfo.value)
