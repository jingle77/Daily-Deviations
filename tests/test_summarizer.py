# tests/test_summarizer.py
from datetime import date

import pytest

import src.summarizer as summ


def _minimal_stock_context():
    return summ.StockContext(
        symbol="TEST",
        company_name="Test Corp",
        as_of_date=date(2024, 1, 15),
        r_D=0.05,
        z_D=3.2,
        mu=0.001,
        sigma=0.02,
        one_year_stock_return=0.10,
        one_year_sp500_return=0.08,
        earnings_events=[],
        dividend_events=[],
        news_items=[],
    )


def test_build_summary_prompt_contains_key_fields():
    ctx = _minimal_stock_context()
    prompt = summ.build_summary_prompt(ctx)

    assert "TEST" in prompt
    assert "Test Corp" in prompt
    assert "3.2" in prompt  # z-score
    assert "2024-01-15" in prompt
    assert "You are a financial journalist" in prompt


class FakeBackend:
    def __init__(self):
        self.calls = []

    def generate(self, prompt: str, max_new_tokens: int, temperature: float) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
            }
        )
        return "FAKE_SUMMARY_OUTPUT"


def test_summarize_stock_context_uses_backend(monkeypatch):
    ctx = _minimal_stock_context()
    fake = FakeBackend()

    # Patch internal _get_backend to return our fake backend
    monkeypatch.setattr(summ, "_get_backend", lambda: fake)

    out = summ.summarize_stock_context(ctx)

    assert out == "FAKE_SUMMARY_OUTPUT"
    assert len(fake.calls) == 1
    assert "TEST" in fake.calls[0]["prompt"]


def test_build_longform_prompt_for_stocks_includes_multiple_symbols():
    ctx1 = _minimal_stock_context()
    ctx2 = _minimal_stock_context()
    ctx2.symbol = "OTHER"
    ctx2.company_name = "Other Corp"

    prompt = summ.build_longform_prompt_for_stocks(
        as_of_date=date(2024, 1, 15),
        contexts=[ctx1, ctx2],
    )

    assert "TEST" in prompt
    assert "Other Corp" in prompt
    assert "RAW DATA FOR ALL STOCKS" in prompt
    assert "WRITING INSTRUCTIONS" in prompt
