# src/summarizer.py
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from textwrap import dedent
from typing import Any, Dict, List, Optional, Protocol

from huggingface_hub import InferenceClient

from .config import settings


@dataclass
class StockContext:
    """
    Structured context for generating a short, focused summary
    about a stock's abnormal move.

    This keeps the summarizer decoupled from the rest of the app.
    Anything in here can be constructed upstream from volatility,
    prices, and news.
    """

    symbol: str
    company_name: Optional[str]
    as_of_date: date

    # Volatility metrics (raw decimals, not percentages)
    r_D: float
    z_D: float
    mu: float
    sigma: float

    # 1-year performance context (optional, decimals)
    one_year_stock_return: Optional[float] = None
    one_year_sp500_return: Optional[float] = None

    # Selected recent events (already filtered to the relevant 1-year window)
    earnings_events: List[Dict[str, Any]] = field(default_factory=list)
    dividend_events: List[Dict[str, Any]] = field(default_factory=list)

    # Recent news items around as_of_date, ordered newest->oldest
    # Each item should typically include: publishedDate, site, title, text, url
    news_items: List[Dict[str, Any]] = field(default_factory=list)


class SummarizerBackend(Protocol):
    """
    Backend interface for generating text from a prompt.
    """

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> str:  # pragma: no cover - interface
        ...


class HfInferenceSummarizer:
    """
    Summarizer backend using Hugging Face Inference API.

    This uses an open-source model (e.g., Mistral-7B-Instruct) hosted by Hugging Face.
    """

    def __init__(
        self,
        model_name: str,
        api_token: Optional[str],
    ) -> None:
        if not api_token:
            raise RuntimeError(
                "HF_API_TOKEN is not set. Provide it in your .env file "
                "or switch SUMMARIZER_BACKEND to 'local'."
            )
        self.client = InferenceClient(model=model_name, token=api_token)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        # We favor a relatively low temperature for analytical writing.
        text = self.client.text_generation(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
        )

        # Some backends might return prompt+completion; defensively strip prefix if present.
        if isinstance(text, str) and text.startswith(prompt):
            return text[len(prompt) :].lstrip()

        return str(text).strip()


class LocalTransformersSummarizer:
    """
    Optional backend: run an open-source model locally via `transformers`.

    This is *not* enabled by default to avoid forcing heavy dependencies
    (torch, transformers) on everyone. If you set SUMMARIZER_BACKEND=local,
    you must install those packages yourself.
    """

    def __init__(self, model_name: str) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import]
            import torch  # type: ignore[import]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Local summarizer backend requires 'transformers' and 'torch' "
                "to be installed. Install them or set SUMMARIZER_BACKEND=hf_inference."
            ) from exc

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        torch = self._torch  # local alias

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                repetition_penalty=1.1,
            )

        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        if text.startswith(prompt):
            text = text[len(prompt) :].lstrip()
        return text.strip()


# module-level singleton
_backend_instance: Optional[SummarizerBackend] = None


def _get_backend() -> SummarizerBackend:
    """
    Lazy-initialize the configured summarizer backend.
    """
    global _backend_instance
    if _backend_instance is not None:
        return _backend_instance

    backend_name = settings.summarizer_backend.lower().strip()
    if backend_name == "hf_inference":
        _backend_instance = HfInferenceSummarizer(
            model_name=settings.hf_model_name,
            api_token=settings.hf_api_token,
        )
    elif backend_name == "local":
        _backend_instance = LocalTransformersSummarizer(
            model_name=settings.hf_model_name
        )
    else:
        raise ValueError(
            f"Unknown summarizer backend '{settings.summarizer_backend}'. "
            "Expected one of: 'hf_inference', 'local'."
        )

    return _backend_instance


# ---------- Prompt construction ----------


def _truncate(text: Optional[str], max_chars: int) -> str:
    if not text:
        return ""
    txt = str(text)
    if len(txt) <= max_chars:
        return txt
    return txt[:max_chars].rstrip() + " ..."


def _format_percentage(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.2f}%"


def _summarize_1y_performance(ctx: StockContext) -> str:
    s = ctx.one_year_stock_return
    b = ctx.one_year_sp500_return
    stock_str = _format_percentage(s)
    bench_str = _format_percentage(b)

    if s is None or b is None:
        return f"1-year performance: {ctx.symbol}: {stock_str}, S&P 500: {bench_str}."

    diff = s - b
    if diff > 0.02:
        rel = "has meaningfully outperformed the S&P 500"
    elif diff < -0.02:
        rel = "has meaningfully underperformed the S&P 500"
    else:
        rel = "has traded roughly in line with the S&P 500"

    return (
        f"Over the past year, {ctx.symbol} returned {stock_str} versus "
        f"{bench_str} for the S&P 500 and {rel} over this period."
    )


def _format_earnings_block(earnings_events: List[Dict[str, Any]], max_events: int = 4) -> str:
    if not earnings_events:
        return "No recent earnings events in the last year."

    lines: List[str] = []
    for e in sorted(earnings_events, key=lambda x: x.get("date", ""))[-max_events:][::-1]:
        date_str = str(e.get("date"))
        eps_actual = e.get("epsActual") or e.get("eps") or e.get("epsActualUSD")
        eps_est = e.get("epsEstimate") or e.get("epsEstimateUSD")
        rev_act = e.get("revenueActual") or e.get("revenue")
        rev_est = e.get("revenueEstimate")

        parts = [f"{date_str}:"]
        if eps_actual is not None or eps_est is not None:
            parts.append(f"EPS actual={eps_actual}, estimate={eps_est}")
        if rev_act is not None or rev_est is not None:
            parts.append(f"Revenue actual={rev_act}, estimate={rev_est}")

        lines.append(" - " + "; ".join(parts))

    return "Recent earnings (most recent first):\n" + "\n".join(lines)


def _format_dividends_block(dividend_events: List[Dict[str, Any]], max_events: int = 4) -> str:
    if not dividend_events:
        return "No recent dividends in the last year."

    lines: List[str] = []
    for d in sorted(dividend_events, key=lambda x: x.get("date", ""))[-max_events:][::-1]:
        date_str = str(d.get("date"))
        amount = d.get("dividend") or d.get("adjDividend") or d.get("amount")
        extra = d.get("recordDate") or d.get("paymentDate") or d.get("exDividendDate")
        parts = [f"{date_str}: dividend={amount}"]
        if extra:
            parts.append(f"additional date={extra}")
        lines.append(" - " + "; ".join(parts))

    return "Recent dividends (most recent first):\n" + "\n".join(lines)


def _format_news_block(
    news_items: List[Dict[str, Any]],
    max_items: int,
    max_text_chars: int = 400,
) -> str:
    if not news_items:
        return "No specific news headlines are available around this date."

    lines: List[str] = []
    for item in news_items[:max_items]:
        date_str = str(item.get("publishedDate", ""))[:10]
        site = item.get("site") or item.get("source") or "unknown"
        title = _truncate(item.get("title"), 160)
        text = _truncate(item.get("text") or item.get("description"), max_text_chars)
        lines.append(
            f"- [{date_str}] ({site}) {title}\n  Summary: {text}"
        )
    return "Recent news around the move:\n" + "\n".join(lines)


def build_summary_prompt(ctx: StockContext) -> str:
    """
    Construct a focused instruction-style prompt for an LLM
    to write 2–4 paragraphs of analysis notes.
    """
    company = ctx.company_name or ctx.symbol

    perf_line = _summarize_1y_performance(ctx)
    earnings_block = _format_earnings_block(ctx.earnings_events)
    dividends_block = _format_dividends_block(ctx.dividend_events)
    news_block = _format_news_block(
        ctx.news_items,
        max_items=settings.summarizer_max_news_items,
    )

    prompt = f"""
    You are a financial journalist writing internal analysis notes about an
    unusually volatile move in a single stock.

    Use ONLY the information provided below. Do not invent any numbers or events
    that are not explicitly stated. Do not give investment advice.

    ---
    STOCK METADATA

    - Ticker: {ctx.symbol}
    - Company name: {company}
    - Analysis date: {ctx.as_of_date.isoformat()}

    VOLATILITY CONTEXT (all returns are daily, simple returns):

    - One-day move on the analysis date (r_D): {_format_percentage(ctx.r_D)}
    - Abnormality relative to its own history (z_D): {ctx.z_D:.2f} standard deviations
    - Historical mean daily return (mu): {_format_percentage(ctx.mu)}
    - Historical daily volatility (sigma): {_format_percentage(ctx.sigma)}
    - Interpretation: a large |z_D| means the move was very unusual relative to
      the stock's own past behavior.

    1-YEAR PERFORMANCE CONTEXT

    - {perf_line}

    FUNDAMENTAL EVENTS (LAST YEAR)

    {earnings_block}

    {dividends_block}

    NEWS CONTEXT AROUND THE MOVE

    {news_block}

    ---
    WRITING TASK

    Write 2–4 concise paragraphs of analysis notes for a longer article that:

    1. Explain why {ctx.symbol}'s move on {ctx.as_of_date.isoformat()} was unusual
       relative to its historical volatility (use the z-score and basic intuition).
    2. Connect the move to any recent earnings, guidance, or dividend events
       that could plausibly matter.
    3. Summarize the main news themes or narratives likely driving sentiment
       (for example: macro factors, sector news, company-specific events, M&A,
       regulatory developments).
    4. Put the move in the context of the stock's 1-year performance versus the
       S&P 500 without restating all the numbers.

    Style requirements:

    - Write in clear, professional journalistic prose.
    - Do not fabricate numeric details beyond what is included above.
    - Do not reference any events after {ctx.as_of_date.isoformat()}.
    - Do not make explicit buy/sell recommendations or give investment advice.
    - Avoid bullet points; use short paragraphs instead.

    Begin your analysis now:
    """
    return dedent(prompt).strip()


# ---------- Public API ----------


def summarize_stock_context(ctx: StockContext) -> str:
    """
    High-level entry point used by the Streamlit app.

    - Builds a structured prompt from `StockContext`.
    - Calls the configured backend (HF Inference by default).
    - Returns raw markdown/text suitable for display in the UI.
    """
    prompt = build_summary_prompt(ctx)
    backend = _get_backend()

    text = backend.generate(
        prompt=prompt,
        max_new_tokens=settings.summarizer_max_new_tokens,
        temperature=settings.summarizer_temperature,
    )
    return text.strip()

# At the bottom of src/summarizer.py

from datetime import date as _date_type  # avoid name clash in type hints


def build_longform_prompt_for_stocks(
    as_of_date: _date_type,
    contexts: list[StockContext],
) -> str:
    """
    Build a single, combined prompt for a long-form multi-stock article.

    This does NOT call any model; it just constructs markdown/text that you
    can feed into another LLM (e.g., ChatGPT) to produce a full article.

    Design choice:
    --------------
    We generate ONE combined prompt for all top volatile stocks rather than
    per-stock prompts. This matches the use case of a multi-name recap
    article ("If You Bought This One Year Ago Today", "Today's Most Surprising
    Movers in the S&P 500", etc.) and gives the target LLM enough context to
    weave a cohesive narrative across names.
    """
    header = f"""You are a financial journalist writing a long-form article about the most unusually volatile stocks in the S&P 500 on {as_of_date.isoformat()}.

Use ONLY the data provided below. Do not invent any numbers or events that are not explicitly stated.
Do not give investment advice or explicit buy/sell recommendations. Focus on explanation, context, and narrative.

For each stock:
- Explain why the move on the analysis date was unusual relative to its own history (use the z-score intuition).
- Connect the move to any relevant earnings, guidance, or dividend events mentioned.
- Summarize the main news themes or narratives driving sentiment.
- Place the move in the context of the stock's 1-year performance versus the S&P 500.

Structure the article as a cohesive piece with clearly separated sections per stock, but you may draw connections across names (e.g., sector themes, macro drivers).

Avoid hallucinating any numbers or events that are not present in the data.

---

RAW DATA FOR ALL STOCKS
"""
    blocks: list[str] = [header]

    for ctx in contexts:
        company = ctx.company_name or ctx.symbol
        perf_line = _summarize_1y_performance(ctx)
        earnings_block = _format_earnings_block(ctx.earnings_events)
        dividends_block = _format_dividends_block(ctx.dividend_events)

        news_block = _format_news_block(
            ctx.news_items,
            max_items=len(ctx.news_items) or settings.summarizer_max_news_items,
            max_text_chars=1_000,  # a bit more generous for long-form
        )

        stock_block = f"""
        ============================================================
        STOCK: {ctx.symbol} ({company})

        ANALYSIS DATE
        - Date: {ctx.as_of_date.isoformat()}

        VOLATILITY METRICS
        - One-day move (r_D): {_format_percentage(ctx.r_D)}
        - Abnormality z-score (z_D): {ctx.z_D:.2f} standard deviations
        - Historical mean daily return (mu): {_format_percentage(ctx.mu)}
        - Historical daily volatility (sigma): {_format_percentage(ctx.sigma)}
        - Interpretation: a large absolute z-score means the move was very
          unusual relative to this stock's own past behavior.

        1-YEAR PERFORMANCE CONTEXT
        - {perf_line}

        FUNDAMENTAL EVENTS (LAST YEAR)
        {earnings_block}

        {dividends_block}

        NEWS ARTICLES AROUND THE MOVE (NEAR {ctx.as_of_date.isoformat()})
        (Include headlines, dates, sources, and article text or summaries verbatim.)

        {news_block}

        """
        blocks.append(dedent(stock_block).strip())

    instructions = """
    ---
    WRITING INSTRUCTIONS

    Using the data above, write a cohesive long-form article (or a set of
    clearly separated mini-sections) that:

    - Explains what happened with each stock on the analysis date and why
      the move was unusual.
    - Ties each move to earnings, guidance, dividends, or other company-specific
      or macro events mentioned in the news.
    - Highlights any common themes across stocks (e.g., sector rotations,
      macro surprises, policy changes, etc.).
    - Uses approximate/qualitative language when referring to magnitudes
      (e.g., "a double-digit decline", "a modest single-day gain") unless
      an exact number is explicitly provided in the data.
    - Does NOT invent numbers, events, or time periods that are not present
      above.
    - Does NOT give explicit investment advice or recommendations.

    Write in clear, professional journalistic prose aimed at an informed
    reader interested in markets and company fundamentals.
    """

    blocks.append(dedent(instructions).strip())
    return "\n\n".join(blocks).strip()
