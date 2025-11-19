# S&P 500 Volatility Writing Assistant

A production-style Streamlit app and reusable Python library that helps you
write near-daily articles about the most **abnormally volatile** stocks in the
S&P 500.

The app:

- Finds the **top N most abnormal movers** in the S&P 500 on a given day.
- Shows a **1-year price chart** vs the S&P 500, with annotated earnings and
  dividend events.
- Pulls **company-specific news** around the move.
- Uses an **open-source LLM** (via Hugging Face) to generate short analysis notes.
- Builds a **combined prompt** (markdown) you can paste into another LLM
  (e.g., ChatGPT) to draft full-length articles.

All market data and news come from the **Financial Modeling Prep (FMP)** API.

---

## Volatility definition

For a chosen analysis date \\( D \\) and a stock:

1. Use **adjusted close** prices (`adjClose`) to compute simple daily returns:

   \\[
   r_t = \frac{P_t - P_{t-1}}{P_{t-1}}
   \\]

2. Build a historical returns series using **all available daily history up to
   and including** \\( D \\), but:

   - Compute historical moments using **returns strictly before \\( D \\)**:
     - \\( \mu \\) = mean of daily returns up to \\( D - 1 \\)
     - \\( \sigma \\) = (sample) standard deviation of daily returns up to \\( D - 1 \\)

3. On the analysis date \\( D \\):

   - Compute that day's return \\( r_D \\).
   - Define the abnormal volatility z-score:

     \\[
     z_D = \frac{r_D - \mu}{\sigma}
     \\]

   - Define the **volatility score** as:

     \\[
     \text{score} = |z_D|
     \\]

4. Filter out stocks where:

   - There is **no price data on \\( D \\)**.
   - There are **fewer than `MIN_HISTORY_DAYS`** prior daily returns
     (default: 60 trading days).
   - \\( \sigma \\) is zero or NaN (i.e., the stock’s historical returns are
     flat or degenerate).

5. Among the remaining S&P 500 stocks:

   - Rank by \\( |z_D| \\) descending.
   - Select the top `TOP_N_VOLATILE` names (default: 5).

All internal returns are decimals (e.g., `0.025` = `+2.5%`); the UI formats
them as percentages.

---

## Architecture

Directory layout:

```text
volatility-writing-assistant/
├── app/
│   └── streamlit_app.py         # Streamlit UI (thin)
├── data/
│   ├── volatility_assistant.duckdb
│   ├── prices/                  # one Parquet per symbol
│   └── news/                    # one Parquet per symbol
├── src/
│   ├── __init__.py
│   ├── config.py                # central settings / .env loader
│   ├── rate_limiter.py          # token-bucket limiter (750 req/min)
│   ├── fmp_client.py            # reusable FMP API client
│   ├── data_access.py           # DuckDB + Parquet access & refresh
│   ├── volatility.py            # abnormal volatility computation
│   ├── news_service.py          # news caching & date-window queries
│   ├── summarizer.py            # LLM prompt + summaries
│   └── charts.py                # Plotly chart construction
├── tests/
│   ├── test_volatility.py
│   ├── test_fmp_client.py
│   ├── test_data_access.py
│   └── test_summarizer.py
├── .env.example
├── README.md
└── requirements.txt
