# src/config.py
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


# Base project directory = repo root
BASE_DIR = Path(__file__).resolve().parents[1]

# Load .env at import time (idempotent)
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """
    Central configuration for the volatility writing assistant.

    All magic constants / environment vars should live here.
    """

    # --- API keys & external services ---
    fmp_base_url: str = "https://financialmodelingprep.com/stable"
    fmp_api_key: str = os.getenv("FMP_API_KEY", "")

    # Hugging Face Inference API (for summarizer)
    hf_api_token: Optional[str] = os.getenv("HF_API_TOKEN") or None
    # Default model: small-ish, instruction-tuned, change as needed
    hf_model_name: str = os.getenv(
        "HF_MODEL_NAME",
        "mistralai/Mistral-7B-Instruct-v0.2",
    )

    # Summarizer backend: "hf_inference" (default) or "local"
    summarizer_backend: str = os.getenv("SUMMARIZER_BACKEND", "hf_inference")
    # Max tokens for generated summary text
    summarizer_max_new_tokens: int = int(os.getenv("SUMMARIZER_MAX_NEW_TOKENS", "320"))
    summarizer_temperature: float = float(os.getenv("SUMMARIZER_TEMPERATURE", "0.4"))
    # How many news items per stock to feed into the short summary
    summarizer_max_news_items: int = int(os.getenv("SUMMARIZER_MAX_NEWS_ITEMS", "8"))

    # --- Data & storage locations ---
    data_dir: Path = BASE_DIR / "data"
    prices_dir: Path = BASE_DIR / "data" / "prices"
    news_dir: Path = BASE_DIR / "data" / "news"
    duckdb_path: Path = BASE_DIR / "data" / "volatility_assistant.duckdb"

    # --- HTTP & rate limiting ---
    # FMP premium: 750 req/min hard limit
    fmp_requests_per_minute: int = int(os.getenv("FMP_REQUESTS_PER_MINUTE", "750"))

    http_timeout_seconds: int = int(os.getenv("HTTP_TIMEOUT_SECONDS", "20"))
    http_max_retries: int = int(os.getenv("HTTP_MAX_RETRIES", "3"))
    http_backoff_base_seconds: float = float(
        os.getenv("HTTP_BACKOFF_BASE_SECONDS", "1.5")
    )

    # --- App-level knobs ---
    # Minimum history length (in trading days) to consider volatility stats "stable"
    min_history_days: int = int(os.getenv("MIN_HISTORY_DAYS", "60"))

    # Default news window around analysis date (inclusive)
    # e.g. 3 -> [D-3, D+3]
    news_window_days: int = int(os.getenv("NEWS_WINDOW_DAYS", "3"))

    # How many top volatile stocks we consider
    top_n_volatile: int = int(os.getenv("TOP_N_VOLATILE", "5"))


settings = Settings()
