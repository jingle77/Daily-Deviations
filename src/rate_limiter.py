# src/rate_limiter.py
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class TokenBucketRateLimiter:
    """
    Simple token-bucket rate limiter.

    - `rate_per_minute`: allowed requests per minute.
    - `capacity`: maximum number of tokens that can accumulate (defaults to rate_per_minute).

    Implementation notes
    --------------------
    - Time is tracked with monotonic() to avoid wall-clock jumps.
    - `acquire()` is blocking and will sleep just enough to obtain 1 token.
    - Thread-safe via a single lock; good enough for modest concurrency.
    """

    rate_per_minute: int
    capacity: Optional[int] = None

    def __post_init__(self) -> None:
        if self.capacity is None:
            self.capacity = self.rate_per_minute
        if self.rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be positive")

        self._rate_per_second: float = self.rate_per_minute / 60.0
        self._tokens: float = float(self.capacity)
        self._last_refill_ts: float = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        """
        Refill tokens based on elapsed time since last refill.
        """
        now = time.monotonic()
        elapsed = now - self._last_refill_ts
        if elapsed <= 0:
            return

        self._tokens = min(
            float(self.capacity),
            self._tokens + elapsed * self._rate_per_second,
        )
        self._last_refill_ts = now

    def acquire(self) -> None:
        """
        Block until at least 1 token is available, then consume it.

        This is designed to be called before each outbound request.
        """
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return

                # Not enough tokens; compute required wait time
                missing = 1.0 - self._tokens
                wait_seconds = missing / self._rate_per_second

            # Sleep outside the lock to avoid blocking other threads wanting to check
            time.sleep(wait_seconds)


class NoOpRateLimiter:
    """
    A rate limiter that does nothing.

    Useful for tests or offline/demo mode where we do not want to
    introduce sleep delays.
    """

    def acquire(self) -> None:  # pragma: no cover - trivial
        return
