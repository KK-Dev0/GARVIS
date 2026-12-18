"""Deterministic sliding-window in-memory rate limiter for GARVIS API endpoints."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter returning retry-after seconds."""

    def __init__(self, *, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0.")
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int, float]:
        """Record a request if permitted.

        Returns `(allowed, remaining, retry_after_seconds)`.
        """
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._buckets[client_key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(0.1, self.window_seconds - (now - dq[0]))
                return False, 0, round(retry_after, 2)
            dq.append(now)
            remaining = max(0, self.max_requests - len(dq))
            return True, remaining, 0.0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
