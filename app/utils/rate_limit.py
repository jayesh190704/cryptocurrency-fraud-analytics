"""Small bounded in-process API mutation limiter."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict


class MutationRateLimiter:
    def __init__(self, limit: int, window_seconds: int, max_keys: int = 10000) -> None:
        self.limit = max(1, int(limit))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(1, int(max_keys))
        self._events: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            events = [
                timestamp
                for timestamp in self._events.get(key, [])
                if timestamp > cutoff
            ]
            self._events.pop(key, None)
            if len(events) >= self.limit:
                self._events[key] = events
                self._events.move_to_end(key)
                return False
            events.append(now)
            self._events[key] = events
            self._events.move_to_end(key)
            while len(self._events) > self.max_keys:
                self._events.popitem(last=False)
            return True

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
