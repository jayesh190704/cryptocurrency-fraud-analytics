"""mempool.space blockchain API client.

This is the *only* module that talks to the public mempool.space REST API.  It
is deliberately isolated so the rest of the platform never depends on the
upstream JSON schema:

* Every response is normalised into the platform's own shape by the pure
  ``normalise_*`` helpers, which are unit-testable without a network.
* Transport concerns (timeouts, retries, exponential backoff, ``Retry-After``,
  rate limiting) live here rather than in the routes.
* Responses are cached in-process for ``cache_ttl`` seconds to stay well inside
  the API's rate limits.

Honesty boundary: mempool.space serves *on-chain facts* only.  Nothing returned
here is a fraud label, a risk score or any claim about who controls an address.
Callers must present it as blockchain data, never as evidence of wrongdoing.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

import requests
from flask import current_app

logger = logging.getLogger(__name__)

SOURCE_MEMPOOL = "mempool"

# Upstream status codes we retry rather than surface immediately.
_RETRYABLE = {429, 500, 502, 503, 504}


class BlockchainAPIError(Exception):
    """Raised when the upstream API cannot be reached or returns a bad payload."""

    def __init__(self, message: str, *, status: int | None = None, code: str = "api_error"):
        super().__init__(message)
        self.status = status
        self.code = code


# ---------------------------------------------------------------------------
# Process-wide response cache and shared HTTP session
# ---------------------------------------------------------------------------
_CACHE: dict[str, tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()
_SESSION: requests.Session | None = None
_SESSION_LOCK = threading.Lock()


def clear_cache() -> None:
    """Drop every cached response (used by tests and after config changes)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _cache_get(key: str) -> Any:
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if expires_at < time.monotonic():
            _CACHE.pop(key, None)
            return None
        return value


def _cache_set(key: str, value: Any, ttl: int) -> None:
    if ttl <= 0:
        return
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic() + ttl, value)


def _shared_session() -> requests.Session:
    """Reuse one connection pool across requests."""
    global _SESSION
    if _SESSION is None:
        with _SESSION_LOCK:
            if _SESSION is None:
                _SESSION = requests.Session()
    return _SESSION


# ---------------------------------------------------------------------------
# Normalisation helpers (pure functions — no I/O)
# ---------------------------------------------------------------------------
def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _sum(*values: Any) -> int | None:
    present = [int(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(present) if present else None


def _iso_from_epoch(value: Any) -> str | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return datetime.fromtimestamp(int(value), tz=timezone.utc).isoformat()


def normalise_transaction(raw: Any) -> dict | None:
    """Convert a mempool.space transaction payload into the platform shape."""
    if not isinstance(raw, dict) or not raw.get("txid"):
        return None

    status = raw.get("status") or {}
    vin = raw.get("vin") or []
    vout = raw.get("vout") or []

    inputs = []
    total_input = 0
    for position, entry in enumerate(vin):
        prevout = entry.get("prevout") or {}
        value = _as_int(prevout.get("value"))
        if value is not None:
            total_input += value
        inputs.append(
            {
                "index": position,
                "prev_txid": entry.get("txid"),
                "prev_vout": entry.get("vout"),
                "address": prevout.get("scriptpubkey_address"),
                "value_sats": value,
                "script_type": prevout.get("scriptpubkey_type"),
                "coinbase": bool(entry.get("is_coinbase")),
            }
        )

    outputs = []
    total_output = 0
    for position, entry in enumerate(vout):
        value = _as_int(entry.get("value"))
        if value is not None:
            total_output += value
        outputs.append(
            {
                "index": position,
                "address": entry.get("scriptpubkey_address"),
                "value_sats": value,
                "script_type": entry.get("scriptpubkey_type"),
                "spent": entry.get("spent"),
            }
        )

    size = _as_int(raw.get("size"))
    vsize = _as_int(raw.get("vsize"))
    fee = _as_int(raw.get("fee"))

    return {
        "txid": raw["txid"],
        "source": SOURCE_MEMPOOL,
        "version": _as_int(raw.get("version")),
        "locktime": _as_int(raw.get("locktime")),
        "size_bytes": size,
        "vsize": vsize,
        "weight": _as_int(raw.get("weight")),
        "fee_sats": fee,
        "fee_rate": round(fee / vsize, 3) if fee is not None and vsize else None,
        "confirmed": bool(status.get("confirmed")),
        "confirmations": None,  # mempool.space reports depth separately; left unknown.
        "block_height": _as_int(status.get("block_height")),
        "block_hash": status.get("block_hash"),
        "timestamp": _iso_from_epoch(status.get("block_time")),
        "input_count": len(vin),
        "output_count": len(vout),
        "total_input_sats": total_input or None,
        "total_output_sats": total_output or None,
        "inputs": inputs,
        "outputs": outputs,
    }


def normalise_address(raw: Any) -> dict | None:
    """Convert a mempool.space address payload into the platform shape."""
    if not isinstance(raw, dict) or not raw.get("address"):
        return None

    chain = raw.get("chain_stats") or {}
    mempool = raw.get("mempool_stats") or {}

    return {
        "address": raw["address"],
        "source": SOURCE_MEMPOOL,
        "tx_count": _sum(chain.get("tx_count"), mempool.get("tx_count")),
        "confirmed_tx_count": _as_int(chain.get("tx_count")),
        "mempool_tx_count": _as_int(mempool.get("tx_count")),
        "total_received_sats": _sum(chain.get("funded_txo_sum"), mempool.get("funded_txo_sum")),
        "total_sent_sats": _sum(chain.get("spent_txo_sum"), mempool.get("spent_txo_sum")),
        "funded_txo_count": _as_int(chain.get("funded_txo_count")),
        "spent_txo_count": _as_int(chain.get("spent_txo_count")),
    }


def normalise_status(raw: Any) -> dict | None:
    """Convert a mempool.space transaction status payload."""
    if not isinstance(raw, dict):
        return None
    return {
        "txid": raw.get("txid"),
        "confirmed": bool(raw.get("confirmed")),
        "block_height": _as_int(raw.get("block_height")),
        "block_hash": raw.get("block_hash"),
        "timestamp": _iso_from_epoch(raw.get("block_time")),
    }


def normalise_block(raw: Any) -> dict | None:
    """Convert a mempool.space block payload."""
    if not isinstance(raw, dict) or not raw.get("id"):
        return None
    return {
        "block_hash": raw["id"],
        "height": _as_int(raw.get("height")),
        "timestamp": _iso_from_epoch(raw.get("timestamp")),
        "tx_count": _as_int(raw.get("tx_count")),
        "size_bytes": _as_int(raw.get("size")),
        "difficulty": raw.get("difficulty"),
    }


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class BlockchainService:
    """Thin, well-behaved wrapper around the mempool.space REST API."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout: int = 10,
        max_retries: int = 3,
        cache_ttl: int = 60,
        enabled: bool = True,
        session: Any | None = None,
        sleep: Callable[[float], None] | None = None,
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.timeout = max(1, int(timeout))
        self.max_retries = max(1, int(max_retries))
        self.cache_ttl = max(0, int(cache_ttl))
        self.enabled = bool(enabled) and bool(self.base_url)
        self._session = session if session is not None else _shared_session()
        self._sleep = sleep or time.sleep

    @classmethod
    def from_config(cls, config, *, session: Any | None = None, sleep=None) -> "BlockchainService":
        """Build a client from a Flask config mapping."""
        return cls(
            base_url=config.get("MEMPOOL_API_BASE", ""),
            timeout=config.get("BLOCKCHAIN_API_TIMEOUT", 10),
            max_retries=config.get("BLOCKCHAIN_API_MAX_RETRIES", 3),
            cache_ttl=config.get("BLOCKCHAIN_API_CACHE_TTL", 60),
            enabled=config.get("BLOCKCHAIN_API_ENABLED", True),
            session=session,
            sleep=sleep,
        )

    # -- transport ----------------------------------------------------------
    def _backoff(self, attempt: int, retry_after: Any = None) -> None:
        try:
            delay = float(retry_after)
        except (TypeError, ValueError):
            delay = min(0.1 * (2 ** attempt), 2.0)
        self._sleep(max(0.0, delay))

    def _request(self, path: str, *, cache: bool = True) -> Any:
        """GET ``path`` and return the decoded JSON, ``None`` for 404."""
        if not self.enabled:
            return None

        url = f"{self.base_url}{path}"
        if cache:
            hit = _cache_get(url)
            if hit is not None:
                return hit

        response = self._request_with_retries(url)

        if response is None:  # upstream 404 — "not found", not an error
            return None

        try:
            payload = response.json()
        except ValueError as exc:  # malformed / non-JSON body
            raise BlockchainAPIError("Upstream returned an unreadable response.", code="bad_response") from exc

        if cache:
            _cache_set(url, payload, self.cache_ttl)
        return payload

    def _request_with_retries(self, url: str):
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._session.get(
                    url, timeout=self.timeout, headers={"Accept": "application/json"}
                )
            except requests.RequestException as exc:
                last_error = exc
                logger.warning("mempool.space request failed (attempt %s/%s): %s", attempt, self.max_retries, exc)
                self._backoff(attempt)
                continue

            status = response.status_code
            if status == 404:
                return None
            if status in _RETRYABLE:
                last_error = BlockchainAPIError(
                    f"Upstream returned {status}.",
                    status=status,
                    code="rate_limited" if status == 429 else "upstream_unavailable",
                )
                logger.warning("mempool.space returned %s (attempt %s/%s)", status, attempt, self.max_retries)
                self._backoff(attempt, (response.headers or {}).get("Retry-After"))
                continue
            if status >= 400:
                raise BlockchainAPIError(
                    f"Upstream rejected the request with {status}.", status=status, code="upstream_error"
                )
            return response

        raise BlockchainAPIError(
            f"mempool.space unavailable after {self.max_retries} attempts.",
            code="unavailable",
        ) from last_error

    # -- public API ---------------------------------------------------------
    def get_transaction(self, txid: str) -> dict | None:
        return normalise_transaction(self._request(f"/tx/{txid}"))

    def get_transaction_status(self, txid: str) -> dict | None:
        return normalise_status(self._request(f"/tx/{txid}/status"))

    def get_address(self, address: str) -> dict | None:
        return normalise_address(self._request(f"/address/{address}"))

    def get_address_transactions(self, address: str, limit: int = 10) -> list[dict] | None:
        raw = self._request(f"/address/{address}/txs")
        if raw is None:
            return None
        if not isinstance(raw, list):
            return []
        transactions = [normalise_transaction(item) for item in raw[:limit]]
        return [tx for tx in transactions if tx is not None]

    def get_block(self, block_hash: str) -> dict | None:
        return normalise_block(self._request(f"/block/{block_hash}"))


def get_service(*, session: Any | None = None) -> BlockchainService:
    """Return a client configured from the running application's config."""
    return BlockchainService.from_config(current_app.config, session=session)


__all__ = [
    "BlockchainAPIError",
    "BlockchainService",
    "SOURCE_MEMPOOL",
    "clear_cache",
    "get_service",
    "normalise_address",
    "normalise_block",
    "normalise_status",
    "normalise_transaction",
]
