"""Tests for the mempool.space client (normalisation, retries, cache).

No test performs a real network call: a fake HTTP session is injected into
:class:`BlockchainService`, so the transport logic is exercised deterministically.
"""

from __future__ import annotations

import pytest
import requests

from app.services import blockchain_service
from app.services.blockchain_service import (
    BlockchainAPIError,
    BlockchainService,
    normalise_address,
    normalise_block,
    normalise_status,
    normalise_transaction,
)

TXID = "a" * 64

# A realistic mempool.space /api/tx payload: one spendable input, one unknown
# (coinbase-free but unresolved) input, one spendable output and one OP_RETURN.
TX_PAYLOAD = {
    "txid": TXID,
    "version": 2,
    "locktime": 0,
    "size": 250,
    "vsize": 140,
    "weight": 560,
    "fee": 1400,
    "status": {
        "confirmed": True,
        "block_height": 800000,
        "block_hash": "b" * 64,
        "block_time": 1700000000,
    },
    "vin": [
        {
            "txid": "c" * 64,
            "vout": 0,
            "prevout": {
                "scriptpubkey_address": "bc1qsender0000000000000000000000000000",
                "scriptpubkey_type": "v0_p2wpkh",
                "value": 100000,
            },
        },
        {"txid": "d" * 64, "vout": 1, "prevout": None},
    ],
    "vout": [
        {"scriptpubkey_address": "1Receiver0000000000000000000000000", "scriptpubkey_type": "p2pkh", "value": 60000, "spent": True},
        {"scriptpubkey": "6a0b", "scriptpubkey_type": "op_return", "value": 0},
    ],
}

ADDRESS = "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"
ADDRESS_PAYLOAD = {
    "address": ADDRESS,
    "chain_stats": {
        "funded_txo_count": 2,
        "funded_txo_sum": 100000,
        "spent_txo_count": 1,
        "spent_txo_sum": 40000,
        "tx_count": 3,
    },
    "mempool_stats": {
        "funded_txo_count": 1,
        "funded_txo_sum": 5000,
        "spent_txo_count": 0,
        "spent_txo_sum": 0,
        "tx_count": 1,
    },
}


class FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Returns queued responses (or raises queued exceptions) in order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[str] = []

    def get(self, url, timeout=None, headers=None):  # noqa: ARG002 - mirrors requests
        self.calls.append(url)
        if not self._responses:
            raise AssertionError(f"unexpected extra request to {url}")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture(autouse=True)
def _clear_cache():
    blockchain_service.clear_cache()
    yield
    blockchain_service.clear_cache()


def make_service(responses, **kwargs):
    return BlockchainService(
        base_url="https://unit.test/api",
        enabled=kwargs.pop("enabled", True),
        cache_ttl=kwargs.pop("cache_ttl", 0),
        max_retries=kwargs.pop("max_retries", 3),
        session=FakeSession(responses),
        sleep=lambda _seconds: None,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def test_normalise_transaction_extracts_amounts_and_structure():
    tx = normalise_transaction(TX_PAYLOAD)

    assert tx["txid"] == TXID
    assert tx["source"] == "mempool"
    assert tx["input_count"] == 2
    assert tx["output_count"] == 2
    assert tx["total_input_sats"] == 100000
    assert tx["total_output_sats"] == 60000
    assert tx["fee_sats"] == 1400
    assert tx["fee_rate"] == pytest.approx(10.0)
    assert tx["confirmed"] is True
    assert tx["block_height"] == 800000
    assert tx["timestamp"].startswith("2023-11-14")
    # An input whose previous output could not be resolved keeps its txid but no value.
    assert tx["inputs"][1]["address"] is None
    assert tx["inputs"][1]["value_sats"] is None
    assert tx["outputs"][1]["address"] is None


def test_normalise_transaction_marks_coinbase_inputs():
    payload = dict(TX_PAYLOAD)
    payload["vin"] = [{"txid": None, "vout": 0, "is_coinbase": True, "prevout": None}]
    tx = normalise_transaction(payload)
    assert tx["inputs"][0]["coinbase"] is True


def test_normalise_transaction_rejects_payload_without_txid():
    assert normalise_transaction({"vin": [], "vout": []}) is None
    assert normalise_transaction("not-a-dict") is None


def test_normalise_address_sums_confirmed_and_mempool_stats():
    address = normalise_address(ADDRESS_PAYLOAD)

    assert address["address"] == ADDRESS
    assert address["tx_count"] == 4
    assert address["total_received_sats"] == 105000
    assert address["total_sent_sats"] == 40000
    assert address["confirmed_tx_count"] == 3
    assert address["mempool_tx_count"] == 1


def test_normalise_status_and_block():
    status = normalise_status({"confirmed": False, "txid": TXID})
    assert status["confirmed"] is False
    assert status["timestamp"] is None

    block = normalise_block({"id": "e" * 64, "height": 800000, "timestamp": 1700000000, "tx_count": 2500})
    assert block["height"] == 800000
    assert block["block_hash"] == "e" * 64
    assert normalise_block({}) is None


# ---------------------------------------------------------------------------
# Transport behaviour
# ---------------------------------------------------------------------------
def test_service_retries_a_transient_error_then_succeeds():
    service = make_service([FakeResponse(500), FakeResponse(200, TX_PAYLOAD)])
    tx = service.get_transaction(TXID)
    assert tx["txid"] == TXID
    assert len(service._session.calls) == 2


def test_service_returns_none_for_a_404():
    service = make_service([FakeResponse(404)])
    assert service.get_transaction(TXID) is None


def test_service_raises_after_exhausting_retries():
    service = make_service([FakeResponse(503), FakeResponse(503)], max_retries=2)
    with pytest.raises(BlockchainAPIError) as excinfo:
        service.get_transaction(TXID)
    assert excinfo.value.code == "unavailable"
    assert len(service._session.calls) == 2


def test_service_retries_on_connection_error():
    service = make_service([requests.ConnectionError("boom"), FakeResponse(200, TX_PAYLOAD)])
    tx = service.get_transaction(TXID)
    assert tx["txid"] == TXID
    assert len(service._session.calls) == 2


def test_service_honours_retry_after_header():
    service = make_service(
        [FakeResponse(429, headers={"Retry-After": "0"}), FakeResponse(200, TX_PAYLOAD)]
    )
    assert service.get_transaction(TXID)["txid"] == TXID


def test_service_rejects_a_non_json_body():
    service = make_service([FakeResponse(200, ValueError("no json"))])
    with pytest.raises(BlockchainAPIError) as excinfo:
        service.get_transaction(TXID)
    assert excinfo.value.code == "bad_response"


def test_repeated_lookups_are_served_from_the_cache():
    service = make_service([FakeResponse(200, TX_PAYLOAD)], cache_ttl=60)
    assert service.get_transaction(TXID)["txid"] == TXID
    assert service.get_transaction(TXID)["txid"] == TXID
    assert len(service._session.calls) == 1


def test_disabled_service_never_calls_the_network():
    service = make_service([FakeResponse(200, TX_PAYLOAD)], enabled=False)
    assert service.enabled is False
    assert service.get_transaction(TXID) is None
    assert service._session.calls == []


def test_address_history_limits_the_number_of_returned_transactions():
    payload = [dict(TX_PAYLOAD, txid=str(i) * 64) for i in range(5)]
    service = make_service([FakeResponse(200, payload)])
    transactions = service.get_address_transactions(ADDRESS, limit=3)
    assert len(transactions) == 3
    assert transactions[0]["txid"] == "0" * 64
