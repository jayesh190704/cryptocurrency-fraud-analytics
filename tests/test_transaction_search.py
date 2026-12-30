"""Tests for transaction / address search.

Covers query classification, the database-first lookup path, the live
mempool.space fallback (via an injected fake HTTP session), persistence of live
records and the in-session search history.
"""

from __future__ import annotations

import pytest

from app.extensions import db
from app.models import Address, Transaction
from app.services import blockchain_service, transaction_service
from tests.test_blockchain_service import (
    ADDRESS,
    ADDRESS_PAYLOAD,
    TXID,
    TX_PAYLOAD,
    FakeResponse,
    FakeSession,
)

OTHER_TXID = "f" * 64


@pytest.fixture(autouse=True)
def _clear_cache():
    blockchain_service.clear_cache()
    yield
    blockchain_service.clear_cache()


def install_service(monkeypatch, responses):
    """Replace the live client with one backed by a queued fake session."""
    service = blockchain_service.BlockchainService(
        base_url="https://unit.test/api",
        enabled=True,
        cache_ttl=0,
        session=FakeSession(responses),
        sleep=lambda _seconds: None,
    )
    monkeypatch.setattr(blockchain_service, "get_service", lambda session=None: service)
    return service


def make_dataset_transaction(txid="12345", label="illicit"):
    row = Transaction(
        txid=txid,
        source="elliptic",
        label=label,
        label_source="dataset",
        time_step=7,
    )
    db.session.add(row)
    db.session.commit()
    return row


# ---------------------------------------------------------------------------
# Query classification
# ---------------------------------------------------------------------------
def test_classify_query_recognises_txid_address_and_dataset_ids(app):
    assert transaction_service.classify_query(TXID) == ("txid", TXID)
    assert transaction_service.classify_query(ADDRESS) == ("address", ADDRESS)
    assert transaction_service.classify_query("12345") == ("identifier", "12345")
    assert transaction_service.classify_query("SYN-000042") == ("identifier", "SYN-000042")


@pytest.mark.parametrize("bad", ["", "   ", "not a hash!", "a" * 200])
def test_classify_query_rejects_unusable_terms(app, bad):
    with pytest.raises(ValueError):
        transaction_service.classify_query(bad)


# ---------------------------------------------------------------------------
# HTML page & authentication
# ---------------------------------------------------------------------------
def test_search_page_requires_login(client):
    response = client.get("/transactions/search", follow_redirects=False)
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_search_page_renders(auth_client):
    response = auth_client.get("/transactions/search")
    assert response.status_code == 200
    assert b"Transaction Search" in response.data
    assert b'id="search-form"' in response.data


def test_search_api_requires_authentication(client):
    response = client.get("/api/transactions/search?q=12345")
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "not_authenticated"


def test_transaction_collection_supports_pagination_and_filters(app, auth_client):
    make_dataset_transaction("12345", "illicit")
    make_dataset_transaction("12346", "licit")

    response = auth_client.get(
        "/api/transactions?page=1&page_size=1&sort=txid&direction=asc"
        "&label=illicit"
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["meta"]["page"] == 1
    assert body["meta"]["page_size"] == 1
    assert body["meta"]["total"] == 1
    assert body["meta"]["total_pages"] == 1
    assert len(body["data"]) == 1


@pytest.mark.parametrize(
    "query",
    [
        "page=0",
        "page_size=101",
        "sort=unknown",
        "direction=sideways",
        "label=unknown_label",
        "risk=critical",
        "dataset_id=abc",
    ],
)
def test_transaction_collection_rejects_invalid_parameters(auth_client, query):
    response = auth_client.get("/api/transactions?" + query)
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# Search behaviour
# ---------------------------------------------------------------------------
def test_invalid_query_returns_400(auth_client):
    response = auth_client.get("/api/transactions/search?q=")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_query"


def test_dataset_transaction_is_found_with_its_label(app, auth_client):
    make_dataset_transaction()

    response = auth_client.get("/api/transactions/search?q=12345")
    assert response.status_code == 200

    body = response.get_json()
    assert body["meta"]["found"] is True
    result = body["data"]["result"]
    assert result["txid"] == "12345"
    assert result["data_source"] == "dataset"
    assert result["label"] == "illicit"
    assert result["time_step"] == 7
    # Anonymised Elliptic rows publish no structure; the UI must say so.
    assert result["structure_available"] is False
    assert any("Anonymised dataset record" in note for note in result["notes"])


def test_unknown_query_reports_not_found_without_touching_the_network(app, auth_client):
    response = auth_client.get(f"/api/transactions/search?q={OTHER_TXID}")
    assert response.status_code == 200

    body = response.get_json()
    assert body["meta"]["found"] is False
    assert body["data"]["result"] is None
    assert body["data"]["result_type"] == "none"


def test_search_history_is_recorded_and_returned(app, auth_client):
    auth_client.get("/api/transactions/search?q=12345")
    response = auth_client.get("/api/transactions/search?q=12345")

    history = response.get_json()["meta"]["history"]
    assert history[0]["value"] == "12345"
    assert history[0]["type"] == "identifier"
    # The term is not duplicated in the history.
    assert sum(1 for entry in history if entry["value"] == "12345") == 1

    page = auth_client.get("/transactions/search")
    assert b'data-query="12345"' in page.data


def test_history_can_be_cleared(app, auth_client):
    auth_client.get("/api/transactions/search?q=12345")

    cleared = auth_client.post("/api/transactions/search/history/clear")
    assert cleared.status_code == 200
    assert cleared.get_json()["data"]["history"] == []

    page = auth_client.get("/transactions/search")
    assert b'data-query="12345"' not in page.data


# ---------------------------------------------------------------------------
# Live mempool.space fallback
# ---------------------------------------------------------------------------
def test_live_transaction_is_returned_and_persisted(app, auth_client, monkeypatch):
    install_service(monkeypatch, [FakeResponse(200, TX_PAYLOAD)])

    response = auth_client.get(f"/api/transactions/search?q={TXID}")
    assert response.status_code == 200

    result = response.get_json()["data"]["result"]
    assert result["data_source"] == "live"
    assert result["txid"] == TXID
    assert result["total_output_sats"] == 60000
    assert result["label"] is None
    assert result["structure_available"] is True
    assert any("mempool.space" in note for note in result["notes"])

    stored = db.session.execute(
        db.select(Transaction).where(Transaction.txid == TXID)
    ).scalar_one()
    assert stored.source == "mempool"
    assert stored.label is None
    assert len(stored.inputs) == 2
    assert len(stored.outputs) == 2

    addresses = {row.address for row in db.session.execute(db.select(Address)).scalars()}
    assert "bc1qsender0000000000000000000000000000" in addresses
    assert "1Receiver0000000000000000000000000" in addresses


def test_second_live_lookup_uses_the_stored_row(app, auth_client, monkeypatch):
    service = install_service(monkeypatch, [FakeResponse(200, TX_PAYLOAD)])
    auth_client.get(f"/api/transactions/search?q={TXID}")

    # A second search must hit the database, not the API again.
    response = auth_client.get(f"/api/transactions/search?q={TXID}")
    assert response.get_json()["data"]["result"]["data_source"] == "live"
    assert len(service._session.calls) == 1


def test_live_lookup_is_skipped_when_the_api_is_disabled(app, auth_client):
    response = auth_client.get(f"/api/transactions/search?q={OTHER_TXID}")
    assert response.get_json()["data"]["result"] is None


def test_live_address_lookup_merges_chain_statistics(app, auth_client, monkeypatch):
    install_service(
        monkeypatch,
        [FakeResponse(200, ADDRESS_PAYLOAD), FakeResponse(200, [TX_PAYLOAD])],
    )

    response = auth_client.get(f"/api/addresses/{ADDRESS}")
    assert response.status_code == 200

    result = response.get_json()["data"]
    assert result["address"] == ADDRESS
    assert result["data_source"] == "live"
    assert result["tx_count"] == 4
    assert result["total_received_sats"] == 105000
    assert result["total_sent_sats"] == 40000
    assert len(result["recent_transactions"]) == 1

    assert db.session.execute(
        db.select(Address).where(Address.address == ADDRESS)
    ).scalar_one().tx_count == 4


def test_address_endpoint_returns_404_when_unknown_and_offline(app, auth_client):
    response = auth_client.get(f"/api/addresses/{ADDRESS}")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


def test_transaction_endpoint_returns_404_when_unknown(app, auth_client):
    response = auth_client.get(f"/api/transactions/{OTHER_TXID}")
    assert response.status_code == 404


def test_transaction_endpoint_returns_a_stored_dataset_row(app, auth_client):
    make_dataset_transaction(txid="999", label="licit")

    response = auth_client.get("/api/transactions/999")
    assert response.status_code == 200
    assert response.get_json()["data"]["label"] == "licit"
