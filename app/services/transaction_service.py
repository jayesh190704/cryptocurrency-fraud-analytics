"""Transaction and address analysis service.

This is the business layer behind the *Transaction Search* page.  It combines
three sources of truth, in this order of preference:

1. Records already imported from a dataset (Elliptic / Elliptic++ / synthetic).
2. Live mempool.space data, for genuine 64-character Bitcoin transaction hashes.
3. An explicit "not found" result.

Live lookups are persisted back into the database (keyed on ``(source, txid)``)
so later phases — graph construction and multi-hop tracing — can operate on the
same records.  Persisted rows are never labelled: the blockchain API does not
know anything about fraud, so ``label`` stays ``unknown``.

Modelling caution (see :mod:`app.models.transaction`): dataset edges are
transaction-to-transaction links with no satoshi amounts, while live edges are
real UTXO spends.  The two are never conflated.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from sqlalchemy import asc, desc, func, or_, select

from app.extensions import db
from app.models import Address, FraudPrediction, Transaction, TransactionInput, TransactionOutput
from app.models.base import utcnow
from app.models.transaction import (
    LABEL_SOURCE_NONE,
    RELATIONSHIP_DATASET_EDGE,
    RELATIONSHIP_UTXO,
    SOURCE_MEMPOOL,
)
from app.services import blockchain_service
from app.utils.validators import is_valid_bitcoin_address, is_valid_txid

logger = logging.getLogger(__name__)

# Anonymised dataset ids (``12345``) and the synthetic fixture ids (``SYN-00042``)
# are neither hashes nor addresses, but they must stay searchable.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_\-]{1,120}$")

QUERY_TXID = "txid"
QUERY_ADDRESS = "address"
QUERY_IDENTIFIER = "identifier"

DATA_SOURCE_DATASET = "dataset"
DATA_SOURCE_LIVE = "live"

# Dataset provenance values that mean "this came from an imported file".
_DATASET_SOURCES = {"elliptic", "elliptic_plus", "synthetic"}


def _data_source(source: str | None) -> str:
    return DATA_SOURCE_LIVE if source == SOURCE_MEMPOOL else DATA_SOURCE_DATASET


# ---------------------------------------------------------------------------
# Query classification
# ---------------------------------------------------------------------------
def classify_query(value: str | None) -> tuple[str, str]:
    """Return ``(kind, normalised_value)`` for a raw search term.

    Raises :class:`ValueError` with a user-facing message when the term cannot
    be a Bitcoin identifier at all.
    """
    term = (value or "").strip()
    if not term:
        raise ValueError("Enter a Bitcoin transaction id or address to search.")
    if len(term) > 120:
        raise ValueError("Search terms must be 120 characters or fewer.")

    if is_valid_bitcoin_address(term):
        return QUERY_ADDRESS, term
    if is_valid_txid(term):
        return QUERY_TXID, term
    if _IDENTIFIER_RE.match(term):
        return QUERY_IDENTIFIER, term
    raise ValueError("That does not look like a Bitcoin transaction id or address.")


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------
def search(value: str | None, *, include_live: bool = True) -> dict:
    """Search by transaction id or address and return a result envelope."""
    kind, term = classify_query(value)

    if kind == QUERY_ADDRESS:
        result = lookup_address(term, include_live=include_live)
        result_type = QUERY_ADDRESS
    else:
        result = lookup_transaction(term, include_live=include_live)
        result_type = QUERY_TXID

    return {
        "query": term,
        "query_type": kind,
        "result_type": result_type if result is not None else "none",
        "result": result,
    }


VALID_TRANSACTION_SORTS = {
    "txid": Transaction.txid,
    "time_step": Transaction.time_step,
    "created_at": Transaction.created_at,
    "risk_score": Transaction.risk_score,
}


def list_transactions(
    *,
    page: int,
    page_size: int,
    sort: str = "created_at",
    direction: str = "desc",
    q: str | None = None,
    label: str | None = None,
    risk: str | None = None,
    source: str | None = None,
    dataset_id: int | None = None,
) -> tuple[list[dict], int]:
    """Page stored transaction records without live API fallback or unbounded loading."""
    stmt = select(Transaction)
    count_stmt = select(func.count(Transaction.id))

    if q:
        term = str(q).strip()
        if len(term) > 120:
            raise ValueError("Search terms must be 120 characters or fewer.")
        if term:
            predicate = Transaction.txid.ilike(f"%{term}%")
            stmt = stmt.where(predicate)
            count_stmt = count_stmt.where(predicate)

    if label:
        label = str(label).strip().lower()
        if label not in {"illicit", "licit", "unknown"}:
            raise ValueError("label must be one of: illicit, licit, unknown.")
        else:
            stmt = stmt.where(Transaction.label == label)
            count_stmt = count_stmt.where(Transaction.label == label)

    if risk:
        risk = str(risk).strip().lower()
        if risk not in {"low", "medium", "high", "unknown"}:
            raise ValueError("risk must be one of: low, medium, high, unknown.")
        stmt = stmt.where(Transaction.risk_category == risk)
        count_stmt = count_stmt.where(Transaction.risk_category == risk)

    if source:
        source = str(source).strip().lower()
        if len(source) > 30:
            raise ValueError("source must be 30 characters or fewer.")
        stmt = stmt.where(Transaction.source == source)
        count_stmt = count_stmt.where(Transaction.source == source)

    if dataset_id is not None:
        try:
            dataset_id = int(dataset_id)
        except (TypeError, ValueError):
            raise ValueError("dataset_id must be an integer.")
        if dataset_id < 1:
            raise ValueError("dataset_id must be positive.")
        stmt = stmt.where(Transaction.dataset_id == dataset_id)
        count_stmt = count_stmt.where(Transaction.dataset_id == dataset_id)

    total = int(db.session.execute(count_stmt).scalar_one())

    sort_name = str(sort).strip().lower()
    if sort_name not in VALID_TRANSACTION_SORTS:
        raise ValueError("sort must be one of: txid, time_step, created_at, risk_score.")
    direction_name = str(direction).strip().lower()
    if direction_name not in {"asc", "desc"}:
        raise ValueError("direction must be one of: asc, desc.")
    sort_key = VALID_TRANSACTION_SORTS[sort_name]
    direction_key = desc if direction_name == "desc" else asc
    stmt = stmt.order_by(direction_key(sort_key), desc(Transaction.id))
    stmt = stmt.offset((page - 1) * page_size).limit(page_size)
    rows = list(db.session.execute(stmt).scalars().all())

    items = []
    for row in rows:
        items.append({
            "id": row.id,
            "txid": row.txid,
            "source": row.source,
            "dataset_id": row.dataset_id,
            "time_step": row.time_step,
            "label": row.label,
            "label_source": row.label_source,
            "risk_score": row.risk_score,
            "risk_category": row.risk_category,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        })
    return items, total


def lookup_transaction(
    txid: str | None, *, include_live: bool = True, persist: bool = True
) -> dict | None:
    """Return a view model for ``txid`` from the database, else the live API."""
    term = (txid or "").strip()
    if not term:
        return None

    row = _find_transaction(term)
    if row is not None:
        return build_transaction_view(row)

    # Only a real 64-char hash can be resolved through mempool.space.
    if not include_live or not is_valid_txid(term):
        return None

    service = blockchain_service.get_service()
    if not service.enabled:
        return None

    payload = service.get_transaction(term)
    if payload is None:
        return None

    if persist:
        try:
            row = persist_live_transaction(payload)
        except Exception:  # pragma: no cover - defensive
            db.session.rollback()
            logger.exception("Failed to persist live transaction %s", term)
            row = None

    return build_transaction_view(row) if row is not None else build_live_transaction_view(payload)


def lookup_address(
    address: str | None, *, include_live: bool = True, persist: bool = True
) -> dict | None:
    """Return a view model for ``address`` from the database and/or the API."""
    term = (address or "").strip()
    if not term:
        return None

    live_payload = None
    live_transactions = None
    if include_live and is_valid_bitcoin_address(term):
        service = blockchain_service.get_service()
        if service.enabled:
            live_payload = service.get_address(term)
            if live_payload is not None:
                try:
                    live_transactions = service.get_address_transactions(term, limit=10)
                except blockchain_service.BlockchainAPIError as exc:
                    logger.warning("Address history lookup failed for %s: %s", term, exc)

    row = _find_address(term)

    if live_payload is not None and persist:
        try:
            row = persist_live_address(live_payload) or row
        except Exception:  # pragma: no cover - defensive
            db.session.rollback()
            logger.exception("Failed to persist live address %s", term)

    if row is None and live_payload is None:
        return None

    return build_address_view(row, live=live_payload, recent=live_transactions)


# ---------------------------------------------------------------------------
# View models
# ---------------------------------------------------------------------------
def build_transaction_view(row: Transaction) -> dict:
    """Serialise a stored transaction into the page/API view model."""
    view = row.serialize()
    view["data_source"] = _data_source(row.source)
    view["dataset"] = _dataset_summary(row.dataset)
    view["prediction"] = _latest_prediction(txid=row.txid, transaction_id=row.id)
    view["inputs"] = [entry.serialize() for entry in row.inputs]
    view["outputs"] = [entry.serialize() for entry in row.outputs]
    view["structure_available"] = bool(view["inputs"] or view["outputs"])
    view["notes"] = _transaction_notes(row)
    return view


def build_live_transaction_view(payload: dict) -> dict:
    """Serialise a live mempool.space transaction that was not persisted."""
    return {
        "txid": payload.get("txid"),
        "source": SOURCE_MEMPOOL,
        "data_source": DATA_SOURCE_LIVE,
        "dataset_id": None,
        "dataset": None,
        "time_step": None,
        "timestamp": payload.get("timestamp"),
        "block_height": payload.get("block_height"),
        "label": None,
        "label_source": LABEL_SOURCE_NONE,
        "size_bytes": payload.get("size_bytes"),
        "vsize": payload.get("vsize"),
        "weight": payload.get("weight"),
        "fee_sats": payload.get("fee_sats"),
        "fee_rate": payload.get("fee_rate"),
        "total_input_sats": payload.get("total_input_sats"),
        "total_output_sats": payload.get("total_output_sats"),
        "input_count": payload.get("input_count"),
        "output_count": payload.get("output_count"),
        "confirmed": payload.get("confirmed"),
        "confirmations": payload.get("confirmations"),
        "risk_score": None,
        "risk_category": None,
        "prediction": None,
        "inputs": payload.get("inputs", []),
        "outputs": payload.get("outputs", []),
        "structure_available": bool(payload.get("inputs") or payload.get("outputs")),
        "notes": [
            "On-chain detail retrieved from mempool.space. This is blockchain data, "
            "not a fraud assessment.",
        ],
    }


def build_address_view(row: Address | None, *, live: dict | None = None, recent: list | None = None) -> dict:
    """Serialise a stored and/or live address into the view model."""
    if row is not None:
        view = row.serialize()
        view["data_source"] = _data_source(row.source)
        view["prediction"] = _latest_prediction(address=row.address, address_id=row.id)
    else:
        view = {
            "id": None,
            "address": (live or {}).get("address"),
            "source": SOURCE_MEMPOOL,
            "data_source": DATA_SOURCE_LIVE,
            "dataset_id": None,
            "time_step": None,
            "label": None,
            "tx_count": None,
            "total_received_sats": None,
            "total_sent_sats": None,
            "risk_score": None,
            "risk_category": None,
            "prediction": None,
        }

    if live is not None:
        view["data_source"] = DATA_SOURCE_LIVE
        view["tx_count"] = live.get("tx_count")
        view["total_received_sats"] = live.get("total_received_sats")
        view["total_sent_sats"] = live.get("total_sent_sats")
        view["confirmed_tx_count"] = live.get("confirmed_tx_count")
        view["mempool_tx_count"] = live.get("mempool_tx_count")
        view["funded_txo_count"] = live.get("funded_txo_count")
        view["spent_txo_count"] = live.get("spent_txo_count")

    view["recent_transactions"] = recent or []
    view["notes"] = _address_notes(row, live)

    return view


# ---------------------------------------------------------------------------
# Persistence of live lookups
# ---------------------------------------------------------------------------
def persist_live_transaction(payload: dict) -> Transaction:
    """Upsert a live transaction and its input/output structure.

    Keyed on ``(source='mempool', txid)`` so repeated lookups update the same
    row instead of duplicating it.  Dataset rows are never touched.
    """
    txid = payload.get("txid")
    row = _find_transaction(txid, source=SOURCE_MEMPOOL)
    if row is None:
        row = Transaction(txid=txid, source=SOURCE_MEMPOOL)
        db.session.add(row)

    row.size_bytes = payload.get("size_bytes")
    row.vsize = payload.get("vsize")
    row.weight = payload.get("weight")
    row.fee_sats = payload.get("fee_sats")
    row.fee_rate = payload.get("fee_rate")
    row.total_input_sats = payload.get("total_input_sats")
    row.total_output_sats = payload.get("total_output_sats")
    row.input_count = payload.get("input_count")
    row.output_count = payload.get("output_count")
    row.confirmed = payload.get("confirmed")
    row.block_height = payload.get("block_height")
    row.timestamp = _parse_iso(payload.get("timestamp"))
    # The API supplies no label; never write one.
    row.label = None
    row.label_source = LABEL_SOURCE_NONE

    db.session.flush()

    if not row.inputs and not row.outputs:
        _store_structure(row, payload)

    db.session.commit()
    return row


def persist_live_address(payload: dict) -> Address | None:
    """Upsert a live address and its chain statistics."""
    address = payload.get("address")
    if not address:
        return None

    row = _find_address(address, source=SOURCE_MEMPOOL)
    if row is None:
        row = Address(address=address, source=SOURCE_MEMPOOL)
        db.session.add(row)

    row.tx_count = payload.get("tx_count")
    row.total_received_sats = payload.get("total_received_sats")
    row.total_sent_sats = payload.get("total_sent_sats")
    row.last_seen = utcnow()
    if row.first_seen is None:
        row.first_seen = row.last_seen

    db.session.commit()
    return row


def _store_structure(row: Transaction, payload: dict) -> None:
    """Create ``TransactionInput`` / ``TransactionOutput`` rows for a live tx."""
    for entry in payload.get("inputs", []):
        address = _get_or_create_address(entry.get("address"), seen_at=row.timestamp)
        db.session.add(
            TransactionInput(
                transaction_id=row.id,
                index=entry.get("index", 0),
                prev_txid=entry.get("prev_txid"),
                prev_vout=entry.get("prev_vout"),
                address_id=address.id if address else None,
                value_sats=entry.get("value_sats"),
                source=SOURCE_MEMPOOL,
                relationship=RELATIONSHIP_UTXO,
                created_at=utcnow(),
            )
        )

    for entry in payload.get("outputs", []):
        address = _get_or_create_address(entry.get("address"), seen_at=row.timestamp)
        db.session.add(
            TransactionOutput(
                transaction_id=row.id,
                index=entry.get("index", 0),
                address_id=address.id if address else None,
                value_sats=entry.get("value_sats"),
                script_type=entry.get("script_type"),
                spent=entry.get("spent"),
                source=SOURCE_MEMPOOL,
                created_at=utcnow(),
            )
        )


def _get_or_create_address(value: str | None, *, seen_at: datetime | None) -> Address | None:
    if not value:
        return None
    row = _find_address(value, source=SOURCE_MEMPOOL)
    if row is None:
        row = Address(address=value, source=SOURCE_MEMPOOL, first_seen=seen_at, last_seen=seen_at)
        db.session.add(row)
        db.session.flush()
    elif seen_at is not None:
        row.last_seen = seen_at
    return row


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------
def _find_transaction(txid: str | None, source: str | None = None) -> Transaction | None:
    if not txid:
        return None
    stmt = db.select(Transaction).where(Transaction.txid == txid)
    if source is not None:
        stmt = stmt.where(Transaction.source == source)
    stmt = stmt.order_by(Transaction.id.asc()).limit(1)
    return db.session.execute(stmt).scalar_one_or_none()


def _find_address(value: str | None, source: str | None = None) -> Address | None:
    if not value:
        return None
    stmt = db.select(Address).where(Address.address == value)
    if source is not None:
        stmt = stmt.where(Address.source == source)
    # Prefer the live (mempool) row when an address exists from several sources.
    stmt = stmt.order_by((Address.source != SOURCE_MEMPOOL).asc(), Address.id.asc()).limit(1)
    return db.session.execute(stmt).scalar_one_or_none()


def _latest_prediction(*, txid=None, transaction_id=None, address=None, address_id=None) -> dict | None:
    conditions = []
    if transaction_id is not None:
        conditions.append(FraudPrediction.transaction_id == transaction_id)
    if txid:
        conditions.append(FraudPrediction.txid == txid)
    if address_id is not None:
        conditions.append(FraudPrediction.address_id == address_id)
    if address:
        conditions.append(FraudPrediction.address == address)
    if not conditions:
        return None

    stmt = (
        db.select(FraudPrediction)
        .where(or_(*conditions))
        .order_by(FraudPrediction.created_at.desc(), FraudPrediction.id.desc())
        .limit(1)
    )
    row = db.session.execute(stmt).scalar_one_or_none()
    return row.serialize() if row is not None else None


def _dataset_summary(dataset) -> dict | None:
    if dataset is None:
        return None
    return {
        "id": dataset.id,
        "name": dataset.name,
        "source": dataset.source,
        "is_synthetic": bool(dataset.is_synthetic),
    }


# ---------------------------------------------------------------------------
# Honest, context-aware notes shown next to every result
# ---------------------------------------------------------------------------
def _transaction_notes(row: Transaction) -> list[str]:
    notes: list[str] = []
    if row.source == SOURCE_MEMPOOL:
        notes.append(
            "On-chain detail retrieved from mempool.space. This is blockchain data, "
            "not a fraud assessment."
        )
    else:
        notes.append(
            "Anonymised dataset record: the Elliptic releases publish no addresses, "
            "satoshi values or timestamps, so only the anonymised features and the "
            "published label are available."
        )

    dataset_edges = [entry for entry in row.inputs if entry.relationship == RELATIONSHIP_DATASET_EDGE]
    if dataset_edges:
        notes.append(
            f"{len(dataset_edges)} link(s) come from the dataset edge list and describe "
            "transaction-to-transaction relationships only; individual fund amounts are "
            "not published."
        )
    return notes


def _address_notes(row: Address | None, live: dict | None) -> list[str]:
    notes: list[str] = []
    if live is not None:
        notes.append(
            "Balances and counts retrieved live from mempool.space. An address is not a "
            "person or an organisation; this platform makes no ownership claim."
        )
    if row is not None and live is not None:
        notes.append("This address also appears in an imported dataset; both views are shown.")
    elif row is not None and row.source in _DATASET_SOURCES:
        notes.append(
            "This address comes from an imported dataset. It carries no live chain "
            "statistics and no ownership information."
        )
    return notes


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
