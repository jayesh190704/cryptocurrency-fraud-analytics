"""Investigation workspace service.

The business layer behind the *Investigations* list and the *Investigation
Details* workspace (PAGE 7) plus their JSON API.  It owns the whole case
lifecycle:

* create / update a case (title, status, risk level, assignee),
* attach transactions and free-text notes,
* persist the results of a multi-hop trace so a case can be revisited later,
* assemble the detail view (selected transaction, connected addresses, related
  transactions, saved graph snapshot, latest model prediction, risk factors)
  and the tamper-evident case history.

Honesty notes
-------------
* Nothing here invents an assessment.  Every displayed number is either stored
  on a row or measured by another service; when a quantity is unknown the payload
  says so (``None`` / empty list) rather than showing a placeholder.
* The case *history* is read straight from the audit trail
  (:class:`app.models.audit_log.AuditLog`) rather than a second, parallel log,
  so there is a single source of truth for who did what and when.
* A prediction is an investigative indicator, not proof of criminal conduct, and
  no address is ever attributed to a person or organisation.
"""

from __future__ import annotations

import logging

from sqlalchemy import asc, desc, func, or_, select

from app.extensions import db
from app.models import (
    Address,
    AuditLog,
    Investigation,
    InvestigationNote,
    InvestigationTransaction,
    Transaction,
    TransactionInput,
    TransactionOutput,
    User,
)
from app.models.audit_log import (
    ACTION_INVESTIGATION_CREATE,
    ACTION_INVESTIGATION_NOTE,
    ACTION_INVESTIGATION_TRACE,
    ACTION_INVESTIGATION_TRANSACTION,
    ACTION_INVESTIGATION_UPDATE,
    STATUS_SUCCESS,
)
from app.models.base import utcnow
from app.models.investigation import (
    RELATION_MANUAL,
    RELATION_SEED,
    STATUS_CLOSED,
    STATUS_OPEN,
    VALID_RELATIONS,
    VALID_STATUSES,
)
from app.models.transaction import (
    LABEL_ILLICIT,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    RISK_UNKNOWN,
)
from app.services import transaction_service

logger = logging.getLogger(__name__)

VALID_RISK_LEVELS = {RISK_LOW, RISK_MEDIUM, RISK_HIGH, RISK_UNKNOWN}
DEFAULT_STATUS = STATUS_OPEN
DEFAULT_RELATION = RELATION_MANUAL
MAX_TITLE = 200
MAX_NOTE = 8000
MAX_IDENTIFIER = 120
LIST_LIMIT = 200
HISTORY_LIMIT = 50
RELATED_LIMIT = 25


VALID_INVESTIGATION_SORTS = {
    "updated_at": Investigation.updated_at,
    "created_at": Investigation.created_at,
    "title": Investigation.title,
    "risk_level": Investigation.risk_level,
    "status": Investigation.status,
}
ADDRESS_LIMIT = 50

# Audit rows for one case are tagged with a stable, filterable target so the
# history endpoint can read them back without a dedicated event table.
AUDIT_TARGET_PREFIX = "investigation:"

DISCLAIMER = (
    "An investigation record collates stored evidence, model indicators and graph "
    "inferences. Model outputs and graph-based inferences are investigative indicators, "
    "not proof of criminal conduct, and they imply no ownership of any address by any "
    "person or organisation."
)

# Keys copied out of a trace payload before it is saved with the case, so a
# stored snapshot stays the same shape as the trace page produces it.
_TRACE_SNAPSHOT_KEYS = (
    "trace_id",
    "graph_id",
    "graph_type",
    "seed",
    "params",
    "filters",
    "created_at",
    "summary",
    "nodes",
    "edges",
    "trace",
    "hop_distance",
    "path_table",
    "paths",
    "risk_threshold",
    "start_points",
    "end_points",
    "notes",
    "disclaimer",
)


class InvestigationError(Exception):
    """Raised when an investigation operation cannot be satisfied.

    ``code`` is a stable, machine-readable token mapped to an HTTP status by the
    route layer.
    """

    def __init__(self, message: str, code: str = "investigation_error"):
        super().__init__(message)
        self.code = code


def can_access(record: Investigation | None, user) -> bool:
    """Return whether a user may view or modify an investigation."""
    if record is None or user is None:
        return False
    if getattr(user, "is_admin", False):
        return True
    user_id = getattr(user, "id", None)
    return bool(
        user_id is not None
        and (record.created_by == user_id or record.assigned_to == user_id)
    )


def require_access(record: Investigation | None, user) -> Investigation:
    """Raise a stable business error for missing or unauthorized cases."""
    if record is None:
        raise InvestigationError("That investigation was not found.", "not_found")
    if not can_access(record, user):
        raise InvestigationError(
            "You do not have access to this investigation.",
            "forbidden",
        )
    return record


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _optional_text(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_status(value, *, default: str | None = None) -> str:
    if value in (None, ""):
        if default is not None:
            return default
        raise InvestigationError("A status is required.", "invalid_request")
    status = str(value).strip().lower()
    if status not in VALID_STATUSES:
        raise InvestigationError(
            f"status must be one of: {', '.join(sorted(VALID_STATUSES))}.", "invalid_request"
        )
    return status


def _clean_risk_level(value) -> str:
    if value in (None, ""):
        return RISK_UNKNOWN
    level = str(value).strip().lower()
    if level not in VALID_RISK_LEVELS:
        raise InvestigationError(
            f"risk_level must be one of: {', '.join(sorted(VALID_RISK_LEVELS))}.",
            "invalid_request",
        )
    return level


def _clean_relation(value) -> str:
    if value in (None, ""):
        return DEFAULT_RELATION
    relation = str(value).strip().lower()
    if relation not in VALID_RELATIONS:
        raise InvestigationError(
            f"relation must be one of: {', '.join(sorted(VALID_RELATIONS))}.", "invalid_request"
        )
    return relation


def _optional_score(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InvestigationError("risk_score must be a number.", "invalid_request") from exc
    if number < 0 or number > 100:
        raise InvestigationError("risk_score must be between 0 and 100.", "invalid_request")
    return round(number, 2)


def _optional_user_id(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        user_id = int(value)
    except (TypeError, ValueError) as exc:
        raise InvestigationError("assigned_to must be a user id.", "invalid_request") from exc
    if db.session.get(User, user_id) is None:
        raise InvestigationError(f"User #{user_id} was not found.", "invalid_request")
    return user_id


def _required_identifier(payload: dict, key: str) -> str:
    value = str(payload.get(key) or "").strip()
    if not value:
        raise InvestigationError(f"'{key}' is required.", "invalid_request")
    if len(value) > MAX_IDENTIFIER:
        raise InvestigationError(f"'{key}' must be {MAX_IDENTIFIER} characters or fewer.", "invalid_request")
    return value


# ---------------------------------------------------------------------------
# Audit + lookups
# ---------------------------------------------------------------------------
def _audit_target(investigation_id) -> str:
    return f"{AUDIT_TARGET_PREFIX}{investigation_id}"


def _audit(action: str, *, investigation_id, user, details: str) -> None:
    from app.services import auth_service

    auth_service.record_audit(
        action,
        STATUS_SUCCESS,
        user=user,
        target=_audit_target(investigation_id),
        details=details,
    )


def get(investigation_id) -> Investigation | None:
    try:
        return db.session.get(Investigation, int(investigation_id))
    except (TypeError, ValueError):
        return None


def _find_transaction(txid: str | None) -> Transaction | None:
    if not txid:
        return None
    stmt = (
        select(Transaction)
        .where(Transaction.txid == txid)
        .order_by(Transaction.id.asc())
        .limit(1)
    )
    return db.session.execute(stmt).scalars().first()


def _find_link(investigation_id: int, transaction_id: int) -> InvestigationTransaction | None:
    stmt = (
        select(InvestigationTransaction)
        .where(
            InvestigationTransaction.investigation_id == investigation_id,
            InvestigationTransaction.transaction_id == transaction_id,
        )
        .limit(1)
    )
    return db.session.execute(stmt).scalars().first()


def selectable_users() -> list[dict]:
    """Active accounts that a case may be assigned to."""
    stmt = select(User).where(User.is_active.is_(True)).order_by(User.full_name.asc())
    return [{"id": row.id, "name": row.display_name, "email": row.email} for row in db.session.execute(stmt).scalars()]


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------
def _user_brief(user_id, cache: dict | None = None) -> dict | None:
    if user_id is None:
        return None
    if cache is not None and user_id in cache:
        return cache[user_id]
    account = db.session.get(User, user_id)
    brief = {"id": user_id, "name": account.display_name} if account else {"id": user_id, "name": None}
    if cache is not None:
        cache[user_id] = brief
    return brief


def payload_for(record: Investigation) -> dict:
    """Compact representation used by the list and create/update responses."""
    data = record.serialize(include_relations=True)
    data["investigator"] = _user_brief(record.created_by)
    data["assignee"] = _user_brief(record.assigned_to)
    data["has_trace"] = bool(record.trace_result)
    return data


def list_payload(
    *,
    status: str | None = None,
    q: str | None = None,
    limit: int = LIST_LIMIT,
    user=None,
) -> list[dict]:
    return [
        payload_for(record)
        for record in list_investigations(status=status, q=q, limit=limit, user=user)
    ]


def list_investigations(
    *,
    status: str | None = None,
    q: str | None = None,
    limit: int = LIST_LIMIT,
    user=None,
) -> list[Investigation]:
    stmt = select(Investigation).order_by(
        Investigation.updated_at.desc(), Investigation.id.desc()
    )
    if user is not None and not getattr(user, "is_admin", False):
        stmt = stmt.where(
            or_(
                Investigation.created_by == getattr(user, "id", None),
                Investigation.assigned_to == getattr(user, "id", None),
            )
        )
    if status:
        stmt = stmt.where(Investigation.status == _clean_status(status))
    if q:
        like = f"%{str(q).strip()}%"
        stmt = stmt.where(
            or_(
                Investigation.title.ilike(like),
                Investigation.start_txid.ilike(like),
                Investigation.start_address.ilike(like),
            )
        )
    stmt = stmt.limit(max(1, min(int(limit), 500)))
    return list(db.session.execute(stmt).scalars().all())


def list_investigation_page(
    *,
    page: int,
    page_size: int,
    status: str | None = None,
    risk: str | None = None,
    q: str | None = None,
    sort: str = "updated_at",
    direction: str = "desc",
    user=None,
) -> tuple[list[dict], int]:
    """Page authorized investigation records with validated filtering."""
    ownership_predicate = None
    if user is not None and not getattr(user, "is_admin", False):
        ownership_predicate = or_(
            Investigation.created_by == getattr(user, "id", None),
            Investigation.assigned_to == getattr(user, "id", None),
        )

    stmt = select(Investigation)
    count_stmt = select(func.count(Investigation.id))

    if ownership_predicate is not None:
        stmt = stmt.where(ownership_predicate)
        count_stmt = count_stmt.where(ownership_predicate)

    if status:
        status = _clean_status(status)
        stmt = stmt.where(Investigation.status == status)
        count_stmt = count_stmt.where(Investigation.status == status)

    if risk:
        risk = str(risk).strip().lower()
        if risk not in VALID_RISK_LEVELS:
            raise InvestigationError(
                "risk must be one of: low, medium, high, unknown.",
                "invalid_request",
            )
        stmt = stmt.where(Investigation.risk_level == risk)
        count_stmt = count_stmt.where(Investigation.risk_level == risk)

    if q:
        term = str(q).strip()
        if len(term) > 120:
            raise InvestigationError(
                "Search terms must be 120 characters or fewer.",
                "invalid_request",
            )
        if term:
            like = f"%{term}%"
            predicate = or_(
                Investigation.title.ilike(like),
                Investigation.start_txid.ilike(like),
                Investigation.start_address.ilike(like),
            )
            stmt = stmt.where(predicate)
            count_stmt = count_stmt.where(predicate)

    sort_name = str(sort).strip().lower()
    if sort_name not in VALID_INVESTIGATION_SORTS:
        raise InvestigationError(
            "sort must be one of: updated_at, created_at, title, risk_level, status.",
            "invalid_request",
        )
    direction_name = str(direction).strip().lower()
    if direction_name not in {"asc", "desc"}:
        raise InvestigationError(
            "direction must be one of: asc, desc.",
            "invalid_request",
        )

    total = int(db.session.execute(count_stmt).scalar_one())
    direction_key = desc if direction_name == "desc" else asc
    stmt = stmt.order_by(
        direction_key(VALID_INVESTIGATION_SORTS[sort_name]),
        desc(Investigation.id),
    )
    stmt = stmt.offset((page - 1) * page_size).limit(page_size)
    rows = list(db.session.execute(stmt).scalars().all())
    return [payload_for(row) for row in rows], total


def stats() -> dict:
    """Real case counts for the list page header and the dashboard."""
    by_status = {
        state: _count(Investigation, Investigation.status == state) for state in sorted(VALID_STATUSES)
    }
    return {
        "total": _count(Investigation),
        "by_status": by_status,
        "open": by_status.get(STATUS_OPEN, 0) + by_status.get("in_progress", 0),
        "high_risk": _count(Investigation, Investigation.risk_level == RISK_HIGH),
        "with_trace": _count(Investigation, Investigation.trace_result.isnot(None)),
    }


def _count(model, *criteria) -> int:
    from sqlalchemy import func

    stmt = select(func.count(model.id))
    if criteria:
        stmt = stmt.where(*criteria)
    return int(db.session.execute(stmt).scalar_one())


# ---------------------------------------------------------------------------
# Create / update
# ---------------------------------------------------------------------------
def create(payload: dict, *, user=None) -> dict:
    """Open a new case.  Returns the created case payload."""
    if not isinstance(payload, dict):
        raise InvestigationError("A JSON object body is required.", "invalid_request")

    title = str(payload.get("title") or "").strip()
    if not title:
        raise InvestigationError("A title is required.", "invalid_request")
    if len(title) > MAX_TITLE:
        raise InvestigationError(f"Title must be {MAX_TITLE} characters or fewer.", "invalid_request")

    description = _optional_text(payload.get("description"))
    status = _clean_status(payload.get("status"), default=DEFAULT_STATUS)
    risk_level = _clean_risk_level(payload.get("risk_level"))
    risk_score = _optional_score(payload.get("risk_score"))

    start_txid = _optional_text(payload.get("start_txid"))
    if start_txid and len(start_txid) > MAX_IDENTIFIER:
        raise InvestigationError("The starting transaction id is too long.", "invalid_request")
    start_address = _optional_text(payload.get("start_address"))
    if start_address and len(start_address) > MAX_IDENTIFIER:
        raise InvestigationError("The starting address is too long.", "invalid_request")

    seed_transaction = None
    if start_txid:
        seed_transaction = _find_transaction(start_txid)
        if seed_transaction is None:
            raise InvestigationError(
                f"Transaction '{start_txid}' is not stored. Search for it first so the case "
                "has a resolvable starting point.",
                "transaction_not_found",
            )

    assigned_to = _optional_user_id(payload.get("assigned_to"))
    creator_id = getattr(user, "id", None)

    record = Investigation(
        title=title,
        description=description,
        status=status,
        risk_level=risk_level,
        risk_score=risk_score,
        start_txid=start_txid,
        start_address=start_address,
        created_by=creator_id,
        assigned_to=assigned_to if assigned_to is not None else creator_id,
    )
    db.session.add(record)
    db.session.flush()  # assign the primary key so related rows and the audit target exist

    if seed_transaction is not None:
        db.session.add(
            InvestigationTransaction(
                investigation_id=record.id,
                transaction_id=seed_transaction.id,
                relation=RELATION_SEED,
                added_by=creator_id,
                created_at=utcnow(),
            )
        )
    db.session.commit()

    _audit(
        ACTION_INVESTIGATION_CREATE,
        investigation_id=record.id,
        user=user,
        details=(
            f"status={status} risk={risk_level} "
            f"start_txid={start_txid or '—'} start_address={start_address or '—'}"
        ),
    )

    initial_note = _optional_text(payload.get("initial_note"))
    if initial_note:
        add_note(record.id, {"body": initial_note}, user=user)

    return payload_for(record)


def update(investigation_id, payload: dict, *, user=None) -> dict:
    """Update the mutable case fields.  Returns the refreshed payload."""
    record = get(investigation_id)
    if record is None:
        raise InvestigationError("That investigation was not found.", "not_found")
    if not isinstance(payload, dict):
        raise InvestigationError("A JSON object body is required.", "invalid_request")

    changed: list[str] = []

    if "title" in payload:
        title = str(payload.get("title") or "").strip()
        if not title:
            raise InvestigationError("A title is required.", "invalid_request")
        if len(title) > MAX_TITLE:
            raise InvestigationError(f"Title must be {MAX_TITLE} characters or fewer.", "invalid_request")
        record.title = title
        changed.append("title")

    if "description" in payload:
        record.description = _optional_text(payload.get("description"))
        changed.append("description")

    if "status" in payload:
        status = _clean_status(payload.get("status"))
        record.status = status
        # Closing stamps the time; reopening clears it so the field is never stale.
        record.closed_at = utcnow() if status == STATUS_CLOSED else None
        changed.append("status")

    if "risk_level" in payload:
        record.risk_level = _clean_risk_level(payload.get("risk_level"))
        changed.append("risk_level")

    if "risk_score" in payload:
        record.risk_score = _optional_score(payload.get("risk_score"))
        changed.append("risk_score")

    if "assigned_to" in payload:
        record.assigned_to = _optional_user_id(payload.get("assigned_to"))
        changed.append("assigned_to")

    if "start_address" in payload:
        start_address = _optional_text(payload.get("start_address"))
        if start_address and len(start_address) > MAX_IDENTIFIER:
            raise InvestigationError("The starting address is too long.", "invalid_request")
        record.start_address = start_address
        changed.append("start_address")

    if not changed:
        raise InvestigationError("No updatable fields were provided.", "invalid_request")

    db.session.commit()
    _audit(
        ACTION_INVESTIGATION_UPDATE,
        investigation_id=record.id,
        user=user,
        details=f"fields={','.join(changed)} status={record.status}",
    )
    return payload_for(record)


# ---------------------------------------------------------------------------
# Notes / transactions / traces
# ---------------------------------------------------------------------------
def add_note(investigation_id, payload: dict, *, user=None) -> dict:
    record = get(investigation_id)
    if record is None:
        raise InvestigationError("That investigation was not found.", "not_found")
    if not isinstance(payload, dict):
        raise InvestigationError("A JSON object body is required.", "invalid_request")

    body = _optional_text(payload.get("body"))
    if not body:
        raise InvestigationError("A note body is required.", "invalid_request")
    if len(body) > MAX_NOTE:
        raise InvestigationError(f"Notes must be {MAX_NOTE} characters or fewer.", "invalid_request")

    note = InvestigationNote(
        investigation_id=record.id,
        author_id=getattr(user, "id", None),
        body=body,
        created_at=utcnow(),
    )
    db.session.add(note)
    db.session.commit()

    _audit(
        ACTION_INVESTIGATION_NOTE,
        investigation_id=record.id,
        user=user,
        details=f"note#{note.id} ({len(body)} chars)",
    )
    return note.serialize()


def add_transaction(investigation_id, payload: dict, *, user=None) -> dict:
    record = get(investigation_id)
    if record is None:
        raise InvestigationError("That investigation was not found.", "not_found")
    if not isinstance(payload, dict):
        raise InvestigationError("A JSON object body is required.", "invalid_request")

    txid = _required_identifier(payload, "txid")
    transaction = _find_transaction(txid)
    if transaction is None:
        raise InvestigationError(
            f"Transaction '{txid}' is not stored. Search for it first, then add it to the case.",
            "transaction_not_found",
        )
    if _find_link(record.id, transaction.id) is not None:
        raise InvestigationError(
            f"Transaction '{txid}' is already part of this investigation.", "already_added"
        )

    relation = _clean_relation(payload.get("relation"))
    link = InvestigationTransaction(
        investigation_id=record.id,
        transaction_id=transaction.id,
        relation=relation,
        note=_optional_text(payload.get("note")),
        added_by=getattr(user, "id", None),
        created_at=utcnow(),
    )
    db.session.add(link)
    db.session.commit()

    _audit(
        ACTION_INVESTIGATION_TRANSACTION,
        investigation_id=record.id,
        user=user,
        details=f"txid={txid} relation={relation}",
    )
    return link.serialize()


def save_trace(investigation_id, payload: dict, *, user=None) -> dict:
    """Persist a trace result with the case.

    Accepts either a full trace payload (as returned by ``POST /api/trace/run``)
    under ``trace`` or a ``trace_id`` referring to a still-cached trace.
    """
    record = get(investigation_id)
    if record is None:
        raise InvestigationError("That investigation was not found.", "not_found")
    if not isinstance(payload, dict):
        raise InvestigationError("A JSON object body is required.", "invalid_request")

    trace = payload.get("trace")
    trace_id = payload.get("trace_id") or (trace or {}).get("trace_id") if isinstance(trace, dict) else payload.get("trace_id")
    if not isinstance(trace, dict):
        if not trace_id:
            raise InvestigationError("A trace payload or trace_id is required.", "invalid_request")
        from app.services import trace_service

        trace = trace_service.get_trace(
            str(trace_id), owner_id=getattr(user, "id", None)
        )
        if trace is None:
            raise InvestigationError(
                "That trace is not available (it may have expired). Run it again.",
                "trace_not_found",
            )

    record.trace_parameters = trace.get("params") or {}
    record.trace_result = _trace_snapshot(trace)
    db.session.commit()

    summary = (record.trace_result or {}).get("summary", {})
    _audit(
        ACTION_INVESTIGATION_TRACE,
        investigation_id=record.id,
        user=user,
        details=(
            f"trace_id={(record.trace_result or {}).get('trace_id') or '—'} "
            f"nodes={summary.get('node_count')} edges={summary.get('edge_count')}"
        ),
    )
    return {
        "trace_id": (record.trace_result or {}).get("trace_id"),
        "summary": summary,
        "saved_at": record.updated_at.isoformat() if record.updated_at else None,
    }


def _trace_snapshot(trace: dict) -> dict:
    return {key: trace[key] for key in _TRACE_SNAPSHOT_KEYS if key in trace}


# ---------------------------------------------------------------------------
# Detail view (PAGE 7)
# ---------------------------------------------------------------------------
def detail_payload(record: Investigation) -> dict:
    """Assemble everything the investigation workspace renders."""
    seed = _find_transaction(record.start_txid) if record.start_txid else None
    seed_view = transaction_service.build_transaction_view(seed) if seed is not None else None
    prediction = _latest_prediction(record.start_txid)

    return {
        "investigation": payload_for(record),
        "seed_transaction": seed_view,
        "connected_addresses": _connected_addresses(seed) if seed is not None else [],
        "related_transactions": _related_transactions(seed) if seed is not None else [],
        "graph_snapshot": record.trace_result,
        "prediction": prediction,
        "risk_factors": _risk_factors(record, seed, prediction),
        "history": history(record.id),
        "disclaimer": DISCLAIMER,
    }


def _latest_prediction(txid: str | None) -> dict | None:
    if not txid:
        return None
    from app.services import fraud_service

    return fraud_service.latest_for_txid(txid)


def _connected_addresses(transaction: Transaction, limit: int = ADDRESS_LIMIT) -> list[dict]:
    """Distinct addresses touching the seed transaction and their satoshi totals."""
    collected: dict[str, dict] = {}

    def _add(address_obj: Address, role: str, value_sats: int | None) -> None:
        entry = collected.setdefault(
            address_obj.address,
            {"address": address_obj.address, "roles": [], "value_sats": 0, "has_value": False, "count": 0},
        )
        if role not in entry["roles"]:
            entry["roles"].append(role)
        entry["count"] += 1
        if value_sats is not None:
            entry["value_sats"] += int(value_sats)
            entry["has_value"] = True

    for item in transaction.inputs:
        if item.address is not None:
            _add(item.address, "input", item.value_sats)
    for item in transaction.outputs:
        if item.address is not None:
            _add(item.address, "output", item.value_sats)

    result = []
    for entry in collected.values():
        result.append(
            {
                "address": entry["address"],
                "roles": entry["roles"],
                "value_sats": entry["value_sats"] if entry["has_value"] else None,
                "count": entry["count"],
            }
        )
    return result[:limit]


def _related_transactions(seed: Transaction, limit: int = RELATED_LIMIT) -> list[dict]:
    """Transactions directly linked to the seed in stored structure.

    * parents  — transactions the seed spends from (dataset edge / UTXO prev),
    * children — transactions that spend the seed,
    * shared-address — transactions touching the same addresses (live data).
    """
    related: dict[str, dict] = {}

    def _remember(tx: Transaction | None, direction: str, relationship: str) -> None:
        if tx is None or tx.id == seed.id:
            return
        entry = related.setdefault(
            tx.txid,
            {
                "id": tx.id,
                "txid": tx.txid,
                "direction": direction,
                "relationships": [],
                "label": tx.label,
                "risk_category": tx.risk_category,
                "time_step": tx.time_step,
                "source": tx.source,
            },
        )
        if relationship not in entry["relationships"]:
            entry["relationships"].append(relationship)

    for item in seed.inputs:
        if item.prev_txid:
            _remember(_find_transaction(item.prev_txid), "incoming", "spent-by-seed")

    child_stmt = (
        select(TransactionInput.transaction_id)
        .where(TransactionInput.prev_txid == seed.txid)
        .limit(limit * 3)
    )
    for child_id in db.session.execute(child_stmt).scalars().all():
        _remember(db.session.get(Transaction, child_id), "outgoing", "spends-seed")

    address_ids = {item.address_id for item in seed.inputs if item.address_id}
    address_ids |= {item.address_id for item in seed.outputs if item.address_id}
    if address_ids:
        tx_ids: set[int] = set()
        inbound = (
            select(TransactionInput.transaction_id)
            .where(TransactionInput.address_id.in_(address_ids))
            .limit(limit * 4)
        )
        outbound = (
            select(TransactionOutput.transaction_id)
            .where(TransactionOutput.address_id.in_(address_ids))
            .limit(limit * 4)
        )
        tx_ids.update(db.session.execute(inbound).scalars().all())
        tx_ids.update(db.session.execute(outbound).scalars().all())
        for tx_id in tx_ids:
            _remember(db.session.get(Transaction, tx_id), "shared-address", "shares-address")

    return list(related.values())[:limit]


def _risk_factors(record: Investigation, seed: Transaction | None, prediction: dict | None) -> list[dict]:
    """Structured list of the observable factors that inform the case."""
    factors: list[dict] = []

    if record.risk_level and record.risk_level != RISK_UNKNOWN:
        detail = f"Investigator-assessed risk level '{record.risk_level}'"
        if record.risk_score is not None:
            detail += f" (score {record.risk_score})"
        factors.append({"source": "investigation", "label": "Investigator risk level", "detail": f"{detail}."})

    if seed is not None:
        if seed.label == LABEL_ILLICIT:
            factors.append(
                {
                    "source": "dataset",
                    "label": "Stored dataset label",
                    "detail": "The starting transaction carries a published illicit label.",
                }
            )
        if seed.risk_category and seed.risk_category != RISK_UNKNOWN:
            factors.append(
                {
                    "source": "stored",
                    "label": "Stored risk band",
                    "detail": f"The starting transaction's stored risk band is '{seed.risk_category}'.",
                }
            )
        if seed.input_count and seed.input_count >= 5:
            factors.append(
                {
                    "source": "structure",
                    "label": "High fan-in",
                    "detail": f"The starting transaction consumes {seed.input_count} inputs.",
                }
            )
        if seed.output_count and seed.output_count >= 5:
            factors.append(
                {
                    "source": "structure",
                    "label": "High fan-out",
                    "detail": f"The starting transaction creates {seed.output_count} outputs.",
                }
            )

    if prediction:
        for rule in prediction.get("risk_rules") or []:
            factors.append(
                {
                    "source": "rule",
                    "label": rule.get("rule", "rule"),
                    "detail": rule.get("detail"),
                }
            )

    return factors


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def history(investigation_id, *, limit: int = HISTORY_LIMIT) -> list[dict]:
    """Chronological case history, read back from the audit trail."""
    stmt = (
        select(AuditLog)
        .where(AuditLog.target == _audit_target(investigation_id))
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .limit(max(1, min(int(limit), 200)))
    )
    rows = list(db.session.execute(stmt).scalars().all())
    cache: dict[int, dict] = {}
    return [
        {
            "id": row.id,
            "action": row.action,
            "status": row.status,
            "details": row.details,
            "actor": _user_brief(row.user_id, cache),
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in rows
    ]


__all__ = [
    "AUDIT_TARGET_PREFIX",
    "DISCLAIMER",
    "InvestigationError",
    "add_note",
    "add_transaction",
    "create",
    "detail_payload",
    "get",
    "history",
    "list_investigations",
    "list_payload",
    "payload_for",
    "save_trace",
    "selectable_users",
    "stats",
    "update",
]
