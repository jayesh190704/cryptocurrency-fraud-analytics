"""Transaction & address search routes.

``GET  /transactions/search``                 the search page (HTML)
``GET  /api/transactions/search?q=...``       search by transaction id or address
``GET  /api/transactions``                    paginated transaction browse / filters
``GET  /api/transactions/<txid>``             one transaction (dataset or live)
``GET  /api/addresses/<address>``             one address (dataset or live)
``POST /api/transactions/search/history/clear``  forget the in-session history

Routes validate input, delegate to :mod:`app.services.transaction_service` and
shape the response.  No analysis logic lives here.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from flask import Blueprint, render_template, request, session
from flask_login import login_required

from app.services import transaction_service
from app.utils.pagination import pagination_meta, parse_pagination
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

transaction_bp = Blueprint("transactions", __name__)

_HISTORY_KEY = "transaction_search_history"
_HISTORY_LIMIT = 8


# ---------------------------------------------------------------------------
# In-session search history (presentation state, not analysis)
# ---------------------------------------------------------------------------
def _history() -> list[dict]:
    return list(session.get(_HISTORY_KEY) or [])


def _remember(query_type: str, value: str) -> list[dict]:
    """Push a search term to the front of the history, de-duplicated."""
    entries = [
        entry
        for entry in _history()
        if not (entry.get("type") == query_type and entry.get("value") == value)
    ]
    entries.insert(
        0,
        {
            "type": query_type,
            "value": value,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    entries = entries[:_HISTORY_LIMIT]
    session[_HISTORY_KEY] = entries
    session.modified = True
    return entries


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
@transaction_bp.get("/transactions/search")
@login_required
def search_page():
    return render_template(
        "transaction_search.html",
        history=_history(),
        api_enabled=bool(_api_enabled()),
    )


def _api_enabled() -> bool:
    from flask import current_app

    return bool(current_app.config.get("BLOCKCHAIN_API_ENABLED", True)) and bool(
        current_app.config.get("MEMPOOL_API_BASE")
    )


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@transaction_bp.get("/api/transactions/search")
@login_required
def api_search():
    query = (request.args.get("q") or "").strip()
    try:
        result = transaction_service.search(query)
    except ValueError as exc:
        return api_error(str(exc), status=400, code="invalid_query")

    history = _remember(result["query_type"], result["query"])
    found = result["result"] is not None
    return api_success(result, meta={"history": history, "found": found})


@transaction_bp.get("/api/transactions")
@login_required
def api_list_transactions():
    try:
        page, page_size = parse_pagination(
            request.args.get("page"),
            request.args.get("page_size"),
        )
        dataset_id = request.args.get("dataset_id")
        dataset_id = int(dataset_id) if dataset_id not in (None, "") else None
        items, total = transaction_service.list_transactions(
            page=page,
            page_size=page_size,
            sort=request.args.get("sort", "created_at"),
            direction=request.args.get("direction", "desc"),
            q=request.args.get("q"),
            label=request.args.get("label"),
            risk=request.args.get("risk"),
            source=request.args.get("source"),
            dataset_id=dataset_id,
        )
    except (TypeError, ValueError) as exc:
        return api_error(str(exc), status=400, code="invalid_query")

    meta = pagination_meta(page=page, page_size=page_size, total=total)
    meta.update({
        "sort": request.args.get("sort", "created_at"),
        "direction": request.args.get("direction", "desc"),
        "filters": {
            "q": request.args.get("q"),
            "label": request.args.get("label"),
            "risk": request.args.get("risk"),
            "source": request.args.get("source"),
            "dataset_id": dataset_id,
        },
    })
    return api_success(items, meta=meta)


@transaction_bp.get("/api/transactions/<txid>")
@login_required
def api_transaction(txid: str):
    view = transaction_service.lookup_transaction(txid)
    if view is None:
        return api_error("Transaction not found.", status=404, code="not_found")
    return api_success(view)


@transaction_bp.get("/api/addresses/<address>")
@login_required
def api_address(address: str):
    view = transaction_service.lookup_address(address)
    if view is None:
        return api_error("Address not found.", status=404, code="not_found")
    return api_success(view)


@transaction_bp.post("/api/transactions/search/history/clear")
@login_required
def api_clear_history():
    session.pop(_HISTORY_KEY, None)
    session.modified = True
    return api_success({"history": []})
