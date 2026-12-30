"""Standardised REST response envelope.

Every JSON endpoint returns the same shape so the front-end can handle success
and failure with one code path::

    {"success": true,  "data": {...},  "meta": {...}}
    {"success": false, "error": {"code": "...", "message": "...", "details": {...}}}

HTTP status codes carry the semantics; the body carries the detail.
"""

from __future__ import annotations

from typing import Any

from flask import jsonify


def api_success(data: Any = None, status: int = 200, meta: dict | None = None):
    """Return a successful JSON response."""
    payload: dict[str, Any] = {"success": True, "data": data}
    if meta is not None:
        payload["meta"] = meta
    return jsonify(payload), status


def api_error(
    message: str,
    status: int = 400,
    code: str = "bad_request",
    details: Any = None,
):
    """Return a failed JSON response with a machine-readable ``code``."""
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return jsonify({"success": False, "error": error}), status
