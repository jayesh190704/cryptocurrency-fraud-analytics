"""Centralised error handling.

HTML requests receive a themed error page; ``/api/*`` requests receive the
standard JSON error envelope.  No stack trace or internal detail is ever sent to
the client.
"""

from __future__ import annotations

import logging

from flask import Flask, render_template, request
from werkzeug.exceptions import HTTPException

from app.utils.responses import api_error

logger = logging.getLogger(__name__)

# Human-readable labels for the status codes we handle explicitly.
_MESSAGES = {
    400: ("Bad request", "The request could not be processed."),
    401: ("Not authenticated", "Please sign in to continue."),
    403: ("Forbidden", "You do not have permission to perform this action."),
    404: ("Page not found", "The page or resource you requested does not exist."),
    405: ("Method not allowed", "That action is not allowed on this resource."),
    413: ("File too large", "The uploaded file exceeds the allowed size."),
    429: ("Too many requests", "Please slow down and try again shortly."),
    500: ("Server error", "Something went wrong on our side."),
}

# Machine-readable codes for the JSON envelope.
_CODES = {
    400: "bad_request",
    401: "not_authenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    429: "rate_limited",
    500: "internal_error",
}


def _wants_json() -> bool:
    return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"


def register_error_handlers(app: Flask) -> None:
    """Attach handlers for HTTP and unexpected errors."""

    @app.errorhandler(HTTPException)
    def handle_http_exception(error: HTTPException):
        title, message = _MESSAGES.get(
            error.code or 500, (error.name, error.description or "Request failed.")
        )
        if _wants_json():
            return api_error(message, status=error.code or 500, code=_CODES.get(error.code or 500, "error"))
        return render_template("errors/error.html", status=error.code, title=title, message=message), error.code

    @app.errorhandler(Exception)
    def handle_unexpected_exception(error: Exception):
        # Log the full traceback server-side; return a safe message to the user.
        logger.exception("Unhandled exception while processing %s %s", request.method, request.path)
        if _wants_json():
            return api_error("An unexpected error occurred.", status=500, code="internal_error")
        return (
            render_template(
                "errors/error.html",
                status=500,
                title="Server error",
                message="Something went wrong while processing your request.",
            ),
            500,
        )
