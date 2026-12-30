"""Authentication and audit-logging service.

All credential checks, account creation and audit writes funnel through this
module so that the HTTP layer only has to deal with request/response plumbing.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone

from flask import has_request_context, request
from sqlalchemy import func

from app.extensions import db
from app.models import AuditLog, User
from app.models.audit_log import (
    ACTION_LOGIN,
    ACTION_LOGIN_FAILED,
    ACTION_LOGOUT,
    ACTION_USER_CREATED,
    STATUS_FAILURE,
    STATUS_INFO,
    STATUS_SUCCESS,
)
from app.models.user import ROLE_INVESTIGATOR, VALID_ROLES
from app.utils.rate_limit import MutationRateLimiter
from app.utils.validators import is_valid_email, normalise_email

logger = logging.getLogger(__name__)

# A single generic message is returned for *both* unknown-email and
# wrong-password so the endpoint cannot be used to enumerate accounts.
GENERIC_LOGIN_ERROR = "Invalid email or password."

_LOGIN_MAX_FAILURES = 5
_LOGIN_LOCK_SECONDS = 15 * 60
_LOGIN_FAILURES_MAX_KEYS = 10000
_LOGIN_FAILURES: OrderedDict[str, list[float]] = OrderedDict()
_LOGIN_FAILURES_LOCK = threading.Lock()
_LOGIN_IP_LIMITER = MutationRateLimiter(limit=20, window_seconds=_LOGIN_LOCK_SECONDS)


def _login_key(email: str) -> str:
    ip = _client_ip() or "unknown"
    return f"{ip}:{email}"


def _is_login_locked(email: str) -> bool:
    now = time.monotonic()
    key = _login_key(email)
    with _LOGIN_FAILURES_LOCK:
        failures = [
            timestamp
            for timestamp in _LOGIN_FAILURES.get(key, [])
            if now - timestamp < _LOGIN_LOCK_SECONDS
        ]
        if failures:
            _LOGIN_FAILURES[key] = failures
            _LOGIN_FAILURES.move_to_end(key)
        else:
            _LOGIN_FAILURES.pop(key, None)
        return len(failures) >= _LOGIN_MAX_FAILURES


def _record_login_failure(email: str) -> None:
    now = time.monotonic()
    key = _login_key(email)
    with _LOGIN_FAILURES_LOCK:
        failures = [
            timestamp
            for timestamp in _LOGIN_FAILURES.get(key, [])
            if now - timestamp < _LOGIN_LOCK_SECONDS
        ]
        failures.append(now)
        _LOGIN_FAILURES[key] = failures
        _LOGIN_FAILURES.move_to_end(key)
        while len(_LOGIN_FAILURES) > _LOGIN_FAILURES_MAX_KEYS:
            _LOGIN_FAILURES.popitem(last=False)


def _clear_login_failure(email: str) -> None:
    key = _login_key(email)
    with _LOGIN_FAILURES_LOCK:
        _LOGIN_FAILURES.pop(key, None)


def clear_login_failures() -> None:
    """Clear in-process login throttle state (used by tests and maintenance)."""
    with _LOGIN_FAILURES_LOCK:
        _LOGIN_FAILURES.clear()
    _LOGIN_IP_LIMITER.clear()


def _client_ip() -> str | None:
    """Return the client IP after any explicitly trusted ProxyFix processing."""
    if not has_request_context():
        return None
    return request.remote_addr or None


def _user_agent() -> str | None:
    if not has_request_context():
        return None
    agent = request.headers.get("User-Agent", "")
    return agent[:255] or None


def record_audit(
    action: str,
    status: str = STATUS_INFO,
    user: User | None = None,
    target: str | None = None,
    details: str | None = None,
) -> AuditLog:
    """Persist an audit entry.

    Audit writes must never break the user-facing request, so failures are
    logged and swallowed rather than propagated.
    """
    entry = AuditLog(
        user_id=user.id if user and user.id else None,
        action=action,
        status=status,
        target=target,
        ip_address=_client_ip(),
        user_agent=_user_agent(),
        details=details,
    )
    try:
        db.session.add(entry)
        db.session.commit()
    except Exception:  # pragma: no cover - defensive
        db.session.rollback()
        logger.exception("Failed to write audit log entry for action=%s", action)
    return entry


# ---------------------------------------------------------------------------
# User lookup / creation
# ---------------------------------------------------------------------------
def get_user_by_email(email: str | None) -> User | None:
    normalised = normalise_email(email)
    if not normalised:
        return None
    return db.session.execute(
        db.select(User).where(func.lower(User.email) == normalised)
    ).scalar_one_or_none()


def get_user_by_id(user_id) -> User | None:
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


def count_users() -> int:
    return db.session.execute(db.select(func.count(User.id))).scalar_one()


def create_user(
    email: str,
    password: str,
    full_name: str,
    role: str = ROLE_INVESTIGATOR,
    *,
    commit: bool = True,
    audit: bool = True,
) -> User:
    """Create a user after validating the input.

    Raises :class:`ValueError` with a human-readable message on invalid input so
    both the CLI and any future admin UI can surface it directly.
    """
    email = normalise_email(email)
    full_name = (full_name or "").strip()
    role = (role or ROLE_INVESTIGATOR).strip().lower()

    if not is_valid_email(email):
        raise ValueError("A valid email address is required.")
    if not full_name:
        raise ValueError("Full name is required.")
    if role not in VALID_ROLES:
        raise ValueError(f"Role must be one of: {', '.join(sorted(VALID_ROLES))}.")
    if get_user_by_email(email) is not None:
        raise ValueError("An account with that email already exists.")

    user = User(email=email, full_name=full_name, role=role)
    user.set_password(password)  # raises ValueError when too short
    db.session.add(user)

    if commit:
        db.session.commit()
    if audit:
        record_audit(
            ACTION_USER_CREATED,
            STATUS_SUCCESS,
            user=user,
            target=email,
            details=f"role={role}",
        )
    return user


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def authenticate(email: str | None, password: str | None) -> tuple[User | None, str | None]:
    """Verify credentials.

    Returns ``(user, None)`` on success or ``(None, error_message)`` on failure.
    Every failure path is written to the audit log.
    """
    email = normalise_email(email)

    ip = _client_ip() or "unknown"
    if not _LOGIN_IP_LIMITER.allow(ip):
        record_audit(
            ACTION_LOGIN_FAILED,
            STATUS_FAILURE,
            target=email or None,
            details="Login temporarily locked after repeated attempts from this client.",
        )
        return None, "Too many login attempts. Please try again later."

    if email and _is_login_locked(email):
        record_audit(
            ACTION_LOGIN_FAILED,
            STATUS_FAILURE,
            target=email,
            details="Login temporarily locked after repeated failures.",
        )
        return None, "Too many login attempts. Try again later."

    if not email or not password:
        record_audit(
            ACTION_LOGIN_FAILED,
            STATUS_FAILURE,
            target=email or None,
            details="Missing email or password.",
        )
        return None, GENERIC_LOGIN_ERROR

    user = get_user_by_email(email)

    if user is None or not user.check_password(password):
        _record_login_failure(email)
        record_audit(
            ACTION_LOGIN_FAILED,
            STATUS_FAILURE,
            target=email,
            details="Invalid credentials.",
        )
        return None, GENERIC_LOGIN_ERROR

    if not user.is_active:
        record_audit(
            ACTION_LOGIN_FAILED,
            STATUS_FAILURE,
            user=user,
            target=email,
            details="Account is disabled.",
        )
        return None, "This account has been disabled. Contact an administrator."

    _clear_login_failure(email)

    return user, None


def mark_login(user: User) -> None:
    """Stamp the successful login and record it in the audit trail."""
    user.last_login_at = datetime.now(timezone.utc)
    try:
        db.session.commit()
    except Exception:  # pragma: no cover - defensive
        db.session.rollback()
        logger.exception("Failed to update last_login_at for user %s", user.id)
    record_audit(ACTION_LOGIN, STATUS_SUCCESS, user=user, target=user.email)


def record_logout(user: User | None) -> None:
    if user is None or not getattr(user, "is_authenticated", False):
        return
    record_audit(ACTION_LOGOUT, STATUS_INFO, user=user, target=user.email)
