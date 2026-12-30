"""Reusable route authorization helpers."""

from __future__ import annotations

import functools

from flask_login import current_user

from app.utils.responses import api_error


def admin_required(view):
    """Allow only authenticated administrators through a JSON route."""

    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated:
            return api_error(
                "Authentication required.",
                status=401,
                code="not_authenticated",
            )
        if not current_user.is_admin:
            return api_error(
                "Administrator privileges required.",
                status=403,
                code="forbidden",
            )
        return view(*args, **kwargs)

    return wrapper
