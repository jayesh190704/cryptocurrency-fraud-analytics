"""Authentication routes: HTML login/logout plus the JSON auth API.

Both flavours delegate to :mod:`app.services.auth_service`, so there is a single
implementation of the authentication rules.
"""

from __future__ import annotations

import logging

from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required, login_user, logout_user

from app.services import auth_service
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

auth_bp = Blueprint("auth", __name__)


def _safe_next_url(candidate: str | None) -> str | None:
    """Only follow ``next`` targets inside this application.

    Prevents the classic open-redirect where ``?next=https://evil.example``
    would bounce a freshly authenticated investigator off-site.
    """
    if not candidate:
        return None
    if candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    return None


# ---------------------------------------------------------------------------
# HTML views
# ---------------------------------------------------------------------------
@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    if request.method == "POST":
        email = request.form.get("email", "")
        password = request.form.get("password", "")

        user, error = auth_service.authenticate(email, password)
        if user is None:
            flash(error or auth_service.GENERIC_LOGIN_ERROR, "error")
            return render_template("login.html", email=email), 401

        login_user(user, remember=bool(request.form.get("remember")))
        auth_service.mark_login(user)
        logger.info("User %s signed in", user.email)

        target = _safe_next_url(request.args.get("next") or request.form.get("next"))
        return redirect(target or url_for("dashboard.index"))

    return render_template("login.html", email="")


@auth_bp.post("/logout")
@login_required
def logout():
    auth_service.record_logout(current_user)
    logout_user()
    flash("You have been signed out.", "success")
    return redirect(url_for("auth.login"))


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@auth_bp.post("/api/auth/login")
def api_login():
    payload = request.get_json(silent=True) or request.form
    user, error = auth_service.authenticate(payload.get("email"), payload.get("password"))

    if user is None:
        return api_error(error or auth_service.GENERIC_LOGIN_ERROR, status=401, code="invalid_credentials")

    login_user(user)
    auth_service.mark_login(user)
    return api_success({"user": user.serialize()})


@auth_bp.post("/api/auth/logout")
@login_required
def api_logout():
    auth_service.record_logout(current_user)
    logout_user()
    return api_success({"message": "Signed out."})


@auth_bp.get("/api/auth/me")
@login_required
def api_me():
    return api_success({"user": current_user.serialize()})
