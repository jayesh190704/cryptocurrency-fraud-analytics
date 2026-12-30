"""Unit and integration tests for authentication, auditing and validation.

These assert real behaviour (session state, database rows, HTTP semantics)
rather than merely checking for a 200 response.
"""

from __future__ import annotations

from app.extensions import db
from app.models import AuditLog, User
from app.models.audit_log import (
    ACTION_LOGIN,
    ACTION_LOGIN_FAILED,
    ACTION_LOGOUT,
    ACTION_USER_CREATED,
)
from app.services import auth_service
from app.utils import validators

from tests.conftest import TEST_EMAIL, TEST_PASSWORD


# ---------------------------------------------------------------------------
# Password handling
# ---------------------------------------------------------------------------
def test_password_is_hashed_not_stored_in_plaintext(app, user):
    assert user.password_hash != TEST_PASSWORD
    assert TEST_PASSWORD not in user.password_hash
    assert user.check_password(TEST_PASSWORD) is True
    assert user.check_password("wrong-password") is False


def test_short_password_is_rejected(app):
    with app.app_context():
        try:
            auth_service.create_user("short@example.org", "abc", "Short Pass")
        except ValueError as exc:
            assert "8" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("Expected a ValueError for a short password")
        assert auth_service.get_user_by_email("short@example.org") is None


def test_duplicate_email_is_rejected(app, user):
    with app.app_context():
        try:
            auth_service.create_user(TEST_EMAIL, "Another#2026", "Duplicate")
        except ValueError as exc:
            assert "already exists" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("Expected a ValueError for a duplicate email")


def test_invalid_email_and_role_are_rejected(app):
    with app.app_context():
        for email, role in [("not-an-email", "investigator"), ("ok@example.org", "superuser")]:
            try:
                auth_service.create_user(email, "Valid#2026", "Someone", role=role)
            except ValueError:
                continue
            raise AssertionError(f"Expected validation failure for {email}/{role}")


def test_email_lookup_is_case_insensitive(app, user):
    with app.app_context():
        assert auth_service.get_user_by_email(TEST_EMAIL.upper()) is not None


# ---------------------------------------------------------------------------
# Authentication flow (HTML)
# ---------------------------------------------------------------------------
def test_login_page_renders(client):
    response = client.get("/login")
    assert response.status_code == 200
    assert b"Investigator Login" in response.data


def test_inline_scripts_use_nonce_csp_without_unsafe_inline(client):
    response = client.get("/login")
    policy = response.headers["Content-Security-Policy"]
    assert "script-src 'self' 'nonce-" in policy
    assert "unsafe-inline" not in policy.split("script-src", 1)[1].split(";", 1)[0]
    assert b"nonce=" in response.data


def test_client_ip_ignores_untrusted_forwarded_header(app):
    with app.test_request_context(
        "/",
        headers={"X-Forwarded-For": "203.0.113.99"},
        environ_base={"REMOTE_ADDR": "127.0.0.1"},
    ):
        assert auth_service._client_ip() == "127.0.0.1"


def test_login_success_sets_session_and_redirects(client, user):
    response = client.post(
        "/login", data={"email": TEST_EMAIL, "password": TEST_PASSWORD}
    )
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/")

    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert b"Investigators" in dashboard.data or b"Audit" in dashboard.data


def test_remember_me_cookie_uses_secure_attributes(app, client, user):
    app.config.update(
        REMEMBER_COOKIE_SECURE=True,
        REMEMBER_COOKIE_HTTPONLY=True,
        REMEMBER_COOKIE_SAMESITE="Lax",
    )
    response = client.post(
        "/login",
        data={"email": TEST_EMAIL, "password": TEST_PASSWORD, "remember": "1"},
    )

    cookie = next(
        value
        for value in response.headers.getlist("Set-Cookie")
        if value.startswith("remember_token=")
    )
    assert "Secure" in cookie
    assert "HttpOnly" in cookie
    assert "SameSite=Lax" in cookie


def test_login_failure_returns_401_and_no_session(client, user):
    response = client.post("/login", data={"email": TEST_EMAIL, "password": "nope"})
    assert response.status_code == 401
    assert b"Invalid email or password" in response.data
    # Still unauthenticated -> protected route redirects.
    assert client.get("/dashboard").status_code == 302


def test_login_is_locked_after_repeated_failures(client, user):
    for _ in range(5):
        response = client.post(
            "/login",
            data={"email": TEST_EMAIL, "password": "wrong-password"},
        )
        assert response.status_code == 401

    locked = client.post(
        "/login",
        data={"email": TEST_EMAIL, "password": TEST_PASSWORD},
    )
    assert locked.status_code == 401
    assert b"Too many login attempts" in locked.data


def test_login_does_not_disclose_which_field_was_wrong(client, user):
    unknown = client.post("/login", data={"email": "ghost@example.org", "password": "whatever"})
    wrong_pw = client.post("/login", data={"email": TEST_EMAIL, "password": "whatever"})
    assert unknown.status_code == wrong_pw.status_code == 401


def test_disabled_account_cannot_login(client, app, user):
    with app.app_context():
        account = auth_service.get_user_by_email(TEST_EMAIL)
        account.is_active = False
        db.session.commit()

    response = client.post("/login", data={"email": TEST_EMAIL, "password": TEST_PASSWORD})
    assert response.status_code == 401
    assert b"disabled" in response.data.lower()


def test_protected_route_redirects_anonymous_user(client):
    response = client.get("/dashboard")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_logout_clears_session(auth_client):
    assert auth_client.get("/dashboard").status_code == 200
    response = auth_client.post("/logout")
    assert response.status_code == 302
    assert auth_client.get("/dashboard").status_code == 302


def test_next_redirect_is_restricted_to_local_paths(client, user):
    response = client.post(
        "/login?next=https://evil.example/phish",
        data={"email": TEST_EMAIL, "password": TEST_PASSWORD},
    )
    assert response.status_code == 302
    assert "evil.example" not in response.headers["Location"]


def test_next_redirect_honours_local_path(client, user):
    response = client.post(
        "/login?next=/dashboard",
        data={"email": TEST_EMAIL, "password": TEST_PASSWORD},
    )
    assert response.headers["Location"] == "/dashboard"


# ---------------------------------------------------------------------------
# Authentication flow (JSON API)
# ---------------------------------------------------------------------------
def test_api_login_and_me(client, user):
    response = client.post(
        "/api/auth/login", json={"email": TEST_EMAIL, "password": TEST_PASSWORD}
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True
    assert body["data"]["user"]["email"] == TEST_EMAIL
    assert "password" not in response.get_data(as_text=True)

    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.get_json()["data"]["user"]["email"] == TEST_EMAIL


def test_api_login_failure_uses_error_envelope(client, user):
    response = client.post(
        "/api/auth/login", json={"email": TEST_EMAIL, "password": "wrong"}
    )
    assert response.status_code == 401
    body = response.get_json()
    assert body["success"] is False
    assert body["error"]["code"] == "invalid_credentials"


def test_api_me_requires_authentication(client):
    response = client.get("/api/auth/me")
    assert response.status_code == 401
    body = response.get_json()
    assert body["success"] is False
    assert body["error"]["code"] == "not_authenticated"


def test_api_404_returns_json_envelope(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.get_json()["success"] is False


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------
def test_successful_login_is_audited(app, client, user):
    client.post("/login", data={"email": TEST_EMAIL, "password": TEST_PASSWORD})
    with app.app_context():
        entries = db.session.execute(
            db.select(AuditLog).where(AuditLog.action == ACTION_LOGIN)
        ).scalars().all()
        assert len(entries) == 1
        assert entries[0].user_id == user.id
        assert entries[0].status == "success"


def test_failed_login_is_audited(app, client, user):
    client.post("/login", data={"email": TEST_EMAIL, "password": "bad-password"})
    with app.app_context():
        entries = db.session.execute(
            db.select(AuditLog).where(AuditLog.action == ACTION_LOGIN_FAILED)
        ).scalars().all()
        assert len(entries) == 1
        assert entries[0].status == "failure"
        assert entries[0].user_id is None  # unverified identity is not attributed


def test_logout_is_audited(app, auth_client, user):
    auth_client.post("/logout")
    with app.app_context():
        entries = db.session.execute(
            db.select(AuditLog).where(AuditLog.action == ACTION_LOGOUT)
        ).scalars().all()
        assert len(entries) == 1


def test_user_creation_is_audited_by_service(app):
    with app.app_context():
        auth_service.create_user("audited@example.org", "Audited#2026", "Audited User")
        entries = db.session.execute(
            db.select(AuditLog).where(AuditLog.action == ACTION_USER_CREATED)
        ).scalars().all()
        assert len(entries) == 1


def test_last_login_timestamp_is_recorded(app, client, user):
    assert user.last_login_at is None
    client.post("/login", data={"email": TEST_EMAIL, "password": TEST_PASSWORD})
    with app.app_context():
        refreshed = db.session.get(User, user.id)
        assert refreshed.last_login_at is not None


# ---------------------------------------------------------------------------
# CSRF protection
# ---------------------------------------------------------------------------
def test_csrf_protection_rejects_post_without_token(app, client, user):
    app.config["WTF_CSRF_ENABLED"] = True
    response = client.post("/login", data={"email": TEST_EMAIL, "password": TEST_PASSWORD})
    assert response.status_code == 400


def test_csrf_protection_allows_post_with_token(app, client, user):
    app.config["WTF_CSRF_ENABLED"] = True
    page = client.get("/login")
    assert page.status_code == 200

    import re

    match = re.search(r'name="csrf_token" value="([^"]+)"', page.get_data(as_text=True))
    assert match, "CSRF token missing from the login page"

    response = client.post(
        "/login",
        data={"email": TEST_EMAIL, "password": TEST_PASSWORD, "csrf_token": match.group(1)},
    )
    assert response.status_code == 302


# ---------------------------------------------------------------------------
# Dashboard data integrity
# ---------------------------------------------------------------------------
def test_dashboard_stats_are_derived_from_the_database(auth_client, app, user):
    response = auth_client.get("/api/dashboard/stats")
    assert response.status_code == 200
    system = response.get_json()["data"]["system"]
    assert system["registered_users"] == 1
    assert system["audit_events"] >= 1  # the login above was audited
    # Investigation analytics must honestly report as unavailable, not zero-valued.
    assert response.get_json()["data"]["investigations"]["available"] is False


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------
def test_email_validator():
    assert validators.is_valid_email("a@b.co")
    assert not validators.is_valid_email("a@b")
    assert not validators.is_valid_email("no-at-sign")
    assert not validators.is_valid_email(None)


def test_txid_validator():
    assert validators.is_valid_txid("a" * 64)
    assert not validators.is_valid_txid("a" * 63)
    assert not validators.is_valid_txid("z" * 64)


def test_bitcoin_address_validator():
    assert validators.is_valid_bitcoin_address("1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2")
    assert validators.is_valid_bitcoin_address("bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq")
    assert not validators.is_valid_bitcoin_address("not-an-address")
    assert not validators.is_valid_bitcoin_address("1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN3")
    assert not validators.is_valid_bitcoin_address(None)
