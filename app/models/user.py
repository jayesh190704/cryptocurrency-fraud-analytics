"""Investigator / analyst account model."""

from __future__ import annotations

from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from app.extensions import db
from app.models.base import TimestampMixin

ROLE_ADMIN = "admin"
ROLE_INVESTIGATOR = "investigator"
VALID_ROLES = {ROLE_ADMIN, ROLE_INVESTIGATOR}

MIN_PASSWORD_LENGTH = 8


class User(UserMixin, TimestampMixin, db.Model):
    """An authenticated platform user (investigator or administrator).

    ``UserMixin`` supplies the Flask-Login contract (``get_id``, ``is_active``,
    ``is_authenticated`` ...).  The ``is_active`` column below intentionally
    overrides the mixin property so an administrator can disable an account.
    """

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(150), nullable=False)
    role = db.Column(db.String(30), nullable=False, default=ROLE_INVESTIGATOR)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    last_login_at = db.Column(db.DateTime(timezone=True), nullable=True)

    # --- Password handling -------------------------------------------------
    def set_password(self, password: str) -> None:
        """Hash and store ``password`` (never store plaintext)."""
        if not password or len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError(
                f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
            )
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        """Return ``True`` when ``password`` matches the stored hash."""
        if not password or not self.password_hash:
            return False
        return check_password_hash(self.password_hash, password)

    # --- Convenience -------------------------------------------------------
    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN

    @property
    def display_name(self) -> str:
        return self.full_name or self.email

    @property
    def initials(self) -> str:
        parts = [p for p in (self.full_name or self.email).split() if p]
        if not parts:
            return "?"
        if len(parts) == 1:
            return parts[0][:2].upper()
        return (parts[0][0] + parts[-1][0]).upper()

    def serialize(self) -> dict:
        """JSON-safe representation (never exposes the password hash)."""
        return {
            "id": self.id,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "is_active": self.is_active,
            "last_login_at": self.last_login_at.isoformat() if isinstance(
                self.last_login_at, datetime
            ) else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<User {self.id} {self.email!r} role={self.role}>"
