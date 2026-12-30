"""Application configuration classes.

Runtime and test databases use MySQL through PyMySQL. See ``.env.example`` for
the supported connection settings.
"""

from __future__ import annotations

import os
import secrets
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL, make_url

# Project root = directory that contains the ``app`` package.
BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCE_DIR = BASE_DIR / "instance"

# Load a local .env file if present.  Real environment variables always win.
load_dotenv(BASE_DIR / ".env")


def _normalise_database_url(url: str) -> str:
    """Normalize MySQL shorthand and reject non-MySQL database backends."""
    if url.startswith("mysql://"):
        return url.replace("mysql://", "mysql+pymysql://", 1)
    if url.startswith("mysql2://"):
        return url.replace("mysql2://", "mysql+pymysql://", 1)
    try:
        drivername = make_url(url).drivername
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Only MySQL databases using PyMySQL are supported.") from exc
    if drivername != "mysql+pymysql":
        raise RuntimeError("Only MySQL databases using PyMySQL are supported.")
    return url


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set in the environment.")
    return value


def _build_engine_options(database_url: str) -> dict:
    _normalise_database_url(database_url)
    return {
        "pool_pre_ping": True,
        "pool_size": _env_int("DB_POOL_SIZE", 10),
        "max_overflow": _env_int("DB_MAX_OVERFLOW", 20, minimum=0),
        "pool_recycle": _env_int("DB_POOL_RECYCLE", 1800),
        "pool_timeout": _env_int("DB_POOL_TIMEOUT", 30),
    }


def _default_mysql_uri() -> str:
    """Build the default MySQL URI from the local database settings."""
    return URL.create(
        drivername="mysql+pymysql",
        username=_required_env("MYSQL_APP_USER"),
        password=_required_env("MYSQL_APP_PASSWORD"),
        host=_required_env("MYSQL_HOST"),
        port=_env_int("MYSQL_PORT", 3306),
        database=_required_env("MYSQL_DATABASE"),
    ).render_as_string(hide_password=False)


def _default_mysql_test_uri() -> str:
    """Build the dedicated test-database URL without falling back to SQLite."""
    test_url = os.environ.get("MYSQL_TEST_DATABASE_URL")
    if test_url:
        return _normalise_database_url(test_url)
    return URL.create(
        drivername="mysql+pymysql",
        username=_required_env("MYSQL_APP_USER"),
        password=_required_env("MYSQL_APP_PASSWORD"),
        host=_required_env("MYSQL_HOST"),
        port=_env_int("MYSQL_PORT", 3306),
        database=os.environ.get("MYSQL_TEST_DATABASE", "crypto_fraud_test"),
    ).render_as_string(hide_password=False)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class BaseConfig:
    """Configuration shared by every environment."""

    # --- Core ---
    SECRET_KEY = os.environ.get("SECRET_KEY")
    ENVIRONMENT = os.environ.get("FLASK_ENV", "development")
    DEBUG = False
    TESTING = False

    # --- Database ---
    SQLALCHEMY_DATABASE_URI = _normalise_database_url(
        os.environ.get("DATABASE_URL") or _default_mysql_uri()
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = _build_engine_options(SQLALCHEMY_DATABASE_URI)

    # --- Sessions / cookies ---
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_SECURE = _env_bool("REMEMBER_COOKIE_SECURE", False)
    PERMANENT_SESSION_LIFETIME = timedelta(hours=int(os.environ.get("SESSION_HOURS", "8")))

    # --- CSRF protection (Flask-WTF) ---
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = None  # tie the token lifetime to the session

    # --- Uploads ---
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_MB", "512")) * 1024 * 1024
    # Matches the extensions the dataset adapters can actually read.  Compressed
    # archives are not auto-extracted, so they are rejected rather than accepted
    # and then silently ignored.
    ALLOWED_DATASET_EXTENSIONS = {".csv", ".txt", ".tsv"}

    # --- External blockchain API ---
    MEMPOOL_API_BASE = os.environ.get("MEMPOOL_API_BASE", "https://mempool.space/api")
    BLOCKCHAIN_API_TIMEOUT = int(os.environ.get("BLOCKCHAIN_API_TIMEOUT", "10"))
    BLOCKCHAIN_API_MAX_RETRIES = int(os.environ.get("BLOCKCHAIN_API_MAX_RETRIES", "3"))
    # Live lookups can be switched off entirely (offline labs, exams, CI).
    BLOCKCHAIN_API_ENABLED = _env_bool("BLOCKCHAIN_API_ENABLED", True)
    # Seconds to cache identical upstream responses; stays inside API rate limits.
    BLOCKCHAIN_API_CACHE_TTL = int(os.environ.get("BLOCKCHAIN_API_CACHE_TTL", "60"))

    # --- Machine learning artifacts ---
    TRAINED_MODELS_DIR = os.environ.get("TRAINED_MODELS_DIR", str(BASE_DIR / "trained_models"))
    DATASETS_DIR = os.environ.get("DATASETS_DIR", str(BASE_DIR / "datasets"))

    # --- Generated reports ---
    # Kept outside ``static/`` so a report is only reachable through the
    # authenticated download endpoint, never as a public file.
    REPORTS_DIR = os.environ.get("REPORTS_DIR", str(INSTANCE_DIR / "reports"))

    # --- Logging ---
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

    # --- API mutation rate limiting (in-process, bounded) ---
    API_MUTATION_LIMIT = _env_int("API_MUTATION_LIMIT", 60)
    API_MUTATION_WINDOW_SECONDS = _env_int("API_MUTATION_WINDOW_SECONDS", 60)
    TRUSTED_PROXY_HOPS = _env_int("TRUSTED_PROXY_HOPS", 0, minimum=0)

    @classmethod
    def validate(cls) -> None:
        if not cls.SECRET_KEY or len(cls.SECRET_KEY) < 32:
            raise RuntimeError(
                "Set SECRET_KEY to a random value of at least 32 characters."
            )


class DevelopmentConfig(BaseConfig):
    DEBUG = True
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "DEBUG")


class TestingConfig(BaseConfig):
    TESTING = True
    DEBUG = False
    # Tests use a dedicated MySQL schema, never the developer database.
    SQLALCHEMY_DATABASE_URI = _default_mysql_test_uri()
    SQLALCHEMY_ENGINE_OPTIONS = _build_engine_options(SQLALCHEMY_DATABASE_URI)
    # CSRF is exercised by a dedicated test that re-enables it explicitly.
    WTF_CSRF_ENABLED = False
    SECRET_KEY = secrets.token_urlsafe(32)
    LOG_LEVEL = "WARNING"
    # Tests must never touch the network; live lookups are enabled explicitly
    # (with an injected fake HTTP session) by the tests that need them.
    BLOCKCHAIN_API_ENABLED = False

    @classmethod
    def validate(cls) -> None:
        super().validate()
        test_database = make_url(cls.SQLALCHEMY_DATABASE_URI).database
        app_database = make_url(BaseConfig.SQLALCHEMY_DATABASE_URI).database
        if test_database == app_database:
            raise RuntimeError(
                "The MySQL test database must be separate from the application database."
            )
        if not test_database or not test_database.endswith("_test"):
            raise RuntimeError(
                "The MySQL test database name must end with '_test'."
            )


class ProductionConfig(BaseConfig):
    DEBUG = False
    SESSION_COOKIE_SECURE = True
    REMEMBER_COOKIE_SECURE = True

    @classmethod
    def validate(cls) -> None:
        super().validate()
        database_url = cls.SQLALCHEMY_DATABASE_URI
        if not database_url.startswith("mysql+pymysql://"):
            raise RuntimeError(
                "Production startup requires MySQL. Set DATABASE_URL to "
                "mysql+pymysql://... with a dedicated application account."
            )


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(config_name: str | None = None):
    """Return the configuration class for ``config_name``.

    Falls back to ``FLASK_ENV`` and finally to ``development``.
    """
    name = config_name or os.environ.get("FLASK_ENV", "development")
    return CONFIG_MAP.get(name.lower(), DevelopmentConfig)
