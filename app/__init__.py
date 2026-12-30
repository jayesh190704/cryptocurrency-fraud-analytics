"""Application factory.

``create_app`` is the single entry point used by the development server, the
Gunicorn worker, the test-suite and the Flask CLI.  Keeping bootstrap in one
place guarantees every environment behaves identically.
"""

from __future__ import annotations

import logging
import os
import secrets
from logging.config import dictConfig
from pathlib import Path

from flask import Flask, g
from werkzeug.middleware.proxy_fix import ProxyFix

from app.config import INSTANCE_DIR, get_config
from app.errors import register_error_handlers
from app.extensions import csrf, db, login_manager, migrate
from app.utils.responses import api_error
from app.utils.rate_limit import MutationRateLimiter

# Sidebar navigation.  Entries are enabled as the corresponding phase lands, so
# the UI never presents a link that leads nowhere.
NAV_ITEMS = [
    {"key": "dashboard", "label": "Dashboard", "icon": "i-dashboard", "endpoint": "dashboard.index", "enabled": True},
    {"key": "search", "label": "Transaction Search", "icon": "i-search", "endpoint": "transactions.search_page", "enabled": True},
    {"key": "graph", "label": "Graph Visualization", "icon": "i-graph", "endpoint": "graph.visualization_page", "enabled": True},
    {"key": "tracing", "label": "Fraud Chain Tracing", "icon": "i-tracing", "endpoint": "trace.tracing_page", "enabled": True},
    {"key": "detection", "label": "Fraud Detection", "icon": "i-shield", "endpoint": "fraud.detection_page", "enabled": True},
    {"key": "investigations", "label": "Investigations", "icon": "i-folder", "endpoint": "investigations.index", "enabled": True},
    {"key": "models", "label": "Model Evaluation", "icon": "i-chart", "endpoint": "models.evaluation_page", "enabled": True},
    {"key": "reports", "label": "Reports", "icon": "i-report", "endpoint": "reports.index", "enabled": True},
]


def configure_logging(app: Flask) -> None:
    """Configure structured, level-controlled logging."""
    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "standard",
                    "level": app.config["LOG_LEVEL"],
                }
            },
            "root": {"handlers": ["console"], "level": app.config["LOG_LEVEL"]},
        }
    )
    app.logger.setLevel(app.config["LOG_LEVEL"])


def register_blueprints(app: Flask) -> None:
    """Import and attach every blueprint."""
    from app.routes.auth_routes import auth_bp
    from app.routes.dashboard_routes import dashboard_bp
    from app.routes.dataset_routes import dataset_bp
    from app.routes.fraud_routes import fraud_bp
    from app.routes.graph_routes import graph_bp
    from app.routes.investigation_routes import investigation_bp
    from app.routes.model_routes import model_bp
    from app.routes.report_routes import report_bp
    from app.routes.trace_routes import trace_bp
    from app.routes.transaction_routes import transaction_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(dataset_bp)
    app.register_blueprint(transaction_bp)
    app.register_blueprint(graph_bp)
    app.register_blueprint(trace_bp)
    app.register_blueprint(fraud_bp)
    app.register_blueprint(investigation_bp)
    app.register_blueprint(model_bp)
    app.register_blueprint(report_bp)


def register_security_headers(app: Flask) -> None:
    """Attach conservative security headers to every response."""

    @app.after_request
    def _set_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
        if app.config.get("ENVIRONMENT") == "production":
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        nonce = getattr(g, "csp_nonce", "")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "img-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; "
            f"script-src 'self' 'nonce-{nonce}'; "
            "connect-src 'self'; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "frame-ancestors 'self'",
        )
        return response


def register_context(app: Flask) -> None:
    """Expose shared template context (navigation, identity, CSRF token)."""

    @app.context_processor
    def _inject_globals():
        return {"nav_items": NAV_ITEMS, "csp_nonce": getattr(g, "csp_nonce", "")}


def create_app(config_name: str | None = None) -> Flask:
    """Build and return a fully configured Flask application."""
    # Make sure the instance folder exists before the database engine opens.
    Path(INSTANCE_DIR).mkdir(parents=True, exist_ok=True)

    app = Flask(__name__, instance_path=str(INSTANCE_DIR), instance_relative_config=False)
    app.config.from_object(get_config(config_name))

    @app.before_request
    def _create_csp_nonce():
        g.csp_nonce = secrets.token_urlsafe(18)

    resolved_name = (config_name or os.environ.get("FLASK_ENV", "development")).lower()
    config_class = get_config(resolved_name)
    config_class.validate()

    trusted_proxy_hops = app.config["TRUSTED_PROXY_HOPS"]
    if trusted_proxy_hops:
        app.wsgi_app = ProxyFix(
            app.wsgi_app,
            x_for=trusted_proxy_hops,
            x_proto=0,
            x_host=0,
            x_port=0,
            x_prefix=0,
        )

    configure_logging(app)

    mutation_limiter = MutationRateLimiter(
        app.config["API_MUTATION_LIMIT"],
        app.config["API_MUTATION_WINDOW_SECONDS"],
    )

    @app.before_request
    def _rate_limit_mutations():
        from flask import request

        if not request.path.startswith("/api/"):
            return None
        if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
            return None
        if not app.config.get("TESTING"):
            remote = request.remote_addr or "unknown"
            key = f"{remote}:{request.endpoint or 'unmatched'}"
            if not mutation_limiter.allow(key):
                return api_error(
                    "Too many requests. Retry later.",
                    status=429,
                    code="rate_limited",
                )
        return None

    # --- Extensions ---
    db.init_app(app)
    migrate.init_app(app, db)
    csrf.init_app(app)
    login_manager.init_app(app)

    # Import models so Flask-Migrate can see them on the metadata.
    from app import models  # noqa: F401  (registration side-effect)

    @login_manager.user_loader
    def load_user(user_id: str):
        from app.services import auth_service

        return auth_service.get_user_by_id(user_id)

    @login_manager.unauthorized_handler
    def unauthorized():
        """JSON for API callers, redirect to the login page for browsers."""
        from flask import request, redirect, url_for

        if request.path.startswith("/api/"):
            return api_error("Authentication required.", status=401, code="not_authenticated")
        return redirect(url_for("auth.login", next=request.full_path))

    # --- Wiring ---
    register_blueprints(app)
    register_error_handlers(app)
    register_security_headers(app)
    register_context(app)

    from app.cli import register_cli

    register_cli(app)

    app.logger.info(
        "Application created (env=%s, database=%s)",
        app.config.get("ENVIRONMENT"),
        _safe_db_label(app.config.get("SQLALCHEMY_DATABASE_URI", "")),
    )
    return app


def _safe_db_label(uri: str) -> str:
    """Return a log-safe database label (never logs credentials)."""
    return uri.split("://", 1)[0] if "://" in uri else "unknown"


__all__ = ["create_app", "NAV_ITEMS"]
