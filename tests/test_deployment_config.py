"""Database-independent checks for production Compose and cookie settings."""

from pathlib import Path

from app.config import ProductionConfig


ROOT = Path(__file__).resolve().parents[1]


def test_web_service_does_not_receive_database_root_secret():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    web = compose.split("  web:\n", 1)[1].split("\n  data-init:\n", 1)[0]
    database = compose.split("\n  db:\n", 1)[1]

    assert "env_file:" not in web
    assert 'user: "10001:10001"' in web
    assert "MYSQL_ROOT_PASSWORD" not in web
    assert "${MYSQL_APP_PASSWORD" in web
    assert "${MYSQL_ROOT_PASSWORD" in database
    assert "ports:" not in database


def test_compose_and_image_use_one_worker_with_explicit_threads():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")

    assert 'WEB_CONCURRENCY: "1"' in compose
    assert "WEB_CONCURRENCY=1" in dockerfile
    assert "--workers ${WEB_CONCURRENCY:-1}" in dockerfile
    assert 'WEB_THREADS: "4"' in compose
    assert "--threads ${WEB_THREADS:-4}" in dockerfile
    assert "WEB_CONCURRENCY=1" in env_example


def test_data_volume_is_initialized_for_the_non_root_app_user():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert 'user: "0:0"' in compose
    assert "chown -R 10001:10001 \"$path\"" in compose
    assert "chaintrace-data:/data" in compose
    assert "/data/datasets /data/trained_models /data/reports /tmp/chaintrace" in dockerfile
    assert "chown -R 10001:10001 /app /data /tmp/chaintrace" in dockerfile
    assert "USER appuser" in dockerfile
    assert "groupadd --gid 10001 appuser" in dockerfile


def test_compose_http_is_loopback_only_and_docs_require_tls_termination():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert '127.0.0.1:${PORT:-8000}:${PORT:-8000}' in compose
    assert "trusted reverse proxy or load balancer" in readme
    assert "Gunicorn itself serves HTTP." in readme


def test_production_remember_cookie_has_secure_http_only_and_samesite():
    assert ProductionConfig.REMEMBER_COOKIE_SECURE is True
    assert ProductionConfig.REMEMBER_COOKIE_HTTPONLY is True
    assert ProductionConfig.REMEMBER_COOKIE_SAMESITE == "Lax"
