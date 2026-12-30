from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask import render_template_string

from app import create_app
from app.extensions import csrf
from app.services import report_service


@pytest.fixture()
def security_app(tmp_path):
    application = create_app("testing")
    application.config["REPORTS_DIR"] = str(tmp_path / "reports")

    @application.post("/api/security-test")
    @csrf.exempt
    def security_test_endpoint():
        return render_template_string('<script nonce="{{ csp_nonce }}">1</script>')

    return application


def test_inline_script_nonce_is_present_on_normal_and_limited_responses(security_app):
    security_app.config["TESTING"] = False
    client = security_app.test_client()

    normal = client.post("/api/security-test")
    assert normal.status_code == 200
    normal_nonce = re.search(
        r"'nonce-([^']+)'", normal.headers["Content-Security-Policy"]
    )
    assert normal_nonce
    assert f'nonce="{normal_nonce.group(1)}"' in normal.get_data(as_text=True)

    for _ in range(59):
        assert client.post("/api/security-test").status_code == 200
    response = client.post("/api/security-test")

    assert response.status_code == 429
    policy = response.headers["Content-Security-Policy"]
    nonce = re.search(r"'nonce-([^']+)'", policy)
    assert nonce
    assert "unsafe-inline" not in policy.split("script-src", 1)[1].split(";", 1)[0]


def test_report_paths_are_confined_to_report_directory(security_app):
    with security_app.app_context():
        safe = SimpleNamespace(filename="safe.json")
        escape = SimpleNamespace(filename="../outside.json")
        root = Path(security_app.config["REPORTS_DIR"]).resolve()

        assert report_service.file_path(safe) == root / "safe.json"
        assert report_service.file_path(escape) is None
