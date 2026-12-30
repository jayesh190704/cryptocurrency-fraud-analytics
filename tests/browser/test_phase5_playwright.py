"""Optional, read-only browser QA for exact viewports and stored transactions.

Install ``requirements-browser.txt`` and Chromium before running this module.
Authenticated checks require E2E_BASE_URL, E2E_EMAIL and E2E_PASSWORD.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

pytest.importorskip(
    "playwright.sync_api",
    reason="Install requirements-browser.txt to run browser QA.",
)
from playwright.sync_api import sync_playwright  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
SCREENSHOT_DIR = ROOT / ".screenshots" / "phase5"
BASE_URL = os.environ.get("E2E_BASE_URL", "http://127.0.0.1:5000").rstrip("/")
EMAIL = os.environ.get("E2E_EMAIL", "")
PASSWORD = os.environ.get("E2E_PASSWORD", "")
VIEWPORTS = (
    {"width": 375, "height": 812},
    {"width": 768, "height": 1024},
    {"width": 1366, "height": 768},
    {"width": 1440, "height": 900},
    {"width": 1920, "height": 1080},
)
AUTHENTICATED_PAGES = (
    ("dashboard", "/"),
    ("transaction_search", "/transactions/search"),
    ("graph_visualization", "/graph"),
    ("fraud_chain_tracing", "/trace"),
    ("fraud_detection", "/fraud"),
    ("investigations", "/investigations"),
    ("model_evaluation", "/models"),
    ("reports", "/reports"),
)


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as playwright:
        instance = playwright.chromium.launch(headless=True)
        yield instance
        instance.close()


@pytest.fixture(scope="session")
def qa_records():
    records: list[dict] = []
    yield records
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    report = SCREENSHOT_DIR / "viewport-results.json"
    report.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _screenshot_path(page_name: str, viewport: dict[str, int]) -> Path:
    directory = SCREENSHOT_DIR / page_name
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{viewport['width']}x{viewport['height']}.png"


def _metrics(page) -> dict:
    return page.evaluate(
        """() => {
          const visible = (el) => {
            const rect = el.getBoundingClientRect();
            return rect.width > 0 && rect.height > 0;
          };
          const rects = (selector) => Array.from(document.querySelectorAll(selector))
            .filter(visible)
            .map((el) => {
              const rect = el.getBoundingClientRect();
              return {
                id: el.id || null,
                className: typeof el.className === 'string' ? el.className : '',
                width: Math.round(rect.width),
                height: Math.round(rect.height)
              };
            });
          const root = document.documentElement;
          const sidebar = document.querySelector('.sidebar');
          return {
            viewport: { width: innerWidth, height: innerHeight },
            document: {
              width: root.scrollWidth,
              height: root.scrollHeight,
              horizontalOverflow: root.scrollWidth > innerWidth
            },
            scrollableVertically: root.scrollHeight > innerHeight,
            sidebarVisible: !!sidebar && visible(sidebar),
            cards: rects('.stat-card, .panel'),
            tables: rects('.data-table'),
            charts: rects('.js-plotly-plot, [id*="chart"], #graph-container, .cytoscape-container'),
            navigationToggleVisible: !!document.querySelector('[data-sidebar-toggle]')
              && visible(document.querySelector('[data-sidebar-toggle]')),
            possibleSiblingOverlaps: Array.from(document.querySelectorAll(
              '.auth-layout, .topbar, .panel-head, .search-bar, .pagination-controls, .table-actions'
            )).flatMap((parent) => {
              const children = Array.from(parent.children).filter(visible);
              const overlaps = [];
              for (let i = 0; i < children.length; i++) {
                for (let j = i + 1; j < children.length; j++) {
                  const a = children[i].getBoundingClientRect();
                  const b = children[j].getBoundingClientRect();
                  if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > 2
                    && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 2) {
                    overlaps.push({
                      parent: parent.className || parent.tagName,
                      first: children[i].textContent.trim().slice(0, 60),
                      second: children[j].textContent.trim().slice(0, 60)
                    });
                  }
                }
              }
              return overlaps;
            })
          };
        }"""
    )


def _login(page, qa_records: list, workflow: str) -> None:
    if not EMAIL or not PASSWORD:
        qa_records.append(
            {
                "page": workflow,
                "status": "BLOCKED",
                "reason": "E2E_EMAIL and E2E_PASSWORD are not both set.",
            }
        )
        pytest.skip(
            "BLOCKED: set E2E_EMAIL and E2E_PASSWORD to disposable "
            "development/test credentials."
        )
    page.goto(f"{BASE_URL}/login", wait_until="domcontentloaded")
    page.locator('input[name="email"]').fill(EMAIL)
    page.locator('input[name="password"]').fill(PASSWORD)
    page.locator("#login-submit").click()
    page.wait_for_url(lambda url: "/login" not in str(url), timeout=15_000)


def _record_view(page, page_name: str, route: str, viewport: dict, qa_records: list) -> dict:
    console_errors: list[str] = []
    javascript_errors: list[str] = []
    on_console = lambda message: console_errors.append(message.text) if message.type == "error" else None
    on_page_error = lambda error: javascript_errors.append(str(error))
    page.on("console", on_console)
    page.on("pageerror", on_page_error)
    page.set_viewport_size(viewport)
    response = page.goto(f"{BASE_URL}{route}", wait_until="domcontentloaded")
    page.wait_for_timeout(300)
    metrics = _metrics(page)
    screenshot = _screenshot_path(page_name, viewport)
    page.screenshot(path=str(screenshot), full_page=True)
    record = {
        "page": page_name,
        "route": route,
        "viewport": viewport,
        "http_status": response.status if response else None,
        "final_url": page.url,
        "metrics": metrics,
        "console_errors": console_errors,
        "javascript_errors": javascript_errors,
        "screenshot": str(screenshot.relative_to(ROOT)),
    }
    qa_records.append(record)
    page.remove_listener("console", on_console)
    page.remove_listener("pageerror", on_page_error)
    assert response is not None and response.status < 400, (
        f"{page_name} at {viewport}: HTTP {record['http_status']}; "
        f"screenshot={record['screenshot']}"
    )
    assert metrics["viewport"] == viewport, (
        f"Browser did not honor exact viewport {viewport}: {metrics['viewport']}"
    )
    assert not metrics["document"]["horizontalOverflow"], (
        f"Horizontal overflow on {page_name} at {viewport}: "
        f"{metrics['document']}; screenshot={record['screenshot']}"
    )
    return record


def _accessible_investigation_id(context) -> str | None:
    requested_id = os.environ.get("E2E_INVESTIGATION_ID")
    if requested_id:
        return requested_id
    response = context.request.get(
        f"{BASE_URL}/api/investigations?page=1&page_size=1"
    )
    if response.status != 200:
        return None
    payload = response.json()
    rows = payload.get("data") or []
    if rows and isinstance(rows[0], dict) and rows[0].get("id") is not None:
        return str(rows[0]["id"])
    return None


def test_login_page_exact_viewports(browser, qa_records):
    context = browser.new_context(viewport=VIEWPORTS[0])
    page = context.new_page()
    try:
        for viewport in VIEWPORTS:
            _record_view(page, "login", "/login", viewport, qa_records)
    finally:
        context.close()


def test_authenticated_pages_exact_viewports(browser, qa_records):
    context = browser.new_context(viewport=VIEWPORTS[0])
    page = context.new_page()
    try:
        _login(page, qa_records, "authenticated_pages")
        investigation_id = _accessible_investigation_id(context)
        routes = list(AUTHENTICATED_PAGES)
        if investigation_id:
            routes.append(
                ("investigation_details", f"/investigations/{investigation_id}")
            )
        else:
            qa_records.append(
                {
                    "page": "investigation_details",
                    "status": "BLOCKED",
                    "reason": "No accessible investigation exists; set "
                    "E2E_INVESTIGATION_ID or provide a disposable test case.",
                }
            )

        for viewport in VIEWPORTS:
            for page_name, route in routes:
                record = _record_view(page, page_name, route, viewport, qa_records)
                assert not record["javascript_errors"], (
                    f"JavaScript error on {page_name} at {viewport}: "
                    f"{record['javascript_errors']}; screenshot={record['screenshot']}"
                )
        page.goto(f"{BASE_URL}/dashboard", wait_until="domcontentloaded")
        page.locator(".sidebar-foot button[type=submit]").click()
        page.wait_for_url("**/login", timeout=15_000)
        qa_records.append({"page": "logout", "status": "PASSED"})
    finally:
        context.close()


def test_transaction_search_uses_real_pagination(browser, qa_records):
    context = browser.new_context(viewport=VIEWPORTS[0])
    page = context.new_page()
    transaction_api_responses = []
    try:
        _login(page, qa_records, "transaction_search")
        page.on(
            "response",
            lambda response: transaction_api_responses.append(response)
            if "/api/transactions?" in response.url
            else None,
        )
        response = context.request.get(
            f"{BASE_URL}/api/transactions?page=1&page_size=25"
        )
        assert response.status == 200, "Could not read the authenticated transaction list."
        payload = response.json()
        rows = payload.get("data") or []
        if not rows:
            qa_records.append(
                {
                    "page": "transaction_search",
                    "status": "BLOCKED",
                    "reason": "No stored transaction rows are available for live-data checks.",
                }
            )
            pytest.skip("BLOCKED: no real stored transaction data is available.")

        page.goto(f"{BASE_URL}/transactions/search", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => document.querySelector('#browse-page-label')?.textContent.includes('Page 1')",
            timeout=15_000,
        )
        txid = str(rows[0]["txid"])

        # Exact lookup continues to use the existing server-side search route.
        page.locator("#search-input").fill(txid)
        page.locator("#search-submit").click()
        page.locator("#result-region").get_by_text(txid, exact=True).wait_for()

        # Page-size, label filter and deterministic sort are applied through the UI.
        label = rows[0].get("label") or "unknown"
        page.locator("#browse-label").select_option(str(label))
        page.locator("#browse-sort").select_option("txid")
        page.locator("#browse-direction").select_option("asc")
        page.locator("#browse-page-size").select_option("50")
        with page.expect_response(
            lambda item: "/api/transactions?" in item.url and item.status == 200
        ):
            page.locator("#transaction-browse-form button[type=submit]").click()
        assert page.locator("#browse-page-label").inner_text().startswith("Page 1 of")
        assert page.locator("#browse-page-size").input_value() == "50"
        filtered_payload = transaction_api_responses[-1].json()
        assert filtered_payload["meta"]["page_size"] == 50
        filtered_rows = filtered_payload.get("data", [])
        assert all(item.get("label") == label for item in filtered_rows)
        transaction_ids = [item["txid"] for item in filtered_rows]
        assert transaction_ids == sorted(transaction_ids)

        page.locator("#browse-q").fill(txid[: min(6, len(txid))])
        with page.expect_response(
            lambda item: "/api/transactions?" in item.url and item.status == 200
        ):
            page.locator("#transaction-browse-form button[type=submit]").click()
        text_filtered_rows = transaction_api_responses[-1].json()["data"]
        assert text_filtered_rows
        assert all(
            txid[: min(6, len(txid))].lower() in row["txid"].lower()
            for row in text_filtered_rows
        )

        # Check that applying filters produces real server metadata and that the
        # controls preserve the active query when moving between pages.
        filtered_url = transaction_api_responses[-1].url
        filtered_query = parse_qs(urlparse(filtered_url).query)
        assert filtered_query.get("label") == [str(label)]
        assert filtered_query.get("sort") == ["txid"]
        assert filtered_query.get("direction") == ["asc"]
        assert filtered_query.get("page_size") == ["50"]

        # Verify the maximum-page-size validation using the authenticated API.
        invalid = context.request.get(
            f"{BASE_URL}/api/transactions?page=1&page_size=101"
        )
        assert invalid.status == 400

        # Use a valid no-match search to exercise the real empty state.
        with page.expect_response(
            lambda item: "/api/transactions?" in item.url and item.status == 200
        ):
            page.locator("#browse-reset").click()
        page.locator("#browse-q").fill("qa-empty-check-no-stored-match")
        with page.expect_response(
            lambda item: "/api/transactions?" in item.url and item.status == 200
        ):
            page.locator("#transaction-browse-form button[type=submit]").click()
        page.locator("#browse-empty").wait_for(state="visible")

        # Restore the real filter and move forward/back only when real metadata
        # advertises another page.
        with page.expect_response(
            lambda item: "/api/transactions?" in item.url and item.status == 200
        ):
            page.locator("#browse-reset").click()
        page.locator("#browse-label").select_option(str(label))
        page.locator("#browse-sort").select_option("txid")
        page.locator("#browse-direction").select_option("asc")
        page.locator("#browse-page-size").select_option("25")
        with page.expect_response(
            lambda item: "/api/transactions?" in item.url and item.status == 200
        ):
            page.locator("#transaction-browse-form button[type=submit]").click()
        list_result = transaction_api_responses[-1].json()
        meta = list_result["meta"]
        assert meta["page"] == 1
        assert meta["page_size"] == 25
        if meta["has_next"]:
            with page.expect_response(
                lambda item: "/api/transactions?" in item.url and item.status == 200
            ):
                page.locator("#browse-next").click()
            next_query = parse_qs(urlparse(transaction_api_responses[-1].url).query)
            assert next_query.get("page") == ["2"]
            assert next_query.get("label") == [str(label)]
            assert next_query.get("sort") == ["txid"]
            assert next_query.get("direction") == ["asc"]
            with page.expect_response(
                lambda item: "/api/transactions?" in item.url and item.status == 200
            ):
                page.locator("#browse-prev").click()
            assert page.locator("#browse-page-label").inner_text().startswith("Page 1 of")
        else:
            qa_records.append(
                {
                    "page": "transaction_pagination",
                    "status": "LIMITED_DATA",
                    "reason": "The real filtered result set has no second page.",
                    "total": meta["total"],
                    "page_size": meta["page_size"],
                }
            )

        qa_records.append(
            {
                "page": "transaction_search",
                "status": "PASSED",
                "real_rows_on_page": len(rows),
                "real_total": payload.get("meta", {}).get("total"),
                "checked_exact_lookup": txid,
                "checked_page_size": 50,
                "checked_filters": {"label": label, "sort": "txid", "direction": "asc"},
                "checked_invalid_page_size_status": invalid.status,
            }
        )
    finally:
        context.close()
