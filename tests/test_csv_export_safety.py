"""Database-independent tests for spreadsheet-safe CSV cell output."""

import pytest

from app.services.report_service import _safe_csv_cell


@pytest.mark.parametrize(
    "value",
    [
        "=1+1",
        "+1+1",
        "-1+1",
        "@SUM(A1:A2)",
        "\t=1+1",
        "\r=1+1",
        "\n=1+1",
        "  =1+1",
    ],
)
def test_formula_leading_csv_values_are_neutralized(value):
    assert _safe_csv_cell(value) == "'" + value


@pytest.mark.parametrize(
    "value",
    ["ordinary text", "  ordinary text", "123", "normal@example.org", ""],
)
def test_normal_csv_values_are_preserved(value):
    assert _safe_csv_cell(value) == value
