"""Tests for the dataset validation primitives."""

from __future__ import annotations

import pytest

from app.dataset.validation import (
    DatasetValidationError,
    ValidationReport,
    find_column,
    find_index,
    looks_like_header,
    normalise_name,
)


def test_normalise_name_strips_case_and_punctuation():
    assert normalise_name("TxId_1") == "txid1"
    assert normalise_name("Time step") == "timestep"
    assert normalise_name("tx-id-2") == "txid2"


def test_find_index_and_column_match_alias():
    header = ["txId", "time_step", "f1", "f2"]
    assert find_index(header, ("txid", "tx_id")) == 0
    assert find_column(header, ("timestep", "time_step")) == "time_step"
    assert find_index(header, ("does_not_exist",)) is None


def test_header_detection_is_safe_for_hex_transaction_ids():
    # A real 64-char hex txid must NOT be mistaken for a header.
    hex_row = ["a3f1" * 16, "0.5", "0.2"]
    assert looks_like_header(hex_row, ("txid", "transactionid")) is False

    header_row = ["txId", "class"]
    assert looks_like_header(header_row, ("txid", "transactionid")) is True


def test_report_collects_errors_and_warnings():
    report = ValidationReport(dataset_name="demo")
    report.warning("missing_edges", "No edge file found.")
    report.stat("rows", 10)

    assert report.is_valid is True
    assert len(report.warnings) == 1
    assert report.warning_messages() == ["missing_edges: No edge file found."]

    report.error("bad_header", "Could not resolve columns.")
    assert report.is_valid is False
    assert report.to_dict()["error_count"] == 1


def test_raise_if_invalid_raises_on_error():
    report = ValidationReport(dataset_name="demo")
    report.error("boom", "fatal")
    with pytest.raises(DatasetValidationError):
        report.raise_if_invalid()
