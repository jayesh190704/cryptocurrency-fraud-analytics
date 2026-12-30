"""Tests for the Elliptic and Elliptic++ adapters.

These write tiny, real CSV files to a temporary directory and assert the
adapters inspect the actual headers rather than assuming a schema.
"""

from __future__ import annotations

import pytest

from app.dataset.elliptic_adapter import EllipticAdapter
from app.dataset.elliptic_plus_adapter import EllipticPlusAdapter
from app.dataset.validation import DatasetValidationError

from app.models.transaction import LABEL_ILLICIT, LABEL_LICIT, LABEL_UNKNOWN


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Base Elliptic (header-less release layout)
# ---------------------------------------------------------------------------
def test_elliptic_discovers_and_streams_headerless_files(tmp_path):
    _write(tmp_path / "elliptic_txs_features.csv", "0,1,0.10,0.20\n1,1,0.30,0.40\n")
    _write(tmp_path / "elliptic_txs_classes.csv", "0,1\n1,2\n2,3\n")
    _write(tmp_path / "elliptic_txs_edgelist.csv", "0,1\n1,2\n")

    adapter = EllipticAdapter(tmp_path)
    files = adapter.discover()
    assert set(files) == {"transactions", "labels", "edges"}

    block = next(adapter.iter_transaction_chunks())
    assert block["txids"] == ["0", "1"]
    assert block["time_steps"] == [1, 1]
    assert block["features"].shape == (2, 2)
    assert block["feature_names"] == ["f1", "f2"]

    labels, counts = adapter.read_labels()
    assert labels == {"0": LABEL_ILLICIT, "1": LABEL_LICIT, "2": LABEL_UNKNOWN}
    assert counts["rows"] == 3

    edges = list(adapter.iter_edge_chunks())
    assert edges[0] == [("0", "1"), ("1", "2")]


def test_elliptic_reads_headered_files(tmp_path):
    _write(tmp_path / "transactions.csv", "txId,time_step,f1,f2\nT1,1,0.1,0.2\nT2,2,0.3,0.4\n")
    _write(tmp_path / "labels.csv", "txId,class\nT1,1\n")
    _write(tmp_path / "edges.csv", "txId1,txId2\nT1,T2\n")

    adapter = EllipticAdapter(tmp_path)
    adapter.discover()
    block = next(adapter.iter_transaction_chunks())
    assert block["txids"] == ["T1", "T2"]
    assert block["feature_names"] == ["f1", "f2"]
    labels, _ = adapter.read_labels()
    assert labels == {"T1": LABEL_ILLICIT}


def test_elliptic_missing_files_raise(tmp_path):
    adapter = EllipticAdapter(tmp_path)
    with pytest.raises(DatasetValidationError):
        adapter.discover()  # empty directory


def test_elliptic_does_not_pick_up_address_files(tmp_path):
    # A base-directory scan must ignore Elliptic++ address files.
    _write(tmp_path / "elliptic_txs_features.csv", "0,1,0.1\n")
    _write(tmp_path / "wallets_features.csv", "addr,time,feat\nA,1,0.5\n")
    _write(tmp_path / "AddrAddr_edgelist.csv", "A,B\n")

    adapter = EllipticAdapter(tmp_path)
    files = adapter.discover()
    assert "addresses" not in files
    assert files["transactions"].name == "elliptic_txs_features.csv"
    # No edges file that belongs to the transaction graph exists.
    assert "edges" not in files


# ---------------------------------------------------------------------------
# Elliptic++ (transaction + address level)
# ---------------------------------------------------------------------------
def test_elliptic_plus_streams_addresses_labels_and_edges(tmp_path):
    _write(tmp_path / "txs_features.csv", "txId,time,f1\n0,1,0.1\n1,1,0.2\n")
    _write(tmp_path / "txs_classes.csv", "txId,class\n0,1\n")
    _write(tmp_path / "txs_edgelist.csv", "txId1,txId2\n0,1\n")
    _write(tmp_path / "wallets_features.csv", "address,Time step,feature_1,feature_2\nA,1,0.1,0.2\nB,1,0.3,0.4\n")
    _write(tmp_path / "wallets_classes.csv", "address,class\nA,1\n")
    _write(tmp_path / "AddrAddr_edgelist.csv", "addr1,addr2\nA,B\n")

    adapter = EllipticPlusAdapter(tmp_path)
    files = adapter.discover()
    assert "addresses" in files
    assert files["addresses"].name == "wallets_features.csv"
    assert files["address_labels"].name == "wallets_classes.csv"
    assert files["address_edges"].name == "AddrAddr_edgelist.csv"

    address_block = next(adapter.iter_address_chunks())
    assert address_block["addresses"] == ["A", "B"]
    assert address_block["features"].shape == (2, 2)
    assert address_block["feature_names"] == ["feature_1", "feature_2"]

    address_labels, _ = adapter.read_address_labels()
    assert address_labels == {"A": LABEL_ILLICIT}

    address_edges = list(adapter.iter_address_edge_chunks())
    assert address_edges[0] == [("A", "B")]


def test_elliptic_plus_reports_address_capability():
    assert EllipticPlusAdapter.provides_addresses is True
    assert EllipticAdapter.provides_addresses is False
