"""End-to-end tests for the ingestion pipeline and DatasetImport lifecycle."""

from __future__ import annotations

import numpy as np

from app.dataset.feature_store import FeatureStore
from app.extensions import db
from app.models import Address, AddressEdge, DatasetImport, Transaction, TransactionInput
from app.models.dataset_import import (
    SOURCE_ELLIPTIC,
    SOURCE_SYNTHETIC,
    STATUS_COMPLETED,
    STATUS_FAILED,
)
from app.models.transaction import (
    LABEL_ILLICIT,
    LABEL_SOURCE_DATASET,
    RELATIONSHIP_DATASET_EDGE,
)
from app.services import dataset_service


def test_synthetic_import_populates_transactions_labels_and_edges(app):
    with app.app_context():
        record = dataset_service.create_synthetic_import(name="demo", n_transactions=120, seed=11)

        assert record.status == STATUS_COMPLETED
        assert record.is_synthetic is True
        assert record.source == SOURCE_SYNTHETIC
        assert record.is_usable is True

        # Counts recorded on the import match the rows actually written.
        assert record.n_transactions == db.session.query(Transaction).count()
        assert record.n_edges == db.session.query(TransactionInput).count()
        assert record.n_labelled_illicit > 0
        assert record.n_unlabelled > 0
        assert record.n_labelled_illicit + record.n_labelled_licit + record.n_unlabelled == record.n_transactions


def test_planted_fraud_chain_is_labelled_illicit(app):
    with app.app_context():
        record = dataset_service.create_synthetic_import(name="chain", n_transactions=60, seed=5)
        metadata = record.artifacts["synthetic_metadata"]
        chain = metadata["planted_chain"]

        labels = dict(
            db.session.execute(
                db.select(Transaction.txid, Transaction.label).where(Transaction.dataset_id == record.id)
            ).all()
        )
        assert labels[chain[0]] == LABEL_ILLICIT
        assert all(labels[txid] == LABEL_ILLICIT for txid in chain)


def test_labels_have_dataset_provenance(app):
    with app.app_context():
        dataset_service.create_synthetic_import(name="prov", n_transactions=40, seed=3)
        labelled = db.session.execute(
            db.select(Transaction).where(Transaction.label == LABEL_ILLICIT)
        ).scalars().first()
        assert labelled is not None
        assert labelled.label_source == LABEL_SOURCE_DATASET


def test_edges_are_stored_as_dataset_edges_without_values(app):
    with app.app_context():
        dataset_service.create_synthetic_import(name="edges", n_transactions=50, seed=9)
        edge = db.session.execute(db.select(TransactionInput)).scalars().first()
        assert edge is not None
        assert edge.relationship == RELATIONSHIP_DATASET_EDGE
        # Dataset edges carry no monetary value: presence of a value would be a
        # fabricated fact for the anonymised release.
        assert edge.value_sats is None


def test_feature_store_artifact_and_manifest(app):
    with app.app_context():
        record = dataset_service.create_synthetic_import(name="store", n_transactions=80, seed=2)
        store = FeatureStore(record.processed_dir)
        batch = store.read()

        assert batch.matrix.shape[0] == record.n_transactions
        assert len(batch.feature_names) == batch.matrix.shape[1]
        assert set(np.unique(batch.labels)).issubset({-1, 0, 1})

        manifest = store.read_manifest()
        assert manifest["rows"] == record.n_transactions
        assert manifest["content_hash"]
        assert manifest["label_distribution"]["illicit"] == record.n_labelled_illicit


def test_failed_import_is_recorded_not_raised(app, tmp_path):
    with app.app_context():
        empty = tmp_path / "empty"
        empty.mkdir()
        record = dataset_service.import_directory(SOURCE_ELLIPTIC, "broken", empty)

        assert record.status == STATUS_FAILED
        assert record.error_message
        assert record.is_usable is False
        # Nothing should have been written for a failed run.
        assert db.session.query(Transaction).count() == 0


def test_import_from_elliptic_layout_directory(app, tmp_path):
    (tmp_path / "elliptic_txs_features.csv").write_text("0,1,0.1,0.2\n1,1,0.3,0.4\n", encoding="utf-8")
    (tmp_path / "elliptic_txs_classes.csv").write_text("0,1\n1,2\n", encoding="utf-8")
    (tmp_path / "elliptic_txs_edgelist.csv").write_text("0,1\n", encoding="utf-8")

    with app.app_context():
        record = dataset_service.import_directory(SOURCE_ELLIPTIC, "base", tmp_path)
        assert record.status == STATUS_COMPLETED
        assert record.is_synthetic is False
        assert record.n_transactions == 2
        assert record.n_labelled_illicit == 1
        assert record.n_labelled_licit == 1


def test_elliptic_plus_address_import(app, tmp_path):
    (tmp_path / "txs_features.csv").write_text("txId,time,f1\n0,1,0.1\n1,1,0.2\n", encoding="utf-8")
    (tmp_path / "txs_classes.csv").write_text("txId,class\n0,1\n", encoding="utf-8")
    (tmp_path / "txs_edgelist.csv").write_text("txId1,txId2\n0,1\n", encoding="utf-8")
    (tmp_path / "wallets_features.csv").write_text(
        "address,Time step,feature_1,feature_2\nA,1,0.1,0.2\nB,1,0.3,0.4\n", encoding="utf-8"
    )
    (tmp_path / "wallets_classes.csv").write_text("address,class\nA,1\n", encoding="utf-8")
    (tmp_path / "AddrAddr_edgelist.csv").write_text("addr1,addr2\nA,B\n", encoding="utf-8")

    with app.app_context():
        # The base adapter must tolerate a mixed directory and simply ignore the
        # address-level files it does not understand.
        record = dataset_service.import_directory(SOURCE_ELLIPTIC, "plus", tmp_path, processed_dir=tmp_path / "proc")
        assert record.status == STATUS_COMPLETED
        assert record.n_addresses == 0

    # Now ingest the same directory with the Elliptic++ adapter.
    with app.app_context():
        from app.models.dataset_import import SOURCE_ELLIPTIC_PLUS

        record = dataset_service.import_directory(
            SOURCE_ELLIPTIC_PLUS, "plus2", tmp_path, processed_dir=tmp_path / "proc2"
        )
        assert record.n_addresses == 2
        # Transaction edge + address edge are both counted in ``n_edges``.
        assert record.n_edges == 2
        assert db.session.query(Address).count() == 2
        assert db.session.query(AddressEdge).count() == 1
