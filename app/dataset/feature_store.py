"""Processed feature store.

Raw dataset files are huge (the Elliptic release ships ~203k transactions x 165
anonymised features).  Keeping that matrix in relational columns would bloat the
database and make every query slow, so the pipeline writes it once to a
compressed NumPy archive inside ``datasets/processed/<dataset>/`` and the machine
learning layer reads it back from there.  The database keeps the *records*
(identity, labels, graph edges, provenance) and points at the artefact.

Artefact contents (``features.npz``)::

    txids   array of str   record identity, aligned with the matrix rows
    X       float32 [n, f] feature matrix
    y       int8   [n]     1 = illicit, 0 = licit, -1 = unknown (unlabelled)
    t       int16  [n]     time step where available, -1 otherwise

``manifest.json`` beside it records the feature names, row counts, label
distribution and a content hash so preprocessing stays reproducible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABEL_ILLICIT_INT = 1
LABEL_LICIT_INT = 0
LABEL_UNKNOWN_INT = -1

LABEL_TO_INT = {"illicit": LABEL_ILLICIT_INT, "licit": LABEL_LICIT_INT, "unknown": LABEL_UNKNOWN_INT}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}

ARTIFACT_NAME = "features.npz"
MANIFEST_NAME = "manifest.json"


def label_to_int(label: str | None) -> int:
    return LABEL_TO_INT.get((label or "unknown").lower(), LABEL_UNKNOWN_INT)


def int_to_label(value: int) -> str:
    return INT_TO_LABEL.get(int(value), "unknown")


@dataclass
class FeatureBatch:
    """One aligned block of the feature store."""

    txids: np.ndarray
    matrix: np.ndarray
    labels: np.ndarray
    time_steps: np.ndarray
    feature_names: list[str]

    def __len__(self) -> int:
        return int(self.matrix.shape[0])


class FeatureStore:
    """Writes and reads processed feature artefacts for one dataset."""

    def __init__(self, processed_dir: str | Path):
        self.processed_dir = Path(processed_dir)

    @property
    def artifact_path(self) -> Path:
        return self.processed_dir / ARTIFACT_NAME

    @property
    def manifest_path(self) -> Path:
        return self.processed_dir / MANIFEST_NAME

    # --- writing -----------------------------------------------------------
    def write(
        self,
        txids: list[str],
        matrix: np.ndarray,
        labels: np.ndarray,
        time_steps: np.ndarray,
        feature_names: list[str],
        *,
        dataset_name: str,
        source: str,
    ) -> dict:
        """Persist the matrix and return the artefact metadata."""
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        txid_array = np.asarray(txids, dtype="U64")
        matrix = np.asarray(matrix, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int8)
        time_steps = np.asarray(time_steps, dtype=np.int16)

        np.savez_compressed(
            self.artifact_path,
            txids=txid_array,
            X=matrix,
            y=labels,
            t=time_steps,
        )

        digest = hashlib.sha256()
        digest.update(matrix.tobytes())
        digest.update(b"".join(t.encode() for t in txid_array[:1000]))

        manifest = {
            "dataset": dataset_name,
            "source": source,
            "rows": int(matrix.shape[0]),
            "features": int(matrix.shape[1]),
            "feature_names": feature_names,
            "label_distribution": {
                "illicit": int(np.sum(labels == LABEL_ILLICIT_INT)),
                "licit": int(np.sum(labels == LABEL_LICIT_INT)),
                "unknown": int(np.sum(labels == LABEL_UNKNOWN_INT)),
            },
            "content_hash": digest.hexdigest(),
            "artifact": ARTIFACT_NAME,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    # --- reading -----------------------------------------------------------
    def read(self) -> FeatureBatch:
        if not self.artifact_path.exists():
            raise FileNotFoundError(f"No feature artefact at {self.artifact_path}")
        with np.load(self.artifact_path, allow_pickle=False) as archive:
            matrix = archive["X"]
            labels = archive["y"]
            time_steps = archive["t"]
            txids = archive["txids"]
        manifest = self.read_manifest()
        return FeatureBatch(
            txids=txids,
            matrix=matrix,
            labels=labels,
            time_steps=time_steps,
            feature_names=manifest.get("feature_names", []),
        )

    def read_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def row_for_txid(self, txid: str) -> np.ndarray | None:
        """Return the feature vector for a single transaction id, if present."""
        batch = self.read()
        matches = np.where(batch.txids == str(txid))[0]
        if matches.size == 0:
            return None
        return batch.matrix[matches[0]]
