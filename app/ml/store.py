"""Persistence for trained model artefacts.

A fitted pipeline is written to ``<TRAINED_MODELS_DIR>/<name>/<version>/model.joblib``
with a small JSON sidecar so the run stays reproducible outside the database.

Security note
-------------
``joblib`` uses pickle under the hood, so a bundle must only ever be loaded from
a directory this application wrote to.  Nothing else in the codebase accepts a
user-supplied path.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

BUNDLE_NAME = "model.joblib"
METADATA_NAME = "metadata.json"


def model_dir(root: str | Path, name: str, version: str) -> Path:
    """Return (and create) the artefact directory for one model version."""
    directory = bundle_path(root, name, version).parent
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def bundle_path(root: str | Path, name: str, version: str) -> Path:
    """Return the canonical model artifact path under the configured root."""
    return Path(root) / _safe(name) / _safe(version) / BUNDLE_NAME


def save_bundle(directory: str | Path, bundle: dict) -> Path:
    """Serialise a fitted pipeline bundle without replacing an existing artifact."""
    path = Path(directory) / BUNDLE_NAME
    with path.open("xb") as handle:
        joblib.dump(bundle, handle)
    return path


def load_bundle(path: str | Path) -> dict:
    """Load a bundle previously written by :func:`save_bundle`."""
    return joblib.load(path)


def write_metadata(directory: str | Path, metadata: dict) -> Path:
    path = Path(directory) / METADATA_NAME
    with path.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    return path


def read_metadata(directory: str | Path) -> dict:
    path = Path(directory) / METADATA_NAME
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _safe(value: str) -> str:
    """Keep filesystem paths inside the models directory."""
    cleaned = "".join(char if char.isalnum() or char in "-_." else "_" for char in str(value))
    return cleaned.strip("._") or "model"
