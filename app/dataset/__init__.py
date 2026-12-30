"""Dataset ingestion package.

Public surface used by the ingestion service, the CLI and the tests:

``get_adapter(source)``
    Return the adapter class for a dataset source (``elliptic`` /
    ``elliptic_plus``).  Imported lazily so importing a single adapter module
    never pulls in the whole package.
``DatasetLoader``
    Orchestrates discovery, streaming and database persistence for one run.
``FeatureStore``
    Reads/writes the compressed feature artefact that the ML layer consumes.
``ValidationReport`` / ``DatasetValidationError``
    Inspection-based validation results.
"""

from __future__ import annotations

from app.dataset.validation import DatasetValidationError, ValidationReport, ValidationIssue
from app.dataset.feature_store import FeatureBatch, FeatureStore, label_to_int, int_to_label

__all__ = [
    "DatasetValidationError",
    "DatasetLoader",
    "DatasetLoaderError",
    "ValidationIssue",
    "ValidationReport",
    "FeatureBatch",
    "FeatureStore",
    "get_adapter",
    "label_to_int",
    "int_to_label",
]


def get_adapter(source: str):
    """Return the adapter class registered for ``source``.

    Imported inside the function to keep module import order unambiguous
    (``base_adapter`` imports sibling modules at import time).
    """
    from app.dataset.elliptic_adapter import EllipticAdapter
    from app.dataset.elliptic_plus_adapter import EllipticPlusAdapter

    registry = {
        "elliptic": EllipticAdapter,
        "elliptic_plus": EllipticPlusAdapter,
        # The synthetic fixture is written in the base Elliptic layout, so it is
        # read by the same adapter.  Its ``synthetic`` provenance is carried on
        # the DatasetImport record, not by a separate reader.
        "synthetic": EllipticAdapter,
    }
    try:
        return registry[source]
    except KeyError as exc:  # pragma: no cover - guarded by callers
        raise DatasetValidationError(
            f"Unknown dataset source '{source}'. Known sources: {sorted(registry)}."
        ) from exc


def __getattr__(name: str):
    # ``DatasetLoader`` lives in ``dataset_loader`` which imports this package,
    # so expose it lazily to avoid a circular import at module load time.
    if name in {"DatasetLoader", "DatasetLoaderError"}:
        from app.dataset import dataset_loader

        return getattr(dataset_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
