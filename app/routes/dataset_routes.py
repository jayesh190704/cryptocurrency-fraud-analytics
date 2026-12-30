"""Dataset management API.

Administrator-only JSON endpoints used to bring data into the platform:

``GET  /api/datasets``               list import runs
``GET  /api/datasets/<id>``          one import run (with its validation report)
``POST /api/datasets/upload``        upload raw CSV/TXT/TSV files, then import
``POST /api/datasets/import``        import from a server-side directory
``POST /api/datasets/synthetic``     generate + import the test fixture

Routes contain no business logic: they validate the request, call
:mod:`app.services.dataset_service`, and shape the JSON response.
"""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Blueprint, current_app, request
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from app.models.dataset_import import SOURCE_ELLIPTIC, SOURCE_ELLIPTIC_PLUS
from app.services import dataset_service
from app.utils.authz import admin_required
from app.utils.responses import api_error, api_success

logger = logging.getLogger(__name__)

dataset_bp = Blueprint("datasets", __name__)


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------
@dataset_bp.get("/api/datasets")
@login_required
def api_list_datasets():
    records = dataset_service.list_imports()
    return api_success([record.serialize() for record in records], meta={"count": len(records)})


@dataset_bp.get("/api/datasets/<int:import_id>")
@login_required
def api_get_dataset(import_id: int):
    record = dataset_service.get_import(import_id)
    if record is None:
        return api_error("Dataset import not found.", status=404, code="not_found")
    return api_success(record.serialize())


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------
@dataset_bp.post("/api/datasets/synthetic")
@admin_required
def api_create_synthetic():
    """Generate and import the clearly-labelled synthetic test fixture."""
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "synthetic-demo").strip()

    try:
        record = dataset_service.create_synthetic_import(
            name=name,
            imported_by=current_user,
            n_transactions=int(payload.get("n_transactions", 400)),
            seed=int(payload.get("seed", 42)),
        )
    except ValueError as exc:
        code = "dataset_destination_exists" if "already exists" in str(exc) else "invalid_request"
        status = 409 if code == "dataset_destination_exists" else 400
        return api_error(str(exc), status=status, code=code)

    status = 201 if record.is_usable else 500
    return api_success(record.serialize(), status=status)


@dataset_bp.post("/api/datasets/import")
@admin_required
def api_import_directory():
    """Import an already-present dataset directory on the server."""
    payload = request.get_json(silent=True) or {}
    source = (payload.get("source") or "").strip().lower()
    name = (payload.get("name") or "").strip()
    raw_dir = (payload.get("raw_dir") or "").strip()

    if source not in {SOURCE_ELLIPTIC, SOURCE_ELLIPTIC_PLUS}:
        return api_error(
            f"source must be one of: {SOURCE_ELLIPTIC}, {SOURCE_ELLIPTIC_PLUS}.",
            status=400,
            code="invalid_source",
        )
    if not name or not raw_dir:
        return api_error("Both 'name' and 'raw_dir' are required.", status=400, code="invalid_request")

    if not Path(raw_dir).is_dir():
        return api_error(f"Directory not found: {raw_dir}", status=400, code="missing_directory")

    try:
        record = dataset_service.import_directory(
            source, name, raw_dir, imported_by=current_user
        )
    except ValueError as exc:
        code = "dataset_destination_exists" if "already exists" in str(exc) else "invalid_request"
        status = 409 if code == "dataset_destination_exists" else 400
        return api_error(str(exc), status=status, code=code)
    status = 201 if record.is_usable else 500
    return api_success(record.serialize(), status=status)


@dataset_bp.post("/api/datasets/upload")
@admin_required
def api_upload_dataset():
    """Accept raw dataset files and immediately ingest them.

    Files are written to ``datasets/raw/<name>/`` using sanitised names; the
    existing original files are left untouched (uploads with a new name land in a
    new directory, so no user data is ever overwritten).
    """
    source = (request.form.get("source") or "").strip().lower()
    name = (request.form.get("name") or "").strip()
    uploaded = request.files.getlist("files")

    if source not in {SOURCE_ELLIPTIC, SOURCE_ELLIPTIC_PLUS}:
        return api_error(
            f"source must be one of: {SOURCE_ELLIPTIC}, {SOURCE_ELLIPTIC_PLUS}.",
            status=400,
            code="invalid_source",
        )
    if not name:
        return api_error("A dataset 'name' is required.", status=400, code="invalid_request")
    if not uploaded or not any(f.filename for f in uploaded):
        return api_error("No files were uploaded.", status=400, code="no_files")

    allowed = set(current_app.config.get("ALLOWED_DATASET_EXTENSIONS", {".csv", ".txt", ".tsv"}))
    raw_dir, _ = dataset_service.import_paths(name)
    if raw_dir.exists() and any(raw_dir.iterdir()):
        return api_error(
            "A dataset with this name already has uploaded files. Use a new dataset name.",
            status=409,
            code="dataset_destination_exists",
        )
    validated = []
    filenames_seen = set()
    for storage in uploaded:
        if not storage.filename:
            continue
        filename = secure_filename(storage.filename)
        if not filename:
            continue
        suffix = Path(filename).suffix.lower()
        if suffix not in allowed:
            return api_error(
                f"Unsupported file type '{suffix}'. Allowed: {sorted(allowed)}.",
                status=400,
                code="unsupported_file_type",
            )
        if filename in filenames_seen:
            return api_error(
                f"Duplicate upload filename '{filename}'.",
                status=400,
                code="duplicate_filename",
            )
        filenames_seen.add(filename)
        validated.append((storage, filename))

    if not validated:
        return api_error("No valid files were saved.", status=400, code="no_files")

    raw_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    try:
        for storage, filename in validated:
            storage.save(raw_dir / filename)
            saved.append(filename)
    except Exception:
        for filename in saved:
            (raw_dir / filename).unlink(missing_ok=True)
        if not any(raw_dir.iterdir()):
            raw_dir.rmdir()
        logger.exception("Failed to save uploaded dataset files")
        return api_error(
            "The dataset upload could not be saved.",
            status=500,
            code="upload_failed",
        )

    if not saved:
        return api_error("No valid files were saved.", status=400, code="no_files")

    record = dataset_service.register_import(
        name, source, raw_dir=raw_dir, imported_by=current_user
    )
    record = dataset_service.run_import(record)

    payload = record.serialize()
    payload["saved_files"] = saved
    status = 201 if record.is_usable else 500
    return api_success(payload, status=status)
