from __future__ import annotations

import pytest

from app.ml.provenance import (
    FEATURE_SCHEMA_VERSION,
    SCHEMA_V3_FEATURE_NAMES,
    build_feature_schema,
    feature_schema_fingerprint,
    is_compatible_schema_v3,
)
from app.ml import store as ml_store


def test_elliptic_raw_feature_ranges_are_explicitly_unapproved_or_excluded():
    schema = build_feature_schema(
        "elliptic",
        [f"f{index}" for index in range(1, 166)],
        "as-of graph policy",
    )
    raw = {
        item["original_source_index"]: item
        for item in schema["feature_definitions"]
        if item["feature_category"] == "raw_transaction"
    }

    assert len(raw) == 165
    assert raw[2]["provenance_status"] == "unapproved"
    assert raw[22]["provenance_status"] == "unapproved"
    assert raw[23]["provenance_status"] == "excluded"
    assert raw[94]["provenance_status"] == "excluded"
    assert raw[95]["provenance_status"] == "unapproved"
    assert raw[130]["provenance_status"] == "unapproved"
    assert raw[131]["provenance_status"] == "excluded"
    assert raw[166]["provenance_status"] == "excluded"
    assert all(not item["inclusion_eligible"] for item in raw.values())

    assert schema["approved_raw_feature_count"] == 0
    assert schema["graph_derived_feature_count"] == 5
    assert schema["ordered_feature_names"] == list(SCHEMA_V3_FEATURE_NAMES)
    assert schema["schema_version"] == FEATURE_SCHEMA_VERSION
    metadata = next(
        item
        for item in schema["feature_definitions"]
        if item["feature_category"] == "temporal_metadata"
    )
    assert metadata["original_source_index"] == 1
    assert not metadata["inclusion_eligible"]
    pagerank = next(
        item
        for item in schema["feature_definitions"]
        if item["internal_feature_name"] == "pagerank"
    )
    assert pagerank["provenance_status"] == "verified_as_of_time"
    assert not pagerank["inclusion_eligible"]
    assert "all-zero" in pagerank["exclusion_reason"]


def test_unknown_upload_columns_are_registered_as_unapproved():
    schema = build_feature_schema(
        "custom_upload",
        ["metric", "future_total", "label_derived"],
        "as-of graph policy",
    )
    raw = [
        item
        for item in schema["feature_definitions"]
        if item["feature_category"] == "raw_transaction"
    ]

    assert len(raw) == 3
    assert {item["provenance_status"] for item in raw} == {"unapproved"}
    assert not any(item["inclusion_eligible"] for item in raw)
    assert {item["schema_version"] for item in raw} == {3}
    assert all(item["exclusion_reason"] for item in raw)


def test_synthetic_schema_warns_about_planted_label_conditioned_graph():
    schema = build_feature_schema(
        "synthetic",
        ["f1"],
        "known time steps <= T",
    )

    assert schema["approved_raw_feature_count"] == 0
    assert "pipeline testing" in schema["provenance_warning"]
    assert schema["dataset_limitations"]


def test_schema_records_source_mapping_and_exclusion_reasons():
    schema = build_feature_schema(
        "elliptic",
        [f"f{index}" for index in range(1, 166)],
        "known time steps <= T",
    )
    selected = [
        item
        for item in schema["feature_definitions"]
        if item["inclusion_eligible"]
    ]

    assert [item["internal_feature_name"] for item in selected] == list(
        SCHEMA_V3_FEATURE_NAMES
    )
    assert all(item["source_dataset"] == "elliptic" for item in selected)
    assert all(item["original_source_index"] is None for item in selected)
    assert all(item["temporal_availability_policy"] == "known time steps <= T" for item in selected)
    assert schema["excluded_feature_count"] == 167
    assert sum(item["count"] for item in schema["excluded_feature_reasons"]) == 167


def test_schema_fingerprint_is_deterministic_and_sensitive_to_contract():
    schema = build_feature_schema("elliptic", [], "as-of")
    reordered = dict(schema)
    reordered["ordered_feature_names"] = list(reversed(schema["ordered_feature_names"]))

    assert feature_schema_fingerprint(schema) == feature_schema_fingerprint(dict(schema))
    assert feature_schema_fingerprint(schema) != feature_schema_fingerprint(reordered)


def test_registry_validation_rejects_raw_feature_marked_as_eligible():
    schema = build_feature_schema("elliptic", ["unmapped"], "as-of")
    malformed = dict(schema)
    malformed["feature_definitions"] = [dict(item) for item in schema["feature_definitions"]]
    malformed["feature_definitions"][0]["inclusion_eligible"] = True
    malformed["feature_definitions"][0]["exclusion_reason"] = None

    assert is_compatible_schema_v3(schema)
    assert not is_compatible_schema_v3(malformed)


def test_model_artifact_save_does_not_overwrite_existing_file(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()
    path = directory / ml_store.BUNDLE_NAME
    path.write_bytes(b"existing artifact")

    with pytest.raises(FileExistsError):
        ml_store.save_bundle(directory, {"feature_schema_version": 3})

    assert path.read_bytes() == b"existing artifact"


def test_model_artifact_saves_and_loads_without_replacing(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()

    path = ml_store.save_bundle(directory, {"feature_schema_version": 3})

    assert ml_store.load_bundle(path) == {"feature_schema_version": 3}


def test_model_metadata_save_does_not_overwrite_existing_file(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()
    path = directory / ml_store.METADATA_NAME
    path.write_text('{"existing": true}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        ml_store.write_metadata(directory, {"feature_schema_version": 3})

    assert path.read_text(encoding="utf-8") == '{"existing": true}'
