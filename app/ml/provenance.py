"""Auditable provenance policy for model feature schemas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

FEATURE_SCHEMA_V2 = 2
FEATURE_SCHEMA_VERSION = 3

SCHEMA_V3_GRAPH_FEATURES: tuple[tuple[str, str], ...] = (
    ("in_degree", "degree"),
    ("out_degree", "degree"),
    ("total_degree", "degree"),
    ("unique_neighbours", "neighbourhood"),
    ("avg_neighbour_degree", "neighbourhood"),
)
SCHEMA_V3_FEATURE_NAMES = tuple(name for name, _ in SCHEMA_V3_GRAPH_FEATURES)

ELLIPTIC_RAW_POLICIES = (
    {
        "source_min": 23,
        "source_max": 94,
        "status": "excluded",
        "temporal_policy": (
            "Published address-history values use activity through dataset construction, "
            "including activity after the described transaction."
        ),
        "reason": (
            "Elliptic documents source features 23-94 as using full address histories "
            "that extend beyond the transaction time."
        ),
    },
    {
        "source_min": 131,
        "source_max": 166,
        "status": "excluded",
        "temporal_policy": (
            "Published forward-child aggregates include transactions that occur after "
            "the described transaction."
        ),
        "reason": (
            "Elliptic documents source features 131-166 as aggregates over future child "
            "transactions."
        ),
    },
    {
        "source_min": 2,
        "source_max": 22,
        "status": "unapproved",
        "temporal_policy": "No field-level point-in-time guarantee is available.",
        "reason": (
            "The exact field calculation and temporal provenance are not documented "
            "well enough to approve this raw feature."
        ),
    },
    {
        "source_min": 95,
        "source_max": 130,
        "status": "unapproved",
        "temporal_policy": (
            "Backward-neighbour timing is documented, but the complete dependency "
            "lineage is not verified."
        ),
        "reason": (
            "Parent-neighbour aggregates are not approved until their inputs and "
            "point-in-time calculation are verified."
        ),
    },
)

PROVENANCE_WARNING = (
    "Schema v3 excludes all raw dataset features and time-step metadata from model "
    "inputs. It uses only approved as-of graph features; this does not certify the "
    "provenance of other dataset fields or establish that a model is leakage-free "
    "for every deployment setting."
)


@dataclass(frozen=True)
class FeatureProvenance:
    source_dataset: str
    original_source_index: int | None
    internal_feature_name: str
    feature_category: str
    provenance_status: str
    temporal_availability_policy: str
    inclusion_eligible: bool
    exclusion_reason: str | None
    schema_version: int = FEATURE_SCHEMA_VERSION

    def as_dict(self) -> dict:
        return asdict(self)


def build_feature_schema(
    source_dataset: str,
    raw_feature_names: list[str],
    graph_availability_policy: str,
) -> dict:
    """Build the complete v3 registry and exact ordered feature allowlist."""
    source = str(source_dataset or "unknown").strip().lower()
    standard_elliptic_layout = source in {"elliptic", "elliptic_plus"} and (
        raw_feature_names == [f"f{index}" for index in range(1, 166)]
    )
    definitions: list[FeatureProvenance] = []
    graph_policy = graph_availability_policy
    provenance_warning = PROVENANCE_WARNING
    dataset_limitations: list[str] = []
    if source == "synthetic":
        synthetic_limitation = (
            "The synthetic fixture deliberately plants graph links around illicit "
            "transaction IDs; its metrics are for pipeline testing, not real-world "
            "predictive validity."
        )
        graph_policy = f"{graph_availability_policy} {synthetic_limitation}"
        provenance_warning = f"{PROVENANCE_WARNING} {synthetic_limitation}"
        dataset_limitations.append(synthetic_limitation)

    for position, name in enumerate(raw_feature_names, start=1):
        source_index = position + 1 if standard_elliptic_layout else None
        definitions.append(
            _raw_feature_definition(source, source_index, str(name), standard_elliptic_layout)
        )

    definitions.append(
        FeatureProvenance(
            source_dataset=source,
            original_source_index=1 if standard_elliptic_layout else None,
            internal_feature_name="time_step",
            feature_category="temporal_metadata",
            provenance_status="metadata",
            temporal_availability_policy=(
                "Used to order temporal splits only; not included in schema v3 model inputs."
            ),
            inclusion_eligible=False,
            exclusion_reason="Time step is metadata and is not approved as a predictive feature.",
        )
    )

    for feature_name, category in SCHEMA_V3_GRAPH_FEATURES:
        definitions.append(
            FeatureProvenance(
                source_dataset=source,
                original_source_index=None,
                internal_feature_name=feature_name,
                feature_category=f"graph_derived:{category}",
                provenance_status="verified_as_of_time",
                temporal_availability_policy=graph_policy,
                inclusion_eligible=True,
                exclusion_reason=None,
            )
        )

    definitions.append(
        FeatureProvenance(
            source_dataset=source,
            original_source_index=None,
            internal_feature_name="pagerank",
            feature_category="graph_derived:centrality",
            provenance_status="verified_as_of_time",
            temporal_availability_policy=graph_policy,
            inclusion_eligible=False,
            exclusion_reason=(
                "Excluded from the fixed v3 allowlist because existing feasibility "
                "limits can replace PageRank with all-zero values on larger graphs."
            ),
        )
    )

    selected = [item for item in definitions if item.inclusion_eligible]
    excluded = [item for item in definitions if not item.inclusion_eligible]
    reason_counts: dict[str, int] = {}
    for item in excluded:
        reason = item.exclusion_reason or "No exclusion reason recorded."
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "dataset_source": source,
        "ordered_feature_names": [item.internal_feature_name for item in selected],
        "feature_definitions": [item.as_dict() for item in definitions],
        "approved_raw_feature_count": 0,
        "graph_derived_feature_count": len(SCHEMA_V3_GRAPH_FEATURES),
        "raw_feature_count": len(raw_feature_names),
        "excluded_feature_count": len(excluded),
        "excluded_feature_reasons": [
            {"reason": reason, "count": count}
            for reason, count in reason_counts.items()
        ],
        "provenance_warning": provenance_warning,
        "dataset_limitations": dataset_limitations,
    }


def feature_schema_fingerprint(schema: dict) -> str:
    """Return a stable digest for the complete ordered provenance contract."""
    serialized = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def is_compatible_schema_v3(schema: object) -> bool:
    """Validate the full ordered allowlist and provenance invariants for v3."""
    if not isinstance(schema, dict) or schema.get("schema_version") != FEATURE_SCHEMA_VERSION:
        return False
    required_schema_fields = {
        "dataset_source",
        "ordered_feature_names",
        "feature_definitions",
        "approved_raw_feature_count",
        "graph_derived_feature_count",
        "raw_feature_count",
        "excluded_feature_count",
        "excluded_feature_reasons",
        "provenance_warning",
        "dataset_limitations",
    }
    if not required_schema_fields.issubset(schema):
        return False
    definitions = schema.get("feature_definitions")
    if not isinstance(definitions, list) or not definitions:
        return False
    if not isinstance(schema.get("dataset_source"), str):
        return False
    if not isinstance(schema.get("provenance_warning"), str):
        return False
    if not isinstance(schema.get("dataset_limitations"), list) or not all(
        isinstance(item, str) for item in schema["dataset_limitations"]
    ):
        return False
    reasons = schema.get("excluded_feature_reasons")
    if not isinstance(reasons, list) or any(
        not isinstance(item, dict)
        or not isinstance(item.get("reason"), str)
        or not isinstance(item.get("count"), int)
        or item["count"] < 1
        for item in reasons
    ):
        return False
    if schema.get("ordered_feature_names") != list(SCHEMA_V3_FEATURE_NAMES):
        return False

    for item in definitions:
        if not isinstance(item, dict):
            return False
        required = {
            "source_dataset",
            "original_source_index",
            "internal_feature_name",
            "feature_category",
            "provenance_status",
            "temporal_availability_policy",
            "inclusion_eligible",
            "exclusion_reason",
            "schema_version",
        }
        if not required.issubset(item) or item.get("schema_version") != FEATURE_SCHEMA_VERSION:
            return False
        if (
            not isinstance(item["source_dataset"], str)
            or not isinstance(item["internal_feature_name"], str)
            or not isinstance(item["feature_category"], str)
            or not isinstance(item["provenance_status"], str)
            or not isinstance(item["temporal_availability_policy"], str)
            or not isinstance(item["inclusion_eligible"], bool)
            or (
                item["exclusion_reason"] is not None
                and not isinstance(item["exclusion_reason"], str)
            )
            or (
                item["original_source_index"] is not None
                and not isinstance(item["original_source_index"], int)
            )
            or item["source_dataset"] != schema["dataset_source"]
        ):
            return False
        if not item.get("inclusion_eligible") and not item.get("exclusion_reason"):
            return False

    selected = [item for item in definitions if item["inclusion_eligible"]]
    excluded = [item for item in definitions if not item["inclusion_eligible"]]
    raw = [
        item
        for item in definitions
        if item["feature_category"].startswith("raw_")
        or item["feature_category"] == "raw_transaction"
    ]
    return (
        [item["internal_feature_name"] for item in selected]
        == list(SCHEMA_V3_FEATURE_NAMES)
        and all(item["feature_category"].startswith("graph_derived:") for item in selected)
        and all(item["provenance_status"] == "verified_as_of_time" for item in selected)
        and all(item["original_source_index"] is None for item in selected)
        and not any(item["inclusion_eligible"] for item in raw)
        and schema.get("approved_raw_feature_count") == 0
        and schema.get("graph_derived_feature_count") == len(SCHEMA_V3_FEATURE_NAMES)
        and schema.get("raw_feature_count") == len(raw)
        and schema.get("excluded_feature_count") == len(excluded)
        and sum(item["count"] for item in reasons) == len(excluded)
    )


def _raw_feature_definition(
    source: str,
    source_index: int | None,
    feature_name: str,
    standard_elliptic_layout: bool,
) -> FeatureProvenance:
    if source == "synthetic":
        return FeatureProvenance(
            source_dataset=source,
            original_source_index=None,
            internal_feature_name=feature_name,
            feature_category="raw_synthetic",
            provenance_status="unapproved",
            temporal_availability_policy=(
                "Synthetic feature values are generated using class membership."
            ),
            inclusion_eligible=False,
            exclusion_reason=(
                "Synthetic fixture features are label-conditioned and are not valid "
                "real-world predictive inputs."
            ),
        )

    if standard_elliptic_layout and source_index is not None:
        for policy in ELLIPTIC_RAW_POLICIES:
            if policy["source_min"] <= source_index <= policy["source_max"]:
                return FeatureProvenance(
                    source_dataset=source,
                    original_source_index=source_index,
                    internal_feature_name=feature_name,
                    feature_category="raw_transaction",
                    provenance_status=policy["status"],
                    temporal_availability_policy=policy["temporal_policy"],
                    inclusion_eligible=False,
                    exclusion_reason=policy["reason"],
                )

    return FeatureProvenance(
        source_dataset=source,
        original_source_index=source_index,
        internal_feature_name=feature_name,
        feature_category="raw_transaction",
        provenance_status="unapproved",
        temporal_availability_policy="No approved point-in-time policy is registered.",
        inclusion_eligible=False,
        exclusion_reason=(
            "Raw feature provenance is unknown or does not match the verified "
            "headerless Elliptic layout; raw columns are excluded by default."
        ),
    )
