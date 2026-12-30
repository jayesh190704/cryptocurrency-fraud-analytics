"""Explainable, configurable risk scoring.

Three distinct quantities are kept separate on purpose, because the project
brief requires it and because conflating them is how "risk dashboards" end up
misleading:

``model probability``
    The calibrated score the classifier actually produced for the illicit class.
    Shown as-is; never re-labelled as anything else.

``rule score``
    A transparent 0-100 score built from observable, stored facts (a stored
    dataset label, a stored risk band, simple fan-in/fan-out heuristics).  Each
    rule's contribution is reported so the number is auditable.

``final assessment``
    A configurable weighted blend of the two, mapped onto low / medium / high.
    The weights and band cut-offs are parameters, not constants buried in code.

None of these is a statement of fact about a person or organisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(max(low, min(high, value)))


@dataclass
class RiskConfig:
    """Configurable blend weights, band cut-offs and rule magnitudes."""

    model_weight: float = 0.7
    rule_weight: float = 0.3
    high_threshold: float = 70.0
    medium_threshold: float = 40.0
    label_illicit_weight: float = 100.0
    risk_band_weights: dict = field(
        default_factory=lambda: {"high": 70.0, "medium": 40.0, "low": 10.0}
    )
    fan_out_step: float = 3.0
    fan_out_cap: float = 35.0
    fan_in_step: float = 2.0
    fan_in_cap: float = 25.0

    def __post_init__(self) -> None:
        for name, value in (
            ("model_weight", self.model_weight),
            ("rule_weight", self.rule_weight),
            ("high_threshold", self.high_threshold),
            ("medium_threshold", self.medium_threshold),
            ("label_illicit_weight", self.label_illicit_weight),
            ("fan_out_step", self.fan_out_step),
            ("fan_out_cap", self.fan_out_cap),
            ("fan_in_step", self.fan_in_step),
            ("fan_in_cap", self.fan_in_cap),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number.")
        if self.model_weight < 0 or self.rule_weight < 0:
            raise ValueError("model_weight and rule_weight must be non-negative.")
        if not 0 <= self.medium_threshold <= 100 or not 0 <= self.high_threshold <= 100:
            raise ValueError("Risk thresholds must be between 0 and 100.")
        if self.label_illicit_weight < 0 or self.fan_out_step < 0 or self.fan_out_cap < 0:
            raise ValueError("Rule weights and fan-out limits must be non-negative.")
        if self.fan_in_step < 0 or self.fan_in_cap < 0:
            raise ValueError("Fan-in limits must be non-negative.")
        for name, value in self.risk_band_weights.items():
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError("risk_band_weights must contain finite non-negative values.")
        total = self.model_weight + self.rule_weight
        if total <= 0:
            raise ValueError("model_weight + rule_weight must be positive.")
        # Normalise so callers may pass unnormalised weights safely.
        self.model_weight = self.model_weight / total
        self.rule_weight = self.rule_weight / total
        if self.medium_threshold >= self.high_threshold:
            raise ValueError("medium_threshold must be lower than high_threshold.")

    @classmethod
    def from_overrides(cls, overrides: dict | None) -> "RiskConfig":
        """Build a config, ignoring unknown keys and coercing numbers."""
        if not overrides:
            return cls()
        allowed = {
            "model_weight",
            "rule_weight",
            "high_threshold",
            "medium_threshold",
            "label_illicit_weight",
            "fan_out_step",
            "fan_out_cap",
            "fan_in_step",
            "fan_in_cap",
        }
        kwargs: dict = {}
        for key, value in overrides.items():
            if key in allowed:
                kwargs[key] = float(value)
            elif key == "risk_band_weights" and isinstance(value, dict):
                kwargs[key] = {str(k): float(v) for k, v in value.items()}
        return cls(**kwargs)


DEFAULT_RISK_CONFIG = RiskConfig()


@dataclass
class RiskBreakdown:
    """The three separate risk quantities plus their provenance."""

    probability: float
    model_score: float
    rule_score: float
    final_score: float
    category: str
    model_weight: float
    rule_weight: float
    contributions: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def model_risk_score(probability: float | None) -> float:
    """Map the model's illicit probability onto a 0-100 score."""
    if probability is None or not np.isfinite(probability):
        return 0.0
    return round(_clamp(float(probability) * 100.0), 2)


def rule_risk(
    *,
    label: str | None = None,
    risk_category: str | None = None,
    out_degree: float | None = None,
    in_degree: float | None = None,
    config: RiskConfig = DEFAULT_RISK_CONFIG,
) -> tuple[float, list[dict]]:
    """Return ``(score, contributions)`` for the transparent rule set."""
    contributions: list[dict] = []

    if (label or "").lower() == "illicit":
        contributions.append(
            {
                "rule": "stored_label",
                "detail": "Stored dataset label is illicit",
                "weight": config.label_illicit_weight,
            }
        )

    band = (risk_category or "").lower()
    if band in config.risk_band_weights:
        contributions.append(
            {
                "rule": "stored_risk_band",
                "detail": f"Stored risk band is {band}",
                "weight": config.risk_band_weights[band],
            }
        )

    if out_degree is not None and out_degree > 0:
        weight = min(config.fan_out_cap, float(out_degree) * config.fan_out_step)
        if weight > 0:
            contributions.append(
                {
                    "rule": "fan_out",
                    "detail": f"Spends to {int(out_degree)} downstream outputs",
                    "weight": round(weight, 2),
                }
            )

    if in_degree is not None and in_degree > 0:
        weight = min(config.fan_in_cap, float(in_degree) * config.fan_in_step)
        if weight > 0:
            contributions.append(
                {
                    "rule": "fan_in",
                    "detail": f"Receives from {int(in_degree)} upstream inputs",
                    "weight": round(weight, 2),
                }
            )

    score = round(_clamp(sum(item["weight"] for item in contributions)), 2)
    return score, contributions


def combine_risk(model_score: float, rule_score: float, config: RiskConfig = DEFAULT_RISK_CONFIG) -> float:
    """Weighted blend of the model score and the rule score."""
    blended = config.model_weight * model_score + config.rule_weight * rule_score
    return round(_clamp(blended), 2)


def categorise(score: float, config: RiskConfig = DEFAULT_RISK_CONFIG) -> str:
    if score >= config.high_threshold:
        return "high"
    if score >= config.medium_threshold:
        return "medium"
    return "low"


def explainable_risk(
    probability: float | None,
    *,
    label: str | None = None,
    risk_category: str | None = None,
    out_degree: float | None = None,
    in_degree: float | None = None,
    config: RiskConfig | None = None,
) -> RiskBreakdown:
    """Assemble the full breakdown for one prediction."""
    config = config or DEFAULT_RISK_CONFIG
    model_score = model_risk_score(probability)
    rule_score, contributions = rule_risk(
        label=label,
        risk_category=risk_category,
        out_degree=out_degree,
        in_degree=in_degree,
        config=config,
    )
    final_score = combine_risk(model_score, rule_score, config)
    return RiskBreakdown(
        probability=float(probability) if probability is not None else 0.0,
        model_score=model_score,
        rule_score=rule_score,
        final_score=final_score,
        category=categorise(final_score, config),
        model_weight=config.model_weight,
        rule_weight=config.rule_weight,
        contributions=contributions,
    )


# ---------------------------------------------------------------------------
# Per-prediction feature attribution
# ---------------------------------------------------------------------------
def local_contributions(
    pipeline,
    x_row: np.ndarray,
    feature_names: list[str],
    groups: dict[str, str],
    *,
    top_k: int = 8,
) -> tuple[list[dict], str]:
    """Return the top feature contributions plus a method label.

    * Linear models: the exact contribution to the decision function
      (``coefficient * transformed value``).
    * Tree ensembles: an approximation that multiplies the model's **global**
      feature importance by the record's **local** standardised deviation.  The
      returned method string says so explicitly.
    * Anything else: an empty list and a "not available" method.
    """
    x_row = np.asarray(x_row, dtype=float).reshape(1, -1)
    estimator = pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline

    try:
        if hasattr(pipeline, "steps") and len(pipeline.steps) > 1:
            transformed = pipeline[:-1].transform(x_row)
        else:
            transformed = x_row
    except Exception:  # pragma: no cover - defensive
        transformed = x_row

    vector = np.asarray(transformed, dtype=float).reshape(-1)
    if vector.size != len(feature_names):
        feature_names = [f"feature_{i}" for i in range(vector.size)]

    if hasattr(estimator, "coef_"):
        weights = np.asarray(estimator.coef_).reshape(-1)
        contributions = weights * vector
        method = "linear coefficient x value"
    elif hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_).reshape(-1)
        contributions = importances * vector
        method = "global importance x local deviation (approximate)"
    else:
        return [], "not available for this algorithm"

    order = np.argsort(np.abs(contributions))[::-1][:top_k]
    rows: list[dict] = []
    for position in order:
        contribution = float(contributions[position])
        rows.append(
            {
                "feature": feature_names[position],
                "group": groups.get(feature_names[position], "dataset"),
                "value": round(float(vector[position]), 6),
                "contribution": round(contribution, 6),
                "direction": "increases risk" if contribution >= 0 else "decreases risk",
            }
        )
    return rows, method
