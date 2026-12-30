"""Explainable risk-scoring tests.

Confirms the three risk quantities stay distinct, that the blend is
configurable, and that per-feature attribution returns a method label (exact for
linear models, explicitly approximate for trees).
"""

from __future__ import annotations

import pytest

from app.ml import training as T
from app.ml.features import build_feature_set
from app.ml.scoring import (
    RiskConfig,
    categorise,
    combine_risk,
    explainable_risk,
    local_contributions,
    model_risk_score,
    rule_risk,
)
from app.services import dataset_service


def test_weights_are_normalised():
    config = RiskConfig(model_weight=3.0, rule_weight=1.0)

    assert config.model_weight == pytest.approx(0.75)
    assert config.rule_weight == pytest.approx(0.25)


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError):
        RiskConfig(high_threshold=30.0, medium_threshold=40.0)


def test_zero_weights_rejected():
    with pytest.raises(ValueError):
        RiskConfig(model_weight=0.0, rule_weight=0.0)


def test_from_overrides_ignores_unknown_keys():
    config = RiskConfig.from_overrides({"model_weight": 1, "rule_weight": 1, "unknown": 9})

    assert config.model_weight == pytest.approx(0.5)
    assert not hasattr(config, "unknown")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_weight": -1.0, "rule_weight": 1.0},
        {"high_threshold": 120.0, "medium_threshold": 40.0},
        {"fan_out_cap": -1.0},
    ],
)
def test_risk_config_rejects_invalid_ranges(kwargs):
    with pytest.raises(ValueError):
        RiskConfig(**kwargs)


def test_model_risk_score_scales_probability():
    assert model_risk_score(0.42) == pytest.approx(42.0)
    assert model_risk_score(None) == 0.0


def test_rule_risk_reports_contributions():
    score, contributions = rule_risk(label="illicit", risk_category="high", out_degree=2)

    rules = {item["rule"] for item in contributions}
    assert {"stored_label", "stored_risk_band", "fan_out"} <= rules
    assert 0.0 <= score <= 100.0


def test_rule_risk_sum_matches_unclamped_score():
    score, contributions = rule_risk(out_degree=3, in_degree=2)

    assert score == pytest.approx(sum(item["weight"] for item in contributions))


def test_rule_risk_fan_out_is_capped():
    config = RiskConfig(fan_out_cap=12.0)
    _, contributions = rule_risk(out_degree=100, config=config)

    fan_out = next(item for item in contributions if item["rule"] == "fan_out")
    assert fan_out["weight"] == pytest.approx(12.0)


def test_categorise_thresholds():
    assert categorise(85.0) == "high"
    assert categorise(50.0) == "medium"
    assert categorise(10.0) == "low"


def test_combine_risk_uses_config_weights():
    config = RiskConfig(model_weight=1.0, rule_weight=0.0)
    assert combine_risk(80.0, 20.0, config) == pytest.approx(80.0)


def test_explainable_risk_keeps_quantities_separate():
    breakdown = explainable_risk(0.9, label="illicit", out_degree=2)

    assert breakdown.model_score == pytest.approx(90.0)
    assert breakdown.rule_score >= 100.0 - 1e-6  # the illicit label alone pins it
    assert 0.0 <= breakdown.final_score <= 100.0
    assert breakdown.category in {"low", "medium", "high"}
    assert breakdown.model_weight + breakdown.rule_weight == pytest.approx(1.0)


@pytest.fixture()
def fitted(app, synthetic_import):
    feature_set = build_feature_set(dataset_service.get_import(synthetic_import))
    logistic = T.train(feature_set, T.ALGORITHM_LOGISTIC)
    forest = T.train(
        feature_set,
        T.ALGORITHM_RANDOM_FOREST,
        hyperparameters={"n_estimators": 20},
    )
    return feature_set, logistic, forest


def test_local_contributions_linear_method(fitted):
    feature_set, logistic, _ = fitted
    rows, method = local_contributions(
        logistic.pipeline,
        feature_set.matrix[:1],
        logistic.feature_names,
        logistic.groups,
    )

    assert method == "linear coefficient x value"
    assert rows
    assert len(rows) <= 8
    assert set(rows[0]) == {"feature", "group", "value", "contribution", "direction"}


def test_local_contributions_tree_method_is_labelled_approximate(fitted):
    feature_set, _, forest = fitted
    rows, method = local_contributions(
        forest.pipeline,
        feature_set.matrix[:1],
        forest.feature_names,
        forest.groups,
    )

    assert "approximate" in method
    assert rows


def test_local_contributions_unsupported_object():
    rows, method = local_contributions(object(), [[1.0, 2.0]], ["a", "b"], {})

    assert rows == []
    assert "not available" in method
