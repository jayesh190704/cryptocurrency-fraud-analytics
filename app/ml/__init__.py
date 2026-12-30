"""Machine-learning layer.

Deliberately free of Flask and request state: everything here operates on NumPy
arrays, plain scikit-learn estimators and a short list of dataclasses.  That
keeps the algorithms independently unit-testable and reusable from a CLI job, a
background worker or the request cycle alike.

Public surface
--------------
``build_feature_set``
    Turn a stored dataset into an aligned feature matrix (dataset features +
    engineered graph / temporal features) ready for training.
``train``
    Fit one of the supported classifiers and measure it on a held-out split.
``explain_prediction``
    Produce the per-prediction feature contributions shown in the UI.
``explainable_risk``
    Combine the model probability with transparent rules into a 0-100 score.
"""

from __future__ import annotations

from app.ml.evaluation import classification_metrics, curve_points
from app.ml.features import FeatureSet, build_feature_set
from app.ml.scoring import (
    DEFAULT_RISK_CONFIG,
    RiskConfig,
    RiskBreakdown,
    combine_risk,
    explainable_risk,
    local_contributions,
)
from app.ml.training import (
    ALGORITHMS,
    DEFAULT_HYPERPARAMETERS,
    SUPERVISED_ALGORITHMS,
    TrainedModel,
    TrainingError,
    train,
)

__all__ = [
    "ALGORITHMS",
    "DEFAULT_HYPERPARAMETERS",
    "DEFAULT_RISK_CONFIG",
    "FeatureSet",
    "RiskBreakdown",
    "RiskConfig",
    "SUPERVISED_ALGORITHMS",
    "TrainedModel",
    "TrainingError",
    "build_feature_set",
    "classification_metrics",
    "combine_risk",
    "curve_points",
    "explainable_risk",
    "local_contributions",
    "train",
]
