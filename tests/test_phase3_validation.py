"""Database-independent Phase 3 graph and ML validation tests."""

from __future__ import annotations

import pytest

from app.services import graph_service, trace_service
from app.ml.training import _temporal_split
import numpy as np


@pytest.mark.parametrize("payload", [[], "invalid", 42])
def test_graph_rejects_non_object_payload(payload):
    with pytest.raises(ValueError, match="JSON object"):
        graph_service.parse_params(payload)


def test_graph_rejects_invalid_time_step_range():
    with pytest.raises(ValueError, match="time_step_min"):
        graph_service.parse_params({
            "graph_type": "transaction",
            "time_step_min": 10,
            "time_step_max": 2,
        })


def test_graph_rejects_invalid_include_metrics():
    with pytest.raises(ValueError, match="include_metrics"):
        graph_service.parse_params({
            "graph_type": "transaction",
            "include_metrics": "yes",
        })


@pytest.mark.parametrize("payload", [[], "invalid", 42])
def test_trace_rejects_non_object_payload(payload):
    with pytest.raises(ValueError, match="JSON object"):
        trace_service.parse_params(payload)


def test_trace_rejects_missing_seed():
    with pytest.raises(ValueError, match="starting"):
        trace_service.parse_params({
            "graph_type": "transaction",
            "seed": "",
        })


def test_temporal_split_keeps_later_test_rows_out_of_training():
    X = np.arange(20).reshape(20, 1)
    y = np.array([0, 0, 1, 1] * 5)
    time_steps = np.array([1] * 5 + [2] * 5 + [3] * 5 + [4] * 5)

    X_train, X_test, y_train, y_test = _temporal_split(
        X,
        y,
        time_steps,
        test_size=0.25,
    )

    assert X_train.max() < X_test.min()
    assert set(np.unique(y_train).tolist()) == {0, 1}
    assert set(np.unique(y_test).tolist()) == {0, 1}
