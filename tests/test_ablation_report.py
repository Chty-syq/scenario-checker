from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from scenario_checker.ablation import Budget
from scenario_checker.ablation_report import depth_components, evaluate_all
from scenario_checker.dataset import obj, scene
from scenario_checker.metrics import geometry_metrics_v2
from scenario_checker.schema import read_json, write_json


def test_hidden_evaluation_is_blocked_during_reconstruction(tmp_path):
    write_json(tmp_path / "state.json", {"status": "running", "jobs": {"a": {"status": "completed"}, "b": {"status": "running"}}})
    with pytest.raises(ValueError, match="finish before private evaluation"):
        evaluate_all(tmp_path)
    assert not (tmp_path / "evaluation").exists()


def test_depth_decomposition_separates_unobserved_translation():
    truth = scene([obj("box", "red", [0, 0, 1], [1, 1, 1])])
    candidate = scene([obj("box", "red", [0, -1, 1], [1, 1, 1])])
    geometry = geometry_metrics_v2(truth, candidate)
    result = depth_components(truth, candidate, geometry, {"position": [0, -8, 1], "target": [0, 0, 1]})
    assert result["view_parallel_center_error_m"] == 1
    assert result["view_perpendicular_center_error_m"] == 0


def test_network_budget_is_shared_and_atomic_across_workers(tmp_path):
    write_json(tmp_path / "request_budget.json", {"maximum_network_attempts": 3, "attempts": []})
    budget = Budget(tmp_path, Event())
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: budget.reserve(tmp_path / f"attempt_{i}"), range(30)))
    assert sum(results) == 3
    assert len(read_json(tmp_path / "request_budget.json")["attempts"]) == 3
