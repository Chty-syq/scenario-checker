from copy import deepcopy

import pytest

from scenario_checker.dataset import obj, pilot_scenes, scene
from scenario_checker.metrics import appearance_metrics, geometry_metrics_v2, match_objects_geometry


def test_color_change_leaves_every_geometric_metric_unchanged():
    target = pilot_scenes()["02_occlusion"]
    candidate = deepcopy(target)
    candidate["objects"][2]["color"] = "orange"
    result = geometry_metrics_v2(target, candidate)
    assert result == geometry_metrics_v2(target, target)
    assert appearance_metrics(target, candidate, result)["matched_color_accuracy"] == pytest.approx(2 / 3)


def test_type_not_used_as_assignment_cost():
    target = pilot_scenes()["03_depth_ambiguity"]
    candidate = deepcopy(target)
    candidate["objects"][0]["type"] = "sphere"
    result = geometry_metrics_v2(target, candidate)
    assert result["matched_center_error_m"] == 0
    assert result["type_accuracy_on_reference_objects"] == 0


def test_missing_geometry_is_counted_even_when_other_pairs_exact():
    target = pilot_scenes()["01_separated"]
    candidate = deepcopy(target)
    candidate["objects"].pop()
    result = geometry_metrics_v2(target, candidate)
    assert result["missing_count"] == 1
    assert result["matched_center_error_m"] == 0
    assert result["relation_accuracy"] == pytest.approx(1 / 3)
    assert "object_recall" not in result


def test_global_assignment_beats_nearest_first_greedy():
    target = scene([obj("box", "red", [0, 0, 0], [1, 1, 1]), obj("box", "red", [2, 0, 0], [1, 1, 1])])
    candidate = scene([obj("box", "blue", [1, 0, 0], [1, 1, 1]), obj("box", "blue", [-2, 0, 0], [1, 1, 1])])
    pairs, cost, ties = match_objects_geometry(target["objects"], candidate["objects"])
    assert pairs == [(0, 1), (1, 0)]
    assert cost == 3
    assert ties == 1


def test_reordering_and_duplicate_geometry_ties():
    target = pilot_scenes()["01_separated"]
    candidate = deepcopy(target)
    candidate["objects"].reverse()
    result = geometry_metrics_v2(target, candidate)
    assert result["matched_center_error_m"] == 0
    assert result["relation_accuracy"] == 1
    duplicate = scene([obj("box", "red", [0, 0, 0], [1, 1, 1]), obj("sphere", "blue", [0, 0, 0], [1, 1, 1])])
    assert geometry_metrics_v2(duplicate, duplicate)["optimal_assignment_count"] == 2


def test_empty_prediction_has_no_conditional_position_score():
    result = geometry_metrics_v2(pilot_scenes()["01_separated"], scene([]))
    assert result["missing_count"] == 3
    assert result["matched_center_error_m"] is None
    assert result["relation_accuracy"] == 0
