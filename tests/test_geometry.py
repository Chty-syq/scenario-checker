from copy import deepcopy

import pytest

from scenario_checker.dataset import obj, pilot_scenes, scene
from scenario_checker.metrics import geometry_metrics


def test_identical_geometry_is_perfect():
    target = pilot_scenes()["01_separated"]
    result = geometry_metrics(target, target)
    assert result["count_absolute_error"] == 0
    assert result["matched_center_error_m"] == 0
    assert result["matched_size_mae_m"] == 0
    assert result["relation_accuracy"] == 1
    assert result["object_recall"] == 1


def test_reordering_does_not_change_correspondence():
    target = pilot_scenes()["01_separated"]
    candidate = deepcopy(target)
    candidate["objects"].reverse()
    assert geometry_metrics(target, candidate)["matched_center_error_m"] == 0


def test_missing_object_is_not_hidden_by_perfect_matched_positions():
    target = pilot_scenes()["01_separated"]
    candidate = deepcopy(target)
    candidate["objects"].pop()
    result = geometry_metrics(target, candidate)
    assert result["matched_center_error_m"] == 0
    assert result["matched_count"] == 2
    assert result["missing_count"] == 1
    assert result["object_recall"] == pytest.approx(2 / 3)
    assert result["relation_accuracy"] == pytest.approx(1 / 3)


def test_same_count_can_still_have_missing_and_extra_objects():
    target = pilot_scenes()["01_separated"]
    candidate = deepcopy(target)
    candidate["objects"][0]["color"] = "green"
    result = geometry_metrics(target, candidate)
    assert result["count_absolute_error"] == 0
    assert result["missing_count"] == result["extra_count"] == 1


def test_repeated_colors_use_best_assignment():
    target = scene([obj("box", "red", [-1, 0, 1], [1, 1, 1]), obj("box", "red", [1, 0, 1], [1, 1, 1])])
    candidate = deepcopy(target)
    candidate["objects"].reverse()
    assert geometry_metrics(target, candidate)["matched_center_error_m"] == 0


def test_wrong_type_is_counted_even_when_color_matches():
    target = pilot_scenes()["03_depth_ambiguity"]
    candidate = deepcopy(target)
    candidate["objects"][0]["type"] = "sphere"
    result = geometry_metrics(target, candidate)
    assert result["matched_count"] == 1
    assert result["type_accuracy_on_reference_objects"] == 0


def test_empty_prediction_reports_missing_and_undefined_conditional_metrics():
    result = geometry_metrics(pilot_scenes()["01_separated"], scene([]))
    assert result["missing_count"] == 3
    assert result["matched_center_error_m"] is None
    assert result["relation_accuracy"] == 0


def test_single_object_has_no_pairwise_relation_score():
    target = pilot_scenes()["03_depth_ambiguity"]
    assert geometry_metrics(target, target)["relation_accuracy"] is None
