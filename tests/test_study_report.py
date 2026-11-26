import math

import pytest

from scenario_checker.study_report import METRICS, candidate_signature, feedback_transition, group_results, macro_statistics, stats
from scenario_checker.schema import write_json


def row(scene, condition, value, status="completed", signature="same"):
    result = {"scene_id": scene, "condition": condition, "status": status}
    if status == "completed":
        result.update(final={key: value for key in METRICS}, candidate_signature=signature, feedback_rounds=0)
    return result


def test_repeat_standard_deviation_is_sample_sd():
    result = stats([0.5, 0.7, 0.9])
    assert result["n"] == 3
    assert result["mean"] == pytest.approx(0.7)
    assert result["sd"] == pytest.approx(0.2)
    assert stats([0.5])["sd"] is None
    assert stats([None, None])["mean"] is None
    with pytest.raises(ValueError):
        stats([math.nan])


def test_failed_runs_remain_in_denominator_and_do_not_become_zero_metrics():
    rows = [row("a", "single", 0.5), row("a", "single", 0.9), row("a", "single", None, status="failed")]
    group = group_results(rows, ["a"], 3)[0]
    assert group["completed"] == 2 and group["failed"] == 1
    assert group["success_rate"] == pytest.approx(2 / 3)
    assert group["metrics"]["held_out_iou"]["mean"] == pytest.approx(0.7)
    assert group["metrics"]["held_out_iou"]["n"] == 2


def test_macro_weights_scenes_equally_despite_missing_repeats():
    rows = [row("a", "single", 0.2)] * 3 + [row("b", "single", 0.8)]
    groups = group_results(rows, ["a", "b"], 3)
    macro = macro_statistics(groups)["single"]["held_out_iou"]
    assert macro["mean"] == pytest.approx(0.5)
    assert macro["n"] == 2


def test_tradeoff_requires_meaningful_changes_in_both_directions():
    before = {"primary_input_iou": 0.8, "held_out_iou": 0.8}
    after = {"primary_input_iou": 0.9, "held_out_iou": 0.7}
    assert feedback_transition(before, after, 0.005)["input_improved_test_worsened"]
    after["held_out_iou"] = 0.799
    assert not feedback_transition(before, after, 0.005)["input_improved_test_worsened"]


def test_geometry_identity_ignores_object_order_and_integer_float_representation(tmp_path):
    a = {"type": "box", "color": "red", "position": [0, 0, 1], "size": [2, 2, 2], "yaw_deg": 0}
    b = {**a, "color": "blue", "position": [2.0, 0.0, 1.0]}
    write_json(tmp_path / "a.json", {"schema_version": 1, "objects": [a, b]})
    write_json(tmp_path / "b.json", {"schema_version": 1, "objects": [b, {**a, "position": [0.0, 0.0, 1.0]}]})
    assert candidate_signature(tmp_path / "a.json") == candidate_signature(tmp_path / "b.json")


def test_color_correction_is_not_a_geometry_change(tmp_path):
    a = {"type": "sphere", "color": "orange", "position": [0, 0, 1], "size": [2, 2, 2], "yaw_deg": 0}
    b = {**a, "color": "yellow"}
    write_json(tmp_path / "a.json", {"schema_version": 1, "objects": [a]})
    write_json(tmp_path / "b.json", {"schema_version": 1, "objects": [b]})
    assert candidate_signature(tmp_path / "a.json") != candidate_signature(tmp_path / "b.json")
    assert candidate_signature(tmp_path / "a.json", include_color=False) == candidate_signature(tmp_path / "b.json", include_color=False)
