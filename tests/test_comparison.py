from pathlib import Path

import pytest

from scenario_checker.report import compare_trials
from scenario_checker.schema import write_json


def make_trial(directory, condition="single", effort="medium", reference_hash="same-scene"):
    write_json(directory / "trial.json", {"status": "completed", "model_experiment": True})
    write_json(directory / "trajectory/run.json", {"reasoning_effort": effort, "max_output_tokens": 8192, "rounds": []})
    write_json(directory / "results.json", {
        "scene_id": "sample", "model": "gpt-6-astra", "condition": condition,
        "rounds": [{"round": 0, "metrics": {"protocol_sha256": "same-protocol", "reference_sha256": reference_hash}}],
        "final_round": 0,
    })
    return directory


@pytest.mark.parametrize("mismatch", ["effort", "reference", "duplicate_condition"])
def test_comparison_rejects_mixed_setup_before_writing_report(tmp_path, mismatch):
    a = make_trial(tmp_path / "a")
    b = make_trial(tmp_path / "b", condition="single" if mismatch == "duplicate_condition" else "multi", effort="high" if mismatch == "effort" else "medium", reference_hash="different" if mismatch == "reference" else "same-scene")
    with pytest.raises(ValueError):
        compare_trials([a, b], tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_comparison_rejects_prepared_request_as_model_result(tmp_path):
    a = make_trial(tmp_path / "a")
    write_json(a / "trial.json", {"status": "prepared", "model_experiment": False})
    with pytest.raises(ValueError, match="not a completed"):
        compare_trials([a], tmp_path / "report")
