from collections import Counter
from pathlib import Path

import pytest

from scenario_checker.api import ApiConfig
from scenario_checker.dataset import generate
from scenario_checker.schema import read_json, write_json
from scenario_checker.study import create_study, reconcile_jobs, run_study, verify_study_inputs


def test_plan_is_balanced_and_repeat_indices_do_not_change_prompts(tmp_path):
    dataset = tmp_path / "dataset"
    generate(dataset)
    first = create_study(dataset, tmp_path / "study1")
    second = create_study(dataset, tmp_path / "study2")
    assert first["total_trajectories"] == 36
    assert first["planned_total_api_calls"] == 72
    counts = Counter((j["scene_id"], j["condition"]) for j in first["jobs"])
    assert set(counts.values()) == {3}
    assert first["execution_order"] == second["execution_order"]
    assert len(set(first["execution_order"])) == 36


def test_changed_target_rejects_run_before_api_access(tmp_path):
    dataset = tmp_path / "dataset"
    generate(dataset)
    study = create_study(dataset, tmp_path / "study")
    path = dataset / "ground_truth/01_separated.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Ground truth changed"):
        verify_study_inputs(study)


def test_interrupted_billable_attempt_is_not_automatically_replayed(tmp_path):
    directory = tmp_path / "trial"
    write_json(directory / "trial.json", {"status": "running"})
    write_json(directory / "trajectory/round_00/call.json", {"status": "submitted"})
    study = {"jobs": [{"directory": str(directory), "status": "running"}]}
    reconcile_jobs(study)
    assert study["jobs"][0]["status"] == "interrupted"
    assert read_json(directory / "trajectory/round_00/call.json")["status"] == "submitted"


def test_resuming_completed_study_does_not_make_duplicate_calls(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    generate(dataset)
    output = tmp_path / "study"
    create_study(dataset, output, repeats=1)
    attempts = []
    def fake_trial(dataset, scene_id, condition, directory, **kwargs):
        attempts.append((scene_id, condition))
        write_json(Path(directory) / "trial.json", {"status": "completed"})
    monkeypatch.setattr("scenario_checker.study.trial", fake_trial)
    monkeypatch.setattr("scenario_checker.study.find_blender", lambda *args: "unused")
    monkeypatch.setattr("scenario_checker.study.validate_completed", lambda *args, **kwargs: None)
    result = run_study(output, config=ApiConfig("fake-test-key"))
    assert result["status"] == "completed" and len(attempts) == 12
    run_study(output, config=ApiConfig("fake-test-key"))
    assert len(attempts) == 12


def test_failure_is_kept_in_denominator_without_replacement(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    generate(dataset)
    output = tmp_path / "study"
    create_study(dataset, output, repeats=1)
    attempts = []
    def fake_trial(dataset, scene_id, condition, directory, **kwargs):
        attempts.append((scene_id, condition))
        write_json(Path(directory) / "trial.json", {"status": "failed" if condition == "single" else "completed"})
        if condition == "single":
            raise RuntimeError("invalid scene output")
    monkeypatch.setattr("scenario_checker.study.trial", fake_trial)
    monkeypatch.setattr("scenario_checker.study.find_blender", lambda *args: "unused")
    monkeypatch.setattr("scenario_checker.study.validate_completed", lambda *args, **kwargs: None)
    result = run_study(output, config=ApiConfig("fake-test-key"))
    assert result["status"] == "completed_with_failures"
    assert sum(j["status"] == "failed" for j in result["jobs"]) == 3
    assert len(result["jobs"]) == len(attempts) == 12
    run_study(output, config=ApiConfig("fake-test-key"))
    assert len(attempts) == 12
