from pathlib import Path

import pytest

from scenario_checker.api import ApiConfig, ModelRunError, sha256
from scenario_checker.experiment import evaluate
from scenario_checker.model_run import reconstruct, trial
from scenario_checker.schema import read_json, write_json


def test_fixed_rounds_finish_before_any_evaluation(tmp_path, monkeypatch):
    events = []
    def export(dataset, scene_id, condition, output):
        events.append("export")
        output.mkdir(parents=True)
        return output
    def run(observation, output, **kwargs):
        assert kwargs["feedback_rounds"] == 2
        rounds = []
        for index in range(3):
            events.append(f"generate_{index}")
            directory = output / f"round_{index:02d}"
            directory.mkdir(parents=True)
            rounds.append({"index": index, "directory": directory.name, "usage": {}})
        return {"status": "completed", "rounds": rounds}
    def score(dataset, scene_id, candidate, output, **kwargs):
        index = int(candidate.parent.name.split("_")[1])
        events.append(f"evaluate_{index}")
        return {"model_experiment": True}
    monkeypatch.setattr("scenario_checker.model_run.find_blender", lambda *a: "unused")
    monkeypatch.setattr("scenario_checker.model_run.export_observation", export)
    monkeypatch.setattr("scenario_checker.model_run.reconstruct", run)
    monkeypatch.setattr("scenario_checker.model_run.evaluate", score)
    monkeypatch.setattr("scenario_checker.report.build_model_report", lambda *a: None)
    result = trial(tmp_path / "private", "sample", "single_feedback", tmp_path / "trial", config=ApiConfig("test"))
    assert events == ["export", "generate_0", "generate_1", "generate_2", "evaluate_0", "evaluate_1", "evaluate_2"]
    assert result["status"] == "completed"


def test_failed_trajectory_never_runs_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr("scenario_checker.model_run.find_blender", lambda *a: "unused")
    monkeypatch.setattr("scenario_checker.model_run.export_observation", lambda *a: tmp_path)
    def fail(*args, **kwargs):
        raise ModelRunError("incomplete output")
    monkeypatch.setattr("scenario_checker.model_run.reconstruct", fail)
    monkeypatch.setattr("scenario_checker.model_run.evaluate", lambda *a, **k: pytest.fail("test scores read before completion"))
    with pytest.raises(ModelRunError):
        trial(tmp_path, "sample", "single", tmp_path / "trial", config=ApiConfig("test"))
    assert read_json(tmp_path / "trial/trial.json")["status"] == "failed"


def test_tampered_candidate_cannot_claim_api_provenance(tmp_path):
    from scenario_checker.dataset import generate
    generate(tmp_path / "dataset")
    candidate = tmp_path / "candidate.json"
    write_json(candidate, {"schema_version": 1, "objects": []})
    receipt = tmp_path / "call.json"
    write_json(receipt, {"status": "completed", "model_experiment": True, "candidate_sha256": "different", "observed_views": ["front"]})
    with pytest.raises(ValueError, match="does not match"):
        evaluate(tmp_path / "dataset", "01_separated", candidate, tmp_path / "eval", model_call=receipt)
    assert not (tmp_path / "eval").exists()
