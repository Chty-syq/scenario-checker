from pathlib import Path

from PIL import Image
import pytest

from scenario_checker.api import ApiConfig
from scenario_checker.challenge import run_challenge_job, screen_packet
from scenario_checker.schema import read_json, write_json


def test_screen_uses_only_public_images_and_strict_threshold(tmp_path):
    write_json(tmp_path / "observation.json", {"cameras": [{"id": "front"}]})
    Image.new("RGB", (32, 32), "red").save(tmp_path / "front.png")
    Image.new("RGB", (32, 32), "red").save(tmp_path / "current_front.png")
    result = screen_packet(tmp_path, 0.98)
    assert result["mean_iou"] == 1
    assert not result["eligible"]
    Image.new("RGB", (32, 32), "white").save(tmp_path / "current_front.png")
    result = screen_packet(tmp_path, 0.98)
    assert result["eligible"]
    assert not result["uses_ground_truth_geometry"]
    assert not result["uses_held_out_views"]
    assert not screen_packet(tmp_path, 0)["eligible"]


@pytest.mark.parametrize("eligible,rounds", [(True, 3), (False, 1)])
def test_challenge_fixed_feedback_before_hidden_evaluation(tmp_path, monkeypatch, eligible, rounds):
    events = []
    def export(dataset, sid, mode, output):
        write_json(output / "observation.json", {"images": ["front.png"]})
        return output
    def call(observation, output, **kwargs):
        events.append("call")
        return {"usage": {}, "response_id": "test"}
    def score(*args, **kwargs):
        events.append("evaluate")
        assert kwargs["geometry_version"] == "v2"
        return {}
    monkeypatch.setattr("scenario_checker.challenge.export_observation", export)
    monkeypatch.setattr("scenario_checker.challenge.call_model", call)
    monkeypatch.setattr("scenario_checker.challenge.feedback", lambda *a: tmp_path)
    monkeypatch.setattr("scenario_checker.challenge.screen_packet", lambda *a: {"eligible": eligible, "mean_iou": 0.5 if eligible else 1})
    monkeypatch.setattr("scenario_checker.challenge.evaluate", score)
    plan = {"dataset": "unreadable_private", "model": "gpt-6-astra", "effort": "medium", "max_output_tokens": 8192,
            "screening_threshold": 0.98, "feedback_rounds_if_eligible": 2}
    job = {"id": "test", "scene_id": "test", "mode": "single", "repeat": 1}
    out = tmp_path / "trial"
    result = run_challenge_job(plan, job, out, ApiConfig("test"))
    assert result["status"] == "completed"
    assert events == ["call"] * rounds + ["evaluate"] * rounds
    saved = read_json(out / "results.json")
    assert saved["final_round"] == rounds - 1
    with pytest.raises(ValueError, match="will not be replayed"):
        run_challenge_job(plan, job, out, ApiConfig("test"))
