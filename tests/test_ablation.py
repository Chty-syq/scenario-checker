from copy import deepcopy
import json
from pathlib import Path
from threading import Event

import httpx
from openai import OpenAI
from PIL import Image
import numpy as np
import pytest

from scenario_checker import ablation_api
from scenario_checker.ablation import Budget, EXTRA_CAMERA, run_branch
from scenario_checker.api import ApiConfig, ModelRunError, sha256
from scenario_checker.dataset import protocol
from scenario_checker.schema import read_json, write_json


def public_packet(tmp_path, arm, multi=False):
    packet = tmp_path / "packet"
    packet.mkdir()
    spec = protocol(32, 8)
    cameras = spec["cameras"][:3 if multi else 1]
    if arm == "extra_view":
        cameras += [EXTRA_CAMERA]
    write_json(packet / "observation.json", {
        "schema_version": 1, "resolution": 32, "coordinate_system": spec["coordinate_system"],
        "palette_srgb": spec["palette_srgb"], "render_settings": {"samples": 8, "seed": 42},
        "cameras": cameras, "images": [c["id"] + ".png" for c in cameras]})
    (packet / "prompt.txt").write_text("Only public evidence.")
    write_json(packet / "current_scene.json", {"schema_version": 1, "objects": []})
    for c in cameras:
        for prefix in ["", "current_", "difference_"]:
            Image.new("RGB", (32, 32), "red").save(packet / f"{prefix}{c['id']}.png")
    return packet


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("arm", ablation_api.ARMS)
def test_arm_has_exact_image_evidence_and_no_private_data(tmp_path, arm, multi):
    packet = public_packet(tmp_path, arm, multi)
    (packet / "ground_truth.json").write_text("PRIVATE_GEOMETRY_CANARY")
    (packet / "held_45.png").write_text("PRIVATE_HELDOUT_CANARY")
    (packet / "metrics.json").write_text("PRIVATE_SCORE_CANARY")
    request, audit = ablation_api.build_request(packet, arm)
    nviews = (3 if multi else 1) + (arm == "extra_view")
    multiplier = {"repeat_only": 1, "render_feedback": 2, "difference_feedback": 3, "extra_view": 2}[arm]
    assert sum(c["type"] == "input_image" for c in request["input"][0]["content"]) == nviews * multiplier
    encoded = json.dumps(request)
    assert "PRIVATE_" not in encoded and "held_" not in encoded
    assert request["tools"] == [] and request["store"] is False
    assert "previous_response_id" not in request
    names = [i["name"] for i in audit["input_files"]]
    if arm == "repeat_only":
        assert not any(n.startswith(("current_", "difference_")) and n.endswith(".png") for n in names)
    assert any(n.startswith("difference_") for n in names) == (arm == "difference_feedback")


@pytest.mark.parametrize("attack", ["hidden_camera", "extra_metadata", "extra_in_wrong_arm", "escaping_image"])
def test_private_evidence_is_rejected(tmp_path, attack):
    packet = public_packet(tmp_path, "render_feedback")
    meta = read_json(packet / "observation.json")
    if attack == "hidden_camera":
        meta["cameras"][0]["id"] = "held_45"
        meta["images"] = ["held_45.png"]
    elif attack == "extra_metadata":
        meta["ground_truth"] = {}
    elif attack == "extra_in_wrong_arm":
        meta["cameras"].append(EXTRA_CAMERA)
        meta["images"].append("extra.png")
    else:
        (packet / "front.png").rename(tmp_path / "outside.png")
        (packet / "front.png").symlink_to(tmp_path / "outside.png")
    write_json(packet / "observation.json", meta)
    with pytest.raises(ValueError):
        ablation_api.build_request(packet, "render_feedback")


def test_difference_legend_matches_public_pixel_calculation(tmp_path):
    a = np.array([[[255, 255, 255], [255, 0, 0], [255, 255, 255], [255, 0, 0]]], dtype=np.uint8)
    b = np.array([[[255, 255, 255], [255, 255, 255], [0, 0, 255], [0, 0, 255]]], dtype=np.uint8)
    Image.fromarray(a).save(tmp_path / "a.png")
    Image.fromarray(b).save(tmp_path / "b.png")
    ablation_api.difference_map(tmp_path / "a.png", tmp_path / "b.png", tmp_path / "difference.png")
    with Image.open(tmp_path / "difference.png") as im:
        assert np.asarray(im).tolist() == [[[255, 255, 255], [230, 40, 40], [30, 90, 230], [180, 40, 200]]]


def test_repeat_packet_never_invokes_renderer(tmp_path, monkeypatch):
    packet = public_packet(tmp_path, "repeat_only")
    monkeypatch.setattr(ablation_api, "render", lambda *a, **k: pytest.fail("repeat-only rendered a candidate"))
    out = ablation_api.make_packet(packet, packet / "current_scene.json", tmp_path / "new", "repeat_only")
    assert not (out / "current_front.png").exists()
    assert (out / "front.png").read_bytes() == (packet / "front.png").read_bytes()


def test_api_receipt_is_actual_sdk_request_and_candidate(tmp_path):
    packet = public_packet(tmp_path, "difference_feedback")
    def handler(request):
        body = json.loads(request.content)
        assert len([x for x in body["input"][0]["content"] if x["type"] == "input_image"]) == 3
        assert body["text"]["format"]["strict"]
        return httpx.Response(200, json={"id": "resp_ablation", "object": "response", "created_at": 1,
            "status": "completed", "model": "gpt-6-astra", "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "annotations": [], "text": '{"schema_version":1,"objects":[]}'}]}],
            "usage": {"input_tokens": 12, "output_tokens": 10, "total_tokens": 22}})
    with OpenAI(api_key="sk-test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        receipt = ablation_api.call_model(packet, "difference_feedback", tmp_path / "call", config=ApiConfig("sk-test"), client=client)
    assert receipt["model_experiment"] and receipt["status"] == "completed"
    assert receipt["candidate_sha256"] == sha256((tmp_path / "call/candidate.json").read_bytes())


def branch_fixture(tmp_path, monkeypatch, fail_first=False):
    baseline = tmp_path / "baselines/base/candidate.json"
    write_json(baseline, {"schema_version": 1, "objects": []})
    write_json(tmp_path / "request_budget.json", {"maximum_network_attempts": 4, "attempts": []})
    calls = []
    def packet(source, current, output, arm, blender):
        write_json(output / "current_scene.json", read_json(current))
    def call(packet, arm, output, *args, **kwargs):
        calls.append(output)
        if fail_first and len(calls) == 1:
            write_json(output / "call.json", {"status": "failed", "transport_failure": True})
            raise ModelRunError("Connection interrupted")
        write_json(output / "candidate.json", read_json(packet / "current_scene.json"))
        write_json(output / "call.json", {"status": "completed", "candidate_sha256": sha256((output / "candidate.json").read_bytes()), "response_id": f"r{len(calls)}"})
    monkeypatch.setattr("scenario_checker.ablation.make_packet", packet)
    monkeypatch.setattr("scenario_checker.ablation.call_model", call)
    plan = {"model": "gpt-6-astra", "effort": "medium", "max_output_tokens": 8192, "max_attempts_per_round": 2}
    job = {"id": "branch", "baseline_id": "base", "arm": "render_feedback"}
    return plan, job, calls


def test_branches_use_fixed_two_calls_and_resume_without_replay(tmp_path, monkeypatch):
    plan, job, calls = branch_fixture(tmp_path, monkeypatch)
    stop = Event()
    budget = Budget(tmp_path, stop)
    assert run_branch(tmp_path, plan, job, object(), budget, stop)["status"] == "completed"
    assert len(calls) == 2
    assert run_branch(tmp_path, plan, job, object(), budget, stop)["status"] == "completed"
    assert len(calls) == 2
    history = read_json(tmp_path / "branches/branch/trajectory.json")
    assert history["initial_sha256"] == sha256((tmp_path / "baselines/base/candidate.json").read_bytes())


def test_transport_resume_preserves_failure_and_requires_explicit_flag(tmp_path, monkeypatch):
    plan, job, calls = branch_fixture(tmp_path, monkeypatch, fail_first=True)
    stop = Event()
    assert run_branch(tmp_path, plan, job, object(), Budget(tmp_path, stop), stop)["status"] == "paused_transport"
    stop = Event()
    assert run_branch(tmp_path, plan, job, object(), Budget(tmp_path, stop), stop)["status"] == "paused_transport"
    assert len(calls) == 1
    stop = Event()
    result = run_branch(tmp_path, plan, job, object(), Budget(tmp_path, stop), stop, retry_transport=True)
    assert result["status"] == "completed" and len(calls) == 3
    assert read_json(tmp_path / "branches/branch/round_01/attempt_01/call.json")["status"] == "failed"
    assert read_json(tmp_path / "branches/branch/round_01/attempt_02/call.json")["status"] == "completed"
