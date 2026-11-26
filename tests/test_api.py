from copy import deepcopy
import json
from pathlib import Path

import httpx
from openai import OpenAI
from PIL import Image
import pytest

from scenario_checker.api import ApiConfig, ModelRunError, build_request, call_model, parse_response
from scenario_checker.dataset import protocol
from scenario_checker.schema import read_json, write_json


@pytest.fixture
def public_packet(tmp_path):
    packet = tmp_path / "public"
    packet.mkdir()
    spec = protocol(32, 8)
    write_json(packet / "observation.json", {
        "schema_version": 1, "resolution": 32,
        "coordinate_system": spec["coordinate_system"], "palette_srgb": spec["palette_srgb"],
        "render_settings": {"samples": 8, "seed": 42},
        "cameras": spec["cameras"][:1], "images": ["front.png"],
    })
    (packet / "prompt.txt").write_text("Reconstruct the scene as JSON.")
    Image.new("RGB", (32, 32), "white").save(packet / "front.png")
    return packet


def response_body(candidate=None):
    return {
        "id": "resp_test", "object": "response", "created_at": 1,
        "status": "completed", "model": "gpt-6-astra",
        "output": [{"type": "message", "id": "msg_test", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "annotations": [], "text": json.dumps(candidate or {"schema_version": 1, "objects": []})}]}],
        "usage": {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 10}},
    }


def sdk(handler, key="sk-test-not-a-real-key"):
    return OpenAI(api_key=key, max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_only_explicit_public_inputs_enter_request(public_packet):
    (public_packet / "ground_truth.json").write_text('"PRIVATE_GEOMETRY_CANARY"')
    (public_packet / "held_45.png").write_text("PRIVATE_HELD_OUT_CANARY")
    (public_packet.parent / ".env").write_text("OPENAI_API_KEY=PRIVATE_CREDENTIAL_CANARY")
    request, audit = build_request(public_packet)
    body = json.dumps(request)
    assert "PRIVATE_" not in body
    assert request["model"] == "gpt-6-astra"
    assert request["tools"] == [] and request["store"] is False
    assert "previous_response_id" not in request
    assert audit["observed_views"] == ["front"]
    images = [p for p in request["input"][0]["content"] if p["type"] == "input_image"]
    assert len(images) == 1 and images[0]["image_url"].startswith("data:image/png;base64,")


@pytest.mark.parametrize("attack", ["extra_metadata", "held_out_camera", "path_traversal", "symlink_escape"])
def test_private_metadata_and_file_escape_are_rejected(public_packet, attack):
    metadata = read_json(public_packet / "observation.json")
    if attack == "extra_metadata":
        metadata["ground_truth"] = {"objects": []}
    elif attack == "held_out_camera":
        metadata["cameras"][0]["id"] = "held_45"
        metadata["images"] = ["held_45.png"]
    elif attack == "path_traversal":
        metadata["images"] = ["../front.png"]
    else:
        target = public_packet.parent / "outside.png"
        Image.new("RGB", (32, 32)).save(target)
        (public_packet / "front.png").unlink()
        (public_packet / "front.png").symlink_to(target)
    write_json(public_packet / "observation.json", metadata)
    with pytest.raises(ValueError):
        build_request(public_packet)


def test_feedback_sends_original_and_current_images_not_report(public_packet):
    write_json(public_packet / "current_scene.json", {"schema_version": 1, "objects": []})
    Image.new("RGB", (32, 32), "blue").save(public_packet / "current_front.png")
    (public_packet / "metrics.json").write_text('"DO_NOT_SEND_TEST_SCORE"')
    payload, audit = build_request(public_packet)
    images = [x for x in payload["input"][0]["content"] if x["type"] == "input_image"]
    assert len(images) == 2 and images[0]["image_url"] != images[1]["image_url"]
    assert "DO_NOT_SEND_TEST_SCORE" not in json.dumps(payload)
    assert audit["feedback"] is True


def test_dry_run_never_loads_credentials_or_calls_api(public_packet, tmp_path, monkeypatch):
    monkeypatch.setattr(ApiConfig, "from_env", lambda *a, **k: pytest.fail("credential access"))
    record = call_model(public_packet, tmp_path / "dry", dry_run=True)
    assert record["status"] == "prepared"
    assert not record["model_experiment"]
    assert not (tmp_path / "dry/candidate.json").exists()


def test_actual_sdk_serialization_and_response_receipt(public_packet, tmp_path):
    seen = []
    key = "sk-test-not-a-real-key"
    def handler(request):
        assert request.url.path == "/v1/responses"
        assert request.headers["authorization"] == "Bearer " + key
        assert key not in request.content.decode()
        body = json.loads(request.content)
        seen.append(body)
        assert body["text"]["format"]["strict"] is True
        return httpx.Response(200, json=response_body(), headers={"x-request-id": "req_test"})
    client = sdk(handler, key)
    try:
        record = call_model(public_packet, tmp_path / "call", config=ApiConfig(key), client=client)
    finally:
        client.close()
    assert len(seen) == 1
    assert record["status"] == "completed" and record["model_experiment"]
    assert record["usage"]["total_tokens"] == 130
    assert record["response_id"] == "resp_test" and record["request_id"] == "req_test"
    assert read_json(tmp_path / "call/candidate.json")["objects"] == []
    assert all(key not in file.read_text() for file in (tmp_path / "call").glob("*.json"))


def test_auth_failure_is_recorded_once_and_credentials_are_redacted(public_packet, tmp_path):
    key = "sk-test-not-a-real-key"
    attempts = []
    def handler(request):
        attempts.append(1)
        return httpx.Response(401, json={"error": {"message": "Invalid API key: " + key, "type": "invalid_request_error", "code": "invalid_api_key"}})
    client = sdk(handler, key)
    try:
        with pytest.raises(ModelRunError) as error:
            call_model(public_packet, tmp_path / "failure", config=ApiConfig(key), client=client)
    finally:
        client.close()
    assert key not in str(error.value)
    receipt = read_json(tmp_path / "failure/call.json")
    assert len(attempts) == 1
    assert receipt["status"] == "failed" and receipt["error"]["http_status"] == 401
    assert key not in json.dumps(receipt)
    assert not (tmp_path / "failure/candidate.json").exists()


@pytest.mark.parametrize("problem", ["incomplete", "refusal", "invalid_json", "invalid_geometry", "wrong_model"])
def test_bad_model_responses_cannot_become_successful_candidates(public_packet, tmp_path, problem):
    data = response_body()
    if problem == "incomplete":
        data["status"] = "incomplete"
        data["incomplete_details"] = {"reason": "max_output_tokens"}
    elif problem == "refusal":
        data["output"][0]["content"] = [{"type": "refusal", "refusal": "Refused"}]
    elif problem == "invalid_json":
        data["output"][0]["content"][0]["text"] = "```json\n{}\n```"
    elif problem == "invalid_geometry":
        data["output"][0]["content"][0]["text"] = '{"schema_version":1,"objects":[{"type":"sphere","color":"red","position":[0,0,0],"size":[1,2,1],"yaw_deg":0}]}'
    else:
        data["model"] = "different-model"
    client = sdk(lambda request: httpx.Response(200, json=data))
    try:
        with pytest.raises(ModelRunError):
            call_model(public_packet, tmp_path / problem, client=client)
    finally:
        client.close()
    assert read_json(tmp_path / problem / "call.json")["status"] == "failed"
    assert (tmp_path / problem / "response.json").exists()
    assert not (tmp_path / problem / "candidate.json").exists()


def test_environment_takes_precedence_and_key_is_not_in_repr(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=file-secret\n")
    monkeypatch.setenv("OPENAI_API_KEY", "process-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    config = ApiConfig.from_env(env)
    assert config.api_key == "process-secret"
    assert "process-secret" not in repr(config)


def test_missing_key_does_not_create_a_call_directory(public_packet, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelRunError, match="missing"):
        ApiConfig.from_env(tmp_path / "absent.env")


def test_existing_call_is_never_overwritten(public_packet, tmp_path):
    path = tmp_path / "existing"
    call_model(public_packet, path, dry_run=True)
    first = (path / "call.json").read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        call_model(public_packet, path, dry_run=True)
    assert (path / "call.json").read_bytes() == first
