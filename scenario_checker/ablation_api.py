"""Public-only requests for paired feedback ablations; historical adapter unchanged."""
import base64
import json
from pathlib import Path
import time

import numpy as np
import openai
from PIL import Image

from .api import (ApiConfig, CAMERA_KEYS, DEFAULT_MODEL, ModelRunError, PUBLIC_KEYS,
                  _redact, now, parse_response, public_file, scene_json_schema, sha256)
from .experiment import PROMPT, white_background
from .renderer import render
from .schema import load_scene, read_json, write_json

ARMS = ("repeat_only", "render_feedback", "difference_feedback", "extra_view")
PUBLIC_IDS = {"front", "right", "top", "extra"}
REVISION = """\nRevise the current scene using the original reference images and the supplied camera parameters. Return the complete revised scene JSON. Reconsider primitive types, positions and dimensions when supported by the supplied evidence. Some camera names are labels rather than cardinal directions; use their numerical parameters. The current scene may contain errors. All diagnostic images, if supplied, refer only to the supplied observation cameras.\n"""
DIFFERENCE_LEGEND = "Diagnostic difference images are derived only from ORIGINAL REFERENCE and CURRENT RENDER pixels. White means no RGB difference above 8 levels; red means reference foreground missing from the current render; blue means extra current foreground; purple means RGB mismatch where both have foreground. Foreground is min(RGB) < 245. These diagnostic colors are NOT scene materials."


def read_observation(directory, arm):
    if arm not in ARMS:
        raise ValueError("Unknown ablation arm")
    public = read_json(public_file(directory, "observation.json"))
    if set(public) != PUBLIC_KEYS or public["schema_version"] != 1:
        raise ValueError("Unexpected public metadata")
    cameras = public["cameras"]
    if not cameras or any(set(c) != CAMERA_KEYS or c["id"] not in PUBLIC_IDS for c in cameras):
        raise ValueError("Only declared public cameras may be sent")
    ids = [c["id"] for c in cameras]
    expected = [["front"], ["front", "right", "top"]]
    if arm == "extra_view":
        expected = [x + ["extra"] for x in expected]
    if ids not in expected or public["images"] != [f"{v}.png" for v in ids]:
        raise ValueError("Public view set does not match this arm")
    return public


def difference_map(reference, current, destination):
    """Public RGB pixels only. No target geometry, object IDs or hidden masks."""
    with Image.open(reference) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.int16)
    with Image.open(current) as im:
        b = np.asarray(im.convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        raise ValueError("Difference-map image sizes differ")
    fa, fb = a.min(axis=-1) < 245, b.min(axis=-1) < 245
    changed = np.abs(a - b).max(axis=-1) > 8
    out = np.full(a.shape, 255, dtype=np.uint8)
    out[changed & fa & fb] = [180, 40, 200]
    out[changed & fa & ~fb] = [230, 40, 40]
    out[changed & ~fa & fb] = [30, 90, 230]
    Image.fromarray(out).save(destination)


def make_packet(observation, current, output, arm, blender=None):
    public = read_observation(observation, arm)
    output, observation = Path(output), Path(observation)
    if output.exists():
        raise ValueError("Refusing to overwrite ablation packet")
    output.mkdir(parents=True)
    write_json(output / "observation.json", public)
    for name in public["images"]:
        (output / name).write_bytes(public_file(observation, name).read_bytes())
    data = load_scene(current)
    write_json(output / "current_scene.json", data)
    (output / "prompt.txt").write_text(PROMPT + REVISION, encoding="utf-8")
    if arm != "repeat_only":
        spec = {"resolution": public["resolution"], **public["render_settings"],
                "palette_srgb": public["palette_srgb"], "cameras": public["cameras"]}
        render(data, spec, output / "current_render", blender=blender)
        for name in public["images"]:
            white_background(output / "current_render" / name, output / f"current_{name}")
            if arm == "difference_feedback":
                difference_map(output / name, output / f"current_{name}", output / f"difference_{name}")
    return output


def build_request(observation, arm, model=DEFAULT_MODEL, effort="medium", max_output_tokens=8192):
    if effort not in {"low", "medium", "high", "xhigh", "max"} or not 256 <= max_output_tokens <= 128000:
        raise ValueError("Invalid inference settings")
    observation = Path(observation)
    public = read_observation(observation, arm)
    prompt = public_file(observation, "prompt.txt").read_text(encoding="utf-8")
    content = [{"type": "input_text", "text": "Public observation metadata:\n" + json.dumps(public, ensure_ascii=False)}]
    inputs = []
    def add_image(name, label):
        path = public_file(observation, name)
        with Image.open(path) as im:
            if im.format != "PNG" or im.size != (public["resolution"], public["resolution"]):
                raise ValueError("Unexpected public image size or format")
            im.verify()
        raw = path.read_bytes()
        content.extend([{"type": "input_text", "text": label},
                        {"type": "input_image", "detail": "high", "image_url": "data:image/png;base64," + base64.b64encode(raw).decode()}])
        inputs.append({"name": name, "sha256": sha256(raw)})
    for name in public["images"]:
        add_image(name, f"Original reference view: {Path(name).stem}")
    path = public_file(observation, "current_scene.json")
    current = load_scene(path)
    content.append({"type": "input_text", "text": "Current scene JSON:\n" + json.dumps(current)})
    inputs.append({"name": "current_scene.json", "sha256": sha256(path.read_bytes())})
    if arm != "repeat_only":
        for name in public["images"]:
            add_image(f"current_{name}", f"Current reconstruction view: {Path(name).stem}")
    if arm == "difference_feedback":
        content.append({"type": "input_text", "text": DIFFERENCE_LEGEND})
        for name in public["images"]:
            add_image(f"difference_{name}", f"Diagnostic pixel difference: {Path(name).stem}")
    payload = {"model": model, "instructions": prompt, "input": [{"role": "user", "content": content}],
               "reasoning": {"effort": effort}, "max_output_tokens": max_output_tokens,
               "text": {"format": {"type": "json_schema", "name": "reconstructed_scene", "strict": True, "schema": scene_json_schema()}},
               "tools": [], "store": False}
    audit = {"arm": arm, "observed_views": [c["id"] for c in public["cameras"]], "input_files": inputs,
             "prompt_sha256": sha256(prompt.encode()), "observation_sha256": sha256((observation / "observation.json").read_bytes()),
             "request_sha256": sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()),
             "input_boundary": "Explicit public camera metadata, reference images and current JSON only; render/difference images depend on arm; no hidden target or test data, no tools/history"}
    return payload, audit


def call_model(observation, arm, output, model=DEFAULT_MODEL, effort="medium", max_output_tokens=8192, config=None, client=None):
    payload, audit = build_request(observation, arm, model, effort, max_output_tokens)
    config = config or ApiConfig.from_env()
    output = Path(output)
    if output.exists():
        raise ValueError("An existing API attempt cannot be overwritten")
    output.mkdir(parents=True)
    write_json(output / "request.json", payload)
    record = {"schema_version": 1, "status": "submitted", "model_experiment": False,
              "requested_model": model, "reasoning_effort": effort, "max_output_tokens": max_output_tokens,
              "started_at": now(), "endpoint": config.base_url, "sdk_version": openai.__version__, "automatic_retries": 0, **audit}
    write_json(output / "call.json", record)
    started, own_client = time.monotonic(), client is None
    try:
        client = config.client() if own_client else client
        response = client.responses.create(**payload)
        raw = response.model_dump(mode="json")
        write_json(output / "response.json", json.loads(_redact(json.dumps(raw), config.api_key)))
        record.update(response_id=raw.get("id"), returned_model=raw.get("model"), usage=raw.get("usage"), request_id=getattr(response, "_request_id", None))
        candidate = parse_response(raw)
        if raw["model"] != model and not raw["model"].startswith(model + "-"):
            raise ModelRunError("Returned model differs from requested model")
        write_json(output / "candidate.json", candidate)
        record.update(status="completed", model_experiment=True, candidate_sha256=sha256((output / "candidate.json").read_bytes()))
    except Exception as error:
        causes, cause = [], error
        for _ in range(5):
            if cause is None:
                break
            causes.append({"type": type(cause).__name__, "message": _redact(str(cause), config.api_key)[:700]})
            cause = cause.__cause__
        record.update(status="failed", transport_failure=isinstance(error, openai.APIConnectionError),
                      error={"type": type(error).__name__, "message": _redact(str(error), config.api_key)[:1500], "causes": causes})
        raise ModelRunError(f"Ablation request failed: {record['error']['message']}; record: {output / 'call.json'}") from None
    finally:
        record.update(finished_at=now(), latency_seconds=round(time.monotonic() - started, 3))
        write_json(output / "call.json", record)
        if own_client and client is not None:
            client.close()
    return record
