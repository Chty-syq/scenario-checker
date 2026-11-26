"""Responses API adapter. Only an explicit public observation is serialized.

No filesystem/search tools, server-side conversation history or target data are
given to the model. Authentication is supplied to the SDK, never to a payload.
"""
import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlparse

from dotenv import dotenv_values
import openai
from openai import OpenAI
from PIL import Image

from .schema import PALETTE, load_scene, read_json, validate_scene, write_json

DEFAULT_MODEL = "gpt-6-astra"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_KEYS = {"schema_version", "resolution", "coordinate_system", "palette_srgb", "render_settings", "cameras", "images"}
CAMERA_KEYS = {"id", "position", "target", "ortho_scale"}
PUBLIC_VIEWS = {"front", "right", "top"}


class ModelRunError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


@dataclass
class ApiConfig:
    api_key: str = field(repr=False)
    base_url: str = "https://api.openai.com/v1"
    project: str = field(default=None, repr=False)
    organization: str = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env_file=None):
        path = Path(env_file) if env_file else PROJECT_ROOT / ".env"
        values = dict(dotenv_values(path, interpolate=False)) if path.is_file() else {}
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_PROJECT_ID", "OPENAI_ORG_ID"):
            if name in os.environ:
                values[name] = os.environ[name]
        key = (values.get("OPENAI_API_KEY") or "").strip()
        if not key:
            raise ModelRunError("OPENAI_API_KEY is missing. Configure it locally in the project .env file or process environment.")
        base_url = (values.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ModelRunError("OPENAI_BASE_URL must be an HTTPS URL without embedded credentials, query or fragment.")
        return cls(key, base_url, values.get("OPENAI_PROJECT_ID") or None, values.get("OPENAI_ORG_ID") or None)

    def client(self):
        # No automatic retries: a failed/ambiguous request is recorded, never
        # silently charged again or selected out of the experimental record.
        return OpenAI(api_key=self.api_key, base_url=self.base_url, project=self.project, organization=self.organization, timeout=180.0, max_retries=0)


def scene_json_schema():
    def vector(low, high):
        return {"type": "array", "items": {"type": "number", "minimum": low, "maximum": high}, "minItems": 3, "maxItems": 3}
    return {
        "type": "object", "additionalProperties": False,
        "required": ["schema_version", "objects"],
        "properties": {
            "schema_version": {"type": "integer", "enum": [1]},
            "objects": {
                "type": "array", "minItems": 0, "maxItems": 8,
                "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["type", "color", "position", "size", "yaw_deg"],
                    "properties": {
                        "type": {"type": "string", "enum": ["box", "sphere", "cylinder"]},
                        "color": {"type": "string", "enum": list(PALETTE)},
                        "position": vector(-10, 10),
                        "size": vector(0.05, 8),
                        "yaw_deg": {"type": "number", "enum": [0]},
                    },
                },
            },
        },
    }


def public_file(directory, name):
    root = Path(directory).resolve()
    if not isinstance(name, str) or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Public observation filenames must be basenames")
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError("Public observation cannot follow a link outside its directory")
    if not path.is_file():
        raise ValueError(f"Missing public observation file: {name}")
    return path


def read_public_observation(directory):
    public = read_json(public_file(directory, "observation.json"))
    if set(public) != PUBLIC_KEYS or public["schema_version"] != 1:
        raise ValueError("Unexpected public observation fields or version")
    cameras = public["cameras"]
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("Observation must contain cameras")
    ids = []
    for camera in cameras:
        if not isinstance(camera, dict) or set(camera) != CAMERA_KEYS or camera["id"] not in PUBLIC_VIEWS:
            raise ValueError("Only public front/right/top camera metadata may be sent")
        ids.append(camera["id"])
    if len(set(ids)) != len(ids) or public["images"] != [f"{name}.png" for name in ids]:
        raise ValueError("Observation image list must match its public cameras in order")
    if set(ids) not in ({"front"}, PUBLIC_VIEWS):
        raise ValueError("Pilot inputs must be front only or front/right/top")
    return public


def build_request(observation, model=DEFAULT_MODEL, effort="medium", max_output_tokens=8192):
    if effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("Unsupported reasoning effort")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Model ID must not be empty")
    if not 256 <= max_output_tokens <= 128000:
        raise ValueError("max_output_tokens must be between 256 and 128000")
    observation = Path(observation)
    public = read_public_observation(observation)
    prompt = public_file(observation, "prompt.txt").read_text(encoding="utf-8")
    content = [{"type": "input_text", "text": "Public observation metadata:\n" + json.dumps(public, ensure_ascii=False)}]
    inputs = []

    def add_image(name, label):
        path = public_file(observation, name)
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != (public["resolution"], public["resolution"]):
                raise ValueError(f"Unexpected PNG format or resolution: {name}")
            image.verify()
        raw = path.read_bytes()
        content.extend([
            {"type": "input_text", "text": label},
            {"type": "input_image", "detail": "high", "image_url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii")},
        ])
        inputs.append({"name": name, "sha256": sha256(raw), "kind": label})

    for name in public["images"]:
        add_image(name, f"Original reference view: {Path(name).stem}")
    current_path = observation / "current_scene.json"
    if current_path.exists():
        current = load_scene(public_file(observation, "current_scene.json"))
        # Prompt files can also describe side-by-side panels for manual use.
        # This adapter supplies original/current images separately at full size.
        content.append({"type": "input_text", "text": "Feedback round: the original reference images above are unchanged. The current scene JSON follows. Current-render images below use those same cameras. Compare ORIGINAL REFERENCE to CURRENT RENDER and return the complete revised scene JSON. Separate images replace any side-by-side panels mentioned in the prompt.\n" + json.dumps(current)})
        inputs.append({"name": "current_scene.json", "sha256": sha256(current_path.read_bytes()), "kind": "current candidate"})
        for name in public["images"]:
            add_image(f"current_{name}", f"Current reconstruction view: {Path(name).stem}")
    payload = {
        "model": model,
        "instructions": prompt,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": effort},
        "max_output_tokens": max_output_tokens,
        "text": {"format": {"type": "json_schema", "name": "reconstructed_scene", "strict": True, "schema": scene_json_schema()}},
        "tools": [],
        "store": False,
    }
    audit = {
        "observed_views": [c["id"] for c in public["cameras"]],
        "feedback": current_path.exists(),
        "input_files": inputs,
        "prompt_sha256": sha256(prompt.encode()),
        "observation_sha256": sha256(public_file(observation, "observation.json").read_bytes()),
        "request_sha256": sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()),
        "input_boundary": "only public metadata, explicit observed PNGs and (for feedback) the current candidate/render; tools=[]; no server-side history",
    }
    return payload, audit


def parse_response(data):
    if data.get("status") != "completed":
        raise ModelRunError(f"Response was not completed: {data.get('status', 'missing')}; inspect response.json for incomplete_details.")
    texts = []
    for item in data.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "refusal":
                raise ModelRunError("Model returned a refusal; inspect response.json.")
            if part.get("type") == "output_text":
                texts.append(part["text"])
    if not texts:
        raise ModelRunError("Model returned no scene JSON")
    try:
        return validate_scene(json.loads("".join(texts)))
    except (ValueError, TypeError) as error:
        raise ModelRunError(f"Model output failed scene validation: {error}") from None


def _redact(value, secret):
    text = value.replace(secret, "[REDACTED]") if secret else value
    return re.sub(r"sk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)


def call_model(observation, output, model=DEFAULT_MODEL, effort="medium", max_output_tokens=8192, config=None, client=None, dry_run=False):
    payload, audit = build_request(observation, model, effort, max_output_tokens)
    if not dry_run and config is None and client is None:
        config = ApiConfig.from_env()
    output = Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite API call record: {output}")
    output.mkdir(parents=True)
    write_json(output / "request.json", payload)
    record = {
        "schema_version": 1, "status": "prepared" if dry_run else "submitted",
        "requested_model": model, "reasoning_effort": effort,
        "max_output_tokens": max_output_tokens, "started_at": now(),
        "endpoint": config.base_url if config else "https://api.openai.com/v1",
        "sdk_version": openai.__version__, "automatic_retries": 0,
        "model_experiment": False, **audit,
    }
    write_json(output / "call.json", record)
    if dry_run:
        return record
    started = time.monotonic()
    own_client = client is None
    secret = config.api_key if config else ""
    try:
        client = config.client() if own_client else client
        response = client.responses.create(**payload)
        data = response.model_dump(mode="json")
        # Raw API output is retained, with credentials redacted defensively.
        safe_data = json.loads(_redact(json.dumps(data), secret))
        write_json(output / "response.json", safe_data)
        record.update(response_id=data.get("id"), returned_model=data.get("model"), usage=data.get("usage"), request_id=getattr(response, "_request_id", None))
        candidate = parse_response(data)
        returned = data.get("model", "")
        if returned != model and not returned.startswith(model + "-"):
            raise ModelRunError("API returned a different model ID; no fallback is accepted. Inspect call.json.")
        write_json(output / "candidate.json", candidate)
        record.update(status="completed", model_experiment=True, candidate_sha256=sha256((output / "candidate.json").read_bytes()))
    except Exception as error:
        message = _redact(str(error), secret)[:1500]
        record.update(status="failed", error={"type": type(error).__name__, "message": message, "http_status": getattr(error, "status_code", None), "request_id": getattr(error, "request_id", None)})
        raise ModelRunError(f"API reconstruction failed: {message}. Record: {output / 'call.json'}") from None
    finally:
        record.update(finished_at=now(), latency_seconds=round(time.monotonic() - started, 3))
        write_json(output / "call.json", record)
        if own_client and client is not None:
            client.close()
    return record
