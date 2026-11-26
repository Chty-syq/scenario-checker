"""Small, data-only scene language. Candidate files never execute Python."""
import json
import math
from pathlib import Path

PALETTE = {
    "red": [0.80, 0.12, 0.16],
    "blue": [0.12, 0.35, 0.85],
    "yellow": [0.95, 0.65, 0.10],
    "green": [0.12, 0.65, 0.38],
    "purple": [0.56, 0.25, 0.78],
    "orange": [0.95, 0.35, 0.10],
}
PRIMITIVES = {"box", "sphere", "cylinder"}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _vector(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a list of three numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(f"{label} must contain finite numbers")


def validate_scene(data):
    if not isinstance(data, dict) or set(data) != {"schema_version", "objects"}:
        raise ValueError("Scene must contain only schema_version and objects")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Only scene schema version 1 is supported")
    objects = data["objects"]
    if not isinstance(objects, list) or len(objects) > 8:
        raise ValueError("objects must be a list containing 0–8 primitives")
    for i, obj in enumerate(objects):
        if not isinstance(obj, dict) or set(obj) != {"type", "color", "position", "size", "yaw_deg"}:
            raise ValueError(f"Object {i}: expected type, color, position, size, yaw_deg")
        if not isinstance(obj["type"], str) or not isinstance(obj["color"], str) or obj["type"] not in PRIMITIVES or obj["color"] not in PALETTE:
            raise ValueError(f"Object {i}: unsupported primitive or color")
        _vector(obj["position"], f"Object {i} position")
        _vector(obj["size"], f"Object {i} size")
        if any(abs(v) > 10 for v in obj["position"]):
            raise ValueError(f"Object {i}: position outside [-10, 10]")
        if any(not 0.05 <= v <= 8 for v in obj["size"]):
            raise ValueError(f"Object {i}: size outside [0.05, 8]")
        yaw = obj["yaw_deg"]
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw) or yaw != 0:
            raise ValueError(f"Object {i}: yaw_deg must be 0 in the axis-aligned pilot")
        x, y, z = obj["size"]
        if obj["type"] == "sphere" and not (math.isclose(x, y) and math.isclose(y, z)):
            raise ValueError(f"Object {i}: sphere size must have equal diameters")
        if obj["type"] == "cylinder" and not math.isclose(x, y):
            raise ValueError(f"Object {i}: cylinder x/y diameters must match")
    return data


def load_scene(path):
    return validate_scene(read_json(path))
