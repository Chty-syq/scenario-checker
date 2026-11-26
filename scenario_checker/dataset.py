"""Deterministic hand-designed pilot scenes and a shared camera protocol."""
import math
from pathlib import Path

from .schema import PALETTE, validate_scene, write_json


def obj(kind, color, position, size, yaw=0):
    return {"type": kind, "color": color, "position": position, "size": size, "yaw_deg": yaw}


def scene(objects):
    return validate_scene({"schema_version": 1, "objects": objects})


def pilot_scenes():
    return {
        "01_separated": scene([
            obj("box", "red", [-1.5, 0, 0.6], [1.2, 1.2, 1.2]),
            obj("sphere", "yellow", [0.1, 0.4, 0.65], [1.3, 1.3, 1.3]),
            obj("cylinder", "blue", [1.65, -0.4, 0.9], [0.9, 0.9, 1.8]),
        ]),
        "02_occlusion": scene([
            obj("box", "red", [-0.3, -0.8, 0.9], [1.8, 1.0, 1.8]),
            obj("cylinder", "blue", [0.35, 0.8, 1.15], [1.0, 1.0, 2.3]),
            obj("sphere", "yellow", [1.75, 0.1, 0.5], [1.0, 1.0, 1.0]),
        ]),
        "03_depth_ambiguity": scene([
            obj("box", "red", [0, 0.5, 1], [2, 2, 2]),
        ]),
    }


def protocol(resolution=256, samples=8):
    def camera(name, position, target=(0, 0, 1.3)):
        return {"id": name, "position": list(position), "target": list(target), "ortho_scale": 6.0}

    cameras = [
        camera("front", (0, -8, 1.3)),
        camera("right", (8, 0, 1.3)),
        camera("top", (0, 0, 9)),
    ]
    for angle in [45, 135, 225, 315]:
        r = math.radians(angle)
        cameras.append(camera(f"held_{angle}", (8 * math.cos(r), 8 * math.sin(r), 4.5)))
    cameras.extend([camera("held_back", (0, 8, 1.3)), camera("held_high", (-5, -6, 8))])
    return {
        "schema_version": 1,
        "resolution": resolution,
        "samples": samples,
        "seed": 42,
        "engine": "CYCLES",
        "device": "CPU",
        "appearance": "unlit emission; transparent background; no floor; no shadows",
        "palette_srgb": PALETTE,
        "coordinate_system": "right-handed; X right, Y away from front camera, Z up; one unit is one meter",
        "single_views": ["front"],
        "multi_views": ["front", "right", "top"],
        "held_out_views": [c["id"] for c in cameras[3:]],
        "cameras": cameras,
        "scene_ids": list(pilot_scenes()),
    }


def generate(output, resolution=256, samples=8):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output is not empty: {output}. Choose a new directory.")
    if not 32 <= resolution <= 2048 or not 1 <= samples <= 128:
        raise ValueError("resolution must be 32–2048; samples must be 1–128")
    spec = protocol(resolution, samples)
    write_json(output / "protocol.json", spec)
    for name, data in pilot_scenes().items():
        write_json(output / "ground_truth" / f"{name}.json", data)
    return spec
