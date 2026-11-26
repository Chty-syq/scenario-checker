import hashlib
from pathlib import Path

from PIL import Image

from .dataset import generate
from .metrics import appearance_metrics, geometry_metrics, geometry_metrics_v2, image_metrics
from .renderer import find_blender, render
from .schema import load_scene, read_json, write_json

CONDITIONS = ("single", "multi", "single_feedback", "multi_feedback")


def observed_views(spec, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    return spec["single_views"] if condition.startswith("single") else spec["multi_views"]


def _require_new(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Refusing to overwrite: {path}")
    return path


def white_background(source, destination):
    with Image.open(source) as raw:
        image = raw.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        background.alpha_composite(image)
        background.convert("RGB").save(destination)


PROMPT = """Reconstruct the objects in the supplied reference image(s) as scene JSON.
All images show the same scene. Return one JSON object with exactly these keys:
{"schema_version": 1, "objects": [...]}
Each object must have exactly: type, color, position, size, yaw_deg.
type: box, sphere, or cylinder. color: one palette name from observation.json.
position: [x,y,z] of the object's CENTER in meters, each in [-10,10].
size: local [x,y,z] full dimensions in meters, each in [0.05,8].
Spheres use equal diameters in all axes. Cylinders stand along Z with equal X/Y
diameters; size[2] is height. All objects are axis-aligned; yaw_deg must be 0.
Return 0–8 objects; the true count is unknown. Object list order has no meaning.
Coordinates and cameras are specified in observation.json. Orthographic scale
is the vertical view span; the square image has the same horizontal span.
Blender cameras look along local -Z with local Y as up; the top camera uses
world +Y as image up. Images use flat unlit colors, no floor and no shadows.
The background is white. No transparency, textures, lights or per-view geometry
are allowed in your output. Use one fixed 3D scene for all views.
Use only the supplied observation package. Do not look for hidden target data,
held-out images, evaluation results, source scenes, or sibling directories.
"""


def export_observation(dataset, scene_id, condition, output):
    dataset = Path(dataset)
    spec = read_json(dataset / "protocol.json")
    if scene_id not in spec["scene_ids"]:
        raise ValueError("Unknown scene ID")
    views = observed_views(spec, condition)
    output = _require_new(output)
    output.mkdir(parents=True)
    for view in views:
        white_background(dataset / "reference" / scene_id / f"{view}.png", output / f"{view}.png")
    write_json(output / "observation.json", {
        "schema_version": 1,
        "resolution": spec["resolution"],
        "coordinate_system": spec["coordinate_system"],
        "palette_srgb": spec["palette_srgb"],
        "render_settings": {"samples": spec["samples"], "seed": spec["seed"]},
        "cameras": [c for c in spec["cameras"] if c["id"] in views],
        "images": [f"{v}.png" for v in views],
    })
    (output / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    return output


def prepare(output, resolution=256, samples=8, blender=None):
    executable = find_blender(blender)
    output = Path(output)
    spec = generate(output, resolution, samples)
    for scene_id in spec["scene_ids"]:
        print(f"Rendering reference {scene_id} (9 views)", flush=True)
        data = load_scene(output / "ground_truth" / f"{scene_id}.json")
        render(data, spec, output / "reference" / scene_id, blender=executable, save_blend=True)
        for condition in ("single", "multi"):
            number = spec["scene_ids"].index(scene_id) + 1
            export_observation(output, scene_id, condition, output / "observations" / condition / f"sample_{number:03d}")
    return output


def feedback(observation, candidate, output, blender=None):
    """This path never opens the private dataset, targets or evaluation reports."""
    observation = Path(observation)
    public = read_json(observation / "observation.json")
    data = load_scene(candidate)
    output = _require_new(output)
    output.mkdir(parents=True)
    spec = {"resolution": public["resolution"], **public["render_settings"], "palette_srgb": public["palette_srgb"], "cameras": public["cameras"]}
    render(data, spec, output / "current_render", blender=blender)
    write_json(output / "current_scene.json", data)
    write_json(output / "observation.json", public)
    from PIL import ImageDraw
    for name in public["images"]:
        white_background(observation / name, output / name)
        white_background(output / "current_render" / name, output / f"current_{name}")
        with Image.open(output / name) as target, Image.open(output / f"current_{name}") as current:
            board = Image.new("RGB", (target.width * 2, target.height + 32), "white")
            board.paste(target.convert("RGB"), (0, 32))
            board.paste(current.convert("RGB"), (target.width, 32))
            draw = ImageDraw.Draw(board)
            draw.text((8, 10), "REFERENCE", fill="black")
            draw.text((target.width + 8, 10), "CURRENT RECONSTRUCTION", fill="black")
            board.save(output / f"compare_{name}")
    (output / "prompt.txt").write_text(PROMPT + "\nRevise current_scene.json using the compare_*.png panels. Left is the original reference; right is the current reconstruction. Return the complete revised scene JSON.\n", encoding="utf-8")
    return output


def evaluate(dataset, scene_id, candidate, output, condition="single", provenance="manual_unverified", blender=None, model_call=None, geometry_version="v1"):
    if geometry_version not in {"v1", "v2"}:
        raise ValueError("Unknown geometry metric version")
    dataset, output = Path(dataset), Path(output)
    spec = read_json(dataset / "protocol.json")
    if scene_id not in spec["scene_ids"]:
        raise ValueError("Unknown scene ID")
    views = observed_views(spec, condition)
    data = load_scene(candidate)
    receipt = None
    if model_call:
        receipt = read_json(model_call)
        digest = hashlib.sha256(Path(candidate).read_bytes()).hexdigest()
        if receipt.get("status") != "completed" or not receipt.get("model_experiment") or receipt.get("candidate_sha256") != digest:
            raise ValueError("API receipt is not completed or does not match the candidate")
        if receipt.get("observed_views") != views:
            raise ValueError("API receipt input views do not match the evaluation condition")
        provenance = "openai_responses_api"
    truth = load_scene(dataset / "ground_truth" / f"{scene_id}.json")
    _require_new(output)
    output.mkdir(parents=True)
    write_json(output / "candidate.json", data)
    renderer = render(data, spec, output / "renders", blender=blender)
    scores = {c["id"]: image_metrics(dataset / "reference" / scene_id / (c["id"] + ".png"), output / "renders" / (c["id"] + ".png")) for c in spec["cameras"]}
    def average(ids, metric):
        values = [scores[v][metric] for v in ids if scores[v][metric] is not None]
        return sum(values) / len(values) if values else None
    result = {
        "schema_version": 1,
        "scene_id": scene_id,
        "condition": condition,
        "provenance": provenance,
        "model_experiment": receipt is not None,
        "provenance_note": "Candidate hash matches a completed API call receipt; only explicit public inputs were sent, with no tools." if receipt else "No model API receipt supplied; this is a synthetic control or unverified manual candidate.",
        "api_call": {key: receipt.get(key) for key in ("requested_model", "returned_model", "response_id", "request_sha256", "usage", "latency_seconds")} if receipt else None,
        "observed_views": views,
        "held_out_views": spec["held_out_views"],
        "primary_input_iou": scores[spec["single_views"][0]]["silhouette_iou"],
        "observed_iou": average(views, "silhouette_iou"),
        "held_out_iou": average(spec["held_out_views"], "silhouette_iou"),
        "held_out_color_iou": average(spec["held_out_views"], "color_region_mean_iou"),
        "geometry": (geometry_metrics_v2 if geometry_version == "v2" else geometry_metrics)(truth, data),
        "per_view": scores,
        "renderer": renderer,
        "protocol_sha256": hashlib.sha256((dataset / "protocol.json").read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256((output / "candidate.json").read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256((dataset / "ground_truth" / f"{scene_id}.json").read_bytes()).hexdigest(),
    }
    if geometry_version == "v2":
        result["geometry_version"] = "geometry_v2"
        result["appearance"] = appearance_metrics(truth, data, result["geometry"])
    write_json(output / "metrics.json", result)
    return result


def demo(dataset, blender=None):
    """Known synthetic controls, NEVER model results."""
    dataset = Path(dataset)
    spec = read_json(dataset / "protocol.json")
    demo_root = _require_new(dataset / "sanity")
    candidates = []
    for name in spec["scene_ids"]:
        candidates.append((f"identity_{name}", name, load_scene(dataset / "ground_truth" / f"{name}.json")))
    missing = load_scene(dataset / "ground_truth/01_separated.json")
    missing["objects"].pop()
    candidates.append(("missing_object", "01_separated", missing))
    swapped = load_scene(dataset / "ground_truth/02_occlusion.json")
    a, b = swapped["objects"][:2]
    a["position"][1], b["position"][1] = b["position"][1], a["position"][1]
    candidates.append(("swapped_depth", "02_occlusion", swapped))
    thin = load_scene(dataset / "ground_truth/03_depth_ambiguity.json")
    thin["objects"][0]["size"][1] = 0.6
    thin["objects"][0]["position"][1] = -0.2  # Preserve the front face at Y=-0.5.
    wide = load_scene(dataset / "ground_truth/03_depth_ambiguity.json")
    wide["objects"][0]["size"][0] = 2.4
    candidates.extend([
        ("depth_wide_before", "03_depth_ambiguity", wide),
        ("depth_thin_after", "03_depth_ambiguity", thin),
    ])
    results = {}
    for label, scene_id, data in candidates:
        path = demo_root / "candidates" / f"{label}.json"
        write_json(path, data)
        print(f"Evaluating synthetic control: {label}", flush=True)
        results[label] = evaluate(dataset, scene_id, path, demo_root / label, provenance="synthetic_control", blender=blender)
    before, after = results["depth_wide_before"], results["depth_thin_after"]
    checks = {
        "identity_exact": all(results[f"identity_{n}"]["held_out_iou"] == 1 and results[f"identity_{n}"]["geometry"]["matched_center_error_m"] == 0 for n in spec["scene_ids"]),
        "missing_object_detected": results["missing_object"]["geometry"]["missing_count"] == 1,
        "depth_relation_error_detected": results["swapped_depth"]["geometry"]["relation_accuracy"] < 1,
        "ambiguous_front_matches": after["primary_input_iou"] == 1,
        "ambiguous_side_differs": after["per_view"]["right"]["silhouette_iou"] < 0.95,
        "input_improves_held_out_worsens": after["primary_input_iou"] > before["primary_input_iou"] and after["held_out_iou"] < before["held_out_iou"],
    }
    write_json(demo_root / "checks.json", checks)
    from .report import build_report
    build_report(dataset)
    if not all(checks.values()):
        raise RuntimeError(f"A synthetic-control check failed: {checks}")
    return checks
