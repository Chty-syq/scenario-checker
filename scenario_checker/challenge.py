"""Predeclared feedback challenge; eligibility reads public images only."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import random

import numpy as np
from PIL import Image

from .api import ApiConfig, DEFAULT_MODEL, call_model, now, sha256
from .dataset import obj, protocol, scene
from .experiment import PROMPT, evaluate, export_observation, feedback
from .metrics import GEOMETRY_V2_PROTOCOL, silhouette_iou
from .renderer import find_blender, render
from .report import contact_sheet
from .schema import load_scene, read_json, write_json


def challenge_scenes():
    return {
        "04_stacked_steps": scene([
            obj("box", "red", [-0.65, 0.15, 0.35], [2.7, 1.5, 0.7]),
            obj("box", "green", [-1.2, 0.25, 1.12], [1.0, 1.1, 0.84]),
            obj("cylinder", "blue", [-1.2, 0.25, 2.05], [0.64, 0.64, 1.02]),
            obj("box", "orange", [0.1, 0.35, 1.39], [0.8, 1.05, 1.38]),
            obj("sphere", "yellow", [0.1, 0.35, 2.5], [0.84, 0.84, 0.84]),
            obj("cylinder", "purple", [1.55, -0.5, 0.68], [0.94, 0.94, 1.36]),
        ]),
        "05_bridge": scene([
            obj("box", "red", [-1.2, 0, 0.85], [0.6, 1.15, 1.7]),
            obj("box", "red", [1.2, 0, 0.85], [0.6, 1.15, 1.7]),
            obj("box", "blue", [0, 0, 1.92], [3.35, 1.15, 0.44]),
            obj("sphere", "yellow", [0.3, 0, 2.56], [0.84, 0.84, 0.84]),
            obj("cylinder", "green", [-0.35, 0.6, 0.66], [0.85, 0.85, 1.32]),
            obj("box", "orange", [0.35, -0.7, 0.36], [0.9, 0.55, 0.72]),
            obj("sphere", "purple", [1.95, 1.15, 0.46], [0.92, 0.92, 0.92]),
        ]),
        "06_layered_occlusion": scene([
            obj("box", "red", [0.25, -0.65, 0.95], [2.45, 0.55, 1.9]),
            obj("cylinder", "blue", [-0.65, 0.65, 1.27], [0.75, 0.75, 2.54]),
            obj("sphere", "green", [0.65, 0.55, 0.57], [1.14, 1.14, 1.14]),
            obj("box", "purple", [-1.6, 0.6, 0.43], [0.7, 1.3, 0.86]),
            obj("cylinder", "yellow", [1.65, 0.7, 0.73], [0.6, 0.6, 1.46]),
            obj("box", "orange", [0.85, -1.1, 0.3], [0.7, 0.35, 0.6]),
            obj("sphere", "orange", [-1.7, -0.95, 0.37], [0.74, 0.74, 0.74]),
        ]),
        "07_depth_layout": scene([
            obj("box", "red", [-0.2, 0, 0.18], [3.8, 2.8, 0.36]),
            obj("box", "blue", [-1.1, 0.7, 0.91], [0.68, 0.72, 1.1]),
            obj("sphere", "yellow", [-1.1, 0.7, 1.78], [0.64, 0.64, 0.64]),
            obj("cylinder", "blue", [0.8, 0.62, 1.18], [0.72, 0.72, 1.64]),
            obj("box", "orange", [0.65, -0.75, 0.59], [1.55, 0.58, 0.46]),
            obj("sphere", "green", [-0.95, -0.65, 0.83], [0.94, 0.94, 0.94]),
        ]),
    }


def prepare_challenge(output, blender=None):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite dataset: {output}")
    executable = find_blender(blender)
    spec = protocol()
    spec.update(scene_ids=list(challenge_scenes()), suite="feedback_challenge_v1",
                coordinate_system="right-handed world coordinates; X and Y horizontal, Z up; one unit is one meter; front is an oblique camera name")
    # Oblique views expose more shape but require reasoning about projection.
    spec["cameras"][0]["position"] = [5.5, -8, 5.3]
    spec["cameras"][1]["position"] = [8, 4, 3.5]
    for camera in spec["cameras"]:
        camera["target"] = [0, 0, 1.45]
        camera["ortho_scale"] = 6.5
    write_json(output / "protocol.json", spec)
    for name, data in challenge_scenes().items():
        write_json(output / "ground_truth" / f"{name}.json", data)
        print(f"Rendering challenge reference: {name}", flush=True)
        render(data, spec, output / "reference" / name, blender=executable, save_blend=True)
        for condition in ["single", "multi"]:
            export_observation(output, name, condition, output / "observations" / condition / name)
    contact_sheet([(name, output / "reference" / name) for name in spec["scene_ids"]],
                  ["front", "right", "top"], output / "overview.png", "Feedback challenge | public input views")
    return output


def public_mask(path):
    """White-composited mask, identically defined for public reference/current."""
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
    alpha = rgba[..., 3:4] / 255
    rgb = rgba[..., :3] * alpha + 255 * (1 - alpha)
    return rgb.min(axis=-1) < 245


def screen_packet(packet, threshold):
    packet = Path(packet)
    public = read_json(packet / "observation.json")
    scores = {c["id"]: silhouette_iou(public_mask(packet / f"{c['id']}.png"),
                                    public_mask(packet / f"current_{c['id']}.png")) for c in public["cameras"]}
    average = sum(scores.values()) / len(scores)
    return {"metric": "mean public white-composited nonwhite silhouette IoU (min RGB < 245)",
            "per_view": scores, "mean_iou": average, "threshold": threshold,
            "eligible": average < threshold, "uses_ground_truth_geometry": False, "uses_held_out_views": False}


def _digest(path):
    return sha256(Path(path).read_bytes())


def create_challenge_plan(dataset, output, repeats=2):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite challenge: {output}")
    if not 1 <= repeats <= 3:
        raise ValueError("Challenge supports 1–3 independent initial repetitions")
    spec = read_json(dataset / "protocol.json")
    jobs = [{"id": f"{sid}_{mode}_{r:02d}", "scene_id": sid, "mode": mode, "repeat": r}
            for sid in spec["scene_ids"] for mode in ["single", "multi"] for r in range(1, repeats + 1)]
    random.Random(20261110).shuffle(jobs)
    files = [dataset / "protocol.json", *sorted((dataset / "ground_truth").glob("*.json")),
             *sorted((dataset / "reference").glob("*/*.png"))]
    source = sorted(Path(__file__).parent.glob("*.py"))
    plan = {"schema_version": 1, "created_at": now(), "dataset": str(dataset),
            "model": DEFAULT_MODEL, "effort": "medium", "max_output_tokens": 8192,
            "repeats": repeats, "scene_ids": spec["scene_ids"], "jobs": jobs,
            "screening_threshold": 0.98, "feedback_rounds_if_eligible": 2,
            "maximum_api_calls": len(jobs) * 3, "order_seed": 20261110,
            "feedback_change_threshold": 0.005, "geometry_protocol": GEOMETRY_V2_PROTOCOL,
            "prompt_sha256": sha256(PROMPT.encode()),
            "input_hashes": {str(p): _digest(p) for p in files},
            "source_hashes": {str(p.resolve()): _digest(p) for p in source},
            "design": "All initial reconstructions retained. Eligibility uses only mean observed-view public nonwhite silhouette IoU < 0.98. Eligible trajectories receive exactly two stateless feedback rounds. Paired comparison against their OWN round 0. No numeric scores, hidden geometry or held-out images are sent to the model. All full evaluations occur after the trajectory finishes. Final always round 2 if eligible, else round 0. No best-round selection. No automatic retry.",
            "limitations": "Exploratory challenge, four designed layouts, two repeats per mode; oblique cameras and layout complexity changed together. No claim that complexity alone causes differences from the original pilot. Feedback contrasts are descriptive, with no repeated-request-without-render ablation."}
    write_json(output / "plan.json", plan)
    write_json(output / "state.json", {"status": "prepared", "jobs": {j["id"]: {"status": "pending"} for j in jobs}})
    return plan


def run_challenge_job(plan, job, output, config, blender=None):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Existing attempt will not be replayed: {output}")
    packet = export_observation(plan["dataset"], job["scene_id"], job["mode"], output / "observation")
    trajectory = output / "trajectory"
    manifest = {"status": "running", "started_at": now(), "rounds": [], "model": plan["model"],
                "reasoning_effort": plan["effort"], "max_output_tokens": plan["max_output_tokens"],
                "observed_views": read_json(packet / "observation.json")["images"]}
    write_json(trajectory / "run.json", manifest)
    def call(index, observation):
        print(f"{job['id']}: API round {index}", flush=True)
        record = call_model(observation, trajectory / f"round_{index:02d}", model=plan["model"], effort=plan["effort"],
                            max_output_tokens=plan["max_output_tokens"], config=config)
        manifest["rounds"].append({"index": index, "directory": f"round_{index:02d}",
                                   "usage": record.get("usage"), "response_id": record.get("response_id")})
        write_json(trajectory / "run.json", manifest)
    try:
        call(0, packet)
        packet = feedback(packet, trajectory / "round_00/candidate.json", trajectory / "feedback_01", blender)
        screening = screen_packet(packet, plan["screening_threshold"])
        write_json(output / "screening.json", screening)
        print(f"{job['id']}: initial public IoU={screening['mean_iou']:.4f}; eligible={screening['eligible']}", flush=True)
        if screening["eligible"]:
            for index in range(1, plan["feedback_rounds_if_eligible"] + 1):
                if index > 1:
                    packet = feedback(packet, trajectory / f"round_{index-1:02d}/candidate.json", trajectory / f"feedback_{index:02d}", blender)
                call(index, packet)
        manifest.update(status="completed", finished_at=now(), model_experiment=True)
        write_json(trajectory / "run.json", manifest)
        # Hidden evaluation starts ONLY after the complete fixed trajectory.
        results = []
        for item in manifest["rounds"]:
            directory = trajectory / item["directory"]
            metrics = evaluate(plan["dataset"], job["scene_id"], directory / "candidate.json",
                               output / "evaluation" / item["directory"], condition=job["mode"],
                               model_call=directory / "call.json", blender=blender, geometry_version="v2")
            results.append({"round": item["index"], "metrics": metrics, "usage": item["usage"]})
        write_json(output / "results.json", {**job, "model": plan["model"], "screening": screening,
                   "rounds": results, "final_round": results[-1]["round"]})
        return {"status": "completed", "eligible": screening["eligible"], "finished_at": now()}
    except Exception:
        manifest.update(status="failed", finished_at=now())
        write_json(trajectory / "run.json", manifest)
        raise


def run_challenge(output, workers=3, config=None, blender=None):
    if workers not in [1, 2, 3, 4]:
        raise ValueError("Use 1–4 workers")
    output = Path(output).resolve()
    plan = read_json(output / "plan.json")
    state = read_json(output / "state.json")
    for name, digest in {**plan["input_hashes"], **plan["source_hashes"]}.items():
        if _digest(name) != digest:
            raise ValueError(f"Frozen protocol input or source changed: {name}")
    config = config or ApiConfig.from_env()
    executable = find_blender(blender)
    state["status"] = "running"
    write_json(output / "state.json", state)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for job in plan["jobs"]:
            item = state["jobs"][job["id"]]
            directory = output / "trials" / job["id"]
            if item["status"] == "completed" or item["status"] in {"failed", "interrupted"}:
                continue
            if directory.exists():
                item["status"] = "interrupted"
                continue
            item["status"] = "running"
            futures[pool.submit(run_challenge_job, plan, job, directory, config, executable)] = job
        write_json(output / "state.json", state)
        for future in as_completed(futures):
            job = futures[future]
            try:
                state["jobs"][job["id"]] = future.result()
            except Exception as error:
                state["jobs"][job["id"]] = {"status": "failed", "error": str(error)[:1800]}
            write_json(output / "state.json", state)
    state["status"] = "completed" if all(x["status"] == "completed" for x in state["jobs"].values()) else "incomplete"
    state["finished_at"] = now()
    write_json(output / "state.json", state)
    return state
