"""Run a fixed reconstruction trajectory, then (separately) evaluate it."""
from pathlib import Path

from .api import ApiConfig, DEFAULT_MODEL, call_model, now, read_public_observation
from .experiment import CONDITIONS, evaluate, export_observation, feedback
from .renderer import find_blender
from .schema import read_json, write_json


def reconstruct(observation, output, feedback_rounds=0, model=DEFAULT_MODEL, effort="medium", max_output_tokens=8192, config=None, dry_run=False, blender=None):
    if not 0 <= feedback_rounds <= 2:
        raise ValueError("This pilot supports 0–2 feedback rounds")
    public = read_public_observation(observation)
    if not dry_run and config is None:
        config = ApiConfig.from_env()
    if feedback_rounds and not dry_run:
        find_blender(blender)
    output = Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite trajectory: {output}")
    output.mkdir(parents=True)
    manifest = {
        "schema_version": 1, "status": "prepared" if dry_run else "running",
        "model": model, "reasoning_effort": effort, "max_output_tokens": max_output_tokens,
        "observed_views": [c["id"] for c in public["cameras"]],
        "feedback_rounds": feedback_rounds, "planned_api_calls": feedback_rounds + 1,
        "started_at": now(), "rounds": [], "model_experiment": False,
        "protocol": "fixed round count; fresh stateless request with original evidence and current candidate; no held-out selection",
    }
    write_json(output / "run.json", manifest)
    packet = Path(observation)
    try:
        for index in range(1 if dry_run else feedback_rounds + 1):
            round_dir = output / f"round_{index:02d}"
            if index:
                packet = feedback(packet, output / f"round_{index - 1:02d}" / "candidate.json", output / f"feedback_{index:02d}", blender)
            print(f"{model}: round {index}/{feedback_rounds} ({'request preparation only' if dry_run else 'API call'})", flush=True)
            record = call_model(packet, round_dir, model, effort, max_output_tokens, config=config, dry_run=dry_run)
            manifest["rounds"].append({"index": index, "directory": round_dir.name, "status": record["status"], "usage": record.get("usage"), "response_id": record.get("response_id")})
            write_json(output / "run.json", manifest)
        manifest.update(status="prepared" if dry_run else "completed", model_experiment=not dry_run)
    except Exception:
        manifest.update(status="failed")
        raise
    finally:
        manifest["finished_at"] = now()
        write_json(output / "run.json", manifest)
    return manifest


def trial(dataset, scene_id, condition, output, model=DEFAULT_MODEL, effort="medium", max_output_tokens=8192, config=None, dry_run=False, blender=None):
    if condition not in CONDITIONS:
        raise ValueError("Unknown condition")
    if not dry_run:
        config = config or ApiConfig.from_env()
        find_blender(blender)
    output = Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite trial: {output}")
    output.mkdir(parents=True)
    manifest = {
        "schema_version": 1, "status": "prepared" if dry_run else "running",
        "scene_id": scene_id, "condition": condition, "model": model,
        "started_at": now(), "model_experiment": False,
    }
    write_json(output / "trial.json", manifest)
    try:
        public = export_observation(dataset, scene_id, condition, output / "observation")
        run = reconstruct(public, output / "trajectory", feedback_rounds=2 if condition.endswith("_feedback") else 0, model=model, effort=effort, max_output_tokens=max_output_tokens, config=config, dry_run=dry_run, blender=blender)
        if dry_run:
            return manifest
        # All reconstruction rounds finish BEFORE any target geometry or
        # held-out images are used in evaluation. No scores go back to the API.
        results = []
        for round_item in run["rounds"]:
            directory = output / "trajectory" / round_item["directory"]
            result = evaluate(dataset, scene_id, directory / "candidate.json", output / "evaluation" / round_item["directory"], condition=condition, blender=blender, model_call=directory / "call.json")
            results.append({"round": round_item["index"], "metrics": result, "usage": round_item["usage"]})
        write_json(output / "results.json", {"model": model, "scene_id": scene_id, "condition": condition, "rounds": results, "final_round": results[-1]["round"]})
        from .report import build_model_report
        build_model_report(dataset, output)
        manifest.update(status="completed", model_experiment=True)
        return manifest
    except Exception:
        manifest.update(status="failed")
        raise
    finally:
        manifest["finished_at"] = now()
        write_json(output / "trial.json", manifest)
