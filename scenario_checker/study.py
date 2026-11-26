"""A predeclared repeated study with resumable, non-overwriting trial records."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import random

from .api import ApiConfig, DEFAULT_MODEL, now, sha256
from .experiment import CONDITIONS, PROMPT, observed_views
from .model_run import trial
from .renderer import find_blender
from .schema import read_json, write_json


def save_manifest(root, manifest):
    root = Path(root)
    temporary = root / "study.json.tmp"
    write_json(temporary, manifest)
    temporary.replace(root / "study.json")


def expected_calls(condition):
    return 3 if condition.endswith("_feedback") else 1


def validate_completed(directory, manifest, scene_id=None, condition=None):
    directory = Path(directory)
    info = read_json(directory / "trial.json")
    run = read_json(directory / "trajectory/run.json")
    results = read_json(directory / "results.json")
    if info.get("status") != "completed" or run.get("status") != "completed" or not info.get("model_experiment"):
        raise ValueError(f"Not a completed model trajectory: {directory}")
    scene_id = scene_id or info["scene_id"]
    condition = condition or info["condition"]
    if info["scene_id"] != scene_id or info["condition"] != condition:
        raise ValueError("Reused trajectory scene/condition mismatch")
    if scene_id not in manifest["scene_ids"] or condition not in CONDITIONS:
        raise ValueError("Reused trajectory is outside the study")
    if (run["model"], run["reasoning_effort"], run["max_output_tokens"]) != (manifest["model"], manifest["reasoning_effort"], manifest["max_output_tokens"]):
        raise ValueError("Reused trajectory model settings differ")
    count = expected_calls(condition)
    if run.get("feedback_rounds") != count - 1 or len(run["rounds"]) != count:
        raise ValueError("Reused trajectory does not have the fixed number of rounds")
    if results["final_round"] != count - 1 or [r["round"] for r in results["rounds"]] != list(range(count)):
        raise ValueError("Reused trajectory is missing its predeclared final round")
    spec = read_json(Path(manifest["dataset"]) / "protocol.json")
    for index, item in enumerate(results["rounds"]):
        metrics = item["metrics"]
        if metrics["protocol_sha256"] != manifest["protocol_sha256"] or metrics["reference_sha256"] != manifest["reference_sha256"][scene_id]:
            raise ValueError("Reused trajectory target geometry or camera protocol changed")
        round_dir = directory / "trajectory" / f"round_{index:02d}"
        receipt = read_json(round_dir / "call.json")
        if receipt.get("status") != "completed" or not receipt.get("model_experiment") or receipt.get("requested_model") != manifest["model"]:
            raise ValueError("Reused trajectory lacks a completed API receipt")
        if receipt.get("candidate_sha256") != sha256((round_dir / "candidate.json").read_bytes()):
            raise ValueError("Reused API candidate was modified")
        if receipt["observed_views"] != observed_views(spec, condition):
            raise ValueError("Reused trajectory has different observed views")
        if index == 0 and receipt["prompt_sha256"] != manifest["initial_prompt_sha256"]:
            raise ValueError("Reused trajectory initial prompt changed")
    return scene_id, condition


def create_study(dataset, output, repeats=3, reuse=(), model=DEFAULT_MODEL, effort="medium", max_output_tokens=8192, order_seed=20261110):
    if not 1 <= repeats <= 20:
        raise ValueError("repeats must be 1–20")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite study: {output}; use run-study to resume pending jobs")
    spec = read_json(dataset / "protocol.json")
    manifest = {
        "schema_version": 1, "status": "planned", "created_at": now(),
        "dataset": str(dataset), "model": model, "reasoning_effort": effort,
        "max_output_tokens": max_output_tokens, "scene_ids": spec["scene_ids"],
        "conditions": list(CONDITIONS), "repeats": repeats,
        "order_seed": order_seed,
        "initial_prompt_sha256": sha256(PROMPT.encode()),
        "protocol_sha256": sha256((dataset / "protocol.json").read_bytes()),
        "reference_sha256": {scene: sha256((dataset / "ground_truth" / f"{scene}.json").read_bytes()) for scene in spec["scene_ids"]},
        "feedback_change_threshold": 0.005,
        "statistical_unit": "scene; repeat SD describes independent API calls for the same fixed scene; views are not independent observations",
        "run_policy": "fixed prompts/settings; fresh stateless calls; last planned round; no silent retries or replacements; shuffle new jobs before execution",
        "gallery_policy": "first repetition in each scene/condition, fixed before new runs",
        "jobs": [],
    }
    reused = {}
    for directory in reuse:
        key = validate_completed(directory, manifest)
        if key in reused:
            raise ValueError("At most one existing trajectory can seed each scene/condition")
        reused[key] = str(Path(directory).resolve())
    for scene in spec["scene_ids"]:
        for condition in CONDITIONS:
            for repeat in range(1, repeats + 1):
                reused_path = reused.get((scene, condition)) if repeat == 1 else None
                path = reused_path or str(output / "trials" / scene / condition / f"repeat_{repeat:02d}")
                manifest["jobs"].append({
                    "id": f"{scene}/{condition}/repeat_{repeat:02d}",
                    "scene_id": scene, "condition": condition, "repeat": repeat,
                    "directory": path, "source": "reused_pilot" if reused_path else "new",
                    "status": "completed" if reused_path else "pending",
                    "planned_api_calls": expected_calls(condition),
                })
    pending = [j["id"] for j in manifest["jobs"] if j["status"] == "pending"]
    random.Random(order_seed).shuffle(pending)
    manifest["execution_order"] = pending
    manifest["total_trajectories"] = len(manifest["jobs"])
    manifest["new_trajectories"] = len(pending)
    manifest["planned_total_api_calls"] = sum(j["planned_api_calls"] for j in manifest["jobs"])
    manifest["planned_new_api_calls"] = sum(j["planned_api_calls"] for j in manifest["jobs"] if j["source"] == "new")
    output.mkdir(parents=True)
    save_manifest(output, manifest)
    return manifest


def verify_study_inputs(manifest):
    dataset = Path(manifest["dataset"])
    if sha256((dataset / "protocol.json").read_bytes()) != manifest["protocol_sha256"]:
        raise ValueError("Dataset protocol changed since the study was planned")
    if sha256(PROMPT.encode()) != manifest["initial_prompt_sha256"]:
        raise ValueError("Initial prompt changed since the study was planned")
    for scene, digest in manifest["reference_sha256"].items():
        if sha256((dataset / "ground_truth" / f"{scene}.json").read_bytes()) != digest:
            raise ValueError("Ground truth changed since the study was planned")


def reconcile_jobs(manifest):
    """Never replay a directory that might already contain a billable request."""
    for job in manifest["jobs"]:
        directory = Path(job["directory"])
        if job["status"] == "completed":
            validate_completed(directory, manifest, job["scene_id"], job["condition"])
        elif directory.exists() and job["status"] in {"running", "pending"}:
            info_path = directory / "trial.json"
            info = read_json(info_path) if info_path.is_file() else {}
            if info.get("status") == "completed":
                validate_completed(directory, manifest, job["scene_id"], job["condition"])
                job["status"] = "completed"
            else:
                job["status"] = "failed" if info.get("status") == "failed" else "interrupted"
                job["error"] = "Existing unfinished attempt preserved; no automatic replay"
        elif job["status"] == "running" and not directory.exists():
            job["status"] = "pending"


def run_study(output, workers=3, config=None, blender=None):
    if not 1 <= workers <= 4:
        raise ValueError("workers must be 1–4")
    output = Path(output)
    manifest = read_json(output / "study.json")
    verify_study_inputs(manifest)
    reconcile_jobs(manifest)
    jobs_by_id = {job["id"]: job for job in manifest["jobs"]}
    queue = [jobs_by_id[key] for key in manifest["execution_order"] if jobs_by_id[key]["status"] == "pending"]
    if not queue:
        manifest["status"] = "completed" if all(j["status"] == "completed" for j in manifest["jobs"]) else "completed_with_failures"
        save_manifest(output, manifest)
        return manifest
    config = config or ApiConfig.from_env()
    executable = find_blender(blender)
    manifest.update(status="running", workers=workers, resumed_at=now())
    save_manifest(output, manifest)
    halted = False

    def execute(job):
        print(f"START {job['id']}", flush=True)
        return trial(manifest["dataset"], job["scene_id"], job["condition"], job["directory"], model=manifest["model"], effort=manifest["reasoning_effort"], max_output_tokens=manifest["max_output_tokens"], config=config, blender=executable)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        while queue or pending:
            while queue and len(pending) < workers and not halted:
                job = queue.pop(0)
                job.update(status="running", started_at=now())
                save_manifest(output, manifest)
                pending[pool.submit(execute, job)] = job
            if not pending:
                break
            finished, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            if not finished:
                complete = sum(j["status"] == "completed" for j in manifest["jobs"])
                print(f"Progress: {complete}/{len(manifest['jobs'])} completed; {len(pending)} active", flush=True)
                continue
            for future in finished:
                job = pending.pop(future)
                try:
                    future.result()
                    validate_completed(job["directory"], manifest, job["scene_id"], job["condition"])
                    job["status"] = "completed"
                except Exception as error:
                    job.update(status="failed", error=str(error)[:1500])
                    for path in Path(job["directory"]).glob("trajectory/round_*/call.json"):
                        failure = read_json(path).get("error") or {}
                        if failure.get("http_status") in {401, 403, 404} or "insufficient_quota" in failure.get("message", ""):
                            halted = True
                job["finished_at"] = now()
                complete = sum(j["status"] == "completed" for j in manifest["jobs"])
                print(f"{job['status'].upper()} {job['id']} ({complete}/{len(manifest['jobs'])} completed)", flush=True)
                save_manifest(output, manifest)
    manifest.update(status="halted" if halted else ("completed" if all(j["status"] == "completed" for j in manifest["jobs"]) else "completed_with_failures"), finished_at=now())
    save_manifest(output, manifest)
    return manifest
