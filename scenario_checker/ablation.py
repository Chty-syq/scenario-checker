"""Fixed paired branches from archived initial candidates, with isolated test views."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
import random
import shutil
from threading import Event, Lock

from .ablation_api import ARMS, REVISION, call_model, make_packet, read_observation
from .api import ApiConfig, now, parse_response, sha256
from .experiment import PROMPT, white_background
from .metrics import GEOMETRY_V2_PROTOCOL
from .renderer import find_blender, render
from .schema import load_scene, read_json, write_json

EXTRA_CAMERA = {"id": "extra", "position": [-8, -2.5, 3.0], "target": [0, 0, 1.45], "ortho_scale": 6.5}


def digest(path):
    return sha256(Path(path).read_bytes())


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    write_json(temp, data)
    temp.replace(path)


def prepare(source_study, output, blender=None):
    source_study, output = Path(source_study).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new ablation output directory")
    source = read_json(source_study / "plan.json")
    state = read_json(source_study / "state.json")
    if state["status"] != "completed" or len(source["jobs"]) != 16:
        raise ValueError("This design requires all 16 archived initial reconstructions")
    dataset = Path(source["dataset"])
    spec = read_json(dataset / "protocol.json")
    if EXTRA_CAMERA["id"] in {c["id"] for c in spec["cameras"]}:
        raise ValueError("Extra camera ID must be new")
    for c in spec["cameras"]:
        if all(c[k] == EXTRA_CAMERA[k] for k in ["position", "target", "ortho_scale"]):
            raise ValueError("Extra camera must not duplicate an existing viewpoint")
    augmented = deepcopy(spec)
    augmented["cameras"].append(EXTRA_CAMERA)
    # Existing six test cameras remain unchanged and never enter public packets.
    write_json(output / "protocol.json", augmented)
    for sid in spec["scene_ids"]:
        print(f"Rendering NEW observation camera only: {sid}", flush=True)
        render(load_scene(dataset / "ground_truth" / f"{sid}.json"), augmented,
               output / "extra_reference" / sid, views=["extra"], blender=blender)
    baselines, jobs = [], []
    for item in source["jobs"]:
        sid, mode, bid = item["scene_id"], item["mode"], item["id"]
        source_dir = source_study / "trials" / bid
        round0 = source_dir / "trajectory/round_00"
        receipt = read_json(round0 / "call.json")
        candidate = load_scene(round0 / "candidate.json")
        if receipt["status"] != "completed" or receipt["candidate_sha256"] != digest(round0 / "candidate.json"):
            raise ValueError("Initial candidate lacks verified API provenance")
        if candidate != parse_response(read_json(round0 / "response.json")):
            raise ValueError("Initial candidate differs from raw response")
        base = output / "baselines" / bid
        base.mkdir(parents=True)
        for name in ["candidate.json", "call.json", "request.json", "response.json"]:
            shutil.copyfile(round0 / name, base / name)
        public = read_json(source_dir / "observation/observation.json")
        expected = spec["single_views"] if mode == "single" else spec["multi_views"]
        if receipt["observed_views"] != expected or [c["id"] for c in public["cameras"]] != expected:
            raise ValueError("Initial observed-view provenance mismatch")
        for kind in ["base", "extra"]:
            packet = base / f"observation_{kind}"
            packet.mkdir()
            metadata = deepcopy(public)
            if kind == "extra":
                metadata["cameras"].append(EXTRA_CAMERA)
                metadata["images"].append("extra.png")
                white_background(output / "extra_reference" / sid / "extra.png", packet / "extra.png")
            write_json(packet / "observation.json", metadata)
            for name in public["images"]:
                shutil.copyfile(source_dir / "observation" / name, packet / name)
        screening = read_json(source_dir / "screening.json")
        baselines.append({"id": bid, "scene_id": sid, "mode": mode, "repeat": item["repeat"],
                          "source_directory": str(source_dir), "candidate_sha256": receipt["candidate_sha256"],
                          "initial_response_id": receipt["response_id"], "base_views": expected,
                          "previous_screening_iou": screening["mean_iou"],
                          "previously_eligible": screening["eligible"]})
        for arm in ARMS:
            jobs.append({"id": f"{bid}__{arm}", "baseline_id": bid, "arm": arm,
                         "scene_id": sid, "mode": mode, "repeat": item["repeat"],
                         "observed_views": expected + (["extra"] if arm == "extra_view" else [])})
    random.Random(20261111).shuffle(jobs)
    inputs = [dataset / "protocol.json", *sorted((dataset / "ground_truth").glob("*.json")),
              *sorted((dataset / "reference").glob("*/*.png")), output / "protocol.json",
              *sorted((output / "baselines").rglob("*.json")), *sorted((output / "baselines").rglob("*.png")),
              *sorted((output / "extra_reference").glob("*/*.png"))]
    sources = sorted(Path(__file__).parent.glob("*.py"))
    plan = {"schema_version": 1, "created_at": now(), "source_study": str(source_study), "dataset": str(dataset),
            "source_plan_sha256": digest(source_study / "plan.json"), "model": source["model"],
            "effort": source["effort"], "max_output_tokens": source["max_output_tokens"],
            "baselines": baselines, "jobs": jobs, "arms": list(ARMS), "feedback_rounds": 2,
            "planned_new_calls": 128, "maximum_network_attempts": 144, "max_attempts_per_round": 2,
            "extra_camera": EXTRA_CAMERA, "held_out_views": spec["held_out_views"], "geometry_protocol": GEOMETRY_V2_PROTOCOL,
            "prompt_sha256": sha256((PROMPT + REVISION).encode()), "order_seed": 20261111,
            "threshold_for_descriptive_tradeoffs": 0.005,
            "design": "All 16 initial candidates included without score filtering. Each initial scene forks into four branches with identical round-0 bytes. Every branch has exactly two fresh stateless revision requests. Same model, effort and output-token cap; actual image/token counts differ by arm. No best-round selection. Original six held-out viewpoints never enter any request; new extra camera is separate. Full private evaluation is forbidden until the entire reconstruction phase is complete.",
            "contrasts": {"render_feedback - repeat_only": "Effect of supplying current render, at equal revision-call count", "difference_feedback - render_feedback": "Incremental effect of public pixel difference maps and their legend", "extra_view - render_feedback": "Incremental effect of one new real observation and its corresponding current render"},
            "outcomes": ["common_input_iou", "held_out_iou", "count_absolute_error", "type_accuracy", "center_error_m", "size_mae_m", "relation_accuracy", "view_parallel_center_error_m", "view_perpendicular_center_error_m"],
            "analysis": "Paired comparisons within the SAME baseline. Report single/multi modes separately; average two initial repetitions inside each scene before scene-level macro statistics. Four designed scenes are the independent layout sample. High-initial-IoU subgroup uses the previously frozen public screening rule, never held-out scores. Exploratory follow-up using previously inspected layouts, not an untouched new-scene confirmatory test. No significance claims.",
            "failure_policy": "No SDK retry. Stop scheduling after connection failure. Resume only through explicit --retry-transport after inspection; resend identical packet in a new attempt directory, max two attempts per round and 144 total attempts. Invalid/refused/model-mismatched outputs remain failures. Preserve all attempts and usage. Never retry based on geometry scores.",
            "input_hashes": {str(p): digest(p) for p in inputs},
            "source_hashes": {str(p.resolve()): digest(p) for p in sources}}
    write_json(output / "plan.json", plan)
    write_json(output / "state.json", {"status": "prepared", "jobs": {j["id"]: {"status": "pending"} for j in jobs}})
    write_json(output / "request_budget.json", {"maximum_network_attempts": 144, "attempts": []})
    for source_path in sources:
        target = output / "source_snapshot/scenario_checker" / source_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target)
    for filename in ["requirements.lock", "pyproject.toml"]:
        shutil.copyfile(Path(__file__).resolve().parents[1] / filename, output / "source_snapshot" / filename)
    return plan


def verify_plan(root):
    root = Path(root)
    plan = read_json(root / "plan.json")
    for path, expected in {**plan["input_hashes"], **plan["source_hashes"]}.items():
        if digest(path) != expected:
            raise ValueError(f"Frozen ablation input/source changed: {path}")
    return plan


class Budget:
    def __init__(self, root, stop):
        self.path, self.stop, self.lock = Path(root) / "request_budget.json", stop, Lock()
        self.data = read_json(self.path)

    def reserve(self, directory):
        with self.lock:
            if self.stop.is_set():
                return False
            if len(self.data["attempts"]) >= self.data["maximum_network_attempts"]:
                self.stop.set()
                return False
            self.data["attempts"].append({"directory": str(Path(directory).resolve()), "reserved_at": now()})
            atomic_json(self.path, self.data)
            return True


def run_branch(root, plan, job, config, budget, stop, retry_transport=False, blender=None):
    root = Path(root)
    branch = root / "branches" / job["id"]
    branch.mkdir(parents=True, exist_ok=True)
    base = root / "baselines" / job["baseline_id"]
    current = base / "candidate.json"
    selected = []
    for index in [1, 2]:
        round_dir = branch / f"round_{index:02d}"
        packet = round_dir / "packet"
        if not packet.exists():
            source = base / ("observation_extra" if job["arm"] == "extra_view" else "observation_base")
            make_packet(source, current, packet, job["arm"], blender)
        if load_scene(packet / "current_scene.json") != load_scene(current):
            raise ValueError("Existing packet does not use the preceding candidate")
        attempts = sorted(round_dir.glob("attempt_*/call.json"))
        complete = [p for p in attempts if read_json(p)["status"] == "completed"]
        if len(complete) > 1:
            raise ValueError("Multiple successful attempts for one round")
        if complete:
            chosen = complete[0].parent
        else:
            if attempts:
                last = read_json(attempts[-1])
                if last["status"] != "failed" or not last.get("transport_failure"):
                    return {"status": "failed", "error": "Existing attempt is not a reviewed transport failure"}
                if not retry_transport:
                    stop.set()
                    return {"status": "paused_transport", "error": "Explicit transport recovery required"}
                if len(attempts) >= plan["max_attempts_per_round"]:
                    return {"status": "failed", "error": "Per-round transport attempt cap reached"}
            chosen = round_dir / f"attempt_{len(attempts)+1:02d}"
            if not budget.reserve(chosen):
                return {"status": "pending", "error": "Scheduling stopped; no new request sent"}
            print(f"{job['id']} | revision {index}/2 | attempt {len(attempts)+1}", flush=True)
            try:
                call_model(packet, job["arm"], chosen, plan["model"], plan["effort"], plan["max_output_tokens"], config=config)
            except Exception as error:
                receipt = read_json(chosen / "call.json") if (chosen / "call.json").exists() else {}
                if receipt.get("transport_failure"):
                    stop.set()
                    return {"status": "paused_transport", "error": str(error)}
                return {"status": "failed", "error": str(error)}
        receipt = read_json(chosen / "call.json")
        current = chosen / "candidate.json"
        if digest(current) != receipt["candidate_sha256"]:
            raise ValueError("Selected candidate was modified")
        selected.append({"round": index, "directory": str(chosen.relative_to(branch)), "candidate_sha256": receipt["candidate_sha256"], "response_id": receipt["response_id"]})
        atomic_json(branch / "trajectory.json", {"status": "running", "baseline_id": job["baseline_id"], "initial_sha256": digest(base / "candidate.json"), "rounds": selected})
    atomic_json(branch / "trajectory.json", {"status": "completed", "baseline_id": job["baseline_id"], "initial_sha256": digest(base / "candidate.json"), "rounds": selected, "finished_at": now()})
    return {"status": "completed", "finished_at": now()}


def run(root, workers=3, retry_transport=False, config=None, blender=None):
    root = Path(root).resolve()
    if workers not in [1, 2, 3, 4]:
        raise ValueError("Use 1–4 workers")
    plan, state = verify_plan(root), read_json(root / "state.json")
    config, executable = config or ApiConfig.from_env(), find_blender(blender)
    stop = Event()
    budget = Budget(root, stop)
    pending = [j for j in plan["jobs"] if state["jobs"][j["id"]]["status"] not in {"completed", "failed"}]
    state["status"] = "running"
    atomic_json(root / "state.json", state)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        def fill():
            while pending and len(active) < workers and not stop.is_set():
                job = pending.pop(0)
                state["jobs"][job["id"]] = {"status": "running"}
                future = pool.submit(run_branch, root, plan, job, config, budget, stop, retry_transport, executable)
                active[future] = job
        fill()
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                try:
                    state["jobs"][job["id"]] = future.result()
                except Exception as error:
                    state["jobs"][job["id"]] = {"status": "failed", "error": str(error)}
                atomic_json(root / "state.json", state)
            fill()
            atomic_json(root / "state.json", state)
    state["status"] = "completed" if all(x["status"] == "completed" for x in state["jobs"].values()) else ("paused_transport" if stop.is_set() else "incomplete")
    state["updated_at"] = now()
    atomic_json(root / "state.json", state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source-study", required=True, type=Path)
    prep.add_argument("--output", required=True, type=Path)
    execute = commands.add_parser("run")
    execute.add_argument("--study", required=True, type=Path)
    execute.add_argument("--workers", type=int, default=3)
    execute.add_argument("--retry-transport", action="store_true")
    for name in ["evaluate", "report"]:
        command = commands.add_parser(name)
        command.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        plan = prepare(args.source_study, args.output)
        print(f"Frozen {len(plan['jobs'])} branches; {plan['planned_new_calls']} planned new calls")
    elif args.command == "run":
        print(run(args.study, args.workers, args.retry_transport)["status"])
    else:
        from .ablation_report import evaluate_all, report
        print(evaluate_all(args.study) if args.command == "evaluate" else report(args.study))


if __name__ == "__main__":
    main()
