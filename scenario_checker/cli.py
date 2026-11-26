import argparse
import json
from pathlib import Path
import subprocess
import sys

from .experiment import CONDITIONS, evaluate, export_observation, feedback, prepare, demo
from .renderer import find_blender
from .report import build_report
from .schema import load_scene


def parser():
    root = argparse.ArgumentParser(description="Controlled 3D reconstruction with Blender and GPT-6 Astra Responses API.")
    sub = root.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Check Python dependencies and Blender")
    doctor.add_argument("--blender")
    prep = sub.add_parser("prepare", help="Create 3 scenes, render 9 views each and export public observation packages")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--resolution", type=int, default=256)
    prep.add_argument("--samples", type=int, default=8)
    prep.add_argument("--blender")
    controls = sub.add_parser("demo", help="Run synthetic controls, never model experiments")
    controls.add_argument("--dataset", type=Path, required=True)
    controls.add_argument("--blender")
    export = sub.add_parser("export", help="Export ONLY observed images and public camera/schema information")
    export.add_argument("--dataset", type=Path, required=True)
    export.add_argument("--scene", required=True)
    export.add_argument("--condition", choices=CONDITIONS, default="single")
    export.add_argument("--output", type=Path, required=True)
    fb = sub.add_parser("feedback", help="Render a candidate at observed views only; never read ground truth or held-out data")
    fb.add_argument("--observation", type=Path, required=True)
    fb.add_argument("--candidate", type=Path, required=True)
    fb.add_argument("--output", type=Path, required=True)
    fb.add_argument("--blender")
    ev = sub.add_parser("evaluate", help="Offline evaluation after reconstruction is finished")
    ev.add_argument("--dataset", type=Path, required=True)
    ev.add_argument("--scene", required=True)
    ev.add_argument("--candidate", type=Path, required=True)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--condition", choices=CONDITIONS, default="single")
    ev.add_argument("--blender")
    ev.add_argument("--model-call", type=Path, help="Completed call.json receipt for API provenance")
    ev.add_argument("--geometry-version", choices=["v1", "v2"], default="v1", help="v1 preserves historical studies; v2 separates geometry and appearance")
    rescore = sub.add_parser("rescore-study", help="Offline geometry V2 revision without model calls or rendering")
    rescore.add_argument("--study", type=Path, required=True)
    rescore.add_argument("--output", type=Path, required=True)
    challenge_prep = sub.add_parser("prepare-challenge", help="Render four harder scenes with oblique public cameras")
    challenge_prep.add_argument("--output", type=Path, required=True)
    challenge_prep.add_argument("--blender")
    challenge_plan = sub.add_parser("plan-challenge", help="Freeze public-only eligibility and paired feedback protocol before requests")
    challenge_plan.add_argument("--dataset", type=Path, required=True)
    challenge_plan.add_argument("--output", type=Path, required=True)
    challenge_plan.add_argument("--repeats", type=int, default=2)
    challenge_run = sub.add_parser("run-challenge", help="Execute pending challenge trajectories; never replay existing attempts")
    challenge_run.add_argument("--study", type=Path, required=True)
    challenge_run.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=3)
    challenge_report = sub.add_parser("summarize-challenge", help="Audit requests and report paired feedback changes")
    challenge_report.add_argument("--study", type=Path, required=True)
    report = sub.add_parser("report", help="Rebuild the local synthetic-control report")
    report.add_argument("--dataset", type=Path, required=True)
    validate = sub.add_parser("validate", help="Validate candidate scene JSON without rendering")
    validate.add_argument("candidate", type=Path)
    api_status = sub.add_parser("api-status", help="Check local API configuration without making a request or showing secrets")
    api_status.add_argument("--env-file", type=Path)
    compare = sub.add_parser("compare", help="Compare completed model trials for one scene and fixed model settings")
    compare.add_argument("trials", type=Path, nargs="+")
    compare.add_argument("--output", type=Path, required=True)
    study = sub.add_parser("study", help="Predeclare and run repeated trials across the prepared scenes")
    study.add_argument("--dataset", type=Path, required=True)
    study.add_argument("--output", type=Path, required=True)
    study.add_argument("--repeats", type=int, default=3)
    study.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=3)
    study.add_argument("--reuse", type=Path, nargs="*", default=[])
    study.add_argument("--plan-only", action="store_true")
    resume = sub.add_parser("run-study", help="Run only pending study jobs; never replay an existing API attempt")
    resume.add_argument("--study", type=Path, required=True)
    resume.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=3)
    summarize = sub.add_parser("summarize-study", help="Aggregate repeated trajectories by scene and condition")
    summarize.add_argument("--study", type=Path, required=True)
    for name, help_text in [("reconstruct", "Call the model using ONLY a public observation package"), ("trial", "Reconstruct a scene, then evaluate the complete trajectory")]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--model", default="gpt-6-astra")
        command.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium")
        command.add_argument("--max-output-tokens", type=int, default=8192)
        command.add_argument("--env-file", type=Path)
        command.add_argument("--dry-run", action="store_true", help="Prepare the first request without contacting the API")
        command.add_argument("--blender")
        if name == "reconstruct":
            command.add_argument("--observation", type=Path, required=True)
            command.add_argument("--feedback-rounds", type=int, choices=[0, 1, 2], default=0)
        else:
            command.add_argument("--dataset", type=Path, required=True)
            command.add_argument("--scene", required=True)
            command.add_argument("--condition", choices=CONDITIONS, default="single")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "doctor":
            import numpy
            import PIL
            blender = find_blender(args.blender)
            print(f"Python {sys.version.split()[0]}, NumPy {numpy.__version__}, Pillow {PIL.__version__}")
            print(f"Blender: {blender}")
            print(subprocess.check_output([blender, "--version"], text=True).splitlines()[0])
        elif args.command == "prepare":
            path = prepare(args.output, args.resolution, args.samples, args.blender)
            print(build_report(path))
        elif args.command == "demo":
            print(json.dumps(demo(args.dataset, args.blender), indent=2))
            print(args.dataset / "report.html")
        elif args.command == "export":
            print(export_observation(args.dataset, args.scene, args.condition, args.output))
        elif args.command == "feedback":
            print(feedback(args.observation, args.candidate, args.output, args.blender))
        elif args.command == "evaluate":
            result = evaluate(args.dataset, args.scene, args.candidate, args.output, args.condition, blender=args.blender, model_call=args.model_call, geometry_version=args.geometry_version)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "report":
            print(build_report(args.dataset))
        elif args.command == "validate":
            data = load_scene(args.candidate)
            print(f"Valid scene: {len(data['objects'])} objects")
        elif args.command == "api-status":
            from .api import ApiConfig, DEFAULT_MODEL
            config = ApiConfig.from_env(args.env_file)
            print(f"API key: configured (value hidden). Endpoint: {config.base_url}. Default model: {DEFAULT_MODEL}.")
            print("This only checks local configuration; model access and billing have not been verified.")
        elif args.command == "compare":
            from .report import compare_trials
            print(compare_trials(args.trials, args.output))
        elif args.command in {"study", "run-study"}:
            from .study import create_study, run_study
            if args.command == "study":
                result = create_study(args.dataset, args.output, args.repeats, args.reuse)
                print(f"Planned {result['total_trajectories']} trajectories, {result['new_trajectories']} new, {result['planned_new_api_calls']} new API calls.")
                if args.plan_only:
                    return 0
                directory = args.output
            else:
                directory = args.study
            result = run_study(directory, workers=args.workers)
            print(f"{result['status']}: {directory}")
            if result["status"] != "completed":
                return 1
        elif args.command == "summarize-study":
            from .study_report import summarize_study
            print(summarize_study(args.study))
        elif args.command == "rescore-study":
            from .rescore import rescore_study
            print(rescore_study(args.study, args.output))
        elif args.command == "prepare-challenge":
            from .challenge import prepare_challenge
            print(prepare_challenge(args.output, args.blender))
        elif args.command == "plan-challenge":
            from .challenge import create_challenge_plan
            plan = create_challenge_plan(args.dataset, args.output, args.repeats)
            print(f"Frozen {len(plan['jobs'])} initial reconstructions, at most {plan['maximum_api_calls']} API calls")
        elif args.command == "run-challenge":
            from .challenge import run_challenge
            result = run_challenge(args.study, args.workers)
            print(result["status"])
            return 0 if result["status"] == "completed" else 1
        elif args.command == "summarize-challenge":
            from .challenge_report import summarize_challenge
            print(summarize_challenge(args.study))
        elif args.command in {"reconstruct", "trial"}:
            from .api import ApiConfig
            from .model_run import reconstruct, trial
            config = None if args.dry_run else ApiConfig.from_env(args.env_file)
            options = dict(model=args.model, effort=args.effort, max_output_tokens=args.max_output_tokens, config=config, dry_run=args.dry_run, blender=args.blender)
            if args.command == "reconstruct":
                result = reconstruct(args.observation, args.output, feedback_rounds=args.feedback_rounds, **options)
            else:
                result = trial(args.dataset, args.scene, args.condition, args.output, **options)
            print(f"{result['status']}: {args.output}")
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
