"""Offline geometry evaluation, complete request audit and paired scene summaries."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import escape
import json
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from .ablation import digest, verify_plan
from .ablation_api import ARMS, build_request, difference_map
from .api import parse_response
from .metrics import appearance_metrics, geometry_metrics_v2, image_metrics
from .renderer import render
from .report import _embed, contact_sheet
from .schema import load_scene, read_json, write_json
from .study_report import candidate_signature, stats, write_csv

LABELS = {"repeat_only": "仅重复修订", "render_feedback": "普通渲染反馈", "difference_feedback": "渲染＋差异图", "extra_view": "渲染＋新增视角"}
ENGLISH = {"repeat_only": "Repeat only", "render_feedback": "Render", "difference_feedback": "Render + diff", "extra_view": "Render + extra view"}
METRICS = ["common_input_iou", "held_out_iou", "held_out_color_iou", "extra_view_iou", "count_absolute_error", "type_accuracy", "center_error_m", "size_mae_m", "relation_accuracy", "view_parallel_center_error_m", "view_perpendicular_center_error_m"]


def require_complete(root):
    state = read_json(Path(root) / "state.json")
    if state["status"] != "completed" or any(s["status"] != "completed" for s in state["jobs"].values()):
        raise ValueError("All reconstruction branches must finish before private evaluation")


def selected_candidate(root, job, index):
    root = Path(root)
    if index == 0:
        return root / "baselines" / job["baseline_id"] / "candidate.json"
    directory = root / "branches" / job["id"]
    trajectory = read_json(directory / "trajectory.json")
    chosen = next(r for r in trajectory["rounds"] if r["round"] == index)
    return directory / chosen["directory"] / "candidate.json"


def audit_requests(root):
    root = Path(root).resolve()
    require_complete(root)
    plan = verify_plan(root)
    ids, checks = [], []
    for job in plan["jobs"]:
        baseline = root / "baselines" / job["baseline_id"]
        base_meta = read_json(baseline / ("observation_extra" if job["arm"] == "extra_view" else "observation_base") / "observation.json")
        reference_packet = baseline / ("observation_extra" if job["arm"] == "extra_view" else "observation_base")
        if set(job["observed_views"]) & set(plan["held_out_views"]):
            raise ValueError("Held-out view entered an observation arm")
        branch = root / "branches" / job["id"]
        trajectory = read_json(branch / "trajectory.json")
        if trajectory["status"] != "completed" or [r["round"] for r in trajectory["rounds"]] != [1, 2]:
            raise ValueError("Fixed two-round protocol violated")
        if trajectory["initial_sha256"] != digest(baseline / "candidate.json"):
            raise ValueError("Branch did not start from the shared baseline")
        for index in [1, 2]:
            candidate_path = selected_candidate(root, job, index)
            current = selected_candidate(root, job, index - 1)
            packet = branch / f"round_{index:02d}/packet"
            receipt = read_json(candidate_path.parent / "call.json")
            payload, audit = build_request(packet, job["arm"], plan["model"], plan["effort"], plan["max_output_tokens"])
            if payload != read_json(candidate_path.parent / "request.json") or audit["request_sha256"] != receipt["request_sha256"]:
                raise ValueError("Recorded request differs from explicit public-only inputs")
            if read_json(packet / "observation.json") != base_meta or receipt["observed_views"] != job["observed_views"]:
                raise ValueError("Observation metadata changed")
            if load_scene(packet / "current_scene.json") != load_scene(current):
                raise ValueError("Feedback uses a different preceding candidate")
            for name in base_meta["images"]:
                if (packet / name).read_bytes() != (reference_packet / name).read_bytes():
                    raise ValueError("Original observation changed during revision")
                if job["arm"] == "difference_feedback":
                    # Recompute from public pixels into an audit-only file.
                    destination = root / "audit_images" / job["id"] / f"round_{index:02d}_{name}"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    difference_map(packet / name, packet / f"current_{name}", destination)
                    if destination.read_bytes() != (packet / f"difference_{name}").read_bytes():
                        raise ValueError("Difference map contains information beyond public pixel differences")
            raw = read_json(candidate_path.parent / "response.json")
            if receipt["status"] != "completed" or not receipt["model_experiment"] or digest(candidate_path) != receipt["candidate_sha256"]:
                raise ValueError("Invalid candidate/API provenance")
            if load_scene(candidate_path) != parse_response(raw) or receipt["returned_model"] != raw["model"]:
                raise ValueError("Candidate differs from raw response")
            if raw["model"] != plan["model"] and not raw["model"].startswith(plan["model"] + "-"):
                raise ValueError("Returned model differs from protocol")
            ids.append(receipt["response_id"])
            checks.append({"job_id": job["id"], "round": index, "response_id": receipt["response_id"],
                           "public_request_verified": True, "reference_unchanged": True,
                           "candidate_matches_response": True, "preceding_candidate_verified": True})
    if len(ids) != len(set(ids)) or len(ids) != 128:
        raise ValueError("Expected 128 distinct successful revision responses")
    attempts = list(root.glob("branches/*/round_*/attempt_*/call.json"))
    budget = read_json(root / "request_budget.json")
    if len(attempts) != len(budget["attempts"]) or len(attempts) > plan["maximum_network_attempts"]:
        raise ValueError("Network attempt ledger/cap mismatch")
    selected_ids = set(ids)
    failed = 0
    for path in attempts:
        receipt = read_json(path)
        if receipt["status"] == "completed":
            if receipt["response_id"] not in selected_ids:
                raise ValueError("A successful response was silently discarded")
        elif receipt["status"] == "failed" and receipt.get("transport_failure"):
            failed += 1
        else:
            raise ValueError("Unexpected abandoned, submitted or nontransport-failed request")
    result = {"passed": True, "network_attempts": len(attempts), "successful_unique_responses": len(ids),
              "transport_failures_preserved": failed, "shared_initial_candidates": 16,
              "test_views_independent": True, "plan_sha256": digest(root / "plan.json"), "checks": checks}
    write_json(root / "audit.json", result)
    return result


def reference_path(root, plan, sid, view):
    return (Path(root) / "extra_reference" / sid / "extra.png" if view == "extra" else
            Path(plan["dataset"]) / "reference" / sid / f"{view}.png")


def depth_components(truth, candidate, geometry, camera):
    direction = np.array(camera["position"], dtype=float) - np.array(camera["target"], dtype=float)
    direction /= np.linalg.norm(direction)
    parallel, perpendicular = [], []
    for match in geometry["matching"]:
        a, b = truth["objects"][match["reference_index"]], candidate["objects"][match["candidate_index"]]
        error = np.array(b["position"]) - np.array(a["position"])
        along = float(error.dot(direction))
        parallel.append(abs(along))
        perpendicular.append(float(np.linalg.norm(error - along * direction)))
    return {"view_parallel_center_error_m": mean(parallel) if parallel else None,
            "view_perpendicular_center_error_m": mean(perpendicular) if perpendicular else None}


def evaluate_candidate(root, plan, task):
    root = Path(root)
    spec = read_json(root / "protocol.json")
    candidate_path, output = Path(task["candidate"]), Path(task["output"])
    if (output / "metrics.json").exists():
        existing = read_json(output / "metrics.json")
        if existing["candidate_sha256"] != digest(candidate_path) or existing["protocol_sha256"] != digest(root / "protocol.json"):
            raise ValueError("Existing evaluation does not match candidate/protocol")
        return existing
    truth = load_scene(Path(plan["dataset"]) / "ground_truth" / f"{task['scene_id']}.json")
    candidate = load_scene(candidate_path)
    renderer = render(candidate, spec, output / "renders")
    scores = {c["id"]: image_metrics(reference_path(root, plan, task["scene_id"], c["id"]), output / "renders" / f"{c['id']}.png") for c in spec["cameras"]}
    geometry = geometry_metrics_v2(truth, candidate)
    def average(views, metric="silhouette_iou"):
        values = [scores[v][metric] for v in views if scores[v][metric] is not None]
        return mean(values) if values else None
    common_views = spec["single_views"] if task["mode"] == "single" else spec["multi_views"]
    result = {"scene_id": task["scene_id"], "mode": task["mode"], "observed_views": task["observed_views"],
              "common_input_views": common_views, "held_out_views": spec["held_out_views"],
              "common_input_iou": average(common_views), "observed_iou": average(task["observed_views"]),
              "primary_input_iou": scores["front"]["silhouette_iou"],
              "held_out_iou": average(spec["held_out_views"]),
              "held_out_color_iou": average(spec["held_out_views"], "color_region_mean_iou"),
              "extra_view_iou": scores["extra"]["silhouette_iou"], "geometry": geometry,
              "appearance": appearance_metrics(truth, candidate, geometry), "per_view": scores,
              "candidate_sha256": digest(candidate_path), "protocol_sha256": digest(root / "protocol.json"),
              "reference_sha256": digest(Path(plan["dataset"]) / "ground_truth" / f"{task['scene_id']}.json"),
              "renderer": renderer, **depth_components(truth, candidate, geometry, spec["cameras"][0])}
    write_json(output / "metrics.json", result)
    return result


def evaluate_all(root):
    root = Path(root).resolve()
    require_complete(root)
    plan = verify_plan(root)
    audit_requests(root)
    tasks = []
    for base in plan["baselines"]:
        tasks.append({**base, "observed_views": base["base_views"],
                      "candidate": str(root / "baselines" / base["id"] / "candidate.json"),
                      "output": str(root / "evaluation/baselines" / base["id"])})
    for job in plan["jobs"]:
        for index in [1, 2]:
            tasks.append({**job, "candidate": str(selected_candidate(root, job, index)),
                          "output": str(root / "evaluation/branches" / job["id"] / f"round_{index:02d}")})
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(evaluate_candidate, root, plan, task) for task in tasks]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count % 12 == 0:
                print(f"Offline evaluation: {count}/{len(tasks)} candidates", flush=True)
    write_json(root / "evaluation/completion.json", {"completed": True, "candidates": len(tasks), "views_per_candidate": 10,
                                                   "model_phase_completed_before_evaluation": True})
    return root / "evaluation/completion.json"


def flatten(metrics):
    g = metrics["geometry"]
    return {**{k: metrics[k] for k in ["common_input_iou", "held_out_iou", "held_out_color_iou", "extra_view_iou", "view_parallel_center_error_m", "view_perpendicular_center_error_m"]},
            "count_absolute_error": g["count_absolute_error"], "type_accuracy": g["type_accuracy_on_reference_objects"],
            "center_error_m": g["matched_center_error_m"], "size_mae_m": g["matched_size_mae_m"],
            "relation_accuracy": g["relation_accuracy"]}


def difference(after, before):
    return {key: after[key] - before[key] if after[key] is not None and before[key] is not None else None for key in METRICS}


def collect(root):
    root = Path(root)
    require_complete(root)
    if not read_json(root / "evaluation/completion.json")["completed"]:
        raise ValueError("Complete all offline evaluations first")
    plan = verify_plan(root)
    baselines = {b["id"]: b for b in plan["baselines"]}
    rows, steps = [], []
    threshold = plan["threshold_for_descriptive_tradeoffs"]
    for job in plan["jobs"]:
        base = baselines[job["baseline_id"]]
        before = flatten(read_json(root / "evaluation/baselines" / job["baseline_id"] / "metrics.json"))
        rounds = [flatten(read_json(root / "evaluation/branches" / job["id"] / f"round_{i:02d}/metrics.json")) for i in [1, 2]]
        after = rounds[-1]
        delta = difference(after, before)
        row = {**job, "initial": before, "round1": rounds[0], "final": after, "delta": delta,
               "previously_eligible": base["previously_eligible"], "previous_screening_iou": base["previous_screening_iou"],
               "geometry_changed": candidate_signature(selected_candidate(root, job, 0), False) != candidate_signature(selected_candidate(root, job, 2), False),
               "input_improved_test_worsened": delta["common_input_iou"] > threshold and delta["held_out_iou"] < -threshold}
        rows.append(row)
        for i, (a, b) in enumerate(zip([before, *rounds[:-1]], rounds), 1):
            change = difference(b, a)
            steps.append({"id": job["id"], "baseline_id": job["baseline_id"], "mode": job["mode"], "arm": job["arm"],
                          "from_round": i - 1, "to_round": i, **change,
                          "input_improved_test_worsened": change["common_input_iou"] > threshold and change["held_out_iou"] < -threshold})
    scenes = sorted({b["scene_id"] for b in plan["baselines"]})
    cells = []
    for scene in scenes:
        for mode in ["single", "multi"]:
            for arm in ARMS:
                subset = [r for r in rows if r["scene_id"] == scene and r["mode"] == mode and r["arm"] == arm]
                cells.append({"scene_id": scene, "mode": mode, "arm": arm, "n": len(subset),
                              **{stage: {k: stats([r[stage][k] for r in subset]) for k in METRICS} for stage in ["initial", "final", "delta"]}})
    groups = []
    for mode in ["single", "multi"]:
        for arm in ARMS:
            group = [c for c in cells if c["mode"] == mode and c["arm"] == arm]
            groups.append({"mode": mode, "arm": arm, "n_scenes": len(group), "n_baselines": sum(c["n"] for c in group),
                           **{stage: {k: stats([c[stage][k]["mean"] for c in group]) for k in METRICS} for stage in ["initial", "final", "delta"]}})
    comparisons = []
    for treatment, control in [("render_feedback", "repeat_only"), ("difference_feedback", "render_feedback"), ("extra_view", "render_feedback")]:
        for base in plan["baselines"]:
            a = next(r for r in rows if r["baseline_id"] == base["id"] and r["arm"] == treatment)
            b = next(r for r in rows if r["baseline_id"] == base["id"] and r["arm"] == control)
            comparisons.append({"baseline_id": base["id"], "scene_id": base["scene_id"], "mode": base["mode"],
                                "treatment": treatment, "control": control, **difference(a["final"], b["final"])})
    contrast_groups = []
    for treatment, control in [("render_feedback", "repeat_only"), ("difference_feedback", "render_feedback"), ("extra_view", "render_feedback")]:
        for mode in ["single", "multi"]:
            subset = [c for c in comparisons if c["treatment"] == treatment and c["control"] == control and c["mode"] == mode]
            scene_means = [{k: stats([c[k] for c in subset if c["scene_id"] == sid])["mean"] for k in METRICS} for sid in scenes]
            contrast_groups.append({"mode": mode, "treatment": treatment, "control": control,
                                    "paired_baselines": len(subset), "independent_layouts": len(scenes),
                                    "metrics": {k: stats([r[k] for r in scene_means]) for k in METRICS},
                                    "test_iou_better_baselines": sum(c["held_out_iou"] > threshold for c in subset),
                                    "test_iou_worse_baselines": sum(c["held_out_iou"] < -threshold for c in subset)})
    high_groups = []
    for mode in ["single", "multi"]:
        for arm in ARMS:
            subset = [r for r in rows if r["mode"] == mode and r["arm"] == arm and not r["previously_eligible"]]
            high_groups.append({"mode": mode, "arm": arm, "n_baselines": len(subset),
                                "n_scenes": len({r["scene_id"] for r in subset}),
                                "delta": {k: stats([r["delta"][k] for r in subset]) for k in METRICS}})
    calls = []
    for path in sorted(root.glob("branches/*/round_*/attempt_*/call.json")):
        record = read_json(path)
        calls.append({"branch": path.parent.parent.parent.name, "round": path.parent.parent.name, "attempt": path.parent.name,
                      **{k: record.get(k) for k in ["status", "arm", "returned_model", "usage", "latency_seconds", "response_id"]}})
    return {"planned_branches": 64, "completed_branches": len(rows), "initial_candidates_reused": 16,
            "new_request_attempts": len(calls), "new_successful_responses": sum(c["status"] == "completed" for c in calls),
            "failed_attempts": sum(c["status"] == "failed" for c in calls),
            "usage": {k: sum((c["usage"] or {}).get(k, 0) for c in calls) for k in ["input_tokens", "output_tokens", "total_tokens"]},
            "groups": groups, "scene_cells": cells, "paired_contrasts": contrast_groups, "paired_differences": comparisons,
            "high_initial_fit": high_groups, "rows": rows, "steps": steps, "calls": calls,
            "tradeoff_trajectories": sum(r["input_improved_test_worsened"] for r in rows),
            "tradeoff_steps": sum(r["input_improved_test_worsened"] for r in steps),
            "geometry_changed_trajectories": sum(r["geometry_changed"] for r in rows),
            "interpretation": "Each branch starts from the same archived candidate within a baseline. Two initial repetitions are averaged within each of four layouts before macro statistics. SD describes variation across four layout means, not a confidence interval. No significance claims. High-input-fit subgroup is selected by prior public screening only. These previously inspected layouts support exploratory, not untouched-test-set population inference."}


def report(root):
    root = Path(root).resolve()
    summary = collect(root)
    write_json(root / "summary.json", summary)
    flat = []
    for r in summary["rows"]:
        row = {k: r[k] for k in ["id", "baseline_id", "scene_id", "mode", "repeat", "arm", "previously_eligible", "geometry_changed", "input_improved_test_worsened"]}
        row.update({f"{stage}_{k}": r[stage][k] for stage in ["initial", "round1", "final", "delta"] for k in METRICS})
        flat.append(row)
    write_csv(root / "branches.csv", flat, list(flat[0]))
    write_csv(root / "paired_differences.csv", summary["paired_differences"], list(summary["paired_differences"][0]))
    write_csv(root / "feedback_steps.csv", summary["steps"], list(summary["steps"][0]))
    _plots(root, summary)
    _html(root, summary)
    return root / "report.html"


def _plots(root, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = ["#7a8392", "#245edb", "#8c46c5", "#13815e"]
    for row, mode in enumerate(["single", "multi"]):
        for col, metric in enumerate(["held_out_iou", "center_error_m"]):
            ax = axes[row, col]
            groups = [next(g for g in summary["groups"] if g["mode"] == mode and g["arm"] == arm) for arm in ARMS]
            values = [g["final"][metric]["mean"] for g in groups]
            ax.bar(range(4), values, color=colors, alpha=.85)
            for i, arm in enumerate(ARMS):
                cells = [g for g in summary["scene_cells"] if g["mode"] == mode and g["arm"] == arm]
                ax.scatter([i] * len(cells), [c["final"][metric]["mean"] for c in cells], color="#172135", s=20, zorder=3)
            ax.axhline(groups[0]["initial"][metric]["mean"], color="#172135", linestyle="--", label="Shared initial mean")
            ax.set(xticks=range(4), xticklabels=[ENGLISH[a] for a in ARMS], title=f"{mode.title()} | {'held-out silhouette' if col == 0 else 'center error'}", ylabel="IoU (higher better)" if col == 0 else "Meters (lower better)")
            ax.tick_params(axis="x", labelrotation=15)
            ax.set_ylim(bottom=0, top=1.03 if col == 0 else None)
            ax.grid(axis="y", alpha=.2)
            ax.legend(fontsize=9)
    fig.suptitle("Paired feedback ablations | dots = four layout means; two initial repetitions per layout")
    fig.savefig(root / "geometry_comparison.png", dpi=160)
    fig.savefig(root / "geometry_comparison.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, mode in zip(axes, ["single", "multi"]):
        contrasts = [c for c in summary["paired_contrasts"] if c["mode"] == mode]
        labels = [f"{ENGLISH[c['treatment']]}\nminus {ENGLISH[c['control']]}" for c in contrasts]
        values = [c["metrics"]["held_out_iou"]["mean"] for c in contrasts]
        ax.bar(range(3), values, color=["#245edb", "#8c46c5", "#13815e"])
        ax.axhline(0, color="#172135", linewidth=1)
        ax.set(xticks=range(3), xticklabels=labels, ylabel="Paired held-out IoU difference", title=mode.title())
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Prespecified contrasts | equal revision-call count; descriptive means across four layouts")
    fig.savefig(root / "paired_contrasts.png", dpi=160)
    fig.savefig(root / "paired_contrasts.svg")
    plt.close(fig)


def _html(root, summary):
    plan = read_json(root / "plan.json")
    def number(x):
        return "—" if x is None else f"{x:.4f}"
    table = []
    for group in summary["groups"]:
        table.append(f"<tr><td>{group['mode']}</td><td>{LABELS[group['arm']]}</td>" +
                     "".join(f"<td>{number(group['final'][k]['mean'])}</td>" for k in ["common_input_iou", "held_out_iou", "count_absolute_error", "center_error_m", "size_mae_m", "type_accuracy", "relation_accuracy", "view_parallel_center_error_m"]) + "</tr>")
    contrasts = []
    for c in summary["paired_contrasts"]:
        contrasts.append(f"<tr><td>{c['mode']}</td><td>{LABELS[c['treatment']]} − {LABELS[c['control']]}</td>" +
                         "".join(f"<td>{number(c['metrics'][k]['mean'])}</td>" for k in ["held_out_iou", "center_error_m", "size_mae_m", "view_parallel_center_error_m"]) +
                         f"<td>{c['test_iou_better_baselines']} / {c['test_iou_worse_baselines']}</td></tr>")
    high = []
    for c in summary["high_initial_fit"]:
        high.append(f"<tr><td>{c['mode']}</td><td>{LABELS[c['arm']]}</td><td>{c['n_baselines']} / {c['n_scenes']}</td><td>{number(c['delta']['held_out_iou']['mean'])}</td><td>{number(c['delta']['center_error_m']['mean'])}</td></tr>")
    cards = []
    # Show every baseline and all arms, avoiding outcome-based gallery selection.
    for base in sorted(plan["baselines"], key=lambda b: b["id"]):
        output = root / "galleries" / f"{base['id']}.png"
        output.parent.mkdir(exist_ok=True)
        views = ["front", "extra", "held_45"]
        target_dir = root / "gallery_reference" / base["scene_id"]
        target_dir.mkdir(parents=True, exist_ok=True)
        for view in views:
            destination = target_dir / f"{view}.png"
            if not destination.exists():
                destination.write_bytes(reference_path(root, plan, base["scene_id"], view).read_bytes())
        images = [("Target", target_dir), ("Shared initial", root / "evaluation/baselines" / base["id"] / "renders")]
        for arm in ARMS:
            images.append((ENGLISH[arm], root / "evaluation/branches" / f"{base['id']}__{arm}" / "round_02/renders"))
        contact_sheet(images, views, output, base["id"])
        cards.append(f"<details><summary>{escape(base['id'])} · {'原高拟合组' if not base['previously_eligible'] else '原低拟合组'}</summary><img src='{_embed(output)}' alt='{base['id']} 四分支完整对照'></details>")
    branch_rows = []
    for r in sorted(summary["rows"], key=lambda x: x["id"]):
        branch_rows.append(f"<tr><td>{r['id']}</td><td>{number(r['initial']['held_out_iou'])}</td><td>{number(r['final']['held_out_iou'])}</td><td>{number(r['delta']['held_out_iou'])}</td><td>{number(r['initial']['center_error_m'])}</td><td>{number(r['final']['center_error_m'])}</td></tr>")
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>配对反馈对照 · 几何恢复</title>
<style>body{{font:16px/1.7 system-ui;background:#eef2f7;color:#172135;margin:0}}main{{max-width:1180px;margin:auto;padding:30px}}section,details{{background:white;padding:24px;margin:24px 0;border:1px solid #dbe2ec;border-radius:10px}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;font-size:14px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}}.scroll{{overflow:auto}}a{{color:#245edb}}summary{{cursor:pointer;font-weight:600}}</style>
<main><h1>三个改进方向的配对对照：几何恢复效果</h1><p>4 个固定场景 × 单/多视图 × 2 份初始重建 × 4 个分支 × 2 轮修订。</p>
<section><h2>完整执行与独立测试</h2><p>完成 {summary['completed_branches']} 条分支、{summary['new_successful_responses']} 次成功修订，沿用 16 份已保存的初始候选。实际请求尝试 {summary['new_request_attempts']} 次，其中 {summary['failed_attempts']} 次连接失败，所有失败保留；仅连接恢复后按相同输入显式补发。已返回用量：输入 {summary['usage']['input_tokens']:,}、输出 {summary['usage']['output_tokens']:,} tokens，失败未返回用量不代表未计费。</p>
<p>同一起点的四个分支使用完全相同的初始 JSON，并固定修订两轮；不筛掉高输入 IoU 案例，不挑选最佳轮。所有重建分支完成后才评价真实几何和测试视角。新增相机位置 [-8,-2.5,3.0]、目标 [0,0,1.45]、正交尺度 6.5，与原六个测试相机完全分开；测试相机和参考图均未改变。</p>
<p>仅重复修订：原始观察图＋当前 JSON。普通反馈：再提供当前渲染。差异图组：再提供仅由原始图和当前渲染计算的像素差异图。新增视角组：在普通反馈基础上增加一个真实观察图及其对应当前渲染。模型、推理强度、输出上限和调用轮数一致，实际输入图像/token 数不同。</p>
<p><a href="plan.json">运行前协议</a> · <a href="audit.json">128 次成功请求审计</a> · <a href="branches.csv">完整分支 CSV</a> · <a href="paired_differences.csv">配对差异 CSV</a> · <a href="feedback_steps.csv">逐步变化</a> · <a href="summary.json">完整统计 JSON</a></p></section>
<section><h2>各分支最终结果</h2><p>先在每个场景内平均两份初始重建的结果，再等权平均四个场景。单/多视图分别报告。共同输入 IoU 始终只计算该起点原有的观察视角，因此新增视角组不会因为多平均一个视角而改变比较口径。中心、尺寸与纵深误差按 V2 几何对应计算，仅对匹配对象取平均，必须结合物体数量差阅读；颜色另评。</p>
<div class="scroll"><table><tr><th>起点模式</th><th>分支</th><th>共同输入 IoU ↑</th><th>测试 IoU ↑</th><th>物体数误差 ↓</th><th>中心误差 / m ↓</th><th>尺寸误差 / m ↓</th><th>类型准确率 ↑</th><th>关系准确率 ↑</th><th>沿原视线误差 / m ↓</th></tr>{''.join(table)}</table></div>
<img src='{_embed(root / 'geometry_comparison.png')}' alt='四分支几何恢复比较'><p>点为四个场景各自的均值，虚线为共同初始结果的均值。图中场景差异不是置信区间。</p></section>
<section><h2>同一起点的预定配对比较</h2><p>每一差值先在同一份初始候选的两个分支间计算，再按场景汇总。测试 IoU 差值为正表示改善；位置/尺寸误差差值为负表示改善。“提高/下降”计数使用 ±0.005 的测试 IoU 阈值，每格共 8 份起点。</p>
<div class="scroll"><table><tr><th>模式</th><th>处理 − 对照</th><th>测试 IoU Δ ↑</th><th>中心误差 Δ / m ↓</th><th>尺寸误差 Δ / m ↓</th><th>沿视线误差 Δ / m ↓</th><th>测试提高 / 下降起点数</th></tr>{''.join(contrasts)}</table></div>
<img src='{_embed(root / 'paired_contrasts.png')}' alt='三个预定配对差值'></section>
<section><h2>原先因输入拟合较高而跳过反馈的起点</h2><p>子集只使用上一轮已冻结的公开图像筛选结果：白底前景 min(RGB)&lt;245 的平均 IoU ≥0.98。以下是相对各自初始候选的变化；属于描述性子组，单视图子组场景数尤其小。</p><div class="scroll"><table><tr><th>模式</th><th>分支</th><th>起点数 / 场景数</th><th>测试 IoU Δ ↑</th><th>中心误差 Δ / m ↓</th></tr>{''.join(high)}</table></div></section>
<section><h2>局限与解释</h2><p>这些场景已用于前期分析，本次是预先固定协议的探索性后续对照，不是全新场景上的确认性泛化测试。独立布局只有 4 个；重复请求、分支和六个测试视角不能当作独立场景扩大样本量。一次分支运行仍含模型随机性，不作显著性或总体能力声明。</p><p>新视角统一固定，未保证每个被遮挡对象都完整显露。差异图和图例作为一个辅助反馈包一起加入；不同分支实际图像/token 用量不同，因此结论针对同等修订调用次数，不是同等计算成本。几何偏离真值也不自动代表违反可见证据。</p><p>初始→最终出现 {summary['tradeoff_trajectories']} 条输入 IoU 提高超过 0.005、测试 IoU 下降超过 0.005 的轨迹；逐轮口径为 {summary['tradeoff_steps']} 步。{summary['geometry_changed_trajectories']} / 64 条轨迹改变了几何。</p></section>
<details><summary>全部 64 条分支的数值结果</summary><div class="scroll"><table><tr><th>分支</th><th>初始测试</th><th>最终测试</th><th>测试 Δ</th><th>初始中心误差</th><th>最终中心误差</th></tr>{''.join(branch_rows)}</table></div></details>
<section><h2>全部起点的可视对照</h2><p>保留全部 16 份起点，未按结果挑选示例。每张图依次展示真值、共同初始候选和四个分支最终候选。列为原 front、新增 extra、独立测试 held_45；只有新增视角分支收到 extra，任何分支都没有收到 held_45。</p></section>{''.join(cards)}</main></html>"""
    (root / "report.html").write_text(html, encoding="utf-8")
