"""Descriptive repeat statistics. Scenes, not rendered views, are the unit."""
import csv
from html import escape
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

from .experiment import CONDITIONS
from .report import _embed, contact_sheet
from .schema import read_json, write_json
from .study import validate_completed, verify_study_inputs

LABELS = {"single": "单视图", "multi": "多视图", "single_feedback": "单视图＋反馈", "multi_feedback": "多视图＋反馈"}
SCENES = {"01_separated": "无遮挡", "02_occlusion": "遮挡", "03_depth_ambiguity": "深度歧义"}
ENGLISH = {"single": "Single", "multi": "Multi", "single_feedback": "Single + feedback", "multi_feedback": "Multi + feedback"}
METRICS = ["primary_input_iou", "observed_iou", "held_out_iou", "held_out_color_iou", "count_absolute_error", "type_accuracy", "relation_accuracy", "matched_center_error_m", "matched_size_mae_m", "object_recall"]


def stats(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite value in study metrics")
    return {"n": len(values), "mean": mean(values), "sd": stdev(values) if len(values) > 1 else None, "min": min(values), "max": max(values)}


def flatten(metrics):
    g = metrics["geometry"]
    return {
        **{key: metrics[key] for key in METRICS[:4]},
        **{key: g[key] for key in ["count_absolute_error", "relation_accuracy", "matched_center_error_m", "matched_size_mae_m", "object_recall"]},
        "type_accuracy": g["type_accuracy_on_reference_objects"],
    }


def candidate_signature(path, include_color=True):
    candidate = read_json(path)
    objects = []
    for obj in candidate["objects"]:
        shape = (obj["type"], tuple(float(v) for v in obj["position"]), tuple(float(v) for v in obj["size"]), float(obj["yaw_deg"]))
        objects.append((obj["color"], *shape) if include_color else shape)
    return json.dumps(sorted(objects), separators=(",", ":"))


def group_results(rows, scene_ids, repeats):
    groups = []
    for scene in scene_ids:
        for condition in CONDITIONS:
            attempts = [r for r in rows if r["scene_id"] == scene and r["condition"] == condition]
            good = [r for r in attempts if r["status"] == "completed"]
            groups.append({
                "scene_id": scene, "condition": condition,
                "planned": repeats, "completed": len(good),
                "failed": sum(r["status"] in {"failed", "interrupted"} for r in attempts),
                "pending": sum(r["status"] in {"pending", "running"} for r in attempts),
                "success_rate": len(good) / repeats,
                "unique_final_scenes": len({r["candidate_signature"] for r in good}),
                "unique_final_geometries": len({r.get("geometry_signature", r["candidate_signature"]) for r in good}),
                "geometry_exact_ignoring_color": sum(r.get("geometry_exact_ignoring_color", False) for r in good),
                "scene_exact_including_color": sum(r.get("scene_exact_including_color", False) for r in good),
                "metrics": {key: stats([r["final"][key] for r in good]) for key in METRICS},
                "feedback_delta_input": stats([r["delta_input"] for r in good if r["feedback_rounds"]]),
                "feedback_delta_test": stats([r["delta_test"] for r in good if r["feedback_rounds"]]),
            })
    return groups


def macro_statistics(groups):
    macro = {}
    for condition in CONDITIONS:
        cells = [g for g in groups if g["condition"] == condition]
        macro[condition] = {key: stats([g["metrics"][key]["mean"] for g in cells]) for key in METRICS}
    return macro


def feedback_transition(before, after, threshold):
    delta_input = after["primary_input_iou"] - before["primary_input_iou"]
    delta_test = after["held_out_iou"] - before["held_out_iou"]
    return {"delta_input": delta_input, "delta_test": delta_test,
            "input_improved_test_worsened": delta_input > threshold and delta_test < -threshold}


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect_summary(root):
    root = Path(root)
    plan = read_json(root / "study.json")
    verify_study_inputs(plan)
    rows, transitions, calls = [], [], []
    threshold = plan["feedback_change_threshold"]
    for job in plan["jobs"]:
        directory = Path(job["directory"])
        row = {key: job[key] for key in ["id", "scene_id", "condition", "repeat", "source", "status", "directory"]}
        for path in sorted(directory.glob("trajectory/round_*/call.json")):
            call = read_json(path)
            if call["status"] == "prepared":
                continue
            calls.append({"trial_id": job["id"], "source": job["source"], "status": call["status"], "returned_model": call.get("returned_model"), "latency_seconds": call.get("latency_seconds"), "usage": call.get("usage"), "request_id": call.get("request_id"), "response_id": call.get("response_id")})
        if job["status"] == "completed":
            validate_completed(directory, plan, job["scene_id"], job["condition"])
            results = read_json(directory / "results.json")
            rounds = [{"round": item["round"], **flatten(item["metrics"])} for item in results["rounds"]]
            final = next(r for r in rounds if r["round"] == results["final_round"])
            initial = rounds[0]
            candidate_path = directory / "trajectory" / f"round_{final['round']:02d}" / "candidate.json"
            truth_path = Path(plan["dataset"]) / "ground_truth" / f"{job['scene_id']}.json"
            geometry_signature = candidate_signature(candidate_path, include_color=False)
            full_signature = candidate_signature(candidate_path)
            row.update(final=final, rounds=rounds, final_round=results["final_round"], feedback_rounds=len(rounds) - 1,
                       delta_input=final["primary_input_iou"] - initial["primary_input_iou"],
                       delta_test=final["held_out_iou"] - initial["held_out_iou"],
                       candidate_signature=full_signature, geometry_signature=geometry_signature,
                       geometry_exact_ignoring_color=geometry_signature == candidate_signature(truth_path, include_color=False),
                       scene_exact_including_color=full_signature == candidate_signature(truth_path))
            for before, after in zip(rounds, rounds[1:]):
                changed = candidate_signature(directory / "trajectory" / f"round_{before['round']:02d}" / "candidate.json") != candidate_signature(directory / "trajectory" / f"round_{after['round']:02d}" / "candidate.json")
                geometry_changed = candidate_signature(directory / "trajectory" / f"round_{before['round']:02d}" / "candidate.json", include_color=False) != candidate_signature(directory / "trajectory" / f"round_{after['round']:02d}" / "candidate.json", include_color=False)
                before_views = results["rounds"][before["round"]]["metrics"]["per_view"]
                after_views = results["rounds"][after["round"]]["metrics"]["per_view"]
                transitions.append({"trial_id": job["id"], "scene_id": job["scene_id"], "condition": job["condition"], "repeat": job["repeat"], "from_round": before["round"], "to_round": after["round"], "candidate_changed": changed, "geometry_changed": geometry_changed, "appearance_only_changed": changed and not geometry_changed,
                                    "delta_input_color_iou": after_views["front"]["color_region_mean_iou"] - before_views["front"]["color_region_mean_iou"], **feedback_transition(before, after, threshold)})
        else:
            row["error"] = job.get("error")
        rows.append(row)
    groups = group_results(rows, plan["scene_ids"], plan["repeats"])
    usage = {key: sum((c["usage"] or {}).get(key, 0) for c in calls) for key in ["input_tokens", "output_tokens", "total_tokens"]}
    new_usage = {key: sum((c["usage"] or {}).get(key, 0) for c in calls if c["source"] == "new") for key in ["input_tokens", "output_tokens", "total_tokens"]}
    return {
        "schema_version": 1, "study_status": plan["status"], "model": plan["model"],
        "reasoning_effort": plan["reasoning_effort"], "max_output_tokens": plan["max_output_tokens"],
        "scene_ids": plan["scene_ids"], "repeats": plan["repeats"],
        "planned_trajectories": len(rows), "completed_trajectories": sum(r["status"] == "completed" for r in rows),
        "failed_trajectories": sum(r["status"] in {"failed", "interrupted"} for r in rows),
        "api_calls": len(calls), "new_api_calls": sum(c["source"] == "new" for c in calls),
        "calls_without_usage": sum(c["usage"] is None for c in calls),
        "usage": usage, "new_usage": new_usage,
        "returned_models": sorted({c["returned_model"] for c in calls if c["returned_model"]}),
        "groups": groups, "macro_by_scene": macro_statistics(groups),
        "feedback_steps": transitions,
        "feedback_change_threshold": threshold,
        "feedback_tradeoff_steps": sum(t["input_improved_test_worsened"] for t in transitions),
        "feedback_candidate_changed_steps": sum(t["candidate_changed"] for t in transitions),
        "feedback_geometry_changed_steps": sum(t["geometry_changed"] for t in transitions),
        "feedback_appearance_only_steps": sum(t["appearance_only_changed"] for t in transitions),
        "trials": rows, "calls": calls,
        "interpretation": "Mean/SD within each cell is over repeated API requests for a fixed scene, not over views. Macro averages give each scene one weight. No confidence interval or significance claim is made for three designed scenes.",
        "supplemental_diagnostic": "Post-run diagnostic: exact equality of primitive type, center, size and yaw, ignoring color and object order. Added after noticing palette misclassification confounds color-based object matching. Original metrics and all trial records remain unchanged; this is not general mesh-equivalence testing.",
    }


def summarize_study(root):
    root = Path(root)
    summary = collect_summary(root)
    write_json(root / "summary.json", summary)
    trial_rows = [{**{k: r.get(k) for k in ["id", "scene_id", "condition", "repeat", "source", "status", "directory", "error", "geometry_exact_ignoring_color", "scene_exact_including_color"]}, **r.get("final", {}), "delta_input": r.get("delta_input"), "delta_test": r.get("delta_test")} for r in summary["trials"]]
    write_csv(root / "trials.csv", trial_rows, ["id", "scene_id", "condition", "repeat", "source", "status", *METRICS, "delta_input", "delta_test", "geometry_exact_ignoring_color", "scene_exact_including_color", "directory", "error"])
    groups = []
    for group in summary["groups"]:
        row = {k: group[k] for k in ["scene_id", "condition", "planned", "completed", "failed", "pending", "unique_final_geometries", "unique_final_scenes", "geometry_exact_ignoring_color", "scene_exact_including_color"]}
        for metric in METRICS:
            for stat in ["n", "mean", "sd"]:
                row[f"{metric}_{stat}"] = group["metrics"][metric][stat]
        groups.append(row)
    write_csv(root / "group_summary.csv", groups, list(groups[0]))
    write_csv(root / "feedback_steps.csv", summary["feedback_steps"], ["trial_id", "scene_id", "condition", "repeat", "from_round", "to_round", "delta_input", "delta_test", "delta_input_color_iou", "candidate_changed", "geometry_changed", "appearance_only_changed", "input_improved_test_worsened"])
    plot_results(root, summary)
    return build_study_report(root, summary)


def plot_results(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = ["#4778c2", "#2c9b88", "#a874c4", "#d69536"]
    titles = {"01_separated": "Separated objects", "02_occlusion": "Partial occlusion", "03_depth_ambiguity": "Depth ambiguity"}
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, len(summary["scene_ids"]), figsize=(12, 4.6), sharey=True, squeeze=False)
        for ax, scene in zip(axes[0], summary["scene_ids"]):
            groups = [next(g for g in summary["groups"] if g["scene_id"] == scene and g["condition"] == c) for c in CONDITIONS]
            means = [g["metrics"]["held_out_iou"]["mean"] if g["completed"] else np.nan for g in groups]
            deviations = [g["metrics"]["held_out_iou"]["sd"] or 0 for g in groups]
            ax.bar(range(4), means, color=colors, alpha=0.72, width=0.62, zorder=2)
            ax.errorbar(range(4), means, yerr=deviations, fmt="none", ecolor="#14253e", capsize=4, zorder=4)
            for index, condition in enumerate(CONDITIONS):
                values = [r["final"]["held_out_iou"] for r in summary["trials"] if r["scene_id"] == scene and r["condition"] == condition and r["status"] == "completed"]
                offsets = np.linspace(-0.09, 0.09, len(values)) if len(values) > 1 else [0] * len(values)
                ax.scatter([index + x for x in offsets], values, color="#14253e", s=18, zorder=5)
                if values:
                    ax.text(index, max(values) + 0.035, f"{mean(values):.3f}", ha="center", fontsize=10)
            ax.set_title(titles.get(scene, scene), pad=12)
            ax.set_xticks(range(4), ["Single", "Multi", "Single\n+ feedback", "Multi\n+ feedback"])
            ax.set_ylim(0, 1.11)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.grid(axis="y", alpha=0.2, zorder=0)
        axes[0, 0].set_ylabel("Held-out silhouette IoU")
        fig.suptitle(f"GPT-6 Astra | {summary['repeats']} trajectories per scene and condition", fontsize=16, y=0.98)
        fig.text(0.5, 0.02, "Dots: separate trajectories. Error bars: sample SD across repeats. Six held-out views are averaged within each trajectory.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 0.93))
        fig.savefig(root / "held_out_results.png", dpi=180)
        fig.savefig(root / "held_out_results.svg")
        plt.close(fig)

        steps = summary["feedback_steps"]
        fig, ax = plt.subplots(figsize=(7.8, 5.2))
        maximum = max([abs(step[k]) for step in steps for k in ["delta_input", "delta_test"]] or [0])
        span = max(0.025, maximum * 1.4)
        threshold = summary["feedback_change_threshold"]
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((threshold, -span), span - threshold, span - threshold, color="#edb1ad", alpha=0.25, label="Input improves, test worsens"))
        for condition, color, marker in [("single_feedback", colors[2], "o"), ("multi_feedback", colors[3], "x")]:
            selected = [s for s in steps if s["condition"] == condition]
            ax.scatter([s["delta_input"] for s in selected], [s["delta_test"] for s in selected], label=ENGLISH[condition], color=color, marker=marker, s=64, alpha=0.8)
        stationary = sum(abs(s["delta_input"]) < 1e-10 and abs(s["delta_test"]) < 1e-10 for s in steps)
        if stationary:
            ax.annotate(f"{stationary} steps at (0, 0)", xy=(0, 0), xytext=(-0.85 * span, 0.6 * span), arrowprops={"arrowstyle": "->", "color": "#526078"}, color="#283b57")
        ax.axhline(0, color="#64748b", lw=0.8)
        ax.axvline(0, color="#64748b", lw=0.8)
        ax.set(xlim=(-span, span), ylim=(-span, span), xlabel="Change in front silhouette IoU", ylabel="Change in held-out silhouette IoU", title=f"Feedback transitions | {len(steps)} steps; threshold = {threshold}")
        ax.legend(loc="lower left", fontsize=9)
        ax.grid(alpha=0.15)
        fig.tight_layout()
        fig.savefig(root / "feedback_changes.png", dpi=180)
        fig.savefig(root / "feedback_changes.svg")
        plt.close(fig)


def format_stats(value):
    if value["mean"] is None:
        return "—"
    return f"{value['mean']:.4f} ± {value['sd']:.4f}" if value["sd"] is not None else f"{value['mean']:.4f} (n=1)"


def build_study_report(root, summary):
    root = Path(root)
    plan = read_json(root / "study.json")
    dataset = Path(plan["dataset"])
    table, geometry_table, trajectory_table, gallery = [], [], [], []
    for group in summary["groups"]:
        m = group["metrics"]
        table.append(f"<tr><td>{SCENES[group['scene_id']]}</td><td>{LABELS[group['condition']]}</td><td>{group['completed']}/{group['planned']}</td><td>{format_stats(m['primary_input_iou'])}</td><td>{format_stats(m['held_out_iou'])}</td><td>{format_stats(m['held_out_color_iou'])}</td><td>{group['unique_final_geometries']}</td></tr>")
        geometry_table.append(f"<tr><td>{SCENES[group['scene_id']]}</td><td>{LABELS[group['condition']]}</td><td>{format_stats(m['count_absolute_error'])}</td><td>{format_stats(m['type_accuracy'])}</td><td>{format_stats(m['relation_accuracy'])}</td><td>{format_stats(m['matched_center_error_m'])}</td><td>{group['geometry_exact_ignoring_color']}/{group['completed']}</td></tr>")
    for row in summary["trials"]:
        if row["status"] == "completed":
            report = Path(row["directory"]) / "report.html"
            link = escape(os.path.relpath(report, root), quote=True)
            status = f"<a href='{link}'>查看轨迹</a>"
            score = f"{row['final']['held_out_iou']:.4f}"
        else:
            status, score = escape(row["status"]), "—"
        trajectory_table.append(f"<tr><td>{SCENES[row['scene_id']]}</td><td>{LABELS[row['condition']]}</td><td>{row['repeat']}</td><td>{'既有先导' if row['source']=='reused_pilot' else '本轮新增'}</td><td>{score}</td><td>{status}</td></tr>")
    notes = {
        "01_separated": "无遮挡正面图可以约束物体数量与投影位置，但正交投影下的纵深以及圆柱/长方体类型仍可能不唯一。",
        "02_occlusion": "部分遮挡提供前后顺序线索，但被遮住的尺寸和具体形状仍可能有多种解释。输入轮廓相似不意味着所有可见颜色区域也一致。",
        "03_depth_ambiguity": "正面图缺少纵深信息。即便单视图结果碰巧接近真值，也不证明该几何可由这张图唯一确定；需要真实侧视图排除其他解释。",
    }
    for scene in summary["scene_ids"]:
        rows = [("Target", dataset / "reference" / scene)]
        for condition in CONDITIONS:
            first = next(r for r in summary["trials"] if r["scene_id"] == scene and r["condition"] == condition and r["repeat"] == 1)
            if first["status"] == "completed":
                rows.append((ENGLISH[condition], Path(first["directory"]) / "evaluation" / f"round_{first['final_round']:02d}" / "renders"))
        image_path = root / f"gallery_{scene}.png"
        contact_sheet(rows, ["front", "right", "held_45"], image_path, f"{scene} | preselected first repetition")
        gallery.append(f"<details><summary>{SCENES[scene]}：第一次重复的全部条件</summary><p>{notes[scene]}</p><img src='{_embed(image_path)}' alt='{SCENES[scene]} 对照图'></details>")
    feedback_rows = []
    for group in summary["groups"]:
        if not group["condition"].endswith("_feedback"):
            continue
        steps = [s for s in summary["feedback_steps"] if s["scene_id"] == group["scene_id"] and s["condition"] == group["condition"]]
        feedback_rows.append(f"<tr><td>{SCENES[group['scene_id']]}</td><td>{LABELS[group['condition']]}</td><td>{format_stats(group['feedback_delta_input'])}</td><td>{format_stats(group['feedback_delta_test'])}</td><td>{sum(s['geometry_changed'] for s in steps)}/{len(steps)}</td><td>{sum(s['appearance_only_changed'] for s in steps)}/{len(steps)}</td></tr>")
    macro_rows = []
    for condition in CONDITIONS:
        cell = summary["macro_by_scene"][condition]["held_out_iou"]
        value = "—" if cell["mean"] is None else f"{cell['mean']:.4f}"
        macro_rows.append(f"<tr><td>{LABELS[condition]}</td><td>{value}</td><td>{cell['n']}</td></tr>")
    successful = [r for r in summary["trials"] if r["status"] == "completed"]
    input_match_geometry_differs = sum(r["final"]["primary_input_iou"] == 1 and not r["geometry_exact_ignoring_color"] for r in successful)
    color_only_errors = sum(r["geometry_exact_ignoring_color"] and not r["scene_exact_including_color"] for r in successful)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Astra · 三场景重复实验</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;background:#eef2f7;color:#172135;margin:0}}main{{max-width:1260px;margin:auto;padding:32px}}h1{{font-size:30px}}h2{{font-size:23px}}section,details{{background:white;border:1px solid #dbe2ec;border-radius:12px;padding:24px;margin:24px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:10px;border-bottom:1px solid #dbe2ec;text-align:left;white-space:nowrap}}.scroll{{overflow:auto}}img{{width:100%;height:auto}}details img{{max-width:768px;display:block;margin:auto}}summary{{cursor:pointer;font-weight:600}}.notice{{border-left:5px solid #245edb}}a{{color:#245edb}}.meta{{color:#526078}}@media(max-width:640px){{main{{padding:16px}}section,details{{padding:16px}}}}</style>
<main><p class='meta'>SCENARIO CHECKER · REPEATED STUDY · 2026-11-10</p><h1>GPT-6 Astra：遮挡、深度歧义与重复运行</h1>
<p>3 个固定场景 × 4 个条件 × {summary['repeats']} 次重复；已完成 {summary['completed_trajectories']}/{summary['planned_trajectories']} 条轨迹，失败或中断 {summary['failed_trajectories']} 条。模型 {escape(summary['model'])}，推理强度 {escape(summary['reasoning_effort'])}，每次输出上限 {summary['max_output_tokens']:,} tokens。</p>
<section class='notice'><strong>重复运行衡量同一场景上的输出波动，场景样本量仍然只有 3。</strong><p>表中的均值和标准差按每个场景的独立轨迹计算；六个测试视角先在每条轨迹内取平均。不同条件的重复编号不代表同一个随机种子。没有训练、重新调参、按测试得分挑选最终轮次或自动替换失败样本。</p><p>已有无遮挡先导轨迹作为各条件的第一次重复保留；其余任务顺序在发出请求前固定打乱。本文仅做描述性分析，不声称统计显著性或对复杂真实场景的泛化能力。</p></section>
<section><h2>本轮观察与解释边界</h2><p>{input_match_geometry_differs}/{len(successful)} 条最终轨迹的正面轮廓与参考完全相同，但图元几何参数没有恢复真值。单视图中不可观测的纵深、位置和类型可以有合理的替代解释。</p><p>有 {color_only_errors} 条最终轨迹的几何参数与真值完全一致，但颜色不同。核对发现，遮挡场景的多视图无反馈组把黄色球输出为橙色，因此原来的颜色匹配会把同一个球记为缺失与额外对象，并连带降低类型、关系得分。</p><p>下方保留原指标，并新增明确标注的事后诊断：不计颜色，对图元类型、中心、尺寸、旋转逐项精确核对。它用于定位颜色与几何的混淆，不替代原有评测，也不声称能判断任意网格的等价性。两种反馈条件从各自独立的初始重建开始；组间均值不同不等于反馈导致退化。</p></section>
<section><h2>测试视角表现</h2><img src='{_embed(root / 'held_out_results.png')}' alt='三个场景四组条件的测试 IoU 与重复波动'><p>柱为均值，误差线为重复运行的样本标准差，点为各次独立轨迹。误差线为零只表示本次重复结果一致。<a href='held_out_results.svg'>下载 SVG</a> · <a href='held_out_results.png'>下载 PNG</a></p><div class='scroll'><table><tr><th>场景</th><th>条件</th><th>完成/计划</th><th>输入 IoU ↑</th><th>测试 IoU ↑</th><th>测试颜色 IoU ↑</th><th>不同最终几何数</th></tr>{''.join(table)}</table></div><p>数值为均值 ± 样本标准差。输入列始终是 front；颜色指标用于补充整体外轮廓看不见的内部差异。“不同最终几何数”按对象顺序无关的场景参数精确比较，不按图像相似度合并。</p></section>
<section><h2>几何属性与匹配限制</h2><div class='scroll'><table><tr><th>场景</th><th>条件</th><th>数量绝对误差 ↓</th><th>按颜色匹配的类型得分 ↑</th><th>按颜色匹配的关系得分 ↑</th><th>匹配位置误差 / m ↓</th><th>几何精确匹配（不计颜色）</th></tr>{''.join(geometry_table)}</table></div><p>最后一列为事后补充诊断，其余列保留原始评分。颜色误分类会影响匹配，不能把这些分数的下降直接解释为几何类型或关系错误。单物体场景的物体间关系没有定义，显示为“—”。位置误差只在匹配对象间计算，必须结合召回率、数量与缺失记录阅读。</p></section>
<section><h2>反馈有没有改变几何？</h2><p>共 {len(summary['feedback_steps'])} 个修改步骤，其中 {summary['feedback_candidate_changed_steps']} 步改变了场景参数：{summary['feedback_geometry_changed_steps']} 步改变几何，{summary['feedback_appearance_only_steps']} 步仅改变颜色。按预先固定的 {summary['feedback_change_threshold']} IoU 变化阈值，检测到 {summary['feedback_tradeoff_steps']} 步“输入轮廓改善、测试轮廓下降”。这一计数只针对所声明的轮廓指标，不代表所有视觉属性。</p><div class='scroll'><table><tr><th>场景</th><th>条件</th><th>初始→最终输入变化</th><th>初始→最终测试变化</th><th>几何改变步骤/全部</th><th>仅颜色改变步骤/全部</th></tr>{''.join(feedback_rows)}</table></div><img src='{_embed(root / 'feedback_changes.png')}' alt='反馈每一步的输入与测试分数变化'><p>反馈效果在同一轨迹内部比较，无反馈组的独立初始样本不会被当作反馈组的初始状态。没有观察到轮廓退化事件，是本次简单场景实验的结果，不意味着此现象在其他场景中不存在。<a href='feedback_steps.csv'>下载逐步数据</a></p></section>
<section><h2>三个场景等权平均</h2><table><tr><th>条件</th><th>测试 IoU 的场景宏平均</th><th>有效场景数</th></tr>{''.join(macro_rows)}</table><p>先在每个场景内平均重复结果，再在场景间等权平均。这里只提供描述性均值；不能把 36 条轨迹或多个渲染视角算作 36 个以上独立场景。</p></section>
<section><h2>图像证据与合理替代重建</h2><p>下面固定展示每个条件的第一次重复，选择规则在新增运行前确定。真值偏差不自动等于输入矛盾；尤其要检查单视图根本无法确定的深度和被遮住的形状。</p>{''.join(gallery)}</section>
<section><h2>记录与复核</h2><p>记录 {summary['api_calls']} 次 API 尝试，其中本轮新增 {summary['new_api_calls']} 次。合计输入 {summary['usage']['input_tokens']:,} tokens、输出 {summary['usage']['output_tokens']:,} tokens（含推理）；{summary['calls_without_usage']} 次记录没有服务端用量。原始请求和响应保留在各轨迹目录。</p><p><a href='summary.json'>完整汇总 JSON</a> · <a href='group_summary.csv'>分组统计 CSV</a> · <a href='trials.csv'>逐轨迹 CSV</a> · <a href='study.json'>预定计划与状态</a></p><details><summary>全部轨迹及原始报告</summary><div class='scroll'><table><tr><th>场景</th><th>条件</th><th>重复</th><th>来源</th><th>测试 IoU</th><th>状态</th></tr>{''.join(trajectory_table)}</table></div></details></section></main></html>"""
    (root / "report.html").write_text(html, encoding="utf-8")
    return root / "report.html"
