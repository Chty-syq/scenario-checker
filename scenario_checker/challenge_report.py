"""Auditable paired analysis; reports every initial attempt and final round."""
from html import escape
import json
import os
from pathlib import Path

from .api import build_request, parse_response, sha256
from .challenge import screen_packet
from .metrics import geometry_metrics_v2
from .report import _embed, contact_sheet
from .schema import load_scene, read_json, write_json
from .study_report import candidate_signature, stats, write_csv


def audit_challenge(root):
    root = Path(root)
    plan, state = read_json(root / "plan.json"), read_json(root / "state.json")
    checks, response_ids = [], []
    if "recovery" in plan:
        recovery = plan["recovery"]
        original = Path(recovery["original_directory"])
        for filename, field in [("plan.json", "original_plan_sha256"), ("state.json", "original_state_sha256")]:
            if sha256((original / filename).read_bytes()) != recovery[field]:
                raise ValueError("Original recovery record changed")
        for job in plan["jobs"]:
            if job["id"] in recovery["failed_jobs_to_restart"]:
                continue
            old = original / "trials" / job["id"]
            new = root / "trials" / job["id"]
            for path in old.glob("trajectory/round_*/*.json"):
                if path.read_bytes() != (new / path.relative_to(old)).read_bytes():
                    raise ValueError("Reused completed API records changed")
    for path, digest in {**plan["input_hashes"], **plan["source_hashes"]}.items():
        if sha256(Path(path).read_bytes()) != digest:
            raise ValueError(f"Frozen input/source changed: {path}")
    for job in plan["jobs"]:
        directory = root / "trials" / job["id"]
        if state["jobs"][job["id"]]["status"] != "completed":
            continue
        results = read_json(directory / "results.json")
        screening = screen_packet(directory / "trajectory/feedback_01", plan["screening_threshold"])
        if screening != read_json(directory / "screening.json") or screening != results["screening"]:
            raise ValueError("Screening mismatch")
        expected = 3 if screening["eligible"] else 1
        if len(results["rounds"]) != expected or results["final_round"] != expected - 1:
            raise ValueError("Fixed final-round protocol violated")
        truth = load_scene(Path(plan["dataset"]) / "ground_truth" / f"{job['scene_id']}.json")
        for item in results["rounds"]:
            index = item["round"]
            packet = directory / "observation" if not index else directory / "trajectory" / f"feedback_{index:02d}"
            call_dir = directory / "trajectory" / f"round_{index:02d}"
            payload, audit = build_request(packet, plan["model"], plan["effort"], plan["max_output_tokens"])
            record = read_json(call_dir / "call.json")
            if payload != read_json(call_dir / "request.json") or audit["request_sha256"] != record["request_sha256"]:
                raise ValueError("Saved request differs from public-only reconstruction")
            if record["status"] != "completed" or not record["model_experiment"]:
                raise ValueError("Missing completed API receipt")
            candidate = load_scene(call_dir / "candidate.json")
            response = read_json(call_dir / "response.json")
            if candidate != parse_response(response):
                raise ValueError("Candidate differs from raw API response")
            if record["candidate_sha256"] != sha256((call_dir / "candidate.json").read_bytes()):
                raise ValueError("Candidate receipt hash mismatch")
            if item["metrics"]["candidate_sha256"] != record["candidate_sha256"]:
                raise ValueError("Evaluated candidate differs from API output")
            if item["metrics"]["geometry"] != geometry_metrics_v2(truth, candidate):
                raise ValueError("Geometry V2 metrics mismatch")
            if response["model"] != record["returned_model"] or not (response["model"] == plan["model"] or response["model"].startswith(plan["model"] + "-")):
                raise ValueError("Returned model mismatch")
            public = read_json(packet / "observation.json")
            for name in public["images"]:
                if (packet / name).read_bytes() != (directory / "observation" / name).read_bytes():
                    raise ValueError("Original reference image changed during feedback")
            if index and candidate_signature(packet / "current_scene.json") != candidate_signature(directory / "trajectory" / f"round_{index-1:02d}/candidate.json"):
                raise ValueError("Feedback candidate differs from preceding round")
            response_ids.append(record["response_id"])
            checks.append({"job_id": job["id"], "round": index, "public_only_request_verified": True,
                           "response_matches_candidate": True, "geometry_v2_verified": True,
                           "original_reference_unchanged": True, "response_id": record["response_id"]})
    if len(response_ids) != len(set(response_ids)):
        raise ValueError("Duplicate API response IDs")
    result = {"passed": True, "completed_calls_checked": len(checks), "unique_response_ids": len(set(response_ids)),
              "plan_sha256": sha256((root / "plan.json").read_bytes()), "checks": checks}
    write_json(root / "audit.json", result)
    return result


def _delta(before, after, threshold):
    observed = after["observed_iou"] - before["observed_iou"]
    held = after["held_out_iou"] - before["held_out_iou"]
    return {"delta_observed_iou": observed, "delta_held_out_iou": held,
            "input_improved_test_worsened": observed > threshold and held < -threshold,
            "input_and_test_improved": observed > threshold and held > threshold}


def summarize_challenge(root):
    root = Path(root).resolve()
    plan, state = read_json(root / "plan.json"), read_json(root / "state.json")
    audit = audit_challenge(root)
    rows, steps, calls = [], [], []
    for job in plan["jobs"]:
        directory = root / "trials" / job["id"]
        row = {**job, **state["jobs"][job["id"]]}
        for path in sorted((directory / "trajectory").glob("round_*/call.json")):
            record = read_json(path)
            calls.append({"job_id": job["id"], "round": path.parent.name,
                          "network_request_sent": "no request sent" not in record.get("error", {}).get("message", ""),
                          **{k: record.get(k) for k in ["status", "response_id", "returned_model", "usage", "latency_seconds"]}})
        initial_candidate = directory / "trajectory/round_00/candidate.json"
        row["initial_candidate_available"] = initial_candidate.exists()
        if (directory / "screening.json").exists():
            row["screening"] = read_json(directory / "screening.json")
        if row["status"] == "completed":
            results = read_json(directory / "results.json")
            initial, final = results["rounds"][0]["metrics"], results["rounds"][-1]["metrics"]
            row.update(screening=results["screening"], initial=initial, final=final, final_round=results["final_round"],
                       **_delta(initial, final, plan["feedback_change_threshold"]))
            row["initial_geometry_signature"] = candidate_signature(directory / "trajectory/round_00/candidate.json", include_color=False)
            row["final_geometry_signature"] = candidate_signature(directory / "trajectory" / f"round_{results['final_round']:02d}/candidate.json", include_color=False)
            row["geometry_changed"] = row["initial_geometry_signature"] != row["final_geometry_signature"]
            for before, after in zip(results["rounds"], results["rounds"][1:]):
                a = directory / "trajectory" / f"round_{before['round']:02d}/candidate.json"
                b = directory / "trajectory" / f"round_{after['round']:02d}/candidate.json"
                steps.append({"job_id": job["id"], "scene_id": job["scene_id"], "mode": job["mode"], "repeat": job["repeat"],
                              "from_round": before["round"], "to_round": after["round"],
                              "geometry_changed": candidate_signature(a, False) != candidate_signature(b, False),
                              **_delta(before["metrics"], after["metrics"], plan["feedback_change_threshold"])})
        rows.append(row)
    # Include abandoned/failed original attempts, without double-counting reused
    # successful response IDs. These never enter paired outcome statistics.
    if "recovery" in plan:
        response_ids = {c["response_id"] for c in calls if c["response_id"]}
        for path in sorted(Path(plan["recovery"]["original_directory"]).glob("trials/*/trajectory/round_*/call.json")):
            record = read_json(path)
            if record.get("response_id") and record["response_id"] in response_ids:
                continue
            calls.append({"job_id": path.parent.parent.parent.name, "round": path.parent.name,
                          "source": "original_abandoned_attempt", "network_request_sent": True,
                          **{k: record.get(k) for k in ["status", "response_id", "returned_model", "usage", "latency_seconds"]}})
    completed = [r for r in rows if r["status"] == "completed"]
    eligible = [r for r in completed if r["screening"]["eligible"]]
    groups = []
    for sid in plan["scene_ids"]:
        for mode in ["single", "multi"]:
            cell = [r for r in completed if r["scene_id"] == sid and r["mode"] == mode]
            chosen = [r for r in cell if r["screening"]["eligible"]]
            groups.append({"scene_id": sid, "mode": mode, "completed": len(cell), "eligible": len(chosen),
                           "initial_observed_iou": stats([r["initial"]["observed_iou"] for r in cell]),
                           "initial_held_out_iou": stats([r["initial"]["held_out_iou"] for r in cell]),
                           "final_observed_iou": stats([r["final"]["observed_iou"] for r in cell]),
                           "final_held_out_iou": stats([r["final"]["held_out_iou"] for r in cell]),
                           "paired_delta_observed_iou": stats([r["delta_observed_iou"] for r in chosen]),
                           "paired_delta_held_out_iou": stats([r["delta_held_out_iou"] for r in chosen])})
    modes = {}
    for mode in ["single", "multi"]:
        subset = [r for r in eligible if r["mode"] == mode]
        modes[mode] = {"eligible": len(subset),
                       **{f"{when}_{metric}": stats([r[when][metric] for r in subset])
                          for when in ["initial", "final"] for metric in ["observed_iou", "held_out_iou"]},
                       "paired_delta_observed_iou": stats([r["delta_observed_iou"] for r in subset]),
                       "paired_delta_held_out_iou": stats([r["delta_held_out_iou"] for r in subset]),
                       "initial_center_error_m": stats([r["initial"]["geometry"]["matched_center_error_m"] for r in subset]),
                       "final_center_error_m": stats([r["final"]["geometry"]["matched_center_error_m"] for r in subset]),
                       "initial_size_mae_m": stats([r["initial"]["geometry"]["matched_size_mae_m"] for r in subset]),
                       "final_size_mae_m": stats([r["final"]["geometry"]["matched_size_mae_m"] for r in subset])}
    summary = {"status": state["status"], "planned": len(rows), "completed": len(completed), "eligible": len(eligible),
               "initial_candidates_available": sum(r["initial_candidate_available"] for r in rows),
               "failed_trajectories": sum(r["status"] == "failed" for r in rows),
               "screened_out": len(completed) - len(eligible), "api_calls": sum(c["network_request_sent"] for c in calls),
               "successful_responses": sum(c["status"] == "completed" for c in calls),
               "failed_network_requests": sum(c["status"] == "failed" and c["network_request_sent"] for c in calls),
               "usage": {k: sum((c["usage"] or {}).get(k, 0) for c in calls) for k in ["input_tokens", "output_tokens", "total_tokens"]},
               "feedback_steps": len(steps), "geometry_changed_steps": sum(s["geometry_changed"] for s in steps),
               "tradeoff_steps": sum(s["input_improved_test_worsened"] for s in steps),
               "tradeoff_trajectories": sum(r["input_improved_test_worsened"] for r in eligible),
               "both_improved_trajectories": sum(r["input_and_test_improved"] for r in eligible),
               "groups": groups, "by_mode": modes, "trials": rows, "steps": steps, "calls": calls,
               "inference_unit": "Four hand-designed layouts. Repeat requests within a layout are not new scenes. Mode aggregates pool eligible trajectories and are descriptive; subset selection can change scene weights.",
               "audit": {k: v for k, v in audit.items() if k != "checks"}}
    write_json(root / "summary.json", summary)
    flat = []
    for row in completed:
        item = {k: row[k] for k in ["id", "scene_id", "mode", "repeat", "status", "final_round", "delta_observed_iou", "delta_held_out_iou", "geometry_changed", "input_improved_test_worsened"]}
        item.update(eligible=row["screening"]["eligible"], screening_iou=row["screening"]["mean_iou"])
        for when in ["initial", "final"]:
            item.update({f"{when}_{k}": row[when][k] for k in ["observed_iou", "primary_input_iou", "held_out_iou"]})
            item.update({f"{when}_{k}": row[when]["geometry"][k] for k in ["predicted_count", "reference_count", "count_absolute_error", "matched_center_error_m", "matched_size_mae_m", "type_accuracy_on_reference_objects", "relation_accuracy", "assignment_ambiguous"]})
        flat.append(item)
    if flat:
        write_csv(root / "trajectories.csv", flat, list(flat[0]))
    if steps:
        write_csv(root / "feedback_steps.csv", steps, list(steps[0]))
    _plot(root, eligible)
    _html(root, plan, summary, completed)
    return root / "report.html"


def _plot(root, eligible):
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    active_modes = [m for m in ["single", "multi"] if any(r["mode"] == m for r in eligible)]
    values = [r[w][metric] for r in eligible for w in ["initial", "final"] for metric in ["observed_iou", "held_out_iou"]]
    import math
    lower = max(0, math.floor((min(values) - 0.03) * 10) / 10) if values else 0
    for ax, metric, title in zip(axes, ["observed_iou", "held_out_iou"], ["Observed silhouette", "Held-out silhouette"]):
        for index, mode in enumerate(active_modes):
            subset = [r for r in eligible if r["mode"] == mode]
            color = {"single": "#245edb", "multi": "#cc6222"}[mode]
            for row in subset:
                ax.plot([index * 3, index * 3 + 1], [row["initial"][metric], row["final"][metric]], marker="o", markersize=3, alpha=.45, color=color)
            if subset:
                values = [sum(r[w][metric] for r in subset) / len(subset) for w in ["initial", "final"]]
                ax.plot([index * 3, index * 3 + 1], values, color=color, linewidth=3, marker="D", markersize=6, label=f"{mode} mean (n={len(subset)})")
        ticks = [i * 3 + j for i in range(len(active_modes)) for j in [0, 1]]
        labels = [f"{mode.title()}\n{when}" for mode in active_modes for when in ["initial", "round 2"]]
        ax.set(xticks=ticks, xticklabels=labels, ylabel="IoU", ylim=(lower, 1.01), title=title)
        if ticks:
            ax.set_xlim(-0.3, ticks[-1] + 0.3)
        else:
            ax.text(.5, .5, "No eligible trajectories", transform=ax.transAxes, ha="center")
        ax.grid(axis="y", alpha=.2)
        if eligible:
            ax.legend(loc="lower left")
    omitted = [m for m in ["single", "multi"] if m not in active_modes]
    note = " | ".join(f"{m.title()}: 0 eligible" for m in omitted)
    fig.suptitle("Paired feedback challenge | eligible trajectories only" + ("\n" + note if note else ""))
    fig.savefig(root / "paired_feedback.png", dpi=160)
    fig.savefig(root / "paired_feedback.svg")
    plt.close(fig)


def _html(root, plan, summary, completed):
    def number(x):
        return "—" if x is None else f"{x:.3f}"
    table, cards = [], []
    for row in sorted(completed, key=lambda r: r["id"]):
        initial, final = row["initial"], row["final"]
        table.append(f"<tr><td><a href='#{row['id']}'>{row['id']}</a></td><td>{'是' if row['screening']['eligible'] else '否'}</td>" +
                     "".join(f"<td>{number(v)}</td>" for v in [initial["observed_iou"], final["observed_iou"], initial["held_out_iou"], final["held_out_iou"], row["delta_held_out_iou"]]) +
                     f"<td>{final['geometry']['predicted_count']} / {final['geometry']['reference_count']}</td></tr>")
        directory = root / "trials" / row["id"]
        results = read_json(directory / "results.json")
        images = [("Target", Path(plan["dataset"]) / "reference" / row["scene_id"])] + [
            (f"Round {r['round']}", directory / "evaluation" / f"round_{r['round']:02d}/renders") for r in results["rounds"]]
        contact_sheet(images, ["front", "right", "held_45"], directory / "comparison.png", row["id"])
        cards.append(f"<details id='{row['id']}'><summary>{escape(row['id'])} · 输入 Δ {row['delta_observed_iou']:+.3f} · 测试 Δ {row['delta_held_out_iou']:+.3f}</summary>"
                     f"<p>同一轨迹依次显示真值、初始重建、各反馈轮。位置误差 {number(initial['geometry']['matched_center_error_m'])} → {number(final['geometry']['matched_center_error_m'])} m；尺寸误差 {number(initial['geometry']['matched_size_mae_m'])} → {number(final['geometry']['matched_size_mae_m'])} m。</p>"
                     f"<img src='{_embed(directory / 'comparison.png')}' alt='{row['id']} 逐轮对照'></details>")
    threshold = plan["feedback_change_threshold"]
    failures = [r for r in summary["trials"] if r["status"] != "completed"]
    failure_rows = "".join(f"<li>{escape(r['id'])}：{escape(r['status'])}；初始候选{'已保存' if r['initial_candidate_available'] else '不可用'}；{escape(r.get('error', ''))}</li>" for r in failures)
    recovery_note = ""
    averages = []
    for mode, values in summary["by_mode"].items():
        if values["eligible"]:
            averages.append(f"{mode}（n={values['eligible']}）：平均输入 IoU {number(values['initial_observed_iou']['mean'])} → {number(values['final_observed_iou']['mean'])}；平均测试 IoU {number(values['initial_held_out_iou']['mean'])} → {number(values['final_held_out_iou']['mean'])}。")
        else:
            averages.append(f"{mode}：没有轨迹进入反馈，不能据此评价该模式的反馈效果。")
    if "recovery" in plan:
        recovery_note = f"<p>本报告合并首批完成轨迹与明确记录的连接故障补跑。首批 {plan['recovery']['original_request_attempts']} 次尝试中失败或中断的原始记录完整保留；只因传输失败补跑，不按模型分数替换结果。两批所有实际网络请求与已返回用量均计入下列总数，复用响应不重复计数。<a href='../astra_feedback_challenge/report.html'>首批报告</a>；完整来源与协议修订在 plan.json 的 recovery 字段。</p>"
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>渲染反馈挑战实验</title>
<style>body{{font:16px/1.7 system-ui;background:#eef2f7;color:#172135;margin:0}}main{{max-width:1160px;margin:auto;padding:32px}}section,details{{padding:24px;background:white;border:1px solid #dbe2ec;border-radius:10px;margin:24px 0}}img{{max-width:100%;height:auto}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}}table{{border-collapse:collapse;font-size:14px}}.scroll{{overflow:auto}}a{{color:#245edb}}summary{{cursor:pointer;font-weight:600}}</style>
<main><h1>渲染反馈能否修正可见几何误差？</h1><p>GPT-6 Astra · {len(plan['scene_ids'])} 个新场景 · 单视图 / 三视图 · 每格 {plan['repeats']} 次独立初始请求 · 符合条件后固定两轮反馈。</p>
<section><h2>执行状态与证据边界</h2><p>状态：{escape(summary['status'])}；完整完成 {summary['completed']} / {summary['planned']} 条轨迹，获得 {summary['initial_candidates_available']} 个初始候选；完成轨迹中 {summary['eligible']} 条进入反馈，{summary['screened_out']} 条未达到预定反馈阈值。实际网络请求 {summary['api_calls']} 次，其中收到完整成功响应 {summary['successful_responses']} 次，连接或请求失败 {summary['failed_network_requests']} 次。已返回记录中的用量：输入 {summary['usage']['input_tokens']:,} tokens、输出 {summary['usage']['output_tokens']:,} tokens；连接失败没有返回用量，无法据此确认其服务端计费。</p>{recovery_note}
<p>在首个 API 请求前固定场景、相机、提示词、阈值、重复次数和轮数。初始公开视角平均轮廓 IoU &lt; 0.98 才进入反馈；筛选只读取白底公开参考与当前渲染，前景定义为 min(RGB) &lt; 245。下表正式评价使用 RGBA alpha ≥ 128，因此筛选与正式指标可能略有差异。</p>
<p>反馈只提供原图、当前场景 JSON 和相同相机的当前渲染，不提供任何分数。测试视角与真实几何评价在各轨迹所有修改完成后进行；最终固定为第 2 轮，不选最佳轮。已核对 {summary['audit']['completed_calls_checked']} 次请求只含公开输入，原始响应与候选一致，反馈原图未变。</p>
<p><a href="plan.json">运行前协议</a> · <a href="audit.json">逐次审计</a> · <a href="trajectories.csv">完整轨迹 CSV</a> · <a href="feedback_steps.csv">逐步变化 CSV</a> · <a href="summary.json">含失败记录的完整 JSON</a></p>{'<h3>未完成轨迹（不进入最终配对统计）</h3><ul>' + failure_rows + '</ul>' if failure_rows else ''}</section>
<section><h2>与各自初始结果配对比较</h2><p>{summary['feedback_steps']} 个反馈步骤中，{summary['geometry_changed_steps']} 步改变几何；{summary['tradeoff_steps']} 步出现输入轮廓提高超过 {threshold}、测试轮廓下降超过 {threshold}。按整条轨迹初始→最终计算，该情况出现 {summary['tradeoff_trajectories']} 次；两项都提高超过阈值的轨迹为 {summary['both_improved_trajectories']} 条。</p>
<p>{' '.join(averages)}</p><img src='{_embed(root / 'paired_feedback.png')}' alt='同一轨迹初始和最终输入及测试 IoU 配对图'><p>细线是一条轨迹，粗线为符合筛选条件的轨迹均值。四个布局才是场景样本；重复请求和六个测试视角不是新场景。没有显著性或总体泛化声明。</p></section>
<section><h2>全部完成轨迹</h2><div class="scroll"><table><tr><th>场景 / 模式 / 重复</th><th>进入反馈</th><th>初始输入</th><th>最终输入</th><th>初始测试</th><th>最终测试</th><th>测试 Δ</th><th>最终数量 / 真值</th></tr>{''.join(table)}</table></div></section>
<section><h2>解释限制</h2><p>几何 V2 用位置和尺寸建立全局最优对应，颜色单独评分。匹配误差应结合数量差与匹配歧义阅读。图像轮廓得分不能覆盖所有内部结构错误，对隐藏真值的偏差也不自动代表违反现有证据。</p><p>这批实验同时改变了场景复杂度和观察相机方向，不能把相对于旧先导实验的差异归因于某一个因素。配对改进描述的是整个额外请求加渲染反馈过程；没有“只增加请求但不提供渲染”的消融组，不能孤立识别渲染图本身的因果贡献。</p><p>下面保留全部完成轨迹，无按测试分数筛选示例。每张图第三列是六个测试视角中的 held_45；完整六视角均进入指标。right 在多视图组属于输入，在单视图组仅作额外诊断。</p></section>
{''.join(cards)}</main></html>"""
    (root / "report.html").write_text(html, encoding="utf-8")
