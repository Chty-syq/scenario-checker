"""Offline, append-only evaluation revision; never render or call a model."""
from html import escape
from pathlib import Path

from .api import now, sha256
from .metrics import GEOMETRY_V2_PROTOCOL, appearance_metrics, geometry_metrics_v2
from .schema import load_scene, read_json, write_json
from .study import validate_completed, verify_study_inputs
from .study_report import stats, write_csv


def rescore_study(study, output):
    study, output = Path(study), Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite rescoring: {output}")
    plan = read_json(study / "study.json")
    verify_study_inputs(plan)
    output.mkdir(parents=True)
    write_json(output / "protocol.json", {**GEOMETRY_V2_PROTOCOL, "created_at": now(),
        "source_study": str(study.resolve()), "source_study_sha256": sha256((study / "study.json").read_bytes()),
        "post_hoc_revision": True, "new_api_calls": 0,
        "image_metrics": "Copied unchanged from completed original evaluations; no re-rendering."})
    rows = []
    for job in plan["jobs"]:
        if job["status"] != "completed":
            continue
        directory = Path(job["directory"])
        validate_completed(directory, plan, job["scene_id"], job["condition"])
        original = read_json(directory / "results.json")
        truth = load_scene(Path(plan["dataset"]) / "ground_truth" / f"{job['scene_id']}.json")
        revised = []
        for item in original["rounds"]:
            candidate = load_scene(directory / "trajectory" / f"round_{item['round']:02d}" / "candidate.json")
            geometry = geometry_metrics_v2(truth, candidate)
            appearance = appearance_metrics(truth, candidate, geometry)
            old = item["metrics"]["geometry"]
            metrics = {**item["metrics"], "geometry_version": "geometry_v2", "geometry": geometry, "appearance": appearance}
            revised.append({**item, "metrics": metrics, "legacy_geometry": old})
            row = {"trial_id": job["id"], "scene_id": job["scene_id"], "condition": job["condition"],
                   "repeat": job["repeat"], "round": item["round"], "is_final": item["round"] == original["final_round"],
                   "source_results_sha256": sha256((directory / "results.json").read_bytes()),
                   "candidate_sha256": metrics["candidate_sha256"],
                   "input_iou": metrics["observed_iou"], "held_out_iou": metrics["held_out_iou"],
                   "color_accuracy": appearance["matched_color_accuracy"]}
            for key in ["missing_count", "extra_count", "type_accuracy_on_reference_objects", "matched_center_error_m", "matched_size_mae_m", "relation_accuracy"]:
                row[f"v1_{key}"] = old[key]
                row[f"v2_{key}"] = geometry[key]
            rows.append(row)
        write_json(output / "trials" / job["id"] / "results.json", {**original, "rounds": revised, "source_directory": str(directory)})
    finals = [r for r in rows if r["is_final"]]
    groups = []
    for scene in plan["scene_ids"]:
        for condition in ["single", "multi", "single_feedback", "multi_feedback"]:
            cell = [r for r in finals if r["scene_id"] == scene and r["condition"] == condition]
            group = {"scene_id": scene, "condition": condition, "n": len(cell)}
            for key in ["v1_type_accuracy_on_reference_objects", "v2_type_accuracy_on_reference_objects", "v1_relation_accuracy", "v2_relation_accuracy", "v2_matched_center_error_m", "v2_matched_size_mae_m", "color_accuracy", "held_out_iou"]:
                group[key] = stats([r[key] for r in cell])
            groups.append(group)
    write_json(output / "summary.json", {"trajectories": len(finals), "rescored_candidates": len(rows), "new_api_calls": 0, "groups": groups})
    write_csv(output / "all_rounds.csv", rows, list(rows[0]))
    write_csv(output / "finals.csv", finals, list(rows[0]))
    def fmt(x):
        return "—" if x is None else f"{x:.3f}"
    table = []
    for group in groups:
        values = [group[k]["mean"] for k in ["v1_type_accuracy_on_reference_objects", "v2_type_accuracy_on_reference_objects", "v1_relation_accuracy", "v2_relation_accuracy", "color_accuracy", "held_out_iou"]]
        table.append(f"<tr><td>{escape(group['scene_id'])}</td><td>{escape(group['condition'])}</td><td>{group['n']}</td>" + "".join(f"<td>{fmt(v)}</td>" for v in values) + "</tr>")
    (output / "report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>几何评价 V2 · 离线复算</title>
<style>body{{font:16px/1.7 system-ui;margin:40px;max-width:1250px;color:#172135}}table{{border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}code{{background:#eee}}</style>
<h1>几何评价 V2：将颜色与几何分开</h1><p>{len(finals)} 条既有轨迹、{len(rows)} 个候选完成离线复算，新增 API 调用 0 次。旧记录完全保留，轮廓与颜色区域图像分数直接沿用。</p>
<p>对象对应只最小化全局位置距离 + 0.5 × 尺寸距离，不使用颜色或类型代价；类型与颜色在对应建立后评分。匹配数固定为两边对象数的较小值，因此缺失/额外数仅表示数量差，不能当作物体检测召回率。位置/尺寸误差是匹配条件下的误差，必须结合对象数阅读。等代价匹配会明确标记。</p>
<p>这是发现颜色混淆后的事后评价修正，不是新的模型实验。每格对同场景同条件的重复求平均；单物体场景没有关系分数。<a href="protocol.json">算法协议</a> · <a href="finals.csv">最终候选 CSV</a> · <a href="all_rounds.csv">全部轮次 CSV</a></p>
<table><tr><th>场景</th><th>条件</th><th>n</th><th>旧类型</th><th>新类型</th><th>旧关系</th><th>新关系</th><th>颜色准确率</th><th>测试 IoU</th></tr>{''.join(table)}</table>
<p>相同轮廓允许不同几何。对真值的偏差应与对已给图像证据的不一致分别解释。</p></html>""", encoding="utf-8")
    return output / "report.html"
