"""Local, self-contained HTML and PNG evidence for the pilot sanity checks."""
import base64
from html import escape
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .schema import read_json


def _rgb(path):
    with Image.open(path) as raw:
        image = raw.convert("RGBA")
        result = Image.new("RGBA", image.size, "white")
        result.alpha_composite(image)
        return result.convert("RGB")


def _embed(path):
    buffer = io.BytesIO()
    _rgb(path).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _font(size):
    for path in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def contact_sheet(rows, views, output, title):
    tile, label, heading = 256, 40, 64
    board = Image.new("RGB", (tile * len(views), heading + (tile + label) * len(rows)), "#eef2f7")
    draw = ImageDraw.Draw(board)
    draw.text((16, 12), title, fill="#172135", font=_font(22))
    for i, (name, folder) in enumerate(rows):
        y = heading + i * (tile + label)
        for j, view in enumerate(views):
            image = _rgb(folder / f"{view}.png").resize((tile, tile))
            board.paste(image, (j * tile, y + label))
            draw.text((j * tile + 10, y + 10), f"{name} / {view}", fill="#172135", font=_font(15))
    board.save(output)


def build_report(dataset):
    dataset = Path(dataset)
    spec = read_json(dataset / "protocol.json")
    results = [(p.parent.name, read_json(p)) for p in sorted((dataset / "sanity").glob("*/metrics.json"))]
    checks_path = dataset / "sanity/checks.json"
    checks = read_json(checks_path) if checks_path.exists() else {}
    views = ["front", "right", "held_45"]
    contact_sheet([(n.split("_", 1)[1], dataset / "reference" / n) for n in spec["scene_ids"]], views, dataset / "overview.png", "Three controlled scenes | front, side, held-out")
    if results:
        contact_sheet([
            ("Target", dataset / "reference/03_depth_ambiguity"),
            ("Before: too wide", dataset / "sanity/depth_wide_before/renders"),
            ("After: too thin", dataset / "sanity/depth_thin_after/renders"),
        ], views, dataset / "ambiguity.png", "Synthetic control | improved input can damage other views")
    table_rows = []
    cards = []
    def number(value):
        return "—" if value is None else f"{value:.3f}"
    for name, result in results:
        g = result["geometry"]
        table_rows.append(f"<tr><td><a href='#{escape(name)}'>{escape(name)}</a></td><td>{number(result['primary_input_iou'])}</td><td>{number(result['held_out_iou'])}</td><td>{g['missing_count']}</td><td>{number(g['matched_center_error_m'])}</td><td>{number(g['relation_accuracy'])}</td></tr>")
        tiles = []
        for label, directory in [("真实场景", dataset / "reference" / result["scene_id"]), ("人工构造的候选", dataset / "sanity" / name / "renders")]:
            for view in views:
                tiles.append(f"<figure><img src='{_embed(directory / (view + '.png'))}' alt='{label} {view}'><figcaption>{label} · {view}</figcaption></figure>")
        cards.append(f"<section id='{escape(name)}'><h2>{escape(name)}</h2><div class='grid'>{''.join(tiles)}</div></section>")
    status = "全部通过" if checks and all(checks.values()) else ("存在失败" if checks else "尚未运行")
    check_items = "".join(f"<li>{'✓' if passed else '✗'} {escape(name)}</li>" for name, passed in checks.items())
    rendering = dataset / "reference" / spec["scene_ids"][0] / "renderer.json"
    version = read_json(rendering)["blender_version"] if rendering.exists() else "unknown"
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>场景几何检查 · 本地试验</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;color:#172135;background:#eef2f7;margin:0}}main{{max-width:1080px;margin:auto;padding:32px 24px}}h1{{font-size:30px;margin-bottom:8px}}h2{{font-size:21px}}p{{max-width:900px}}section,.notice{{background:white;border:1px solid #dbe2ec;border-radius:12px;padding:22px;margin:24px 0}}.notice{{border-left:5px solid #245edb}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0}}img{{width:100%;background:white}}figcaption{{font-size:13px;color:#526078}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{text-align:left;border-bottom:1px solid #dbe2ec;padding:10px}}.scroll{{overflow:auto}}a{{color:#245edb}}code{{background:#f0f3f9;padding:2px 5px}}@media(max-width:640px){{main{{padding:16px}}.grid{{grid-template-columns:1fr}}}}</style>
<main><p>SCENARIO CHECKER · LOCAL PILOT</p><h1>输入图相似，几何也正确吗？</h1>
<div class="notice"><strong>本报告仅验证实验管线，尚未运行模型重建。</strong><p>所有候选均为人工构造的对照。结果不能用于评价模型能力，也不能作为反馈方法有效性的实验证据。</p></div>
<p>三个已知几何场景，单视图输入为 front，多视图输入为 front / right / top；六个固定视角作为测试集。Blender {escape(version)}，Cycles CPU，{spec['resolution']} × {spec['resolution']}，{spec['samples']} samples，seed {spec['seed']}。</p>
<p>当前使用正交相机、无光照变化的纯色材质、透明背景，不设置地面和阴影。这是隔离几何问题的受控设置，结论不能直接推广到真实照片。</p>
<section><h2>场景预览</h2><img src='{_embed(dataset / 'overview.png')}' alt='三个场景的输入、侧面和留出视角'></section>
<section><h2>管线检查：{status}</h2><ul>{check_items}</ul></section>
<section><h2>人工对照的评价结果</h2><div class='scroll'><table><thead><tr><th>对照样例</th><th>输入 IoU ↑</th><th>测试 IoU ↑</th><th>缺失数 ↓</th><th>匹配物体位置误差 / m ↓</th><th>空间关系准确率 ↑</th></tr></thead><tbody>{''.join(table_rows)}</tbody></table></div><p>位置和尺寸误差只对匹配成功的物体计算；缺失与额外物体另行计数。空间关系包含所有真实物体对，缺失物体对应的关系计错。单物体场景没有物体间关系，显示为“—”。测试 IoU 是六个测试视角的平均值。</p></section>
<section><h2>关键示例的含义</h2><p>depth_wide_before 的宽度偏大；depth_thin_after 修正了正面宽度，却把深度压薄。检查输入匹配改善的同时，测试视角是否变差。薄长方体在正面与真值一致，属于当前单视图证据下合理的替代几何；真实侧视图能够揭示差异。</p><p>这两个候选由我们主动构造，证明评测能够识别该现象，不代表模型已经出现了该行为。</p></section>
{''.join(cards)}
<section><h2>下一步：模型实验</h2><p>只向模型发送 observations 中一个样本目录的文件。反馈使用公开观察包与当前候选，不读取测试视角或真值。模型配置确定后，再加入调用记录、固定轮数、重复运行及四组对照。测试结果仅在轨迹结束后汇总。</p></section></main></html>"""
    (dataset / "report.html").write_text(html, encoding="utf-8")
    return dataset / "report.html"


def build_model_report(dataset, output):
    dataset, output = Path(dataset), Path(output)
    results = read_json(output / "results.json")
    run = read_json(output / "trajectory/run.json")
    views = ["front", "right", "held_45"]
    rows, sections = [], []
    inputs, outputs = 0, 0
    def number(value):
        return "—" if value is None else f"{value:.3f}"
    for item in results["rounds"]:
        index, result = item["round"], item["metrics"]
        usage = item.get("usage") or {}
        inputs += usage.get("input_tokens", 0)
        outputs += usage.get("output_tokens", 0)
        g = result["geometry"]
        rows.append(f"<tr><td>{index}</td><td>{number(result['primary_input_iou'])}</td><td>{number(result['held_out_iou'])}</td><td>{number(result['held_out_color_iou'])}</td><td>{g['predicted_count']} / {g['reference_count']}</td><td>{number(g['matched_center_error_m'])}</td></tr>")
        tiles = []
        for label, directory in [("真实场景", dataset / "reference" / results["scene_id"]), (f"模型 · 第 {index} 轮", output / "evaluation" / f"round_{index:02d}" / "renders")]:
            for view in views:
                tiles.append(f"<figure><img src='{_embed(directory / (view + '.png'))}'><figcaption>{label} · {view}</figcaption></figure>")
        sections.append(f"<section><h2>第 {index} 轮</h2><div class='grid'>{''.join(tiles)}</div></section>")
    final = results["final_round"]
    contact_sheet([("Target", dataset / "reference" / results["scene_id"]), ("Model final", output / "evaluation" / f"round_{final:02d}" / "renders")], views, output / "comparison.png", "Actual API reconstruction | target and final candidate")
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Astra 场景重建实验</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;background:#eef2f7;color:#172135;margin:0}}main{{max-width:1080px;margin:auto;padding:32px}}section{{background:white;border:1px solid #dbe2ec;border-radius:12px;padding:24px;margin:24px 0}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0}}img{{width:100%}}figcaption{{color:#526078;font-size:13px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #dbe2ec;text-align:left}}.scroll{{overflow:auto}}@media(max-width:640px){{main{{padding:16px}}.grid{{grid-template-columns:1fr}}}}</style>
<main><p>SCENARIO CHECKER · MODEL EXPERIMENT</p><h1>{escape(results['model'])} · 真实 API 重建</h1>
<p>场景：{escape(results['scene_id'])}；条件：{escape(results['condition'])}；推理强度：{escape(run['reasoning_effort'])}；观察视角：{escape(', '.join(run['observed_views']))}。</p>
<p>完成 {len(results['rounds'])} 次 API 调用；输入 {inputs:,} tokens，输出 {outputs:,} tokens（包含推理用量）。每次输出上限 {run['max_output_tokens']:,} tokens。完整响应和实际返回模型保存在 trajectory 各轮目录。</p>
<section><h2>实验边界</h2><p>模型只收到公开观察图、相机参数，以及反馈轮的当前候选和对应渲染；没有文件、搜索或其他工具。所有轮次完成后才进行真实几何和六个固定测试视角的评价，最终结果固定为第 {final} 轮。</p><p>这是一条轨迹的试运行，不能据此推断模型整体能力或方法优劣。偏离隐藏真值也不自动等于违反输入证据。</p></section>
<section><h2>逐轮结果</h2><div class='scroll'><table><tr><th>轮次</th><th>输入 IoU ↑</th><th>测试 IoU ↑</th><th>测试颜色 IoU ↑</th><th>物体数 / 真值</th><th>匹配位置误差 / m ↓</th></tr>{''.join(rows)}</table></div><p>输入列为各条件共有的 front 轮廓 IoU；位置误差只统计匹配对象，必须结合物体缺失情况阅读。right 在单视图条件下既不属于输入，也不属于固定六视角测试集，仅作额外诊断。</p></section>
{''.join(sections)}</main></html>"""
    (output / "report.html").write_text(html, encoding="utf-8")
    return output / "report.html"


def compare_trials(trials, output):
    """Compare completed conditions for ONE scene and one fixed model setup."""
    output = Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite comparison: {output}")
    cases, identities, conditions = [], set(), set()
    for directory in map(Path, trials):
        trial = read_json(directory / "trial.json")
        if trial.get("status") != "completed" or not trial.get("model_experiment"):
            raise ValueError(f"Trial is not a completed model experiment: {directory}")
        result = read_json(directory / "results.json")
        run = read_json(directory / "trajectory/run.json")
        final = next(item for item in result["rounds"] if item["round"] == result["final_round"])
        metrics = final["metrics"]
        identities.add((result["scene_id"], result["model"], run["reasoning_effort"], run["max_output_tokens"], metrics["protocol_sha256"], metrics["reference_sha256"]))
        if result["condition"] in conditions:
            raise ValueError("Comparison expects one trajectory per condition")
        conditions.add(result["condition"])
        calls = [read_json(directory / "trajectory" / item["directory"] / "call.json") for item in run["rounds"]]
        cases.append({"condition": result["condition"], "rounds": result["rounds"], "final_round": result["final_round"], "api_calls": len(calls), "input_tokens": sum((c.get("usage") or {}).get("input_tokens", 0) for c in calls), "output_tokens": sum((c.get("usage") or {}).get("output_tokens", 0) for c in calls), "directory": str(directory.resolve())})
    if not cases or len(identities) != 1:
        raise ValueError("Compare only the same scene, model, reasoning effort, token cap and evaluation protocol")
    from .schema import write_json
    output.mkdir(parents=True)
    ordered = {"single": 0, "multi": 1, "single_feedback": 2, "multi_feedback": 3}
    cases.sort(key=lambda c: ordered[c["condition"]])
    scene, model, effort, cap, _, _ = next(iter(identities))
    summary = {"scene_id": scene, "model": model, "reasoning_effort": effort, "max_output_tokens": cap, "trajectories_per_condition": 1, "cases": cases}
    write_json(output / "summary.json", summary)
    names = {"single": "单视图", "multi": "多视图", "single_feedback": "单视图＋两轮反馈", "multi_feedback": "多视图＋两轮反馈"}
    table, cards = [], []
    for case in cases:
        final = next(r for r in case["rounds"] if r["round"] == case["final_round"])
        m, g = final["metrics"], final["metrics"]["geometry"]
        table.append(f"<tr><td>{names[case['condition']]}</td><td>{m['primary_input_iou']:.3f}</td><td>{m['held_out_iou']:.3f}</td><td>{m['held_out_color_iou']:.3f}</td><td>{g['predicted_count']} / {g['reference_count']}</td><td>{g['type_accuracy_on_reference_objects']:.3f}</td><td>{case['api_calls']}</td></tr>")
        directory = Path(case["directory"])
        deltas = ""
        if len(case["rounds"]) > 1:
            first = case["rounds"][0]["metrics"]
            deltas = f"<p>从本轨迹初始重建到最终轮次：输入 IoU 变化 {m['primary_input_iou']-first['primary_input_iou']:+.3f}，测试 IoU 变化 {m['held_out_iou']-first['held_out_iou']:+.3f}。</p>"
        cards.append(f"<section><h2>{names[case['condition']]}</h2>{deltas}<img src='{_embed(directory / 'comparison.png')}' alt='真实场景与最终模型重建'></section>")
    total_calls = sum(c["api_calls"] for c in cases)
    total_input = sum(c["input_tokens"] for c in cases)
    total_output = sum(c["output_tokens"] for c in cases)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Astra 四组先导实验</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;color:#172135;background:#eef2f7;margin:0}}main{{max-width:1080px;margin:auto;padding:32px}}section{{background:white;border:1px solid #dbe2ec;border-radius:12px;padding:24px;margin:24px 0}}img{{width:100%;max-width:768px;display:block;margin:auto}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #dbe2ec}}.scroll{{overflow:auto}}.note{{border-left:5px solid #245edb}}@media(max-width:640px){{main{{padding:16px}}}}</style>
<main><p>SCENARIO CHECKER · PILOT COMPARISON</p><h1>{escape(model)} · 四组先导实验</h1><p>场景 {escape(scene)}；推理强度 {escape(effort)}；每次输出上限 {cap:,} tokens。</p>
<section class='note'><strong>一个场景，每个条件一条独立轨迹。</strong><p>这次运行验证 API、反馈和评测流程，不是稳定性或显著性结论。反馈组包含初始重建与两轮修改；它的初始重建独立于无反馈组。隐藏几何与真值不同也可能是输入证据下合理的替代解释。</p></section>
<section><h2>最终轮次对照</h2><div class='scroll'><table><tr><th>条件</th><th>输入 IoU ↑</th><th>测试 IoU ↑</th><th>测试颜色 IoU ↑</th><th>数量 / 真值</th><th>类型准确率 ↑</th><th>调用数</th></tr>{''.join(table)}</table></div><p>输入为共有的 front 视角；测试为固定六视角平均。最终轮次预先固定，不按测试分数选择。原始数据保存在 summary.json。</p></section>
<p>合计 {total_calls} 次实际 API 调用，输入 {total_input:,} tokens，输出 {total_output:,} tokens（含推理）。各请求原文、原始响应与用量记录保存在对应 trial 目录。</p>{''.join(cards)}</main></html>"""
    (output / "report.html").write_text(html, encoding="utf-8")
    return output / "report.html"
