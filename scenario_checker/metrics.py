"""Geometry metrics plus silhouette and color-region comparison.

Matching uses color as a public correspondence cue. Repeated colors are matched
by minimum total center distance. Missing objects stay in recall/relation
denominators; conditional position/size metrics explicitly expose match count.
"""
from itertools import combinations, permutations
import math

import numpy as np
from PIL import Image

from .schema import PALETTE, validate_scene


def _distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def match_objects(reference, candidate):
    pairs = []
    for color in PALETTE:
        truth = [i for i, x in enumerate(reference) if x["color"] == color]
        predicted = [j for j, x in enumerate(candidate) if x["color"] == color]
        if not truth or not predicted:
            continue
        if len(truth) <= len(predicted):
            choices = (list(zip(truth, p)) for p in permutations(predicted, len(truth)))
        else:
            choices = (list(zip(t, predicted)) for t in permutations(truth, len(predicted)))
        best = min(choices, key=lambda pairs: sum(_distance(reference[i]["position"], candidate[j]["position"]) for i, j in pairs))
        pairs.extend(best)
    return sorted(pairs)


def _mean(values):
    return sum(values) / len(values) if values else None


def geometry_metrics(reference, candidate, relation_tolerance=0.05):
    gt = validate_scene(reference)["objects"]
    pred = validate_scene(candidate)["objects"]
    pairs = match_objects(gt, pred)
    return _geometry_from_pairs(gt, pred, pairs, relation_tolerance)


def _geometry_from_pairs(gt, pred, pairs, relation_tolerance):
    mapping = dict(pairs)
    position = [_distance(gt[i]["position"], pred[j]["position"]) for i, j in pairs]
    size = [sum(abs(a - b) for a, b in zip(gt[i]["size"], pred[j]["size"])) / 3 for i, j in pairs]
    correct_relations = 0
    total_relations = 3 * len(list(combinations(range(len(gt)), 2)))

    def relation(v):
        return 0 if abs(v) <= relation_tolerance else (1 if v > 0 else -1)

    for a, b in combinations(range(len(gt)), 2):
        if a not in mapping or b not in mapping:
            continue
        for axis in range(3):
            truth = gt[a]["position"][axis] - gt[b]["position"][axis]
            estimate = pred[mapping[a]]["position"][axis] - pred[mapping[b]]["position"][axis]
            correct_relations += relation(truth) == relation(estimate)
    correct_types = sum(gt[i]["type"] == pred[j]["type"] for i, j in pairs)
    return {
        "reference_count": len(gt),
        "predicted_count": len(pred),
        "count_absolute_error": abs(len(pred) - len(gt)),
        "matched_count": len(pairs),
        "missing_count": len(gt) - len(pairs),
        "extra_count": len(pred) - len(pairs),
        "object_recall": len(pairs) / len(gt) if gt else None,
        "object_precision": len(pairs) / len(pred) if pred else None,
        "type_accuracy_on_reference_objects": correct_types / len(gt) if gt else None,
        "matched_center_error_m": _mean(position),
        "matched_size_mae_m": _mean(size),
        "relation_accuracy": correct_relations / total_relations if total_relations else None,
        "relation_count": total_relations,
        "relation_tolerance_m": relation_tolerance,
        "matching": [{"reference_index": i, "candidate_index": j} for i, j in pairs],
    }


GEOMETRY_V2_PROTOCOL = {
    "version": "geometry_v2",
    "assignment": "global minimum cost, cardinality min(reference_count, predicted_count)",
    "cost": "Euclidean center distance + 0.5 * Euclidean full-dimension distance (meters)",
    "uses_color": False,
    "uses_type": False,
    "ties": "lexicographic center/size ordering, then original index; equal-cost ties reported",
    "relation_tolerance_m": 0.05,
    "limitation": "Unmatched counts are cardinality deficits/surpluses, not semantic object detection. Conditional errors require count context. Equal-cost correspondences can make type/relation/color scores ambiguous.",
}


def match_objects_geometry(reference, candidate):
    """Exact global assignment for at most 8 objects; no palette dependence."""
    def order(objects):
        return sorted(range(len(objects)), key=lambda i: (
            tuple(objects[i]["position"]), tuple(objects[i]["size"])))
    truth, predicted = order(reference), order(candidate)
    if not truth or not predicted:
        return [], 0.0, 1
    costs = [[_distance(a["position"], b["position"]) +
              0.5 * _distance(a["size"], b["size"]) for b in candidate] for a in reference]
    if len(truth) <= len(predicted):
        choices = (list(zip(truth, p)) for p in permutations(predicted, len(truth)))
    else:
        choices = (list(zip(t, predicted)) for t in permutations(truth, len(predicted)))
    best, minimum, ties = [], math.inf, 0
    for pairs in choices:
        cost = sum(costs[i][j] for i, j in pairs)
        if cost < minimum - 1e-12:
            best, minimum, ties = pairs, cost, 1
        elif abs(cost - minimum) <= 1e-12:
            ties += 1
    return sorted(best), minimum, ties


def geometry_metrics_v2(reference, candidate):
    gt = validate_scene(reference)["objects"]
    pred = validate_scene(candidate)["objects"]
    pairs, cost, ties = match_objects_geometry(gt, pred)
    metrics = _geometry_from_pairs(gt, pred, pairs, 0.05)
    # Full-cardinality assignment is not a detection-precision/recall metric.
    metrics["reference_assignment_coverage"] = metrics.pop("object_recall")
    metrics["candidate_assignment_coverage"] = metrics.pop("object_precision")
    metrics.update(version="geometry_v2", assignment_cost_m=cost,
                   optimal_assignment_count=ties, assignment_ambiguous=ties > 1)
    return metrics


def appearance_metrics(reference, candidate, geometry):
    """Score color after a fixed geometry-only correspondence has been chosen."""
    gt, pred = reference["objects"], candidate["objects"]
    pairs = geometry["matching"]
    correct = sum(gt[p["reference_index"]]["color"] == pred[p["candidate_index"]]["color"] for p in pairs)
    return {"matched_color_accuracy": correct / len(pairs) if pairs else None,
            "color_accuracy_on_reference_objects": correct / len(gt) if gt else None,
            "matched_count": len(pairs), "assignment_ambiguous": geometry["assignment_ambiguous"]}


def silhouette_iou(a, b):
    if a.shape != b.shape:
        raise ValueError("Mask dimensions differ")
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def image_metrics(reference_path, candidate_path):
    with Image.open(reference_path) as image:
        reference = np.asarray(image.convert("RGBA"), dtype=np.float32)
    with Image.open(candidate_path) as image:
        candidate = np.asarray(image.convert("RGBA"), dtype=np.float32)
    if reference.shape != candidate.shape:
        raise ValueError("Rendered image dimensions differ")
    foreground = [x[..., 3] >= 128 for x in (reference, candidate)]
    names = list(PALETTE)
    colors = np.array(list(PALETTE.values()), dtype=np.float32) * 255
    labels = [((x[..., None, :3] - colors) ** 2).sum(axis=-1).argmin(axis=-1) for x in (reference, candidate)]
    color_ious = {}
    for index, color in enumerate(names):
        a, b = [(label == index) & mask for label, mask in zip(labels, foreground)]
        if a.any() or b.any():
            color_ious[color] = silhouette_iou(a, b)
    composited = []
    for x in (reference, candidate):
        alpha = x[..., 3:4] / 255
        composited.append((x[..., :3] / 255) * alpha + (1 - alpha))
    return {
        "silhouette_iou": silhouette_iou(*foreground),
        "color_region_mean_iou": _mean(list(color_ious.values())),
        "color_region_ious": color_ious,
        "rgb_mae_white_background": float(np.abs(composited[0] - composited[1]).mean()),
    }
