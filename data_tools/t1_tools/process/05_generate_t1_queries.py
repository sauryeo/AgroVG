#!/usr/bin/env python3
"""
Generate T1 Generalized Instance Grounding queries from a finalized image pool.

Expected input layout:
<final_root>/
  annotations.jsonl          # full final image pool (image-level records)
  dev.jsonl                  # split file (either full records or image_id-only records)
  test.jsonl                 # split file (either full records or image_id-only records)
  images/

Output:
<out_root>/
  queries_dev.jsonl
  queries_test.jsonl
  query_stats.json
  query_policy.json

Task definition
---------------
T1 is a unified generalized bbox grounding task.
The model always predicts a SET of boxes:
  - single : exactly 1 target box
  - multi  : >=2 target boxes
  - empty  : []

This script generates program-verifiable queries only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# -----------------------------------------------------------------------------
# Default policy
# -----------------------------------------------------------------------------

DEFAULT_SCENE_NEGATIVE_PREF = {
    "crop_weed": ["fruit", "pest", "disease", "wheat_head", "tree"],
    "fruit": ["pest", "disease", "crop", "weed", "wheat_head", "tree"],
    "pest": ["fruit", "disease", "crop", "weed", "wheat_head", "tree"],
    "plant_disease": ["fruit", "pest", "crop", "weed", "wheat_head", "tree"],
    "wheat_head": ["fruit", "pest", "disease", "crop", "weed", "tree"],
    "forest_tree_cover": ["fruit", "pest", "disease", "crop", "weed", "wheat_head"],
    "oil_palm_plantation": ["fruit", "pest", "disease", "crop", "weed", "wheat_head"],
}

FAMILY_SINGULAR = {
    "crop": "crop plant",
    "weed": "weed",
    "fruit": "fruit",
    "pest": "pest",
    "disease": "disease",
    "wheat_head": "wheat head",
    "tree": "tree",
    "oil_palm": "oil palm",
}

FAMILY_PLURAL = {
    "crop": "crop plants",
    "weed": "weeds",
    "fruit": "fruits",
    "pest": "pests",
    "disease": "diseases",
    "wheat_head": "wheat heads",
    "tree": "trees",
    "oil_palm": "oil palms",
}

BAD_FINE_PATTERNS = [
    r"^raw_\d+$",
    r"_unspecified$",
    r"^vegetation$",
    r"^ignore$",
]

MIN_MULTI_TARGETS = 2
MAX_MULTI_TARGETS = 20
MAX_TOPK_QUERY_K = 5
TOPK_LEFTMOST_MARGIN_FRAC = 0.04
TOPK_LARGEST_RATIO_MARGIN = 1.15
SIDE_REGION_MARGIN_FRAC = 0.05
DEFAULT_QUERY_BUCKET_FRAC = {
    "single": 0.50,
    "multi_core": 0.20,
    "multi_challenge": 0.15,
    "empty": 0.15,
}
MULTI_CORE_PROGRAM_TYPES = {
    "multi_family_all",
    "multi_family_topk_leftmost",
}
MULTI_DENSITY_PREFERRED = ["2-5", "6-20", "21-50"]
MULTI_DENSITY_FALLBACK = ["51-100", "1", ">100", "0"]
MAX_SAFE_MULTI_ALL_TARGETS = 10
MAX_SAFE_MULTI_SIDE_TARGETS = 8
MIN_SAFE_MULTI_BOX_AREA_RATIO = 0.00025
SOFT_MULTI_BOX_AREA_RATIO = 0.00100
MAX_SAFE_MULTI_PAIR_IOU = 0.55
SOFT_MULTI_PAIR_IOU = 0.30
MIN_MULTI_CANDIDATE_SCORE = 0.58


# -----------------------------------------------------------------------------
# Dataclasses
# -----------------------------------------------------------------------------

@dataclass
class Obj:
    object_id: str
    family: str
    coarse: str
    fine: str
    bbox: List[float]
    ignore: bool
    stem_xy: Optional[List[float]]


@dataclass
class ImageRec:
    image_id: str
    source: str
    scene_family: str
    sensor_type: str
    rgb_relpath: str
    width: int
    height: int
    group_id: str
    split_source: str
    instances: List[Obj]
    raw: Dict[str, Any]


@dataclass
class CandidatePack:
    image: ImageRec
    single_candidates: List[Dict[str, Any]]
    multi_candidates: List[Dict[str, Any]]
    multi_core_candidates: List[Dict[str, Any]]
    multi_challenge_candidates: List[Dict[str, Any]]
    empty_candidates: List[Dict[str, Any]]
    density_bucket: str
    queryable_count: int
    best_multi_score: float
    best_multi_core_score: float
    best_multi_challenge_score: float


# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# -----------------------------------------------------------------------------
# Normalization helpers
# -----------------------------------------------------------------------------

def get_instance_list(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "instances" in rec and isinstance(rec["instances"], list):
        return rec["instances"]
    if "objects" in rec and isinstance(rec["objects"], list):
        return rec["objects"]
    return []


def normalize_family(raw: str) -> str:
    fam = str(raw).strip().lower()
    aliases = {
        "forest_tree_cover": "tree",
        "tree_cover": "tree",
        "forest_tree": "tree",
        "canopy_tree": "tree",
        "oil_palm": "tree",
    }
    return aliases.get(fam, fam)


def normalize_coarse(raw: str) -> str:
    return normalize_family(raw)


def normalize_fine(raw: str) -> str:
    return str(raw).strip()


def safe_bbox(obj: Dict[str, Any]) -> Optional[List[float]]:
    bbox = obj.get("bbox_xyxy") or obj.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def safe_stem(obj: Dict[str, Any]) -> Optional[List[float]]:
    stem = obj.get("stem_xy")
    if stem is None:
        extra = obj.get("extra", {}) if isinstance(obj.get("extra"), dict) else {}
        stem = extra.get("stem_xy")
    if not isinstance(stem, list) or len(stem) != 2:
        return None
    try:
        return [float(stem[0]), float(stem[1])]
    except Exception:
        return None


def is_ignored(obj: Dict[str, Any]) -> bool:
    return bool(obj.get("ignore_for_query_generation", False))


def rec_to_image(rec: Dict[str, Any]) -> ImageRec:
    instances: List[Obj] = []
    for obj in get_instance_list(rec):
        bbox = safe_bbox(obj)
        if bbox is None:
            continue
        instances.append(
            Obj(
                object_id=str(obj.get("object_id", "")),
                family=normalize_family(obj.get("class_family_global") or obj.get("class_coarse") or "unknown"),
                coarse=normalize_coarse(obj.get("class_coarse") or obj.get("class_family_global") or "unknown"),
                fine=normalize_fine(obj.get("class_fine") or obj.get("label_fine") or obj.get("class_coarse") or "unknown"),
                bbox=bbox,
                ignore=is_ignored(obj),
                stem_xy=safe_stem(obj),
            )
        )

    return ImageRec(
        image_id=str(rec["image_id"]),
        source=str(rec.get("source", "unknown")),
        scene_family=str(rec.get("scene_family", "unknown")),
        sensor_type=str(rec.get("sensor_type", "unknown")),
        rgb_relpath=str(rec.get("rgb_relpath", "")),
        width=int(rec.get("width", 0)),
        height=int(rec.get("height", 0)),
        group_id=str(rec.get("group_id", rec.get("image_id"))),
        split_source=str(rec.get("split_source", "unspecified")),
        instances=instances,
        raw=rec,
    )


# -----------------------------------------------------------------------------
# Geometry / linguistics
# -----------------------------------------------------------------------------

def cxcy(obj: Obj) -> Tuple[float, float]:
    x1, y1, x2, y2 = obj.bbox
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def area(obj: Obj) -> float:
    x1, y1, x2, y2 = obj.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(a: Obj, b: Obj) -> float:
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = area(a) + area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def max_pairwise_iou(objs: List[Obj]) -> float:
    best = 0.0
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            best = max(best, bbox_iou(objs[i], objs[j]))
    return best


def median_value(vals: List[float]) -> float:
    if not vals:
        return 0.0
    xs = sorted(float(v) for v in vals)
    mid = len(xs) // 2
    if len(xs) % 2 == 1:
        return xs[mid]
    return 0.5 * (xs[mid - 1] + xs[mid])


def density_bucket(n: int) -> str:
    if n <= 0:
        return "0"
    if n == 1:
        return "1"
    if 2 <= n <= 5:
        return "2-5"
    if 6 <= n <= 20:
        return "6-20"
    if 21 <= n <= 50:
        return "21-50"
    if 51 <= n <= 100:
        return "51-100"
    return ">100"


def counter_to_sorted_dict(counter: Counter) -> Dict[str, int]:
    return {k: int(counter[k]) for k in sorted(counter)}


def allocate_evenly(total: int, labels: List[str]) -> Dict[str, int]:
    labels = list(labels)
    out = {lab: 0 for lab in labels}
    if total <= 0 or not labels:
        return out
    base = total // len(labels)
    rem = total % len(labels)
    for lab in labels:
        out[lab] = base
    for lab in labels[:rem]:
        out[lab] += 1
    return out


def allocate_evenly_with_caps(total: int, caps: Dict[str, int], order: List[str]) -> Dict[str, int]:
    quotas = {k: 0 for k in caps}
    active = [k for k in order if caps.get(k, 0) > 0]
    remaining = total
    while remaining > 0 and active:
        step = allocate_evenly(remaining, active)
        progressed = 0
        next_active: List[str] = []
        for key in active:
            spare = caps.get(key, 0) - quotas.get(key, 0)
            take = min(spare, step.get(key, 0))
            if take > 0:
                quotas[key] = quotas.get(key, 0) + take
                progressed += take
            if quotas.get(key, 0) < caps.get(key, 0):
                next_active.append(key)
        if progressed <= 0:
            break
        remaining -= progressed
        active = next_active
    return quotas


def allocate_by_ratios(total: int, ratios: Dict[str, float], order: List[str]) -> Dict[str, int]:
    quotas = {key: 0 for key in order}
    if total <= 0:
        return quotas
    raw = {key: max(0.0, float(ratios.get(key, 0.0))) * total for key in order}
    assigned = 0
    remainders: List[Tuple[float, int, str]] = []
    for idx, key in enumerate(order):
        base = int(raw[key])
        quotas[key] = base
        assigned += base
        remainders.append((raw[key] - base, -idx, key))
    remaining = max(0, total - assigned)
    for _, _, key in sorted(remainders, reverse=True)[:remaining]:
        quotas[key] += 1
    return quotas


def allocate_by_priority_with_caps(total: int, caps: Dict[str, int], order: List[str]) -> Dict[str, int]:
    quotas = {key: 0 for key in caps}
    remaining = max(0, total)
    for key in order:
        if remaining <= 0:
            break
        take = min(remaining, max(0, int(caps.get(key, 0))))
        quotas[key] = take
        remaining -= take
    return quotas


def is_clean_fine(fine: str) -> bool:
    s = fine.strip().lower()
    for pat in BAD_FINE_PATTERNS:
        if re.search(pat, s):
            return False
    return True


def singular_phrase(family: str) -> str:
    return FAMILY_SINGULAR.get(family, family.replace("_", " "))


def plural_phrase(family: str) -> str:
    return FAMILY_PLURAL.get(family, family.replace("_", " ") + "s")


def humanize_fine(fine: str) -> str:
    return fine.replace("_", " ")


def pluralize_phrase(phrase: str) -> str:
    p = phrase.strip()
    low = p.lower()
    if low.endswith("s"):
        return p
    if low.endswith(("ch", "sh", "x", "z", "o")):
        return p + "es"
    if low.endswith("y") and len(low) >= 2 and low[-2] not in "aeiou":
        return p[:-1] + "ies"
    return p + "s"


def dedupe_candidates(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for cand in cands:
        targets = cand.get("targets", [])
        key = (
            cand.get("query_type"),
            cand.get("query"),
            tuple(sorted(str(o.object_id) for o in targets)),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
    return out


def group_by_family(objs: List[Obj]) -> Dict[str, List[Obj]]:
    out: Dict[str, List[Obj]] = defaultdict(list)
    for o in objs:
        out[o.family].append(o)
    return out


def group_by_fine(objs: List[Obj]) -> Dict[str, List[Obj]]:
    out: Dict[str, List[Obj]] = defaultdict(list)
    for o in objs:
        if is_clean_fine(o.fine):
            out[o.fine].append(o)
    return out


def uniq_rank_candidate(objs: List[Obj], key_fn, reverse: bool, margin: float) -> Optional[Obj]:
    if len(objs) < 2:
        return None
    ranked = sorted(objs, key=key_fn, reverse=reverse)
    v0 = key_fn(ranked[0])
    v1 = key_fn(ranked[1])
    if reverse:
        okay = (v0 - v1) >= margin
    else:
        okay = (v1 - v0) >= margin
    return ranked[0] if okay else None


def uniq_area_candidate(objs: List[Obj], largest: bool, ratio_margin: float = 1.25) -> Optional[Obj]:
    if len(objs) < 2:
        return None
    ranked = sorted(objs, key=area, reverse=largest)
    a0, a1 = area(ranked[0]), area(ranked[1])
    if largest:
        return ranked[0] if a0 >= a1 * ratio_margin else None
    return ranked[0] if a1 >= a0 * ratio_margin else None


def topk_leftmost_candidate(objs: List[Obj], k: int, width: float, margin_frac: float) -> Optional[List[Obj]]:
    if len(objs) <= k:
        return None
    ranked = sorted(objs, key=lambda o: cxcy(o)[0])
    boundary_left = cxcy(ranked[k - 1])[0]
    boundary_right = cxcy(ranked[k])[0]
    if (boundary_right - boundary_left) < (margin_frac * width):
        return None
    return ranked[:k]


def topk_largest_candidate(objs: List[Obj], k: int, ratio_margin: float) -> Optional[List[Obj]]:
    if len(objs) <= k:
        return None
    ranked = sorted(objs, key=area, reverse=True)
    kth_area = area(ranked[k - 1])
    next_area = area(ranked[k])
    if next_area <= 0:
        return ranked[:k]
    if kth_area < next_area * ratio_margin:
        return None
    return ranked[:k]


def side_subset_candidate(
    objs: List[Obj],
    side: str,
    width: float,
    min_targets: int,
    max_targets: int,
    margin_frac: float,
) -> Optional[List[Obj]]:
    if len(objs) < min_targets + 1:
        return None
    margin = margin_frac * width
    center = 0.5 * width
    if side == "left":
        subset = [o for o in objs if cxcy(o)[0] < (center - margin)]
        other = [o for o in objs if cxcy(o)[0] > (center + margin)]
    else:
        subset = [o for o in objs if cxcy(o)[0] > (center + margin)]
        other = [o for o in objs if cxcy(o)[0] < (center - margin)]
    if not (min_targets <= len(subset) <= max_targets):
        return None
    if not other:
        return None
    return sorted(subset, key=lambda o: o.object_id)


def multi_template_base_score(program_type: str) -> float:
    if program_type == "multi_family_all":
        return 1.00
    if program_type == "multi_family_topk_largest":
        return 0.97
    if program_type == "multi_family_topk_leftmost":
        return 0.93
    if program_type.startswith("multi_family_side_"):
        return 0.90
    if program_type == "multi_fine_all":
        return 0.86
    if program_type == "multi_fine_topk_largest":
        return 0.83
    if program_type == "multi_fine_topk_leftmost":
        return 0.79
    if program_type.startswith("multi_fine_side_"):
        return 0.76
    return 0.70


def multi_query_bucket(program_type: str) -> str:
    if program_type in MULTI_CORE_PROGRAM_TYPES:
        return "multi_core"
    return "multi_challenge"


def score_multi_candidate(img: ImageRec, cand: Dict[str, Any]) -> float:
    targets: List[Obj] = list(cand.get("targets", []))
    if len(targets) < MIN_MULTI_TARGETS:
        return -1.0

    program_type = str(cand.get("program_type", ""))
    target_count = len(targets)
    img_area = max(1.0, float(img.width * img.height))
    area_ratios = [area(o) / img_area for o in targets]
    min_area_ratio = min(area_ratios) if area_ratios else 0.0
    median_area_ratio = median_value(area_ratios)
    overlap = max_pairwise_iou(targets)
    queryable_total = sum(1 for o in img.instances if not o.ignore)

    # Hard filters for especially brittle multi queries.
    if min_area_ratio < MIN_SAFE_MULTI_BOX_AREA_RATIO:
        return -1.0
    if overlap > MAX_SAFE_MULTI_PAIR_IOU:
        return -1.0
    if program_type.endswith("_all") and target_count > MAX_SAFE_MULTI_ALL_TARGETS:
        return -1.0
    if "side_" in program_type and target_count > MAX_SAFE_MULTI_SIDE_TARGETS:
        return -1.0

    score = multi_template_base_score(program_type)

    # Penalize larger target sets; exact-set evaluation becomes brittle as count grows.
    if target_count > 4:
        score -= 0.04 * (target_count - 4)
    if target_count > 8:
        score -= 0.02 * (target_count - 8)

    # Penalize tiny objects and crowded/overlapping targets.
    if median_area_ratio < SOFT_MULTI_BOX_AREA_RATIO:
        score -= 0.12
    if min_area_ratio < SOFT_MULTI_BOX_AREA_RATIO:
        score -= 0.08
    if overlap > SOFT_MULTI_PAIR_IOU:
        score -= 0.15
    elif overlap > 0.15:
        score -= 0.08

    # Dense scenes are still useful, but down-rank them for multi selection.
    if queryable_total > 40:
        score -= 0.06
    if queryable_total > 80:
        score -= 0.06

    return score


def rank_multi_candidates(img: ImageRec, cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranked: List[Tuple[float, Dict[str, Any]]] = []
    for cand in cands:
        score = score_multi_candidate(img, cand)
        if score < MIN_MULTI_CANDIDATE_SCORE:
            continue
        cand2 = dict(cand)
        meta = dict(cand.get("meta", {}))
        meta["quality_score"] = round(score, 4)
        cand2["meta"] = meta
        ranked.append((score, cand2))

    ranked.sort(key=lambda x: (x[0], -len(x[1].get("targets", [])), x[1].get("program_type", "")), reverse=True)
    return [cand for _, cand in ranked]


# -----------------------------------------------------------------------------
# Candidate generation
# -----------------------------------------------------------------------------

def single_candidates(img: ImageRec) -> List[Dict[str, Any]]:
    qobjs = [o for o in img.instances if not o.ignore]
    if not qobjs:
        return []

    cands: List[Dict[str, Any]] = []
    by_family = group_by_family(qobjs)
    by_fine = group_by_fine(qobjs)

    # unique fine class
    for fine, objs in by_fine.items():
        if len(objs) == 1:
            target = objs[0]
            cands.append({
                "query": f"the {humanize_fine(fine)}",
                "query_type": "single",
                "program_type": "single_fine_unique",
                "template_id": "single_fine_unique_v1",
                "targets": [target],
                "meta": {"target_fine": fine, "target_family": target.family},
            })

    # unique family
    for fam, objs in by_family.items():
        if len(objs) == 1:
            target = objs[0]
            cands.append({
                "query": f"the {singular_phrase(fam)}",
                "query_type": "single",
                "program_type": "single_family_unique",
                "template_id": "single_family_unique_v1",
                "targets": [target],
                "meta": {"target_family": fam},
            })

    # rank / geometric uniqueness
    width = max(1.0, float(img.width))
    height = max(1.0, float(img.height))
    x_margin = 0.08 * width
    y_margin = 0.08 * height

    for fam, objs in by_family.items():
        if len(objs) < 2:
            continue
        leftmost = uniq_rank_candidate(objs, lambda o: cxcy(o)[0], reverse=False, margin=x_margin)
        if leftmost is not None:
            cands.append({
                "query": f"the leftmost {singular_phrase(fam)}",
                "query_type": "single",
                "program_type": "single_rank_leftmost",
                "template_id": "single_rank_leftmost_v1",
                "targets": [leftmost],
                "meta": {"target_family": fam, "rank": "leftmost"},
            })
        rightmost = uniq_rank_candidate(objs, lambda o: cxcy(o)[0], reverse=True, margin=x_margin)
        if rightmost is not None:
            cands.append({
                "query": f"the rightmost {singular_phrase(fam)}",
                "query_type": "single",
                "program_type": "single_rank_rightmost",
                "template_id": "single_rank_rightmost_v1",
                "targets": [rightmost],
                "meta": {"target_family": fam, "rank": "rightmost"},
            })
        topmost = uniq_rank_candidate(objs, lambda o: cxcy(o)[1], reverse=False, margin=y_margin)
        if topmost is not None:
            cands.append({
                "query": f"the topmost {singular_phrase(fam)}",
                "query_type": "single",
                "program_type": "single_rank_topmost",
                "template_id": "single_rank_topmost_v1",
                "targets": [topmost],
                "meta": {"target_family": fam, "rank": "topmost"},
            })
        bottommost = uniq_rank_candidate(objs, lambda o: cxcy(o)[1], reverse=True, margin=y_margin)
        if bottommost is not None:
            cands.append({
                "query": f"the bottommost {singular_phrase(fam)}",
                "query_type": "single",
                "program_type": "single_rank_bottommost",
                "template_id": "single_rank_bottommost_v1",
                "targets": [bottommost],
                "meta": {"target_family": fam, "rank": "bottommost"},
            })
        largest = uniq_area_candidate(objs, largest=True)
        if largest is not None:
            cands.append({
                "query": f"the largest {singular_phrase(fam)}",
                "query_type": "single",
                "program_type": "single_rank_largest",
                "template_id": "single_rank_largest_v1",
                "targets": [largest],
                "meta": {"target_family": fam, "rank": "largest"},
            })

    # safe crop/weed relation queries
    if img.scene_family == "crop_weed":
        for anchor_family, target_family in [("crop", "weed"), ("weed", "crop")]:
            anchors = by_family.get(anchor_family, [])
            targets = by_family.get(target_family, [])
            if len(anchors) != 1 or len(targets) < 1:
                continue
            anchor = anchors[0]
            acx, acy = cxcy(anchor)
            rel_sets = {
                "left of": [t for t in targets if cxcy(t)[0] < acx],
                "right of": [t for t in targets if cxcy(t)[0] > acx],
                "above": [t for t in targets if cxcy(t)[1] < acy],
                "below": [t for t in targets if cxcy(t)[1] > acy],
            }
            for rel, ts in rel_sets.items():
                if len(ts) == 1:
                    target = ts[0]
                    cands.append({
                        "query": f"the {singular_phrase(target_family)} {rel} the {singular_phrase(anchor_family)}",
                        "query_type": "single",
                        "program_type": "single_relation_family",
                        "template_id": "single_relation_family_v1",
                        "targets": [target],
                        "meta": {
                            "target_family": target_family,
                            "anchor_family": anchor_family,
                            "relation": rel,
                            "anchor_object_id": anchor.object_id,
                        },
                    })

    return dedupe_candidates(cands)


def multi_candidates(img: ImageRec) -> List[Dict[str, Any]]:
    qobjs = [o for o in img.instances if not o.ignore]
    if not qobjs:
        return []
    cands: List[Dict[str, Any]] = []
    by_family = group_by_family(qobjs)
    by_fine = group_by_fine(qobjs)
    width = max(1.0, float(img.width))

    for fam, objs in by_family.items():
        if MIN_MULTI_TARGETS <= len(objs) <= MAX_MULTI_TARGETS:
            cands.append({
                "query": f"all {plural_phrase(fam)}",
                "query_type": "multi",
                "program_type": "multi_family_all",
                "template_id": "multi_family_all_v1",
                "targets": list(objs),
                "meta": {"target_family": fam},
            })

        for k in range(MIN_MULTI_TARGETS, min(MAX_TOPK_QUERY_K, len(objs) - 1) + 1):
            subset = topk_leftmost_candidate(objs, k=k, width=width, margin_frac=TOPK_LEFTMOST_MARGIN_FRAC)
            if subset is not None:
                cands.append({
                    "query": f"the {k} leftmost {plural_phrase(fam)}",
                    "query_type": "multi",
                    "program_type": "multi_family_topk_leftmost",
                    "template_id": "multi_family_topk_leftmost_v1",
                    "targets": subset,
                    "meta": {"target_family": fam, "k": k, "rank": "leftmost"},
                })

            subset = topk_largest_candidate(objs, k=k, ratio_margin=TOPK_LARGEST_RATIO_MARGIN)
            if subset is not None:
                cands.append({
                    "query": f"the {k} largest {plural_phrase(fam)}",
                    "query_type": "multi",
                    "program_type": "multi_family_topk_largest",
                    "template_id": "multi_family_topk_largest_v1",
                    "targets": subset,
                    "meta": {"target_family": fam, "k": k, "rank": "largest"},
                })

        for side in ("left", "right"):
            subset = side_subset_candidate(
                objs,
                side=side,
                width=width,
                min_targets=MIN_MULTI_TARGETS,
                max_targets=MAX_MULTI_TARGETS,
                margin_frac=SIDE_REGION_MARGIN_FRAC,
            )
            if subset is not None:
                cands.append({
                    "query": f"all {plural_phrase(fam)} on the {side} side",
                    "query_type": "multi",
                    "program_type": f"multi_family_side_{side}",
                    "template_id": f"multi_family_side_{side}_v1",
                    "targets": subset,
                    "meta": {"target_family": fam, "side": side},
                })

    for fine, objs in by_fine.items():
        if MIN_MULTI_TARGETS <= len(objs) <= MAX_MULTI_TARGETS:
            phrase = pluralize_phrase(humanize_fine(fine))
            cands.append({
                "query": f"all {phrase}",
                "query_type": "multi",
                "program_type": "multi_fine_all",
                "template_id": "multi_fine_all_v1",
                "targets": list(objs),
                "meta": {"target_fine": fine, "target_family": objs[0].family},
            })

        phrase = pluralize_phrase(humanize_fine(fine))
        for k in range(MIN_MULTI_TARGETS, min(MAX_TOPK_QUERY_K, len(objs) - 1) + 1):
            subset = topk_leftmost_candidate(objs, k=k, width=width, margin_frac=TOPK_LEFTMOST_MARGIN_FRAC)
            if subset is not None:
                cands.append({
                    "query": f"the {k} leftmost {phrase}",
                    "query_type": "multi",
                    "program_type": "multi_fine_topk_leftmost",
                    "template_id": "multi_fine_topk_leftmost_v1",
                    "targets": subset,
                    "meta": {"target_fine": fine, "target_family": objs[0].family, "k": k, "rank": "leftmost"},
                })

            subset = topk_largest_candidate(objs, k=k, ratio_margin=TOPK_LARGEST_RATIO_MARGIN)
            if subset is not None:
                cands.append({
                    "query": f"the {k} largest {phrase}",
                    "query_type": "multi",
                    "program_type": "multi_fine_topk_largest",
                    "template_id": "multi_fine_topk_largest_v1",
                    "targets": subset,
                    "meta": {"target_fine": fine, "target_family": objs[0].family, "k": k, "rank": "largest"},
                })

        for side in ("left", "right"):
            subset = side_subset_candidate(
                objs,
                side=side,
                width=width,
                min_targets=MIN_MULTI_TARGETS,
                max_targets=MAX_MULTI_TARGETS,
                margin_frac=SIDE_REGION_MARGIN_FRAC,
            )
            if subset is not None:
                cands.append({
                    "query": f"all {phrase} on the {side} side",
                    "query_type": "multi",
                    "program_type": f"multi_fine_side_{side}",
                    "template_id": f"multi_fine_side_{side}_v1",
                    "targets": subset,
                    "meta": {"target_fine": fine, "target_family": objs[0].family, "side": side},
                })

    ranked = rank_multi_candidates(img, dedupe_candidates(cands))
    for cand in ranked:
        cand["query_bucket"] = multi_query_bucket(str(cand.get("program_type", "")))
    return ranked


def empty_candidates(img: ImageRec, global_families: List[str]) -> List[Dict[str, Any]]:
    qobjs = [o for o in img.instances if not o.ignore]
    present_fams = sorted({o.family for o in qobjs})
    absent = [f for f in global_families if f not in present_fams]
    if not absent:
        return []

    preferred = DEFAULT_SCENE_NEGATIVE_PREF.get(img.scene_family, [])
    ordered: List[str] = []
    ordered.extend([f for f in preferred if f in absent])
    ordered.extend([f for f in absent if f not in ordered])

    cands: List[Dict[str, Any]] = []
    for fam in ordered:
        cands.append({
            "query": f"the {singular_phrase(fam)}",
            "query_type": "empty",
            "program_type": "empty_family_negative",
            "template_id": "empty_family_negative_v1",
            "targets": [],
            "meta": {"negative_family": fam, "present_families": present_fams},
        })
    return cands


# -----------------------------------------------------------------------------
# Candidate packing / quota planning
# -----------------------------------------------------------------------------

def build_candidate_packs(images: List[ImageRec], global_families: List[str]) -> List[CandidatePack]:
    packs: List[CandidatePack] = []
    for img in images:
        queryable = [o for o in img.instances if not o.ignore]
        single_cands = single_candidates(img)
        multi_cands = multi_candidates(img)
        multi_core_cands = [cand for cand in multi_cands if cand.get("query_bucket") == "multi_core"]
        multi_challenge_cands = [cand for cand in multi_cands if cand.get("query_bucket") == "multi_challenge"]
        empty_cands = empty_candidates(img, global_families)
        best_multi_score = float(multi_cands[0].get("meta", {}).get("quality_score", 0.0)) if multi_cands else -1.0
        best_multi_core_score = float(multi_core_cands[0].get("meta", {}).get("quality_score", 0.0)) if multi_core_cands else -1.0
        best_multi_challenge_score = float(multi_challenge_cands[0].get("meta", {}).get("quality_score", 0.0)) if multi_challenge_cands else -1.0
        packs.append(
            CandidatePack(
                image=img,
                single_candidates=single_cands,
                multi_candidates=multi_cands,
                multi_core_candidates=multi_core_cands,
                multi_challenge_candidates=multi_challenge_cands,
                empty_candidates=empty_cands,
                density_bucket=density_bucket(len(queryable)),
                queryable_count=len(queryable),
                best_multi_score=best_multi_score,
                best_multi_core_score=best_multi_core_score,
                best_multi_challenge_score=best_multi_challenge_score,
            )
        )
    return packs


def compute_scene_query_targets(
    packs: List[CandidatePack],
    query_bucket_frac: Dict[str, float],
    empty_fraction: float,
) -> Dict[str, Dict[str, int]]:
    scene_counts = Counter(pack.image.scene_family for pack in packs)
    single_eligible = Counter(pack.image.scene_family for pack in packs if pack.single_candidates)
    multi_core_eligible = Counter(pack.image.scene_family for pack in packs if pack.multi_core_candidates)
    multi_challenge_eligible = Counter(pack.image.scene_family for pack in packs if pack.multi_challenge_candidates)
    empty_eligible = Counter(pack.image.scene_family for pack in packs if pack.empty_candidates)

    ratios = dict(query_bucket_frac)
    ratios["empty"] = empty_fraction
    total_ratio = sum(max(0.0, float(v)) for v in ratios.values())
    if total_ratio <= 0:
        raise ValueError("At least one query bucket fraction must be positive.")
    if total_ratio > 1.000001:
        raise ValueError(f"Query bucket fractions sum to {total_ratio:.4f}, which exceeds 1.0.")
    if total_ratio < 1.0:
        ratios["single"] = ratios.get("single", 0.0) + (1.0 - total_ratio)

    bucket_order = ["single", "multi_core", "multi_challenge", "empty"]
    topup_order = ["single", "multi_core", "multi_challenge", "empty"]
    targets: Dict[str, Dict[str, int]] = {}
    for scene_family in sorted(scene_counts):
        total = int(scene_counts[scene_family])
        desired = allocate_by_ratios(total, ratios, bucket_order)
        caps = {
            "single": int(single_eligible.get(scene_family, 0)),
            "multi_core": int(multi_core_eligible.get(scene_family, 0)),
            "multi_challenge": int(multi_challenge_eligible.get(scene_family, 0)),
            "empty": int(empty_eligible.get(scene_family, 0)),
        }
        clipped = {key: min(desired.get(key, 0), caps.get(key, 0)) for key in bucket_order}
        remaining = max(0, total - sum(clipped.values()))
        if remaining > 0:
            spare = {key: max(0, caps.get(key, 0) - clipped.get(key, 0)) for key in bucket_order}
            refill = allocate_by_priority_with_caps(remaining, spare, topup_order)
            for key, extra in refill.items():
                clipped[key] = clipped.get(key, 0) + int(extra)

        targets[scene_family] = {
            "single": int(clipped["single"]),
            "multi_core": int(clipped["multi_core"]),
            "multi_challenge": int(clipped["multi_challenge"]),
            "multi": int(clipped["multi_core"] + clipped["multi_challenge"]),
            "empty": int(clipped["empty"]),
        }
    return targets


def rank_single_packs(packs: List[CandidatePack], rng: random.Random) -> List[CandidatePack]:
    ranked = list(packs)
    rng.shuffle(ranked)
    ranked.sort(
        key=lambda pack: (
            len(pack.single_candidates),
            -pack.queryable_count,
            pack.image.image_id,
        ),
        reverse=True,
    )
    return ranked


def rank_empty_packs(packs: List[CandidatePack], rng: random.Random) -> List[CandidatePack]:
    ranked = list(packs)
    rng.shuffle(ranked)
    ranked.sort(
        key=lambda pack: (
            -len(pack.single_candidates),
            len(pack.empty_candidates),
            -pack.queryable_count,
            pack.image.image_id,
        ),
        reverse=True,
    )
    return ranked


def select_multi_packs_by_density(
    packs: List[CandidatePack],
    target: int,
    rng: random.Random,
    score_attr: str,
) -> List[CandidatePack]:
    if target <= 0 or not packs:
        return []

    by_bucket: Dict[str, List[CandidatePack]] = defaultdict(list)
    for pack in packs:
        by_bucket[pack.density_bucket].append(pack)

    for bucket_packs in by_bucket.values():
        rng.shuffle(bucket_packs)
        bucket_packs.sort(
            key=lambda pack: (
                float(getattr(pack, score_attr)),
                -len(pack.single_candidates),
                -pack.queryable_count,
                pack.image.image_id,
            ),
            reverse=True,
        )

    selected: List[CandidatePack] = []
    selected_ids: set[str] = set()

    preferred_caps = {b: len(by_bucket.get(b, [])) for b in MULTI_DENSITY_PREFERRED}
    preferred_quota = allocate_evenly_with_caps(
        min(target, sum(preferred_caps.values())),
        preferred_caps,
        MULTI_DENSITY_PREFERRED,
    )
    for bucket in MULTI_DENSITY_PREFERRED:
        take = preferred_quota.get(bucket, 0)
        if take <= 0:
            continue
        chosen = by_bucket.get(bucket, [])[:take]
        selected.extend(chosen)
        selected_ids.update(pack.image.image_id for pack in chosen)

    if len(selected) < target:
        remaining_needed = target - len(selected)
        fallback_caps = {
            b: len([pack for pack in by_bucket.get(b, []) if pack.image.image_id not in selected_ids])
            for b in MULTI_DENSITY_FALLBACK
        }
        fallback_quota = allocate_evenly_with_caps(remaining_needed, fallback_caps, MULTI_DENSITY_FALLBACK)
        for bucket in MULTI_DENSITY_FALLBACK:
            take = fallback_quota.get(bucket, 0)
            if take <= 0:
                continue
            rest = [pack for pack in by_bucket.get(bucket, []) if pack.image.image_id not in selected_ids]
            chosen = rest[:take]
            selected.extend(chosen)
            selected_ids.update(pack.image.image_id for pack in chosen)

    if len(selected) < target:
        leftovers = [pack for pack in packs if pack.image.image_id not in selected_ids]
        rng.shuffle(leftovers)
        leftovers.sort(
            key=lambda pack: (
                float(getattr(pack, score_attr)),
                -len(pack.single_candidates),
                -pack.queryable_count,
                pack.image.image_id,
            ),
            reverse=True,
        )
        selected.extend(leftovers[: target - len(selected)])

    return selected[:target]


def select_packs_by_scene_quota(
    packs: List[CandidatePack],
    scene_targets: Dict[str, int],
    used_ids: set[str],
    rng: random.Random,
    query_type: str,
) -> List[CandidatePack]:
    selected: List[CandidatePack] = []
    for scene_family in sorted(scene_targets):
        target = int(scene_targets.get(scene_family, 0))
        if target <= 0:
            continue
        scene_packs = [
            pack for pack in packs
            if pack.image.scene_family == scene_family and pack.image.image_id not in used_ids
        ]
        if query_type == "single":
            eligible = [pack for pack in scene_packs if pack.single_candidates]
            chosen = rank_single_packs(eligible, rng)[:target]
        elif query_type == "empty":
            eligible = [pack for pack in scene_packs if pack.empty_candidates]
            chosen = rank_empty_packs(eligible, rng)[:target]
        else:
            raise ValueError(f"Unsupported query_type={query_type}")
        selected.extend(chosen)
        used_ids.update(pack.image.image_id for pack in chosen)
    return selected


# -----------------------------------------------------------------------------
# Split loading / candidate packaging
# -----------------------------------------------------------------------------

def load_master_annotations(final_root: Path) -> Dict[str, Dict[str, Any]]:
    ann_path = final_root / "annotations.jsonl"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotations.jsonl under {final_root}")
    records = load_jsonl(ann_path)
    out: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        out[str(rec["image_id"])] = rec
    return out


def resolve_split_records(final_root: Path, split_filename: str, master: Dict[str, Dict[str, Any]]) -> List[ImageRec]:
    split_path = final_root / split_filename
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")
    raw_records = load_jsonl(split_path)
    resolved: List[ImageRec] = []
    for rec in raw_records:
        if "instances" in rec or "objects" in rec:
            resolved.append(rec_to_image(rec))
        else:
            image_id = str(rec.get("image_id") or rec.get("id") or "")
            if not image_id:
                raise ValueError(f"Unsupported split record format in {split_path}: {rec}")
            if image_id not in master:
                raise KeyError(f"image_id='{image_id}' from {split_path.name} not found in annotations.jsonl")
            resolved.append(rec_to_image(master[image_id]))
    return resolved


# -----------------------------------------------------------------------------
# Query selection
# -----------------------------------------------------------------------------

def choose_candidate(rng: random.Random, cands: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not cands:
        return None
    return rng.choice(cands)


def choose_multi_candidate(rng: random.Random, cands: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not cands:
        return None
    top = cands[: min(3, len(cands))]
    weights: List[float] = []
    for idx, cand in enumerate(top):
        score = float(cand.get("meta", {}).get("quality_score", 0.0))
        weights.append(max(0.01, score - (0.05 * idx)))
    return rng.choices(top, weights=weights, k=1)[0]


def query_record_from_candidate(
    qid: str,
    split_name: str,
    img: ImageRec,
    cand: Dict[str, Any],
) -> Dict[str, Any]:
    targets: List[Obj] = cand.get("targets", [])
    query_bucket = str(cand.get("query_bucket") or cand["query_type"])
    return {
        "qid": qid,
        "split": split_name,
        "image_id": img.image_id,
        "source": img.source,
        "scene_family": img.scene_family,
        "sensor_type": img.sensor_type,
        "rgb_relpath": img.rgb_relpath,
        "width": img.width,
        "height": img.height,
        "group_id": img.group_id,
        "query": cand["query"],
        "query_type": cand["query_type"],
        "query_bucket": query_bucket,
        "program_type": cand["program_type"],
        "template_id": cand["template_id"],
        "target_object_ids": [o.object_id for o in targets],
        "target_boxes": [o.bbox for o in targets],
        "target_count": len(targets),
        "is_empty": len(targets) == 0,
        "meta": cand.get("meta", {}),
    }


def generate_queries_for_split(
    split_name: str,
    images: List[ImageRec],
    global_families: List[str],
    single_fraction: float,
    multi_core_fraction: float,
    multi_challenge_fraction: float,
    empty_fraction: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    packs = build_candidate_packs(images, global_families)
    scene_query_targets = compute_scene_query_targets(
        packs,
        query_bucket_frac={
            "single": single_fraction,
            "multi_core": multi_core_fraction,
            "multi_challenge": multi_challenge_fraction,
        },
        empty_fraction=empty_fraction,
    )

    used_ids: set[str] = set()

    selected_multi_core: List[CandidatePack] = []
    for scene_family in sorted(scene_query_targets):
        target = int(scene_query_targets[scene_family].get("multi_core", 0))
        if target <= 0:
            continue
        eligible = [
            pack for pack in packs
            if pack.image.scene_family == scene_family
            and pack.image.image_id not in used_ids
            and pack.multi_core_candidates
        ]
        chosen = select_multi_packs_by_density(eligible, target, rng, score_attr="best_multi_core_score")
        selected_multi_core.extend(chosen)
        used_ids.update(pack.image.image_id for pack in chosen)

    selected_multi_challenge: List[CandidatePack] = []
    for scene_family in sorted(scene_query_targets):
        target = int(scene_query_targets[scene_family].get("multi_challenge", 0))
        if target <= 0:
            continue
        eligible = [
            pack for pack in packs
            if pack.image.scene_family == scene_family
            and pack.image.image_id not in used_ids
            and pack.multi_challenge_candidates
        ]
        chosen = select_multi_packs_by_density(eligible, target, rng, score_attr="best_multi_challenge_score")
        selected_multi_challenge.extend(chosen)
        used_ids.update(pack.image.image_id for pack in chosen)

    selected_empty = select_packs_by_scene_quota(
        packs=packs,
        scene_targets={scene: cfg["empty"] for scene, cfg in scene_query_targets.items()},
        used_ids=used_ids,
        rng=rng,
        query_type="empty",
    )
    scene_counts = Counter(pack.image.scene_family for pack in packs)
    realized_multi_core_counts = Counter(pack.image.scene_family for pack in selected_multi_core)
    realized_multi_challenge_counts = Counter(pack.image.scene_family for pack in selected_multi_challenge)
    realized_empty_counts = Counter(pack.image.scene_family for pack in selected_empty)
    single_scene_targets: Dict[str, int] = {}
    for scene_family in sorted(scene_query_targets):
        residual = max(
            0,
            int(scene_counts.get(scene_family, 0))
            - int(realized_multi_core_counts.get(scene_family, 0))
            - int(realized_multi_challenge_counts.get(scene_family, 0))
            - int(realized_empty_counts.get(scene_family, 0)),
        )
        remaining_single_eligible = sum(
            1
            for pack in packs
            if pack.image.scene_family == scene_family
            and pack.image.image_id not in used_ids
            and pack.single_candidates
        )
        single_scene_targets[scene_family] = min(residual, remaining_single_eligible)
    selected_single = select_packs_by_scene_quota(
        packs=packs,
        scene_targets=single_scene_targets,
        used_ids=used_ids,
        rng=rng,
        query_type="single",
    )

    queries: List[Dict[str, Any]] = []
    qidx = 0
    realized = defaultdict(Counter)

    # 1) single queries on the single-only pool
    for pack in selected_single:
        chosen = choose_candidate(rng, pack.single_candidates)
        if chosen is None:
            continue
        qidx += 1
        queries.append(query_record_from_candidate(f"{split_name}_T1_{qidx:06d}", split_name, pack.image, chosen))
        realized[pack.image.scene_family]["single"] += 1

    # 2) multi-core queries on a scene-aware, density-stratified disjoint pool
    for pack in selected_multi_core:
        chosen = choose_multi_candidate(rng, pack.multi_core_candidates)
        if chosen is None:
            continue
        qidx += 1
        queries.append(query_record_from_candidate(f"{split_name}_T1_{qidx:06d}", split_name, pack.image, chosen))
        realized[pack.image.scene_family]["multi_core"] += 1
        realized[pack.image.scene_family]["multi"] += 1

    # 3) multi-challenge queries on a disjoint residual multi pool
    for pack in selected_multi_challenge:
        chosen = choose_multi_candidate(rng, pack.multi_challenge_candidates)
        if chosen is None:
            continue
        qidx += 1
        queries.append(query_record_from_candidate(f"{split_name}_T1_{qidx:06d}", split_name, pack.image, chosen))
        realized[pack.image.scene_family]["multi_challenge"] += 1
        realized[pack.image.scene_family]["multi"] += 1

    # 4) empty queries on a disjoint pool
    for pack in selected_empty:
        cands = pack.empty_candidates
        if not cands:
            continue
        # bias toward earlier preferred negatives
        chosen = cands[0] if len(cands) == 1 else choose_candidate(rng, cands[: min(3, len(cands))])
        qidx += 1
        queries.append(query_record_from_candidate(f"{split_name}_T1_{qidx:06d}", split_name, pack.image, chosen))
        realized[pack.image.scene_family]["empty"] += 1

    selected_single_ids = {pack.image.image_id for pack in selected_single}
    selected_multi_core_ids = {pack.image.image_id for pack in selected_multi_core}
    selected_multi_challenge_ids = {pack.image.image_id for pack in selected_multi_challenge}
    selected_multi_ids = selected_multi_core_ids | selected_multi_challenge_ids
    selected_empty_ids = {pack.image.image_id for pack in selected_empty}

    query_plan = {
        "scene_query_targets": {
            scene: {
                "single": int(single_scene_targets.get(scene, 0)),
                "multi_core": int(cfg.get("multi_core", 0)),
                "multi_challenge": int(cfg.get("multi_challenge", 0)),
                "multi": int(cfg.get("multi", 0)),
                "empty": int(cfg.get("empty", 0)),
            }
            for scene, cfg in sorted(scene_query_targets.items())
        },
        "scene_query_realized": {
            scene: {
                "single": int(realized[scene].get("single", 0)),
                "multi_core": int(realized[scene].get("multi_core", 0)),
                "multi_challenge": int(realized[scene].get("multi_challenge", 0)),
                "multi": int(realized[scene].get("multi", 0)),
                "empty": int(realized[scene].get("empty", 0)),
            }
            for scene in sorted(scene_query_targets)
        },
        "multi_core_density_realized": counter_to_sorted_dict(Counter(pack.density_bucket for pack in selected_multi_core)),
        "multi_challenge_density_realized": counter_to_sorted_dict(Counter(pack.density_bucket for pack in selected_multi_challenge)),
        "multi_density_realized": counter_to_sorted_dict(Counter(pack.density_bucket for pack in (selected_multi_core + selected_multi_challenge))),
        "image_pool_overlap": {
            "single_multi": len(selected_single_ids & selected_multi_ids),
            "single_empty": len(selected_single_ids & selected_empty_ids),
            "multi_empty": len(selected_multi_ids & selected_empty_ids),
            "multi_core_challenge": len(selected_multi_core_ids & selected_multi_challenge_ids),
        },
    }

    return queries, query_plan


# -----------------------------------------------------------------------------
# Stats
# -----------------------------------------------------------------------------

def build_query_stats(
    split_to_queries: Dict[str, List[Dict[str, Any]]],
    split_to_plans: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for split, qs in split_to_queries.items():
        by_type = Counter(q["query_type"] for q in qs)
        by_bucket = Counter(q.get("query_bucket", q["query_type"]) for q in qs)
        by_program = Counter(q["program_type"] for q in qs)
        by_source = Counter(q["source"] for q in qs)
        by_family = Counter(q["scene_family"] for q in qs)
        by_family_type: Dict[str, Counter] = defaultdict(Counter)
        by_family_bucket: Dict[str, Counter] = defaultdict(Counter)
        for q in qs:
            by_family_type[q["scene_family"]][q["query_type"]] += 1
            by_family_bucket[q["scene_family"]][q.get("query_bucket", q["query_type"])] += 1
        out[split] = {
            "num_queries": len(qs),
            "by_query_type": dict(sorted(by_type.items())),
            "by_query_bucket": dict(sorted(by_bucket.items())),
            "by_program_type": dict(sorted(by_program.items())),
            "by_source": dict(sorted(by_source.items())),
            "by_scene_family": dict(sorted(by_family.items())),
            "by_scene_family_and_query_type": {
                fam: {qt: int(by_family_type[fam][qt]) for qt in sorted(by_family_type[fam])}
                for fam in sorted(by_family_type)
            },
            "by_scene_family_and_query_bucket": {
                fam: {qb: int(by_family_bucket[fam][qb]) for qb in sorted(by_family_bucket[fam])}
                for fam in sorted(by_family_bucket)
            },
            "query_plan": split_to_plans.get(split, {}),
        }
    return out


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate T1 queries from a finalized T1 image pool.")
    ap.add_argument("--final-root", type=Path, default=Path("data/work/t1_source_pool/04_build"), help="Path to the finalized T1 image pool root.")
    ap.add_argument("--out-root", type=Path, default=Path("data/work/t1_source_pool/05_generate_query"), help="Output directory for query files.")
    ap.add_argument(
        "--split-files",
        nargs="+",
        default=["dev.jsonl", "test.jsonl"],
        help="Split files to process under final-root. Defaults to dev.jsonl test.jsonl",
    )
    ap.add_argument(
        "--single-fraction",
        type=float,
        default=DEFAULT_QUERY_BUCKET_FRAC["single"],
        help="Target fraction of single queries per split. Defaults to 0.50",
    )
    ap.add_argument(
        "--multi-core-fraction",
        type=float,
        default=DEFAULT_QUERY_BUCKET_FRAC["multi_core"],
        help="Target fraction of multi-core queries per split. Defaults to 0.20",
    )
    ap.add_argument(
        "--multi-challenge-fraction",
        type=float,
        default=DEFAULT_QUERY_BUCKET_FRAC["multi_challenge"],
        help="Target fraction of multi-challenge queries per split. Defaults to 0.15",
    )
    ap.add_argument(
        "--empty-fraction",
        type=float,
        default=DEFAULT_QUERY_BUCKET_FRAC["empty"],
        help="Target fraction of empty queries per split. Defaults to 0.15",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_root: Path = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    # Protect against accidental overwrite
    query_files = [out_root / f"queries_{Path(s).stem}.jsonl" for s in args.split_files]
    if not args.overwrite:
        existing = [p for p in query_files if p.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing files: {[str(p) for p in existing]}. Use --overwrite.")

    master = load_master_annotations(args.final_root)

    # Global families are derived from queryable objects in the full final pool.
    global_family_counter = Counter()
    for rec in master.values():
        img = rec_to_image(rec)
        for obj in img.instances:
            if not obj.ignore:
                global_family_counter[obj.family] += 1
    global_families = [fam for fam, _ in sorted(global_family_counter.items())]

    split_to_images: Dict[str, List[ImageRec]] = {}
    for split_file in args.split_files:
        split_name = Path(split_file).stem
        split_to_images[split_name] = resolve_split_records(args.final_root, split_file, master)

    split_to_queries: Dict[str, List[Dict[str, Any]]] = {}
    split_to_plans: Dict[str, Dict[str, Any]] = {}
    for split_name, images in split_to_images.items():
        split_seed = args.seed + sum(ord(c) for c in split_name)
        queries, query_plan = generate_queries_for_split(
            split_name=split_name,
            images=images,
            global_families=global_families,
            single_fraction=args.single_fraction,
            multi_core_fraction=args.multi_core_fraction,
            multi_challenge_fraction=args.multi_challenge_fraction,
            empty_fraction=args.empty_fraction,
            seed=split_seed,
        )
        split_to_queries[split_name] = queries
        split_to_plans[split_name] = query_plan

    for split_name, qs in split_to_queries.items():
        write_jsonl(out_root / f"queries_{split_name}.jsonl", qs)

    stats = build_query_stats(split_to_queries, split_to_plans)
    policy = {
        "task": "T1 Generalized Instance Grounding (bbox)",
        "split_files": args.split_files,
        "query_bucket_fraction": {
            "single": args.single_fraction,
            "multi_core": args.multi_core_fraction,
            "multi_challenge": args.multi_challenge_fraction,
            "empty": args.empty_fraction,
        },
        "empty_fraction": args.empty_fraction,
        "multi_bucket_definition": {
            "multi_core_program_types": sorted(MULTI_CORE_PROGRAM_TYPES),
            "multi_challenge_program_types": "all remaining multi_* program types",
        },
        "scene_query_quota_policy": {
            "single": "scene_family-level quota from single_fraction, with residual fallback when other buckets lack eligible images",
            "multi_core": "scene_family-level quota from multi_core_fraction",
            "multi_challenge": "scene_family-level quota from multi_challenge_fraction",
            "empty": "scene_family-level quota from empty_fraction",
            "image_pool_overlap": "single/multi_core/multi_challenge/empty image pools are disjoint unless later code is changed",
        },
        "multi_density_policy": {
            "preferred_buckets": MULTI_DENSITY_PREFERRED,
            "fallback_buckets": MULTI_DENSITY_FALLBACK,
            "selection_rule": "multi-core and multi-challenge images are each stratified by density bucket within each scene family",
        },
        "multi_target_count_range": {
            "min": MIN_MULTI_TARGETS,
            "max": MAX_MULTI_TARGETS,
        },
        "multi_quality_guardrails": {
            "max_safe_multi_all_targets": MAX_SAFE_MULTI_ALL_TARGETS,
            "max_safe_multi_side_targets": MAX_SAFE_MULTI_SIDE_TARGETS,
            "min_safe_multi_box_area_ratio": MIN_SAFE_MULTI_BOX_AREA_RATIO,
            "soft_multi_box_area_ratio": SOFT_MULTI_BOX_AREA_RATIO,
            "max_safe_multi_pair_iou": MAX_SAFE_MULTI_PAIR_IOU,
            "soft_multi_pair_iou": SOFT_MULTI_PAIR_IOU,
            "min_multi_candidate_score": MIN_MULTI_CANDIDATE_SCORE,
        },
        "topk_query_policy": {
            "max_k": MAX_TOPK_QUERY_K,
            "leftmost_margin_fraction": TOPK_LEFTMOST_MARGIN_FRAC,
            "largest_ratio_margin": TOPK_LARGEST_RATIO_MARGIN,
        },
        "side_query_policy": {
            "side_region_margin_fraction": SIDE_REGION_MARGIN_FRAC,
        },
        "scene_negative_preference": DEFAULT_SCENE_NEGATIVE_PREF,
        "global_families": global_families,
        "seed": args.seed,
        "notes": [
            "Query quotas are computed per split at the scene_family x query_bucket level.",
            "Single, multi-core, multi-challenge, and empty queries are assigned to disjoint image pools whenever possible.",
            "Single queries are generated on the residual single-only pool after multi-core, multi-challenge, and empty image selection.",
            "Multi queries are only kept when the target set size is between 2 and 20.",
            "Multi queries with tiny targets, excessive overlap, or overly large exact target sets are filtered out.",
            "When multiple multi templates are available, higher-quality candidates are preferred over brittle ones.",
            "Multi-core and multi-challenge image selection are each stratified by density bucket to avoid over-concentrating on very dense scenes.",
            "Additional VG-style multi templates include top-k leftmost, top-k largest, and left/right-side subsets.",
            "The smallest-object single query template is disabled to avoid unstable tiny-target references.",
            "Empty queries are generated using family-negative programs; natural-empty images are not required.",
        ],
    }
    write_json(out_root / "query_stats.json", stats)
    write_json(out_root / "query_policy.json", policy)

    print("[DONE] T1 query generation finished.")
    for split_name, qs in split_to_queries.items():
        print(f"  {split_name}: {len(qs)} queries -> {out_root / f'queries_{split_name}.jsonl'}")
    print(f"  stats:  {out_root / 'query_stats.json'}")
    print(f"  policy: {out_root / 'query_policy.json'}")


if __name__ == "__main__":
    main()
