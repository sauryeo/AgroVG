#!/usr/bin/env python3
"""Generate T2 generalized mask-grounding queries from a finalized image pool."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

TOOL_ROOT = Path(__file__).resolve().parents[1]
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))

from t2_common import (
    DEFAULT_TARGET_FAMILIES,
    largest_remainder_allocation,
    read_jsonl,
    safe_instance_bbox,
    write_json,
    write_jsonl,
)


DEFAULT_SOURCE_POOL_ROOT = Path("data/work/t2_source_pool")
DEFAULT_FINAL_ROOT = DEFAULT_SOURCE_POOL_ROOT / "04_t2_final"
DEFAULT_OUT_ROOT = DEFAULT_SOURCE_POOL_ROOT / "05_t2_queries"
DEFAULT_QUERY_FRAC = {
    "single": 0.50,
    "multi": 0.35,
    "empty": 0.15,
}
DEFAULT_SCENE_NEGATIVE_PREF = {
    "crop_weed": ["fruit", "disease"],
    "plant_disease": ["fruit", "crop", "weed"],
    "orchard_fruit": ["crop", "weed", "disease"],
    "fruit_blueberry": ["crop", "weed", "disease"],
    "fruit_peach": ["crop", "weed", "disease"],
}
FAMILY_SINGULAR = {
    "crop": "crop plant",
    "weed": "weed",
    "fruit": "fruit",
    "disease": "disease",
}
FAMILY_PLURAL = {
    "crop": "crop plants",
    "weed": "weeds",
    "fruit": "fruits",
    "disease": "diseases",
}
TARGET_FAMILY_ORDER = ["crop", "weed", "fruit", "disease"]


@dataclass
class Obj:
    object_id: str
    instance_local_id: int
    family: str
    coarse: str
    fine: str
    bbox: List[float]
    mask_area: float
    ignore: bool


@dataclass
class ImageRec:
    image_id: str
    source: str
    scene_family: str
    sensor_type: str
    rgb_relpath: str
    mask_relpath: str
    width: int
    height: int
    group_id: str
    benchmark_split: str
    objects: List[Obj]
    raw: Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate T2 mask-grounding queries from a finalized image pool.")
    parser.add_argument("--final-root", type=Path, default=DEFAULT_FINAL_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--single-fraction", type=float, default=DEFAULT_QUERY_FRAC["single"])
    parser.add_argument("--multi-fraction", type=float, default=DEFAULT_QUERY_FRAC["multi"])
    parser.add_argument("--empty-fraction", type=float, default=DEFAULT_QUERY_FRAC["empty"])
    parser.add_argument("--max-multi-targets", type=int, default=20)
    return parser.parse_args()


def normalize_family(raw: str) -> str:
    family = str(raw).strip().lower()
    aliases = {
        "orchard_fruit": "fruit",
        "fruit_blueberry": "fruit",
        "fruit_peach": "fruit",
    }
    return aliases.get(family, family)


def singular_phrase(family: str) -> str:
    return FAMILY_SINGULAR.get(family, family.replace("_", " "))


def plural_phrase(family: str) -> str:
    return FAMILY_PLURAL.get(family, family.replace("_", " ") + "s")


def bbox_center(obj: Obj) -> Tuple[float, float]:
    x1, y1, x2, y2 = obj.bbox
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def rec_to_image(rec: Dict[str, Any]) -> ImageRec:
    objects: List[Obj] = []
    for inst in rec.get("instances", []):
        bbox = safe_instance_bbox(inst)
        if bbox is None:
            continue
        objects.append(
            Obj(
                object_id=str(inst.get("object_id", "")),
                instance_local_id=int(inst.get("instance_local_id", -1)),
                family=normalize_family(inst.get("class_family_global") or inst.get("class_coarse") or "unknown"),
                coarse=str(inst.get("class_coarse") or inst.get("class_family_global") or "unknown"),
                fine=str(inst.get("class_fine") or inst.get("class_coarse") or "unknown"),
                bbox=bbox,
                mask_area=float(inst.get("mask_area", 0.0) or 0.0),
                ignore=bool(inst.get("ignore_for_query_generation", False)),
            )
        )
    return ImageRec(
        image_id=str(rec["image_id"]),
        source=str(rec.get("source", "unknown")),
        scene_family=str(rec.get("scene_family", "unknown")),
        sensor_type=str(rec.get("sensor_type", "unknown")),
        rgb_relpath=str(rec.get("rgb_relpath", "")),
        mask_relpath=str(rec.get("mask_relpath", "")),
        width=int(rec.get("width", 0)),
        height=int(rec.get("height", 0)),
        group_id=str(rec.get("group_id", rec.get("image_id"))),
        benchmark_split=str(rec.get("benchmark_split", "unspecified")),
        objects=objects,
        raw=rec,
    )


def queryable_objects(img: ImageRec) -> List[Obj]:
    return [obj for obj in img.objects if not obj.ignore and obj.instance_local_id >= 0]


def group_by(items: Sequence[Obj], key: str) -> Dict[str, List[Obj]]:
    out: Dict[str, List[Obj]] = defaultdict(list)
    for obj in items:
        out[str(getattr(obj, key))].append(obj)
    return out


def candidate_payload(
    img: ImageRec,
    query: str,
    query_type: str,
    program_type: str,
    targets: Sequence[Obj],
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    targets = list(targets)
    return {
        "image_id": img.image_id,
        "query": query,
        "query_type": query_type,
        "program_type": program_type,
        "template_id": f"{program_type}_v1",
        "target_instance_local_ids": [obj.instance_local_id for obj in targets],
        "target_object_ids": [obj.object_id for obj in targets],
        "target_count": len(targets),
        "is_empty": len(targets) == 0,
        "meta": dict(meta or {}),
    }


def generate_single_candidates(img: ImageRec) -> List[Dict[str, Any]]:
    qobjs = queryable_objects(img)
    if not qobjs:
        return []

    candidates: List[Dict[str, Any]] = []
    by_family = group_by(qobjs, "family")
    by_fine = group_by(qobjs, "fine")

    for fine, objs in by_fine.items():
        if len(objs) == 1:
            obj = objs[0]
            candidates.append(
                candidate_payload(
                    img,
                    query=f"segment the {fine}",
                    query_type="single",
                    program_type="single_fine_unique",
                    targets=[obj],
                    meta={"target_fine": fine, "target_family": obj.family},
                )
            )

    for family, objs in by_family.items():
        if len(objs) == 1:
            candidates.append(
                candidate_payload(
                    img,
                    query=f"segment the {singular_phrase(family)}",
                    query_type="single",
                    program_type="single_family_unique",
                    targets=[objs[0]],
                    meta={"target_family": family},
                )
            )

        if len(objs) >= 2:
            leftmost = min(objs, key=lambda obj: bbox_center(obj)[0])
            rightmost = max(objs, key=lambda obj: bbox_center(obj)[0])
            topmost = min(objs, key=lambda obj: bbox_center(obj)[1])
            bottommost = max(objs, key=lambda obj: bbox_center(obj)[1])
            largest = max(objs, key=lambda obj: obj.mask_area)
            smallest = min(objs, key=lambda obj: obj.mask_area)
            for rank, target in [
                ("leftmost", leftmost),
                ("rightmost", rightmost),
                ("topmost", topmost),
                ("bottommost", bottommost),
                ("largest", largest),
                ("smallest", smallest),
            ]:
                candidates.append(
                    candidate_payload(
                        img,
                        query=f"segment the {rank} {singular_phrase(family)}",
                        query_type="single",
                        program_type=f"single_rank_{rank}",
                        targets=[target],
                        meta={"target_family": family, "rank": rank},
                    )
                )
    return candidates


def generate_multi_candidates(img: ImageRec, max_multi_targets: int) -> List[Dict[str, Any]]:
    qobjs = queryable_objects(img)
    if len(qobjs) < 2:
        return []

    candidates: List[Dict[str, Any]] = []
    by_family = group_by(qobjs, "family")
    for family, objs in by_family.items():
        if len(objs) < 2:
            continue

        sorted_left = sorted(objs, key=lambda obj: (bbox_center(obj)[0], obj.instance_local_id))
        sorted_large = sorted(objs, key=lambda obj: (-obj.mask_area, obj.instance_local_id))

        if len(objs) <= max_multi_targets:
            candidates.append(
                candidate_payload(
                    img,
                    query=f"segment all {plural_phrase(family)}",
                    query_type="multi",
                    program_type="multi_family_all",
                    targets=objs,
                    meta={"target_family": family},
                )
            )

        k = min(3, len(objs))
        if k >= 2:
            candidates.append(
                candidate_payload(
                    img,
                    query=f"segment the {k} leftmost {plural_phrase(family)}",
                    query_type="multi",
                    program_type="multi_family_topk_leftmost",
                    targets=sorted_left[:k],
                    meta={"target_family": family, "rank": "leftmost", "k": k},
                )
            )
            candidates.append(
                candidate_payload(
                    img,
                    query=f"segment the {k} largest {plural_phrase(family)}",
                    query_type="multi",
                    program_type="multi_family_topk_largest",
                    targets=sorted_large[:k],
                    meta={"target_family": family, "rank": "largest", "k": k},
                )
            )
    return candidates


def generate_empty_candidates(img: ImageRec) -> List[Dict[str, Any]]:
    qobjs = queryable_objects(img)
    present = {obj.family for obj in qobjs}
    preferred = DEFAULT_SCENE_NEGATIVE_PREF.get(img.scene_family, [])
    absent = [family for family in preferred if family not in present]
    if not absent:
        absent = [family for family in DEFAULT_TARGET_FAMILIES if family not in present]
    candidates: List[Dict[str, Any]] = []
    for family in absent:
        candidates.append(
            candidate_payload(
                img,
                query=f"segment the {plural_phrase(family)}",
                query_type="empty",
                program_type="empty_family_absent",
                targets=[],
                meta={"target_family": family},
            )
        )
    return candidates


def choose_one(rng: random.Random, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    return dict(rng.choice(list(candidates)))


def candidate_target_family(candidate: Dict[str, Any]) -> str:
    meta = candidate.get("meta") if isinstance(candidate.get("meta"), dict) else {}
    family = str(meta.get("target_family", "")).strip().lower()
    if not family:
        return "unknown"
    return normalize_family(family)


def choose_candidate_for_family(rng: random.Random, candidates: List[Dict[str, Any]], family: Optional[str]) -> Dict[str, Any]:
    if family:
        matched = [cand for cand in candidates if candidate_target_family(cand) == family]
        if matched:
            return choose_one(rng, matched)
    return choose_one(rng, candidates)


def select_packs_by_target_family(
    rng: random.Random,
    packs: List[Tuple[ImageRec, List[Dict[str, Any]]]],
    target: int,
    excluded_image_ids: Optional[Sequence[str]] = None,
) -> List[Tuple[ImageRec, List[Dict[str, Any]], Optional[str]]]:
    if target <= 0 or not packs:
        return []

    excluded = {str(x) for x in (excluded_image_ids or [])}
    available_packs = [pack for pack in packs if pack[0].image_id not in excluded]
    if not available_packs:
        return []

    family_to_packs: Dict[str, List[Tuple[ImageRec, List[Dict[str, Any]]]]] = defaultdict(list)
    for pack in available_packs:
        families = {
            candidate_target_family(cand)
            for cand in pack[1]
            if candidate_target_family(cand) in TARGET_FAMILY_ORDER
        }
        for family in families:
            family_to_packs[family].append(pack)

    present_families = [family for family in TARGET_FAMILY_ORDER if family_to_packs.get(family)]
    quotas = (
        largest_remainder_allocation(target, {family: 1 for family in present_families})
        if present_families
        else {}
    )

    selected: List[Tuple[ImageRec, List[Dict[str, Any]], Optional[str]]] = []
    used_ids = set(excluded)
    for family in present_families:
        family_packs = list(family_to_packs[family])
        rng.shuffle(family_packs)
        quota = int(quotas.get(family, 0))
        taken = 0
        for pack in family_packs:
            image_id = pack[0].image_id
            if image_id in used_ids:
                continue
            selected.append((pack[0], pack[1], family))
            used_ids.add(image_id)
            taken += 1
            if taken >= quota:
                break

    if len(selected) < target:
        remaining = [pack for pack in available_packs if pack[0].image_id not in used_ids]
        rng.shuffle(remaining)
        for pack in remaining[: target - len(selected)]:
            image_id = pack[0].image_id
            if image_id in used_ids:
                continue
            selected.append((pack[0], pack[1], None))
            used_ids.add(image_id)
    return selected[:target]


def generate_split_queries(
    split_name: str,
    records: List[dict],
    seed: int,
    single_fraction: float,
    multi_fraction: float,
    empty_fraction: float,
    max_multi_targets: int,
) -> Tuple[List[Dict[str, Any]], dict]:
    rng = random.Random(seed)
    images = [rec_to_image(rec) for rec in records]
    quotas = largest_remainder_allocation(
        len(images),
        {
            "single": int(round(single_fraction * 1000)),
            "multi": int(round(multi_fraction * 1000)),
            "empty": int(round(empty_fraction * 1000)),
        },
    )

    single_packs: List[Tuple[ImageRec, List[Dict[str, Any]]]] = []
    multi_packs: List[Tuple[ImageRec, List[Dict[str, Any]]]] = []
    empty_packs: List[Tuple[ImageRec, List[Dict[str, Any]]]] = []
    for img in images:
        singles = generate_single_candidates(img)
        multis = generate_multi_candidates(img, max_multi_targets=max_multi_targets)
        empties = generate_empty_candidates(img)
        if singles:
            single_packs.append((img, singles))
        if multis:
            multi_packs.append((img, multis))
        if empties:
            empty_packs.append((img, empties))

    selected_multi = select_packs_by_target_family(
        rng,
        multi_packs,
        min(quotas.get("multi", 0), len(multi_packs)),
    )
    used_ids = {pack[0].image_id for pack in selected_multi}

    selected_empty = select_packs_by_target_family(
        rng,
        empty_packs,
        min(quotas.get("empty", 0), len(empty_packs)),
        excluded_image_ids=sorted(used_ids),
    )
    used_ids.update(pack[0].image_id for pack in selected_empty)

    selected_single = select_packs_by_target_family(
        rng,
        single_packs,
        min(quotas.get("single", 0), len(single_packs)),
        excluded_image_ids=sorted(used_ids),
    )
    used_ids.update(pack[0].image_id for pack in selected_single)

    selected_topup: List[Tuple[ImageRec, List[Dict[str, Any]], Optional[str]]] = []
    if len(used_ids) < len(images):
        pack_by_image_id: Dict[str, Tuple[ImageRec, List[Dict[str, Any]]]] = {}
        for pack in empty_packs + single_packs + multi_packs:
            pack_by_image_id.setdefault(pack[0].image_id, pack)

        missing_ids = [img.image_id for img in images if img.image_id not in used_ids]
        rng.shuffle(missing_ids)
        for image_id in missing_ids:
            pack = pack_by_image_id.get(image_id)
            if pack is None:
                continue
            selected_topup.append((pack[0], pack[1], None))
            used_ids.add(image_id)

    queries: List[Dict[str, Any]] = []
    stats_counter = {
        "by_query_type": Counter(),
        "by_scene_family": Counter(),
        "by_program_type": Counter(),
        "by_target_family": Counter(),
    }

    def emit(selected: Iterable[Tuple[ImageRec, List[Dict[str, Any]], Optional[str]]]) -> None:
        for img, candidates, family_hint in selected:
            cand = choose_candidate_for_family(rng, candidates, family_hint)
            idx = len(queries) + 1
            query = {
                "query_id": f"{split_name}_{idx:06d}_{cand['query_type']}",
                "image_id": img.image_id,
                "benchmark_split": split_name,
                "source": img.source,
                "scene_family": img.scene_family,
                "sensor_type": img.sensor_type,
                "rgb_relpath": img.rgb_relpath,
                "mask_relpath": img.mask_relpath,
                "query": cand["query"],
                "query_type": cand["query_type"],
                "program_type": cand["program_type"],
                "template_id": cand["template_id"],
                "target_instance_local_ids": cand["target_instance_local_ids"],
                "target_object_ids": cand["target_object_ids"],
                "target_count": cand["target_count"],
                "is_empty": cand["is_empty"],
                "meta": cand["meta"],
            }
            queries.append(query)
            stats_counter["by_query_type"][query["query_type"]] += 1
            stats_counter["by_scene_family"][query["scene_family"]] += 1
            stats_counter["by_program_type"][query["program_type"]] += 1
            stats_counter["by_target_family"][candidate_target_family(cand)] += 1

    emit(selected_single)
    emit(selected_multi)
    emit(selected_empty)
    emit(selected_topup)

    stats = {
        "num_images": len(images),
        "num_queries": len(queries),
        "quota": quotas,
        "topup_queries": len(selected_topup),
        "realized": {
            "by_query_type": {k: int(v) for k, v in sorted(stats_counter["by_query_type"].items())},
            "by_scene_family": {k: int(v) for k, v in sorted(stats_counter["by_scene_family"].items())},
            "by_program_type": {k: int(v) for k, v in sorted(stats_counter["by_program_type"].items())},
            "by_target_family": {k: int(v) for k, v in sorted(stats_counter["by_target_family"].items())},
        },
        "eligible": {
            "single": len(single_packs),
            "multi": len(multi_packs),
            "empty": len(empty_packs),
        },
    }
    return queries, stats


def main() -> None:
    args = parse_args()
    final_root = args.final_root
    dev_records = read_jsonl(final_root / "dev.jsonl")
    test_records = read_jsonl(final_root / "test.jsonl")

    dev_queries, dev_stats = generate_split_queries(
        "dev",
        dev_records,
        seed=args.seed + 1,
        single_fraction=args.single_fraction,
        multi_fraction=args.multi_fraction,
        empty_fraction=args.empty_fraction,
        max_multi_targets=args.max_multi_targets,
    )
    test_queries, test_stats = generate_split_queries(
        "test",
        test_records,
        seed=args.seed + 2,
        single_fraction=args.single_fraction,
        multi_fraction=args.multi_fraction,
        empty_fraction=args.empty_fraction,
        max_multi_targets=args.max_multi_targets,
    )

    write_jsonl(args.out_root / "queries_dev.jsonl", dev_queries)
    write_jsonl(args.out_root / "queries_test.jsonl", test_queries)
    write_json(
        args.out_root / "query_stats.json",
        {
            "dev": dev_stats,
            "test": test_stats,
        },
    )
    write_json(
        args.out_root / "query_policy.json",
        {
            "single_fraction": args.single_fraction,
            "multi_fraction": args.multi_fraction,
            "empty_fraction": args.empty_fraction,
            "max_multi_targets": args.max_multi_targets,
            "scene_negative_preferences": DEFAULT_SCENE_NEGATIVE_PREF,
            "target_family_space": DEFAULT_TARGET_FAMILIES,
            "family_balance_rule": "within each query bucket, prefer an even spread across crop / weed / fruit / disease when candidates exist",
            "output_answer_format": "target_instance_local_ids",
        },
    )

    print("[DONE] generated T2 queries")
    print(f"  dev  queries: {len(dev_queries)}")
    print(f"  test queries: {len(test_queries)}")
    print(f"  out         : {args.out_root}")


if __name__ == "__main__":
    main()
