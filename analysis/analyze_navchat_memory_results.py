#!/usr/bin/env python3
"""Aggregate NavChat memory benchmark results.

This script is intentionally independent of Habitat/3D-Mem runtime code. It
only reads generated benchmark JSON files and result JSON files, then writes
CSV/JSON tables for paper-facing analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _object_category(object_id: Optional[str]) -> str:
    if not object_id:
        return "unknown"
    return re.sub(r"_\d+$", "", str(object_id)).strip() or "unknown"


def _cue_domain_key(cue: Optional[Dict[str, Any]]) -> str:
    domains = cue.get("domains") if isinstance(cue, dict) else None
    if not domains:
        return "unknown"
    return "+".join(sorted(str(x) for x in domains))


def _cue_type_key(cue: Optional[Dict[str, Any]]) -> str:
    types = cue.get("types") if isinstance(cue, dict) else None
    if not types:
        return "unknown"
    return "+".join(sorted(str(x) for x in types))


def _compositional_key(cue: Optional[Dict[str, Any]]) -> str:
    if not isinstance(cue, dict):
        return "unknown"
    return "compositional" if bool(cue.get("compositional")) else "single"


def _as_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"true", "1", "yes"}:
            return True
        if lower in {"false", "0", "no"}:
            return False
    return None


def _bool_mean(rows: Iterable[Dict[str, Any]], key: str) -> Optional[float]:
    vals = []
    for row in rows:
        value = _as_bool(row.get(key))
        if value is not None:
            vals.append(1.0 if value else 0.0)
    return mean(vals) if vals else None


def _num_mean(rows: Iterable[Dict[str, Any]], key: str) -> Optional[float]:
    vals = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)):
            vals.append(float(value))
    return mean(vals) if vals else None


def _fmt_float(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 6)


def _item_list(data: Any, keys: List[str]) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if not isinstance(data, dict):
        return []
    for key in keys:
        value = data.get(key)
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
    return []


def _ambiguity_bucket(max_same: int) -> str:
    if max_same <= 1:
        return "none"
    if max_same == 2:
        return "mild"
    if max_same == 3:
        return "strong"
    return "very_strong"


def _phase1_goal_bucket(num_goals: Any) -> str:
    try:
        n = int(num_goals)
    except Exception:
        return "unknown"
    if n <= 0:
        return "unknown"
    if n <= 6:
        return "short_5_6g"
    if n <= 9:
        return "medium_7_9g"
    return "long_10g_plus"


def _normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def _turn_timing_case(turn: Dict[str, Any]) -> str:
    content_ids = [str(x) for x in (turn.get("content_object_ids") or []) if x]
    visible_ids = {str(x) for x in (turn.get("visible_object_ids") or []) if x}
    temporal_note = str(turn.get("temporal_note") or "").lower()
    if not content_ids:
        return "unknown"
    if "desync" in temporal_note or "not_yet_visible" in temporal_note:
        return "mismatched"
    if all(obj_id in visible_ids for obj_id in content_ids):
        return "aligned"
    return "mismatched"


def _dialogue_fact_candidates(turn: Dict[str, Any], fact_ref: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for key in ["value", "evidence_text"]:
        if fact_ref.get(key):
            out.append(_normalize_text(fact_ref.get(key)))
    payload = fact_ref.get("payload")
    if isinstance(payload, dict):
        for key in ["old", "new", "target_fact_type"]:
            if payload.get(key):
                out.append(_normalize_text(payload.get(key)))
    if turn.get("text"):
        out.append(_normalize_text(turn.get("text")))
    return [x for x in out if x]


def _load_dialogue_turn_index(ep_dir: Path) -> Dict[str, Any]:
    path = ep_dir / "dialogue_metadata.json"
    if not path.is_file():
        return {"turns": [], "fact_index": defaultdict(list)}
    data = _load_json(path)
    turns = data.get("turns") if isinstance(data, dict) else None
    turns = turns if isinstance(turns, list) else []
    fact_index: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        timing_case = _turn_timing_case(turn)
        content_ids = [str(x) for x in (turn.get("content_object_ids") or []) if x]
        for fact_ref in turn.get("fact_refs") or []:
            if not isinstance(fact_ref, dict):
                continue
            fact_type = fact_ref.get("type")
            if not fact_type and isinstance(fact_ref.get("payload"), dict):
                fact_type = fact_ref["payload"].get("target_fact_type")
            fact_type = str(fact_type or "unknown")
            for object_id in content_ids:
                fact_index[(object_id, fact_type)].append(
                    {
                        "turn_idx": idx,
                        "timing_case": timing_case,
                        "text": str(turn.get("text") or ""),
                        "normalized_text": _normalize_text(turn.get("text")),
                        "value_candidates": _dialogue_fact_candidates(turn, fact_ref),
                    }
                )
    return {"turns": turns, "fact_index": fact_index}


def _match_dialogue_evidence(
    evidence_list: Any,
    dialogue_index: Dict[str, Any],
) -> Dict[str, Any]:
    if not isinstance(evidence_list, list):
        return {
            "dialogue_evidence_count": 0,
            "dialogue_timing_case": "no_dialogue_evidence",
            "dialogue_timing_mismatched": None,
        }

    cases: List[str] = []
    matched_turns = 0
    dialogue_evidence_count = 0
    fact_index = dialogue_index.get("fact_index", {})
    for evidence in evidence_list:
        if not isinstance(evidence, dict):
            continue
        if str(evidence.get("source_file") or "") != "dialogue_metadata.json":
            continue
        dialogue_evidence_count += 1
        object_id = str(evidence.get("object_id") or "")
        fact_type = str(evidence.get("fact_type") or "unknown")
        evidence_text = _normalize_text(evidence.get("evidence_text"))
        candidates = list(fact_index.get((object_id, fact_type), []))
        matched = []
        if evidence_text:
            matched = [
                c
                for c in candidates
                if evidence_text in c["value_candidates"] or evidence_text in c["normalized_text"]
            ]
        if not matched:
            matched = candidates
        if not matched:
            cases.append("unmatched")
            continue
        matched_turns += len(matched)
        cases.extend(c["timing_case"] for c in matched)

    if dialogue_evidence_count == 0:
        bucket = "no_dialogue_evidence"
    else:
        uniq = set(cases)
        if not uniq:
            bucket = "unmatched"
        elif uniq == {"aligned"}:
            bucket = "aligned"
        elif uniq == {"mismatched"}:
            bucket = "mismatched"
        elif uniq == {"unmatched"}:
            bucket = "unmatched"
        else:
            bucket = "mixed"
    mismatched = None
    if bucket in {"aligned", "mismatched", "mixed"}:
        mismatched = bucket in {"mismatched", "mixed"}
    return {
        "dialogue_evidence_count": dialogue_evidence_count,
        "matched_dialogue_turns": matched_turns,
        "dialogue_timing_case": bucket,
        "dialogue_timing_mismatched": mismatched,
    }


def _dialogue_turn_analysis_for_item(
    item: Dict[str, Any],
    task: str,
    dialogue_index: Dict[str, Any],
) -> Dict[str, Any]:
    retrieval = _match_dialogue_evidence(item.get("retrieval_evidence"), dialogue_index)
    answer = _match_dialogue_evidence(item.get("answer_evidence"), dialogue_index)
    generic = _match_dialogue_evidence(item.get("evidence"), dialogue_index)
    out = {
        "retrieval_dialogue_timing_case": retrieval["dialogue_timing_case"],
        "retrieval_dialogue_timing_mismatched": retrieval["dialogue_timing_mismatched"],
        "answer_dialogue_timing_case": answer["dialogue_timing_case"],
        "answer_dialogue_timing_mismatched": answer["dialogue_timing_mismatched"],
        "evidence_dialogue_timing_case": generic["dialogue_timing_case"],
        "evidence_dialogue_timing_mismatched": generic["dialogue_timing_mismatched"],
    }
    if task == "qa":
        out["dialogue_timing_case"] = (
            answer["dialogue_timing_case"]
            if answer["dialogue_timing_case"] != "no_dialogue_evidence"
            else retrieval["dialogue_timing_case"]
        )
        out["dialogue_timing_mismatched"] = (
            answer["dialogue_timing_mismatched"]
            if answer["dialogue_timing_case"] != "no_dialogue_evidence"
            else retrieval["dialogue_timing_mismatched"]
        )
    else:
        out["dialogue_timing_case"] = generic["dialogue_timing_case"]
        out["dialogue_timing_mismatched"] = generic["dialogue_timing_mismatched"]
    return out


def _load_episode_ambiguity(ep_dir: Path) -> Dict[str, Any]:
    episode = ep_dir.name
    info_path = ep_dir / "episode_info.json"
    if not info_path.is_file():
        return {
            "episode": episode,
            "num_phase1_goals": 0,
            "phase1_goal_bucket": "unknown",
            "category_counts": {},
            "max_same_category_count": 0,
            "max_same_category_ratio": 0.0,
            "has_duplicate_category": False,
            "has_3plus_same_category": False,
            "has_4plus_same_category": False,
            "majority_same_category": False,
            "dominant_category": "unknown",
            "ambiguity_bucket": "unknown",
        }

    info = _load_json(info_path)
    phase1_goals = info.get("phase1_goals") if isinstance(info, dict) else None
    categories: List[str] = []
    if isinstance(phase1_goals, list):
        for goal in phase1_goals:
            if not isinstance(goal, dict):
                continue
            categories.append(goal.get("category") or _object_category(goal.get("object_id")))

    counts = Counter(categories)
    num_goals = len(categories)
    dominant_category = "unknown"
    max_same = 0
    if counts:
        dominant_category, max_same = counts.most_common(1)[0]
    ratio = (max_same / num_goals) if num_goals else 0.0
    return {
        "episode": episode,
        "scene_id": info.get("scene_id") if isinstance(info, dict) else None,
        "num_phase1_goals": num_goals,
        "phase1_goal_bucket": _phase1_goal_bucket(num_goals),
        "category_counts": dict(sorted(counts.items())),
        "max_same_category_count": max_same,
        "max_same_category_ratio": ratio,
        "has_duplicate_category": max_same >= 2,
        "has_3plus_same_category": max_same >= 3,
        "has_4plus_same_category": max_same >= 4,
        "majority_same_category": ratio > 0.5,
        "dominant_category": dominant_category,
        "ambiguity_bucket": _ambiguity_bucket(max_same),
    }


def load_benchmark_metadata(benchmark_dir: Path) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    item_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
    episode_meta: Dict[str, Dict[str, Any]] = {}

    for ep_dir in sorted(p for p in benchmark_dir.iterdir() if p.is_dir()):
        episode = ep_dir.name
        ambiguity = _load_episode_ambiguity(ep_dir)
        episode_meta[episode] = ambiguity
        dialogue_index = _load_dialogue_turn_index(ep_dir)

        qa_path = ep_dir / "qa.json"
        if qa_path.is_file():
            qa_data = _load_json(qa_path)
            for item in _item_list(qa_data, ["qa"]):
                spec_id = item.get("spec_id")
                if spec_id:
                    row = {
                        "task": "qa",
                        "episode": episode,
                        "scene_id": item.get("scene_id") or qa_data.get("scene_id"),
                        "spec_id": spec_id,
                        "retrieval_cue": item.get("retrieval_cue"),
                        "reasoning_difficulty": item.get("reasoning_difficulty"),
                        "answer_domain": item.get("answer_domain"),
                        "answer_cue_type": item.get("answer_cue_type"),
                        "object_id": item.get("object_id_ref"),
                        "object_category": _object_category(item.get("object_id_ref")),
                    }
                    row.update(_dialogue_turn_analysis_for_item(item, "qa", dialogue_index))
                    item_meta[(episode, str(spec_id))] = row

        nav_path = ep_dir / "navigation_instructions.json"
        if nav_path.is_file():
            nav_data = _load_json(nav_path)
            for item in _item_list(nav_data, ["instructions", "navigation_instructions", "navigation"]):
                spec_id = item.get("spec_id")
                object_id = item.get("object_id") or item.get("target_object_id")
                if spec_id:
                    row = {
                        "task": "navigation",
                        "episode": episode,
                        "scene_id": item.get("scene_id") or nav_data.get("scene_id"),
                        "spec_id": spec_id,
                        "retrieval_cue": item.get("retrieval_cue"),
                        "reasoning_difficulty": item.get("reasoning_difficulty"),
                        "object_id": object_id,
                        "object_category": _object_category(object_id),
                    }
                    row.update(_dialogue_turn_analysis_for_item(item, "navigation", dialogue_index))
                    item_meta[(episode, str(spec_id))] = row
    return item_meta, episode_meta


def _method_from_result_dir(result_dir: Path) -> str:
    name = result_dir.name
    prefix = "exp_eval_navchat_memory_"
    if name.startswith(prefix):
        return name[len(prefix) :]
    return name


def _load_result_rows(
    results_dirs: List[Path],
    item_meta: Dict[Tuple[str, str], Dict[str, Any]],
    episode_meta: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    qa_rows: List[Dict[str, Any]] = []
    nav_rows: List[Dict[str, Any]] = []
    for result_dir in results_dirs:
        default_method = _method_from_result_dir(result_dir)
        for filename, target in [
            ("navchat_qa_results.json", qa_rows),
            ("navchat_nav_results.json", nav_rows),
        ]:
            path = result_dir / filename
            if not path.is_file():
                continue
            data = _load_json(path)
            if not isinstance(data, list):
                continue
            for row in data:
                if not isinstance(row, dict):
                    continue
                row = dict(row)
                episode = row.get("episode")
                spec_id = row.get("spec_id")
                meta = item_meta.get((str(episode), str(spec_id)), {})
                for key in [
                    "retrieval_cue",
                    "reasoning_difficulty",
                    "answer_domain",
                    "answer_cue_type",
                    "object_id",
                    "object_category",
                    "dialogue_timing_case",
                    "dialogue_timing_mismatched",
                    "retrieval_dialogue_timing_case",
                    "retrieval_dialogue_timing_mismatched",
                    "answer_dialogue_timing_case",
                    "answer_dialogue_timing_mismatched",
                    "evidence_dialogue_timing_case",
                    "evidence_dialogue_timing_mismatched",
                ]:
                    if row.get(key) is None and meta.get(key) is not None:
                        row[key] = meta[key]
                row["result_dir"] = str(result_dir)
                row["method"] = row.get("memory_backend") or default_method
                if episode in episode_meta:
                    row["episode_ambiguity"] = episode_meta[str(episode)]
                    row["ambiguity_bucket"] = episode_meta[str(episode)]["ambiguity_bucket"]
                    row["num_phase1_goals"] = episode_meta[str(episode)]["num_phase1_goals"]
                    row["phase1_goal_bucket"] = episode_meta[str(episode)]["phase1_goal_bucket"]
                    row["max_same_category_count"] = episode_meta[str(episode)]["max_same_category_count"]
                    row["max_same_category_ratio"] = episode_meta[str(episode)]["max_same_category_ratio"]
                else:
                    row["ambiguity_bucket"] = "unknown"
                    row["num_phase1_goals"] = 0
                    row["phase1_goal_bucket"] = "unknown"
                target.append(row)
    return qa_rows, nav_rows


def _group_rows(rows: List[Dict[str, Any]], group_keys: List[str]) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k, "unknown") for k in group_keys)
        groups[key].append(row)
    return groups


def _qa_summary(group_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    llm_scores = []
    for row in group_rows:
        llm = row.get("llm_match")
        if isinstance(llm, dict) and isinstance(llm.get("score_0_100"), (int, float)):
            llm_scores.append(float(llm["score_0_100"]))
    return {
        "num_items": len(group_rows),
        "exact": _fmt_float(_bool_mean([r.get("match", {}) for r in group_rows], "exact")),
        "contains": _fmt_float(_bool_mean([r.get("match", {}) for r in group_rows], "contains")),
        "token_f1": _fmt_float(_num_mean([r.get("match", {}) for r in group_rows], "token_f1")),
        "llm_match_score": _fmt_float(mean(llm_scores) if llm_scores else None),
        "num_llm_match_scored": len(llm_scores),
        "avg_memory_items": _fmt_float(_num_mean(group_rows, "n_memory_items")),
    }


def _nav_summary(group_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "num_items": len(group_rows),
        "selection_made": _fmt_float(_bool_mean(group_rows, "selection_made")),
        "selection_success": _fmt_float(_bool_mean(group_rows, "selection_success")),
        "geodesic_success": _fmt_float(_bool_mean(group_rows, "geodesic_success")),
        "navigation_success": _fmt_float(_bool_mean(group_rows, "navigation_success")),
        "target_observed_from_selected_frame": _fmt_float(_bool_mean(group_rows, "target_observed_from_selected_frame")),
        "target_visible_from_selected_frame_semantic": _fmt_float(_bool_mean(group_rows, "target_visible_from_selected_frame_semantic")),
        "planner_arrived": _fmt_float(_bool_mean(group_rows, "planner_arrived")),
        "rollout_success": _fmt_float(_bool_mean(group_rows, "rollout_success")),
        "selected_distance_to_target": _fmt_float(_num_mean(group_rows, "selected_distance_to_target")),
        "geodesic_distance_to_target": _fmt_float(_num_mean(group_rows, "geodesic_distance_to_target")),
        "final_distance_to_target": _fmt_float(_num_mean(group_rows, "final_distance_to_target")),
        "avg_memory_items": _fmt_float(_num_mean(group_rows, "n_memory_items")),
    }


def _summarize_by(
    rows: List[Dict[str, Any]],
    group_keys: List[str],
    summary_fn,
) -> List[Dict[str, Any]]:
    out = []
    for key, values in sorted(_group_rows(rows, group_keys).items()):
        row = {group_key: key[idx] for idx, group_key in enumerate(group_keys)}
        row.update(summary_fn(values))
        out.append(row)
    return out


def _augment_rows_for_grouping(rows: List[Dict[str, Any]]) -> None:
    for row in rows:
        cue = row.get("retrieval_cue")
        row["cue_domain"] = _cue_domain_key(cue)
        row["cue_type"] = _cue_type_key(cue)
        row["cue_compositionality"] = _compositional_key(cue)
        row["reasoning_difficulty"] = row.get("reasoning_difficulty") or "unknown"
        row["answer_domain"] = row.get("answer_domain") or "unknown"
        row["answer_cue_type"] = row.get("answer_cue_type") or "unknown"
        row["ambiguity_bucket"] = row.get("ambiguity_bucket") or "unknown"
        row["phase1_goal_bucket"] = row.get("phase1_goal_bucket") or _phase1_goal_bucket(row.get("num_phase1_goals"))
        row["num_phase1_goals"] = row.get("num_phase1_goals") or 0
        row["dialogue_timing_case"] = row.get("dialogue_timing_case") or "no_dialogue_evidence"
        row["retrieval_dialogue_timing_case"] = row.get("retrieval_dialogue_timing_case") or "no_dialogue_evidence"
        row["answer_dialogue_timing_case"] = row.get("answer_dialogue_timing_case") or "no_dialogue_evidence"
        row["evidence_dialogue_timing_case"] = row.get("evidence_dialogue_timing_case") or "no_dialogue_evidence"


def _nav_failure_category(row: Dict[str, Any]) -> str:
    if _as_bool(row.get("navigation_success")) is True:
        return "success"
    if _as_bool(row.get("selection_made")) is not True:
        return "no_valid_selection"
    if (
        _as_bool(row.get("target_visible_from_selected_frame_semantic")) is True
        and _as_bool(row.get("navigation_success")) is False
    ):
        return "target_visible_but_not_actionable"
    if (
        _as_bool(row.get("planner_arrived")) is True
        and _as_bool(row.get("navigation_success")) is False
    ):
        return "planner_arrived_wrong_gt"
    if (
        _as_bool(row.get("selection_success")) is True
        and _as_bool(row.get("geodesic_success")) is False
    ):
        return "near_by_euclidean_but_geodesic_fail"
    if _as_bool(row.get("target_visible_from_selected_frame_semantic")) is False:
        return "target_not_visible_from_selected_frame"
    if _as_bool(row.get("geodesic_success")) is False:
        return "selected_target_geodesic_fail"
    return "other_failure"


def _failure_taxonomy(nav_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for row in nav_rows:
        row["failure_category"] = _nav_failure_category(row)
    out = []
    for method, rows in sorted(_group_rows(nav_rows, ["method"]).items()):
        total = len(rows)
        counts = Counter(row["failure_category"] for row in rows)
        for category, count in sorted(counts.items()):
            out.append(
                {
                    "method": method[0],
                    "failure_category": category,
                    "count": count,
                    "rate": _fmt_float(count / total if total else 0.0),
                    "num_items": total,
                }
            )
    return out


def _markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    if not rows:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        vals = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                value = round(value * 100, 2) if col not in {"llm_match_score", "token_f1", "avg_memory_items", "selected_distance_to_target", "geodesic_distance_to_target", "final_distance_to_target"} else round(value, 3)
            vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _write_phase1_length_report(
    output_dir: Path,
    qa_bucket_rows: List[Dict[str, Any]],
    nav_bucket_rows: List[Dict[str, Any]],
    qa_count_rows: List[Dict[str, Any]],
    nav_count_rows: List[Dict[str, Any]],
) -> None:
    text = f"""# Phase1 Length Analysis

Phase1 length is measured by the number of phase1 goals encoded in the episode name and `episode_info.json`.

Buckets:

- `short_5_6g`: 5-6 phase1 goals
- `medium_7_9g`: 7-9 phase1 goals
- `long_10g_plus`: 10+ phase1 goals

## QA by Phase1 Goal Bucket

{_markdown_table(qa_bucket_rows, ["method", "phase1_goal_bucket", "num_items", "exact", "contains", "token_f1", "llm_match_score", "avg_memory_items"])}

## Navigation by Phase1 Goal Bucket

{_markdown_table(nav_bucket_rows, ["method", "phase1_goal_bucket", "num_items", "selection_made", "selection_success", "geodesic_success", "navigation_success", "target_visible_from_selected_frame_semantic", "avg_memory_items"])}

## QA by Exact Phase1 Goal Count

{_markdown_table(qa_count_rows, ["method", "num_phase1_goals", "num_items", "exact", "contains", "token_f1", "llm_match_score", "avg_memory_items"])}

## Navigation by Exact Phase1 Goal Count

{_markdown_table(nav_count_rows, ["method", "num_phase1_goals", "num_items", "selection_made", "selection_success", "geodesic_success", "navigation_success", "target_visible_from_selected_frame_semantic", "avg_memory_items"])}
"""
    (output_dir / "phase1_length_summary.md").write_text(text, encoding="utf-8")


def _write_dialogue_timing_report(
    output_dir: Path,
    qa_answer_rows: List[Dict[str, Any]],
    qa_retrieval_rows: List[Dict[str, Any]],
    nav_rows: List[Dict[str, Any]],
) -> None:
    text = f"""# Dialogue Timing Alignment Analysis

This analysis compares items whose relevant dialogue evidence was spoken when the referenced object was visible (`aligned`) versus cases where the dialogue turn refers to an object not currently visible at that observation moment (`mismatched`).

Turn-level heuristic:

- `aligned`: content object is visible in the current turn observation
- `mismatched`: temporal note indicates desynchronization, or the content object is not in `visible_object_ids`
- `mixed`: multiple matched turns with both aligned and mismatched cases
- `unmatched`: dialogue evidence exists but no matching turn was recovered from `dialogue_metadata.json`

## QA by Answer Dialogue Timing

{_markdown_table(qa_answer_rows, ["method", "answer_dialogue_timing_case", "num_items", "exact", "contains", "token_f1", "llm_match_score", "avg_memory_items"])}

## QA by Retrieval Dialogue Timing

{_markdown_table(qa_retrieval_rows, ["method", "retrieval_dialogue_timing_case", "num_items", "exact", "contains", "token_f1", "llm_match_score", "avg_memory_items"])}

## Navigation by Dialogue Timing

{_markdown_table(nav_rows, ["method", "dialogue_timing_case", "num_items", "selection_made", "selection_success", "geodesic_success", "navigation_success", "target_visible_from_selected_frame_semantic", "avg_memory_items"])}
"""
    (output_dir / "dialogue_timing_alignment_summary.md").write_text(text, encoding="utf-8")


def _dataset_stats(
    item_meta: Dict[Tuple[str, str], Dict[str, Any]],
    episode_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    qa_items = [v for v in item_meta.values() if v.get("task") == "qa"]
    nav_items = [v for v in item_meta.values() if v.get("task") == "navigation"]
    all_items = list(item_meta.values())
    for row in all_items:
        cue = row.get("retrieval_cue")
        row["cue_domain"] = _cue_domain_key(cue)
        row["cue_type"] = _cue_type_key(cue)
        row["cue_compositionality"] = _compositional_key(cue)

    ambiguity_counts = Counter(meta["ambiguity_bucket"] for meta in episode_meta.values())
    phase1_goal_bucket_counts = Counter(meta["phase1_goal_bucket"] for meta in episode_meta.values())
    phase1_goal_count_counts = Counter(str(meta["num_phase1_goals"]) for meta in episode_meta.values())
    max_same_counts = Counter(str(meta["max_same_category_count"]) for meta in episode_meta.values())
    dominant_categories = Counter(meta["dominant_category"] for meta in episode_meta.values())
    return {
        "num_episodes": len(episode_meta),
        "num_qa_items": len(qa_items),
        "num_navigation_items": len(nav_items),
        "qa_cue_domains": dict(Counter(row["cue_domain"] for row in qa_items)),
        "nav_cue_domains": dict(Counter(row["cue_domain"] for row in nav_items)),
        "qa_cue_types": dict(Counter(row["cue_type"] for row in qa_items)),
        "nav_cue_types": dict(Counter(row["cue_type"] for row in nav_items)),
        "qa_reasoning_difficulty": dict(Counter(row.get("reasoning_difficulty") or "unknown" for row in qa_items)),
        "nav_reasoning_difficulty": dict(Counter(row.get("reasoning_difficulty") or "unknown" for row in nav_items)),
        "qa_compositionality": dict(Counter(row["cue_compositionality"] for row in qa_items)),
        "nav_compositionality": dict(Counter(row["cue_compositionality"] for row in nav_items)),
        "qa_answer_domains": dict(Counter(row.get("answer_domain") or "unknown" for row in qa_items)),
        "episode_ambiguity_buckets": dict(ambiguity_counts),
        "episode_phase1_goal_buckets": dict(phase1_goal_bucket_counts),
        "episode_phase1_goal_counts": dict(phase1_goal_count_counts),
        "episode_max_same_category_counts": dict(max_same_counts),
        "dominant_phase1_categories_top20": dict(dominant_categories.most_common(20)),
    }


def _episode_ambiguity_rows(episode_meta: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for meta in sorted(episode_meta.values(), key=lambda x: x["episode"]):
        row = dict(meta)
        row["category_counts"] = json.dumps(row["category_counts"], ensure_ascii=False, sort_keys=True)
        rows.append(row)
    return rows


def _discover_result_dirs(results_parent: Path, glob_pattern: str) -> List[Path]:
    return sorted(
        p
        for p in results_parent.glob(glob_pattern)
        if p.is_dir() and ((p / "navchat_qa_results.json").is_file() or (p / "navchat_nav_results.json").is_file())
    )


def analyze(args: argparse.Namespace) -> None:
    benchmark_dir = Path(args.benchmark_dir)
    output_dir = Path(args.output_dir)
    item_meta, episode_meta = load_benchmark_metadata(benchmark_dir)

    results_dirs = [Path(p) for p in args.results_dirs]
    if not results_dirs:
        results_dirs = _discover_result_dirs(Path(args.results_parent), args.results_glob)
    if not results_dirs:
        raise SystemExit("No result directories found. Use --results_dirs or --results_parent/--results_glob.")

    qa_rows, nav_rows = _load_result_rows(results_dirs, item_meta, episode_meta)
    _augment_rows_for_grouping(qa_rows)
    _augment_rows_for_grouping(nav_rows)

    tables: Dict[str, List[Dict[str, Any]]] = {
        "episode_ambiguity_metadata": _episode_ambiguity_rows(episode_meta),
    }
    stats = _dataset_stats(item_meta, episode_meta)

    if qa_rows:
        tables.update(
            {
                "qa_overall_by_method": _summarize_by(qa_rows, ["method"], _qa_summary),
                "qa_by_cue_domain": _summarize_by(qa_rows, ["method", "cue_domain"], _qa_summary),
                "qa_by_retrieval_type": _summarize_by(qa_rows, ["method", "cue_type"], _qa_summary),
                "qa_by_answer_domain": _summarize_by(qa_rows, ["method", "answer_domain"], _qa_summary),
                "qa_by_reasoning_difficulty": _summarize_by(qa_rows, ["method", "reasoning_difficulty"], _qa_summary),
                "qa_by_compositionality": _summarize_by(qa_rows, ["method", "cue_compositionality"], _qa_summary),
                "qa_by_ambiguity": _summarize_by(qa_rows, ["method", "ambiguity_bucket"], _qa_summary),
                "qa_by_phase1_goal_bucket": _summarize_by(qa_rows, ["method", "phase1_goal_bucket"], _qa_summary),
                "qa_by_num_phase1_goals": _summarize_by(qa_rows, ["method", "num_phase1_goals"], _qa_summary),
                "qa_by_cue_domain_and_ambiguity": _summarize_by(
                    qa_rows, ["method", "cue_domain", "ambiguity_bucket"], _qa_summary
                ),
                "qa_by_dialogue_timing": _summarize_by(qa_rows, ["method", "dialogue_timing_case"], _qa_summary),
                "qa_by_retrieval_dialogue_timing": _summarize_by(
                    qa_rows, ["method", "retrieval_dialogue_timing_case"], _qa_summary
                ),
                "qa_by_answer_dialogue_timing": _summarize_by(
                    qa_rows, ["method", "answer_dialogue_timing_case"], _qa_summary
                ),
            }
        )

    if nav_rows:
        tables.update(
            {
                "nav_overall_by_method": _summarize_by(nav_rows, ["method"], _nav_summary),
                "nav_by_cue_domain": _summarize_by(nav_rows, ["method", "cue_domain"], _nav_summary),
                "nav_by_retrieval_type": _summarize_by(nav_rows, ["method", "cue_type"], _nav_summary),
                "nav_by_reasoning_difficulty": _summarize_by(nav_rows, ["method", "reasoning_difficulty"], _nav_summary),
                "nav_by_compositionality": _summarize_by(nav_rows, ["method", "cue_compositionality"], _nav_summary),
                "nav_by_ambiguity": _summarize_by(nav_rows, ["method", "ambiguity_bucket"], _nav_summary),
                "nav_by_phase1_goal_bucket": _summarize_by(nav_rows, ["method", "phase1_goal_bucket"], _nav_summary),
                "nav_by_num_phase1_goals": _summarize_by(nav_rows, ["method", "num_phase1_goals"], _nav_summary),
                "nav_by_cue_domain_and_ambiguity": _summarize_by(
                    nav_rows, ["method", "cue_domain", "ambiguity_bucket"], _nav_summary
                ),
                "nav_by_dialogue_timing": _summarize_by(
                    nav_rows, ["method", "dialogue_timing_case"], _nav_summary
                ),
                "nav_failure_taxonomy": _failure_taxonomy(nav_rows),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "dataset_stats.json", stats)
    _write_json(output_dir / "analysis_tables.json", tables)
    for name, rows in tables.items():
        _write_csv(output_dir / f"{name}.csv", rows)

    _write_phase1_length_report(
        output_dir,
        tables.get("qa_by_phase1_goal_bucket", []),
        tables.get("nav_by_phase1_goal_bucket", []),
        tables.get("qa_by_num_phase1_goals", []),
        tables.get("nav_by_num_phase1_goals", []),
    )
    _write_dialogue_timing_report(
        output_dir,
        tables.get("qa_by_answer_dialogue_timing", []),
        tables.get("qa_by_retrieval_dialogue_timing", []),
        tables.get("nav_by_dialogue_timing", []),
    )

    manifest = {
        "benchmark_dir": str(benchmark_dir),
        "results_dirs": [str(p) for p in results_dirs],
        "output_dir": str(output_dir),
        "num_qa_result_rows": len(qa_rows),
        "num_nav_result_rows": len(nav_rows),
        "tables": sorted(tables),
    }
    _write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark_dir",
        default="/path/to/benchmark",
        help="NavChat memory benchmark directory containing episode subdirectories.",
    )
    parser.add_argument(
        "--results_dirs",
        nargs="*",
        default=[],
        help="One or more result directories containing navchat_*_results.json.",
    )
    parser.add_argument(
        "--results_parent",
        default="3D-Mem/results_smoke",
        help="Parent directory used when --results_dirs is omitted.",
    )
    parser.add_argument(
        "--results_glob",
        default="exp_eval_navchat_memory*",
        help="Glob under --results_parent used when --results_dirs is omitted.",
    )
    parser.add_argument(
        "--output_dir",
        default="3D-Mem/results_analysis/navchat_memory",
        help="Directory for CSV/JSON analysis outputs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
