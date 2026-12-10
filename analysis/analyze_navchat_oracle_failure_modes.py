#!/usr/bin/env python3
"""Analyze oracle frame-pose failure modes and select figure examples."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from analyze_navchat_oracle_failures import (
    _cue_domains,
    _dialogue_turn_snippets_for_item,
    _evidence_presence,
    _first_line,
    _llm_score,
    _load_episode_bundle,
    _load_results,
    _nav_taxonomy,
    _normalize_text,
    _object_category,
    _oracle_memory_for_object,
    _plot_bar,
    _qa_success,
    _qa_taxonomy,
    _write_csv,
    _write_json,
    _write_text,
)


def _mean(values: List[float]) -> Optional[float]:
    return mean(values) if values else None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_dir", required=True, type=Path)
    parser.add_argument("--benchmark_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--qa_success_mode", default="llm_100", choices=["exact", "contains", "llm_75", "llm_100"])
    parser.add_argument("--nav_success_distance", type=float, default=1.0)
    parser.add_argument("--top_examples_per_group", type=int, default=8)
    return parser.parse_args()


def _is_unknown_prediction(prediction: Any) -> bool:
    first = _normalize_text(_first_line(prediction))
    return first in {"", "unknown", "dont know", "do not know", "not sure", "cannot determine"}


def _qa_failure_group(row: Dict[str, Any], taxonomy: str) -> str:
    if taxonomy == "wrong_fact_same_object":
        return "same_object_wrong_fact"
    if taxonomy == "memory_present_but_unanswered":
        return "unanswered_despite_memory"
    if taxonomy == "reasoning_or_extraction_failure":
        return "answer_extraction_or_composition_failure"
    if taxonomy == "schema_missing_info":
        return "schema_missing_info"
    return "other"


def _nav_failure_group(row: Dict[str, Any]) -> str:
    selection_made = bool(row.get("selection_made"))
    if not selection_made:
        return "instance_matching_failure"
    return "pose_proxy_failure"


def _qa_example_priority(row: Dict[str, Any]) -> tuple:
    llm = row.get("llm_match_score")
    llm = 101.0 if llm is None else float(llm)
    pred_len = len(str(row.get("prediction") or ""))
    return (llm, pred_len, str(row.get("episode")), str(row.get("spec_id")))


def _nav_instance_example_priority(row: Dict[str, Any]) -> tuple:
    visible = 1 if row.get("target_visible_from_selected_frame_semantic") else 0
    ratio = float(row.get("selected_frame_target_pixel_ratio") or 0.0)
    response_len = len(str(row.get("raw_model_response") or ""))
    return (-visible, -ratio, response_len, str(row.get("episode")), str(row.get("spec_id")))


def _nav_pose_example_priority(row: Dict[str, Any]) -> tuple:
    ratio = float(row.get("selected_frame_target_pixel_ratio") or 0.0)
    dist = float(row.get("geodesic_distance_to_target") or 0.0)
    return (-ratio, -dist, str(row.get("episode")), str(row.get("spec_id")))


def main() -> None:
    args = _parse_args()
    exp_dir = args.exp_dir
    benchmark_dir = args.benchmark_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    qa_rows = _load_results(exp_dir, "navchat_qa_results")
    nav_rows = _load_results(exp_dir, "navchat_nav_results")

    episodes = sorted({str(r.get("episode")) for r in qa_rows + nav_rows if r.get("episode")})
    bundle_cache = {ep: _load_episode_bundle(benchmark_dir, ep) for ep in episodes}

    qa_failures: List[Dict[str, Any]] = []
    nav_failures: List[Dict[str, Any]] = []

    for row in qa_rows:
        if _qa_success(row, args.qa_success_mode):
            continue
        episode = str(row.get("episode"))
        spec_id = str(row.get("spec_id"))
        bundle = bundle_cache[episode]
        item = (bundle.get("qa_items") or {}).get(spec_id, {})
        object_id = str(
            item.get("object_id_ref")
            or (item.get("target_metadata") or {}).get("object_id")
            or ""
        )
        object_row = (bundle.get("object_rows") or {}).get(object_id, {})
        oracle_memory = _oracle_memory_for_object(
            object_row,
            bundle.get("dialogue_data") or {},
            bundle.get("object_desc_map") or {},
        )
        presence = _evidence_presence(item, oracle_memory, row.get("expected_answer"))
        taxonomy = _qa_taxonomy(row, item, oracle_memory["memory_text"], presence)
        group = _qa_failure_group(row, taxonomy)
        qa_failures.append(
            {
                "episode": episode,
                "spec_id": spec_id,
                "question": row.get("question"),
                "expected_answer": row.get("expected_answer"),
                "prediction": row.get("prediction"),
                "raw_model_response": row.get("raw_model_response"),
                "llm_match_score": _llm_score(row),
                "answer_domain": row.get("answer_domain") or item.get("answer_domain"),
                "retrieval_domains": _cue_domains(row.get("retrieval_cue") or item.get("retrieval_cue")),
                "reasoning_difficulty": row.get("reasoning_difficulty"),
                "object_id": object_id,
                "object_category": _object_category(object_id),
                "failure_taxonomy": taxonomy,
                "failure_group": group,
                "prediction_is_unknown": _is_unknown_prediction(row.get("prediction")),
                "answer_evidence_present": presence.get("answer_evidence_present"),
                "retrieval_evidence_present": presence.get("retrieval_evidence_present"),
                "expected_answer_present": presence.get("expected_answer_present"),
                "oracle_memory_text": oracle_memory.get("memory_text"),
                "oracle_social_texts": " | ".join(oracle_memory.get("social_texts") or []),
                "oracle_dynamic_texts": " | ".join(oracle_memory.get("dynamic_texts") or []),
                "oracle_episodic_texts": " | ".join(oracle_memory.get("episodic_texts") or []),
                "dialogue_evidence_snippets": " || ".join(
                    _dialogue_turn_snippets_for_item(item, (bundle.get("dialogue_data") or {}).get("dialogue_turns") or [])
                ),
            }
        )

    for row in nav_rows:
        if bool(row.get("navigation_success")):
            continue
        episode = str(row.get("episode"))
        spec_id = str(row.get("spec_id"))
        bundle = bundle_cache[episode]
        item = (bundle.get("nav_items") or {}).get(spec_id, {})
        object_id = str(
            item.get("object_id")
            or (item.get("target_metadata") or {}).get("object_id")
            or row.get("target_object_id")
            or ""
        )
        object_row = (bundle.get("object_rows") or {}).get(object_id, {})
        oracle_memory = _oracle_memory_for_object(
            object_row,
            bundle.get("dialogue_data") or {},
            bundle.get("object_desc_map") or {},
        )
        presence = _evidence_presence(item, oracle_memory, None)
        taxonomy = _nav_taxonomy(
            row,
            item,
            oracle_memory["memory_text"],
            presence,
            args.nav_success_distance,
        )
        group = _nav_failure_group(row)
        nav_failures.append(
            {
                "episode": episode,
                "spec_id": spec_id,
                "instruction": row.get("instruction"),
                "raw_model_response": row.get("raw_model_response"),
                "failure_taxonomy": taxonomy,
                "failure_group": group,
                "selection_made": row.get("selection_made"),
                "selection_success": row.get("selection_success"),
                "navigation_success": row.get("navigation_success"),
                "geodesic_success": row.get("geodesic_success"),
                "retrieval_domains": _cue_domains(row.get("retrieval_cue") or item.get("retrieval_cue")),
                "reasoning_difficulty": row.get("reasoning_difficulty"),
                "object_id": object_id,
                "object_category": _object_category(object_id),
                "selected_frame_target_pixel_ratio": row.get("selected_frame_target_pixel_ratio"),
                "selected_frame_target_pixel_count": row.get("selected_frame_target_pixel_count"),
                "selected_distance_to_target": row.get("selected_distance_to_target"),
                "geodesic_distance_to_target": row.get("geodesic_distance_to_target"),
                "target_visible_from_selected_frame_semantic": row.get("target_visible_from_selected_frame_semantic"),
                "oracle_memory_text": oracle_memory.get("memory_text"),
                "dialogue_evidence_snippets": " || ".join(
                    _dialogue_turn_snippets_for_item(item, (bundle.get("dialogue_data") or {}).get("dialogue_turns") or [])
                ),
            }
        )

    qa_failure_groups = Counter(row["failure_group"] for row in qa_failures)
    nav_failure_groups = Counter(row["failure_group"] for row in nav_failures)

    qa_by_domain: Dict[str, Counter] = defaultdict(Counter)
    for row in qa_failures:
        qa_by_domain[str(row.get("answer_domain") or "unknown")][row["failure_group"]] += 1

    nav_by_domain: Dict[str, Counter] = defaultdict(Counter)
    for row in nav_failures:
        nav_by_domain[str(row.get("retrieval_domains") or "unknown")][row["failure_group"]] += 1

    selection_fail_rows = [r for r in nav_failures if r["failure_group"] == "instance_matching_failure"]
    pose_fail_rows = [r for r in nav_failures if r["failure_group"] == "pose_proxy_failure"]

    summary = {
        "exp_dir": str(exp_dir),
        "qa_total": len(qa_rows),
        "qa_failures": len(qa_failures),
        "qa_successes": len(qa_rows) - len(qa_failures),
        "qa_failure_groups": dict(qa_failure_groups.most_common()),
        "qa_failure_taxonomy": dict(Counter(r["failure_taxonomy"] for r in qa_failures).most_common()),
        "qa_failure_by_answer_domain": {
            k: dict(v.most_common()) for k, v in sorted(qa_by_domain.items())
        },
        "nav_total": len(nav_rows),
        "nav_failures": len(nav_failures),
        "nav_successes": len(nav_rows) - len(nav_failures),
        "nav_failure_groups": dict(nav_failure_groups.most_common()),
        "nav_failure_taxonomy": dict(Counter(r["failure_taxonomy"] for r in nav_failures).most_common()),
        "nav_failure_by_retrieval_domain": {
            k: dict(v.most_common()) for k, v in sorted(nav_by_domain.items())
        },
        "nav_selection_failure_mean_target_pixel_ratio": _mean(
            [float(r["selected_frame_target_pixel_ratio"]) for r in selection_fail_rows if r.get("selected_frame_target_pixel_ratio") is not None]
        ),
        "nav_pose_failure_mean_target_pixel_ratio": _mean(
            [float(r["selected_frame_target_pixel_ratio"]) for r in pose_fail_rows if r.get("selected_frame_target_pixel_ratio") is not None]
        ),
        "nav_pose_failure_mean_geodesic_distance": _mean(
            [float(r["geodesic_distance_to_target"]) for r in pose_fail_rows if r.get("geodesic_distance_to_target") is not None]
        ),
    }

    qa_examples_by_group: Dict[str, List[Dict[str, Any]]] = {}
    for group in ["same_object_wrong_fact", "unanswered_despite_memory", "answer_extraction_or_composition_failure"]:
        rows = [r for r in qa_failures if r["failure_group"] == group]
        rows.sort(key=_qa_example_priority)
        qa_examples_by_group[group] = rows[: args.top_examples_per_group]

    nav_examples_by_group: Dict[str, List[Dict[str, Any]]] = {}
    inst = [r for r in nav_failures if r["failure_group"] == "instance_matching_failure"]
    inst.sort(key=_nav_instance_example_priority)
    nav_examples_by_group["instance_matching_failure"] = inst[: args.top_examples_per_group]
    pose = [r for r in nav_failures if r["failure_group"] == "pose_proxy_failure"]
    pose.sort(key=_nav_pose_example_priority)
    nav_examples_by_group["pose_proxy_failure"] = pose[: args.top_examples_per_group]

    _write_json(output_dir / "summary.json", summary)
    _write_csv(output_dir / "qa_failures.csv", qa_failures)
    _write_csv(output_dir / "nav_failures.csv", nav_failures)
    _write_json(output_dir / "qa_example_candidates.json", qa_examples_by_group)
    _write_json(output_dir / "nav_example_candidates.json", nav_examples_by_group)

    plots_dir = output_dir / "plots"
    _plot_bar(plots_dir / "qa_failure_groups.png", "QA Oracle Failure Groups", dict(qa_failure_groups))
    _plot_bar(plots_dir / "nav_failure_groups.png", "Nav Oracle Failure Groups", dict(nav_failure_groups))

    report_lines = [
        "# Oracle Failure-Mode Analysis",
        "",
        f"- Experiment: `{exp_dir}`",
        f"- QA items: {len(qa_rows)} total, {len(qa_failures)} failures",
        f"- Nav items: {len(nav_rows)} total, {len(nav_failures)} failures",
        "",
        "## QA failure groups",
    ]
    for k, v in qa_failure_groups.items():
        report_lines.append(f"- {k}: {v}")
    report_lines.extend(["", "## Navigation failure groups"])
    for k, v in nav_failure_groups.items():
        report_lines.append(f"- {k}: {v}")
    report_lines.extend(["", "## Figure candidate groups"])
    for group, rows in qa_examples_by_group.items():
        report_lines.append(f"- QA / {group}: {len(rows)} candidates")
    for group, rows in nav_examples_by_group.items():
        report_lines.append(f"- Nav / {group}: {len(rows)} candidates")
    _write_text(output_dir / "report.md", "\n".join(report_lines) + "\n")


if __name__ == "__main__":
    main()
