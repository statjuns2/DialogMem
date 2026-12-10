#!/usr/bin/env python3
"""Focused analyses for oracle/upper-bound studies.

Produces three analyses:
1. baseline fail -> upper bound success transfer sets
2. upper bound failure breakdown
3. cue/domain-wise gain of upper bound over baseline

Baseline inputs are optional. Without them, the script still writes the upper
bound failure breakdown.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Tuple

from analyze_navchat_oracle_failures import (
    _cfg_bool,
    _compare_label,
    _cue_domains,
    _load_episode_bundle,
    _load_results,
    _mean_num,
    _object_category,
    _oracle_memory_for_object,
    _plot_bar,
    _plot_grouped_bar,
    _qa_success,
    _qa_taxonomy,
    _nav_taxonomy,
    _evidence_presence,
    _write_csv,
    _write_json,
    _write_text,
)


def _parse_baseline_arg(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("baseline must be LABEL=PATH")
    label, path = value.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("baseline label is empty")
    return label, Path(path).expanduser()


def _bucket_rows(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key) or "unknown")].append(row)
    return out


def _rate(rows: Iterable[Dict[str, Any]], key: str) -> Optional[float]:
    vals = []
    for row in rows:
        value = _cfg_bool(row.get(key))
        if value is not None:
            vals.append(1.0 if value else 0.0)
    return mean(vals) if vals else None


def _analysis_oracle_failures(
    oracle_qa_rows: List[Dict[str, Any]],
    oracle_nav_rows: List[Dict[str, Any]],
    benchmark_dir: Path,
    qa_success_mode: str,
    nav_success_distance: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    episodes = sorted(
        {
            str(row.get("episode"))
            for row in oracle_qa_rows + oracle_nav_rows
            if row.get("episode")
        }
    )
    episode_cache = {episode: _load_episode_bundle(benchmark_dir, episode) for episode in episodes}

    qa_failures: List[Dict[str, Any]] = []
    nav_failures: List[Dict[str, Any]] = []

    for row in oracle_qa_rows:
        success = _qa_success(row, qa_success_mode)
        if success:
            continue
        episode = str(row.get("episode"))
        spec_id = str(row.get("spec_id"))
        bundle = episode_cache.get(episode, {})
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
        qa_failures.append(
            {
                "episode": episode,
                "spec_id": spec_id,
                "failure_taxonomy": _qa_taxonomy(row, item, oracle_memory["memory_text"], presence),
                "answer_domain": row.get("answer_domain") or item.get("answer_domain"),
                "retrieval_domains": _cue_domains(row.get("retrieval_cue") or item.get("retrieval_cue")),
                "reasoning_difficulty": row.get("reasoning_difficulty"),
                "object_category": _object_category(object_id),
            }
        )

    for row in oracle_nav_rows:
        success = _cfg_bool(row.get("navigation_success")) is True
        if success:
            continue
        episode = str(row.get("episode"))
        spec_id = str(row.get("spec_id"))
        bundle = episode_cache.get(episode, {})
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
        nav_failures.append(
            {
                "episode": episode,
                "spec_id": spec_id,
                "failure_taxonomy": _nav_taxonomy(row, item, oracle_memory["memory_text"], presence, nav_success_distance),
                "retrieval_domains": _cue_domains(row.get("retrieval_cue") or item.get("retrieval_cue")),
                "reasoning_difficulty": row.get("reasoning_difficulty"),
                "object_category": _object_category(object_id),
                "selection_success": _cfg_bool(row.get("selection_success")),
                "geodesic_success": _cfg_bool(row.get("geodesic_success")),
                "selected_distance_to_target": row.get("selected_distance_to_target"),
                "geodesic_distance_to_target": row.get("geodesic_distance_to_target"),
            }
        )

    summary = {
        "qa_failures": len(qa_failures),
        "nav_failures": len(nav_failures),
        "qa_failure_taxonomy": dict(Counter(row["failure_taxonomy"] for row in qa_failures).most_common()),
        "nav_failure_taxonomy": dict(Counter(row["failure_taxonomy"] for row in nav_failures).most_common()),
        "qa_failure_answer_domains": dict(Counter(str(row.get("answer_domain") or "unknown") for row in qa_failures).most_common()),
        "qa_failure_retrieval_domains": dict(Counter(row["retrieval_domains"] for row in qa_failures).most_common()),
        "nav_failure_retrieval_domains": dict(Counter(row["retrieval_domains"] for row in nav_failures).most_common()),
        "nav_failure_selected_distance_mean": _mean_num(nav_failures, "selected_distance_to_target"),
        "nav_failure_geodesic_distance_mean": _mean_num(nav_failures, "geodesic_distance_to_target"),
    }
    return qa_failures, nav_failures, summary


def _analysis_transfer_and_gain(
    label: str,
    oracle_rows: List[Dict[str, Any]],
    baseline_rows: List[Dict[str, Any]],
    task: str,
    qa_success_mode: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    baseline_map = {(str(r.get("episode")), str(r.get("spec_id"))): r for r in baseline_rows}
    transfer_rows: List[Dict[str, Any]] = []
    compare_rows: List[Dict[str, Any]] = []

    for oracle_row in oracle_rows:
        key = (str(oracle_row.get("episode")), str(oracle_row.get("spec_id")))
        baseline_row = baseline_map.get(key)
        if task == "qa":
            oracle_success = _qa_success(oracle_row, qa_success_mode)
        else:
            oracle_success = _cfg_bool(oracle_row.get("navigation_success")) is True
        compare_label = _compare_label(oracle_success, baseline_row, task, qa_success_mode)
        merged = {
            "baseline": label,
            "task": task,
            "episode": key[0],
            "spec_id": key[1],
            "compare_label": compare_label,
            "reasoning_difficulty": oracle_row.get("reasoning_difficulty"),
            "retrieval_domains": _cue_domains(oracle_row.get("retrieval_cue")),
        }
        if task == "qa":
            merged["answer_domain"] = oracle_row.get("answer_domain")
            merged["oracle_success"] = oracle_success
            merged["baseline_success"] = None if baseline_row is None else _qa_success(baseline_row, qa_success_mode)
        else:
            merged["oracle_success"] = oracle_success
            merged["baseline_success"] = None if baseline_row is None else (_cfg_bool(baseline_row.get("navigation_success")) is True)
            merged["oracle_selection_success"] = _cfg_bool(oracle_row.get("selection_success"))
            merged["oracle_geodesic_success"] = _cfg_bool(oracle_row.get("geodesic_success"))
        compare_rows.append(merged)
        if compare_label == "oracle_only_success":
            transfer_rows.append(merged)
    return transfer_rows, compare_rows


def _gain_table(
    label: str,
    oracle_rows: List[Dict[str, Any]],
    baseline_rows: List[Dict[str, Any]],
    task: str,
    qa_success_mode: str,
    bucket_key: str,
) -> List[Dict[str, Any]]:
    baseline_map = {(str(r.get("episode")), str(r.get("spec_id"))): r for r in baseline_rows}
    grouped: Dict[str, List[Tuple[bool, Optional[bool]]]] = defaultdict(list)
    for oracle_row in oracle_rows:
        key = (str(oracle_row.get("episode")), str(oracle_row.get("spec_id")))
        bucket = str(oracle_row.get(bucket_key) or "unknown")
        baseline_row = baseline_map.get(key)
        if task == "qa":
            oracle_success = _qa_success(oracle_row, qa_success_mode)
            baseline_success = None if baseline_row is None else _qa_success(baseline_row, qa_success_mode)
        else:
            oracle_success = _cfg_bool(oracle_row.get("navigation_success")) is True
            baseline_success = None if baseline_row is None else (_cfg_bool(baseline_row.get("navigation_success")) is True)
        grouped[bucket].append((oracle_success, baseline_success))

    rows: List[Dict[str, Any]] = []
    for bucket, vals in sorted(grouped.items()):
        paired = [(o, b) for (o, b) in vals if b is not None]
        if not paired:
            continue
        oracle_rate = mean(1.0 if o else 0.0 for o, _ in paired)
        baseline_rate = mean(1.0 if b else 0.0 for _, b in paired)
        rows.append(
            {
                "baseline": label,
                "task": task,
                "bucket_key": bucket_key,
                "bucket": bucket,
                "num_items": len(paired),
                "baseline_success_rate": round(baseline_rate, 6),
                "oracle_success_rate": round(oracle_rate, 6),
                "gain": round(oracle_rate - baseline_rate, 6),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle_result_dir", type=Path, required=True)
    parser.add_argument("--benchmark_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        type=_parse_baseline_arg,
        help="Repeatable. Format LABEL=/abs/path/to/result_dir",
    )
    parser.add_argument(
        "--qa_success_mode",
        choices=["llm_100", "llm_75", "contains", "exact"],
        default="llm_100",
    )
    parser.add_argument("--nav_success_distance", type=float, default=1.5)
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    oracle_qa_rows = _load_results(args.oracle_result_dir, "navchat_qa_results")
    oracle_nav_rows = _load_results(args.oracle_result_dir, "navchat_nav_results")

    qa_failures, nav_failures, failure_summary = _analysis_oracle_failures(
        oracle_qa_rows=oracle_qa_rows,
        oracle_nav_rows=oracle_nav_rows,
        benchmark_dir=args.benchmark_dir,
        qa_success_mode=args.qa_success_mode,
        nav_success_distance=args.nav_success_distance,
    )
    _write_csv(output_dir / "upper_bound_failures_qa.csv", qa_failures)
    _write_csv(output_dir / "upper_bound_failures_nav.csv", nav_failures)

    all_transfer_rows: List[Dict[str, Any]] = []
    all_compare_rows: List[Dict[str, Any]] = []
    all_gain_rows: List[Dict[str, Any]] = []

    for label, baseline_dir in args.baseline:
        baseline_qa_rows = _load_results(baseline_dir, "navchat_qa_results")
        baseline_nav_rows = _load_results(baseline_dir, "navchat_nav_results")

        transfer_qa, compare_qa = _analysis_transfer_and_gain(
            label, oracle_qa_rows, baseline_qa_rows, "qa", args.qa_success_mode
        )
        transfer_nav, compare_nav = _analysis_transfer_and_gain(
            label, oracle_nav_rows, baseline_nav_rows, "navigation", args.qa_success_mode
        )
        all_transfer_rows.extend(transfer_qa)
        all_transfer_rows.extend(transfer_nav)
        all_compare_rows.extend(compare_qa)
        all_compare_rows.extend(compare_nav)

        all_gain_rows.extend(
            _gain_table(label, oracle_qa_rows, baseline_qa_rows, "qa", args.qa_success_mode, "answer_domain")
        )
        all_gain_rows.extend(
            _gain_table(label, oracle_qa_rows, baseline_qa_rows, "qa", args.qa_success_mode, "retrieval_domains")
        )
        all_gain_rows.extend(
            _gain_table(label, oracle_nav_rows, baseline_nav_rows, "navigation", args.qa_success_mode, "retrieval_domains")
        )

    _write_csv(output_dir / "transfer_baseline_fail_to_upper_success.csv", all_transfer_rows)
    _write_csv(output_dir / "oracle_vs_baseline_compare.csv", all_compare_rows)
    _write_csv(output_dir / "gain_by_domain.csv", all_gain_rows)

    summary = {
        "oracle_result_dir": str(args.oracle_result_dir),
        "benchmark_dir": str(args.benchmark_dir),
        "qa_success_mode": args.qa_success_mode,
        "nav_success_distance": args.nav_success_distance,
        "num_oracle_qa_items": len(oracle_qa_rows),
        "num_oracle_nav_items": len(oracle_nav_rows),
        "failure_breakdown": failure_summary,
        "baselines": [],
    }

    for label, baseline_dir in args.baseline:
        rows = [r for r in all_compare_rows if r.get("baseline") == label]
        transfer = [r for r in all_transfer_rows if r.get("baseline") == label]
        gain = [r for r in all_gain_rows if r.get("baseline") == label]
        summary["baselines"].append(
            {
                "label": label,
                "result_dir": str(baseline_dir),
                "transfer_counts": dict(
                    Counter((r["task"] for r in transfer)).most_common()
                ),
                "compare_counts": dict(
                    Counter((f"{r['task']}:{r['compare_label']}" for r in rows)).most_common()
                ),
                "num_gain_rows": len(gain),
            }
        )

    _write_json(output_dir / "summary.json", summary)

    _plot_bar(
        output_dir / "plots" / "upper_bound_fail_qa_taxonomy.png",
        "Upper Bound QA Failure Breakdown",
        failure_summary["qa_failure_taxonomy"],
    )
    _plot_bar(
        output_dir / "plots" / "upper_bound_fail_nav_taxonomy.png",
        "Upper Bound Navigation Failure Breakdown",
        failure_summary["nav_failure_taxonomy"],
    )

    if args.baseline:
        transfer_counts = defaultdict(lambda: {"qa": 0, "navigation": 0})
        for row in all_transfer_rows:
            transfer_counts[str(row["baseline"])][str(row["task"])] += 1
        _plot_grouped_bar(
            output_dir / "plots" / "transfer_counts.png",
            "Baseline Fail -> Upper Bound Success",
            transfer_counts,
        )

        gain_counter = defaultdict(dict)
        for label, _ in args.baseline:
            label_rows = [r for r in all_gain_rows if r["baseline"] == label and r["bucket_key"] == "retrieval_domains" and r["task"] == "navigation"]
            if not label_rows:
                continue
            top = sorted(label_rows, key=lambda r: r["gain"], reverse=True)[:6]
            gain_counter[label] = {str(r["bucket"]): int(round(float(r["gain"]) * 100)) for r in top}
        if gain_counter:
            _plot_grouped_bar(
                output_dir / "plots" / "nav_gain_top_domains.png",
                "Navigation Gain by Retrieval Domain (top gains, % points)",
                gain_counter,
            )

    lines = []
    lines.append("# Upper Bound Study\n")
    lines.append("## 1. Baseline Fail -> Upper Bound Success")
    if args.baseline:
        for baseline in summary["baselines"]:
            lines.append(f"- {baseline['label']}: {baseline['transfer_counts']}")
    else:
        lines.append("- no baselines provided")
    lines.append("")
    lines.append("## 2. Upper Bound Failure Breakdown")
    lines.append(f"- QA: {failure_summary['qa_failure_taxonomy']}")
    lines.append(f"- Nav: {failure_summary['nav_failure_taxonomy']}")
    lines.append("")
    lines.append("## 3. Gain by Domain")
    if all_gain_rows:
        for label, _ in args.baseline:
            top = [r for r in all_gain_rows if r["baseline"] == label]
            top = sorted(top, key=lambda r: (r["task"], -float(r["gain"])))[:12]
            lines.append(f"### {label}")
            for row in top:
                lines.append(
                    f"- {row['task']} / {row['bucket_key']} / {row['bucket']}: gain={row['gain']:.3f} ({row['num_items']} items)"
                )
    else:
        lines.append("- no baselines provided")
    _write_text(output_dir / "report.md", "\n".join(lines) + "\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
