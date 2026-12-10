#!/usr/bin/env python3
"""Merge shard-wise NavChat memory evaluation outputs.

This script merges shard result files written by `run_navchat_memory_evaluation.py`
back into canonical non-sharded files inside the same output directory.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _as_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes"}:
            return True
        if v in {"false", "0", "no"}:
            return False
    return None


def _mean(values: Iterable[float]) -> Optional[float]:
    vals = [float(v) for v in values]
    if not vals:
        return None
    return sum(vals) / len(vals)


def summarize_results(results: List[Dict[str, Any]], task: str) -> Dict[str, Any]:
    memory_backends = sorted({r.get("memory_backend") for r in results if r.get("memory_backend")})
    if task == "qa":
        n = len(results)
        llm_scores = [
            r["llm_match"]["score_0_100"]
            for r in results
            if r.get("llm_match") and r["llm_match"].get("score_0_100") is not None
        ]
        exact = _mean(1.0 if r.get("match", {}).get("exact") else 0.0 for r in results) if n else 0.0
        contains = _mean(1.0 if r.get("match", {}).get("contains") else 0.0 for r in results) if n else 0.0
        token_f1 = _mean(float(r.get("match", {}).get("token_f1") or 0.0) for r in results) if n else 0.0
        return {
            "num_items": n,
            "exact": exact if exact is not None else 0.0,
            "contains": contains if contains is not None else 0.0,
            "token_f1": token_f1 if token_f1 is not None else 0.0,
            "llm_match_score": _mean(llm_scores),
            "num_llm_match_scored": len(llm_scores),
            "memory_backends": memory_backends,
        }

    n = len(results)
    nav_success = _mean(1.0 if _as_bool(r.get("navigation_success")) else 0.0 for r in results) if n else 0.0
    sel_success = _mean(1.0 if _as_bool(r.get("selection_success")) else 0.0 for r in results) if n else 0.0
    geodesic_values = [
        1.0 if _as_bool(r.get("geodesic_success")) else 0.0
        for r in results
        if _as_bool(r.get("geodesic_success")) is not None
    ]
    rollout_values = [
        1.0 if _as_bool(r.get("rollout_success")) else 0.0
        for r in results
        if _as_bool(r.get("rollout_success")) is not None
    ]
    return {
        "num_items": n,
        "navigation_success": nav_success if nav_success is not None else 0.0,
        "selection_success": sel_success if sel_success is not None else 0.0,
        "geodesic_success": _mean(geodesic_values),
        "rollout_success": _mean(rollout_values),
        "memory_backends": memory_backends,
    }


def _spec_sort_key(spec_id: Any) -> Tuple[int, str]:
    text = str(spec_id or "")
    match = re.search(r"_(\d+)$", text)
    if match:
        return int(match.group(1)), text
    return 10**9, text


def _result_sort_key(row: Dict[str, Any]) -> Tuple[str, int, str]:
    return str(row.get("episode") or ""), *_spec_sort_key(row.get("spec_id"))


def _dedup_results(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
    duplicates: List[Tuple[str, str]] = []
    for row in rows:
        key = (str(row.get("episode") or ""), str(row.get("spec_id") or ""))
        if key in merged:
            duplicates.append(key)
        merged[key] = row
    out = sorted(merged.values(), key=_result_sort_key)
    return out, duplicates


def _manifest_sort_key(row: Dict[str, Any]) -> Tuple[str, int, str]:
    return str(row.get("episode") or ""), *_spec_sort_key(row.get("spec_id"))


def _merge_manifest_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for row in sorted(rows, key=_manifest_sort_key):
        key = (str(row.get("episode") or ""), str(row.get("spec_id") or ""))
        if key in seen:
            continue
        seen.add(key)
        out.append({"episode": key[0], "spec_id": key[1]})
    return out


def _glob_shard_files(output_dir: Path, stem: str) -> List[Path]:
    return sorted(output_dir.glob(f"{stem}_shard_*.json"))


def merge_output_dir(output_dir: Path, overwrite: bool = False) -> Dict[str, Any]:
    qa_files = _glob_shard_files(output_dir, "navchat_qa_results")
    nav_files = _glob_shard_files(output_dir, "navchat_nav_results")
    summary_files = _glob_shard_files(output_dir, "navchat_summary")
    manifest_files = _glob_shard_files(output_dir, "navchat_resolved_manifest")

    qa_rows: List[Dict[str, Any]] = []
    nav_rows: List[Dict[str, Any]] = []
    for path in qa_files:
        data = _load_json(path)
        if isinstance(data, list):
            qa_rows.extend(x for x in data if isinstance(x, dict))
    for path in nav_files:
        data = _load_json(path)
        if isinstance(data, list):
            nav_rows.extend(x for x in data if isinstance(x, dict))

    merged_qa, dup_qa = _dedup_results(qa_rows)
    merged_nav, dup_nav = _dedup_results(nav_rows)

    merged_manifest = {"qa": [], "nav": []}
    qa_manifest_rows: List[Dict[str, Any]] = []
    nav_manifest_rows: List[Dict[str, Any]] = []
    for path in manifest_files:
        data = _load_json(path)
        if not isinstance(data, dict):
            continue
        qa_manifest_rows.extend(x for x in (data.get("qa") or []) if isinstance(x, dict))
        nav_manifest_rows.extend(x for x in (data.get("nav") or []) if isinstance(x, dict))
    merged_manifest["qa"] = _merge_manifest_rows(qa_manifest_rows)
    merged_manifest["nav"] = _merge_manifest_rows(nav_manifest_rows)

    merged_summary: Dict[str, Any] = {}
    if merged_qa:
        merged_summary["qa"] = summarize_results(merged_qa, "qa")
    if merged_nav:
        merged_summary["navigation"] = summarize_results(merged_nav, "nav")
    merged_summary["merge"] = {
        "qa_shard_files": [p.name for p in qa_files],
        "nav_shard_files": [p.name for p in nav_files],
        "summary_shard_files": [p.name for p in summary_files],
        "manifest_shard_files": [p.name for p in manifest_files],
        "num_duplicate_qa_keys": len(dup_qa),
        "num_duplicate_nav_keys": len(dup_nav),
    }

    qa_out = output_dir / "navchat_qa_results.json"
    nav_out = output_dir / "navchat_nav_results.json"
    summary_out = output_dir / "navchat_summary.json"
    manifest_out = output_dir / "navchat_resolved_manifest.json"

    if not overwrite:
        for path, rows in (
            (qa_out, merged_qa),
            (nav_out, merged_nav),
            (summary_out, merged_summary),
            (manifest_out, merged_manifest),
        ):
            if path.exists():
                raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")

    if merged_qa:
        _write_json(qa_out, merged_qa)
    if merged_nav:
        _write_json(nav_out, merged_nav)
    _write_json(summary_out, merged_summary)
    _write_json(manifest_out, merged_manifest)

    return {
        "qa_items": len(merged_qa),
        "nav_items": len(merged_nav),
        "qa_duplicates": len(dup_qa),
        "nav_duplicates": len(dup_nav),
        "qa_shards": len(qa_files),
        "nav_shards": len(nav_files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        epilog=(
            "Examples:\n"
            "  python tools/merge_navchat_memory_shards.py \\\n"
            "    --output_dir results_smoke/exp_eval_navchat_memory_suite_object_memory_simple\n\n"
            "  python tools/merge_navchat_memory_shards.py \\\n"
            "    --output_dir results_smoke/exp_eval_navchat_memory_suite_3dmem \\\n"
            "    --overwrite"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--output_dir", required=True, help="Experiment output directory containing shard JSON files.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite canonical merged files if they already exist.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    summary = merge_output_dir(output_dir, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
