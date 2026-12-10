#!/usr/bin/env python3
"""Analyze QA performance by cue type and dialogue verbalization."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Tuple


ROOT = Path("/path/to/workspace")
BENCHMARK_DIR = ROOT / "/path/to/benchmark"
RESULTS_DIR = ROOT / "3D-Mem/results_smoke"
VERB_CSV = (
    ROOT
    / "3D-Mem/results_analysis/navchat_memory_suite_keyframe_delayed_dynamic/qa_verbalization_full/qa_full_verbalization_features.csv"
)
OUT_DIR = (
    ROOT
    / "3D-Mem/results_analysis/navchat_memory_suite_keyframe_delayed_dynamic/cue_type_verbalized_full"
)

METHODS = [
    "dialogue",
    "frames",
    "frames_dialogue",
    "conceptgraph",
    "conceptgraph_no_dialogue",
    "3dmem",
    "3dmem_no_dialogue",
]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_bool(value: str) -> str:
    value = str(value or "").strip()
    if value in {"True", "False", "None"}:
        return value
    return "None"


def _qa_metrics(rows: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    rows = list(rows)
    token_f1 = []
    exact = []
    contains = []
    llm = []
    for row in rows:
        match = row.get("match") or {}
        if isinstance(match.get("token_f1"), (int, float)):
            token_f1.append(float(match["token_f1"]))
        if isinstance(match.get("exact"), bool):
            exact.append(1.0 if match["exact"] else 0.0)
        if isinstance(match.get("contains"), bool):
            contains.append(1.0 if match["contains"] else 0.0)
        llm_match = row.get("llm_match") or {}
        if isinstance(llm_match.get("score_0_100"), (int, float)):
            llm.append(float(llm_match["score_0_100"]))
    return {
        "num_items": len(rows),
        "token_f1": mean(token_f1) if token_f1 else float("nan"),
        "exact": mean(exact) if exact else float("nan"),
        "contains": mean(contains) if contains else float("nan"),
        "llm_match_score": mean(llm) if llm else float("nan"),
    }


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
        writer.writerows(rows)


def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:.1f}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    verbalized = {}
    for row in csv.DictReader(VERB_CSV.open(encoding="utf-8")):
        verbalized[(row["episode"], row["spec_id"])] = {
            "answer_evidence_verbalized": _normalize_bool(row.get("answer_evidence_verbalized", "")),
            "retrieval_evidence_verbalized": _normalize_bool(row.get("retrieval_evidence_verbalized", "")),
        }

    benchmark_meta = {}
    for ep_dir in sorted(BENCHMARK_DIR.iterdir()):
        qa_path = ep_dir / "qa.json"
        if not qa_path.is_file():
            continue
        data = _load_json(qa_path)
        for item in data.get("qa", []):
            key = (ep_dir.name, str(item.get("spec_id")))
            benchmark_meta[key] = {
                "retrieval_type": "+".join(sorted((item.get("retrieval_cue") or {}).get("types") or [])) or "unknown",
                "answer_type": str(item.get("answer_cue_type") or item.get("answer_type") or "unknown"),
            }

    retrieval_rows: List[Dict[str, Any]] = []
    answer_rows: List[Dict[str, Any]] = []
    combo_rows: List[Dict[str, Any]] = []
    coverage_rows: List[Dict[str, Any]] = []

    for method in METHODS:
        qa_path = RESULTS_DIR / f"exp_eval_navchat_memory_suite_{method}" / "navchat_qa_results.json"
        if not qa_path.is_file():
            continue
        data = _load_json(qa_path)
        enriched = []
        for row in data:
            key = (str(row.get("episode")), str(row.get("spec_id")))
            if key not in benchmark_meta or key not in verbalized:
                continue
            merged = dict(row)
            merged.update(benchmark_meta[key])
            merged.update(verbalized[key])
            enriched.append(merged)

        coverage_rows.append(
            {
                "method": method,
                "qa_num_items": len(enriched),
                "qa_coverage_pct": round(100.0 * len(enriched) / 11338.0, 1),
            }
        )

        retrieval_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        answer_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        combo_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)

        for row in enriched:
            retrieval_groups[(row["retrieval_type"], row["retrieval_evidence_verbalized"])].append(row)
            answer_groups[(row["answer_type"], row["answer_evidence_verbalized"])].append(row)
            combo_groups[
                (
                    row["retrieval_type"],
                    row["answer_type"],
                    row["answer_evidence_verbalized"],
                )
            ].append(row)

        for (cue_type, verbalized_label), rows in sorted(
            retrieval_groups.items(), key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1])
        ):
            metrics = _qa_metrics(rows)
            retrieval_rows.append(
                {
                    "method": method,
                    "retrieval_type": cue_type,
                    "retrieval_evidence_verbalized": verbalized_label,
                    **metrics,
                }
            )

        for (cue_type, verbalized_label), rows in sorted(
            answer_groups.items(), key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1])
        ):
            metrics = _qa_metrics(rows)
            answer_rows.append(
                {
                    "method": method,
                    "answer_type": cue_type,
                    "answer_evidence_verbalized": verbalized_label,
                    **metrics,
                }
            )

        for (retrieval_type, answer_type, verbalized_label), rows in sorted(
            combo_groups.items(), key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1], kv[0][2])
        ):
            metrics = _qa_metrics(rows)
            combo_rows.append(
                {
                    "method": method,
                    "retrieval_type": retrieval_type,
                    "answer_type": answer_type,
                    "answer_evidence_verbalized": verbalized_label,
                    **metrics,
                }
            )

    _write_csv(OUT_DIR / "qa_by_retrieval_type_and_verbalized.csv", retrieval_rows)
    _write_csv(OUT_DIR / "qa_by_answer_type_and_verbalized.csv", answer_rows)
    _write_csv(OUT_DIR / "qa_by_retrieval_answer_type_and_answer_verbalized.csv", combo_rows)
    _write_csv(OUT_DIR / "qa_method_coverage.csv", coverage_rows)

    top_retrieval = [r for r in retrieval_rows if r["num_items"] >= 100 and r["method"] in {"dialogue", "frames", "frames_dialogue", "conceptgraph", "3dmem"}]
    top_answer = [r for r in answer_rows if r["num_items"] >= 100 and r["method"] in {"dialogue", "frames", "frames_dialogue", "conceptgraph", "3dmem"}]
    top_combo = [r for r in combo_rows if r["num_items"] >= 80 and r["method"] in {"dialogue", "frames", "frames_dialogue", "conceptgraph", "3dmem"}]

    md: List[str] = []
    md.append("# Cue Type x Verbalized Analysis\n")
    md.append("Coverage note:\n")
    md.append("| method | qa_num_items | qa_coverage_pct |")
    md.append("| --- | ---: | ---: |")
    for row in coverage_rows:
        md.append(f"| {row['method']} | {row['qa_num_items']} | {row['qa_coverage_pct']:.1f}% |")

    md.append("\n## Retrieval Type x Retrieval Verbalized\n")
    md.append("| method | retrieval_type | retrieval_verbalized | num_items | llm_match | token_f1 |")
    md.append("| --- | --- | --- | ---: | ---: | ---: |")
    for row in sorted(top_retrieval, key=lambda r: (r["retrieval_type"], r["method"], r["retrieval_evidence_verbalized"])):
        md.append(
            f"| {row['method']} | {row['retrieval_type']} | {row['retrieval_evidence_verbalized']} | "
            f"{row['num_items']} | {_fmt_pct(row['llm_match_score'] / 100.0)} | {_fmt_pct(row['token_f1'])} |"
        )

    md.append("\n## Answer Type x Answer Verbalized\n")
    md.append("| method | answer_type | answer_verbalized | num_items | llm_match | token_f1 |")
    md.append("| --- | --- | --- | ---: | ---: | ---: |")
    for row in sorted(top_answer, key=lambda r: (r["answer_type"], r["method"], r["answer_evidence_verbalized"])):
        md.append(
            f"| {row['method']} | {row['answer_type']} | {row['answer_evidence_verbalized']} | "
            f"{row['num_items']} | {_fmt_pct(row['llm_match_score'] / 100.0)} | {_fmt_pct(row['token_f1'])} |"
        )

    md.append("\n## Retrieval Type x Answer Type x Answer Verbalized\n")
    md.append("| method | retrieval_type | answer_type | answer_verbalized | num_items | llm_match | token_f1 |")
    md.append("| --- | --- | --- | --- | ---: | ---: | ---: |")
    for row in sorted(top_combo, key=lambda r: (r["retrieval_type"], r["answer_type"], r["method"], r["answer_evidence_verbalized"])):
        md.append(
            f"| {row['method']} | {row['retrieval_type']} | {row['answer_type']} | {row['answer_evidence_verbalized']} | "
            f"{row['num_items']} | {_fmt_pct(row['llm_match_score'] / 100.0)} | {_fmt_pct(row['token_f1'])} |"
        )

    (OUT_DIR / "cue_type_verbalized_summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
