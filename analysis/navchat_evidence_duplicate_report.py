#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def normalize_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_evidence_item(ev: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    return (
        str(ev.get("source_file") or ""),
        str(ev.get("source_section") or ""),
        str(ev.get("object_id") or ""),
        str(ev.get("fact_type") or ""),
        normalize_text(ev.get("evidence_text") or ""),
    )


def normalize_evidence_set(evidence: Iterable[Dict[str, Any]]) -> Tuple[Tuple[str, str, str, str, str], ...]:
    return tuple(sorted(normalize_evidence_item(ev) for ev in (evidence or [])))


def iter_episode_dirs(root: Path) -> Iterable[Path]:
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "qa.json").exists() and (path / "navigation_instructions.json").exists():
            yield path


def collect_nav_duplicates(root: Path) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for ep_dir in iter_episode_dirs(root):
        nav_data = json.loads((ep_dir / "navigation_instructions.json").read_text(encoding="utf-8"))
        items = nav_data["instructions"]
        for item in items:
            key = (
                ep_dir.name,
                str(item.get("object_id") or ""),
                str(item.get("goal_id") or ""),
                normalize_evidence_set(item.get("evidence") or []),
            )
            groups[key].append(
                {
                    "episode": ep_dir.name,
                    "spec_id": item.get("spec_id"),
                    "instruction_en": item.get("instruction_en"),
                    "cue_summary": item.get("cue_summary"),
                    "reason": item.get("reason"),
                    "retrieval_cue": item.get("retrieval_cue"),
                    "object_id": item.get("object_id"),
                    "goal_id": item.get("goal_id"),
                    "evidence": item.get("evidence") or [],
                }
            )
    return groups


def collect_qa_duplicates(root: Path) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for ep_dir in iter_episode_dirs(root):
        qa_data = json.loads((ep_dir / "qa.json").read_text(encoding="utf-8"))
        items = qa_data["qa"]
        for item in items:
            key = (
                ep_dir.name,
                str(item.get("object_id_ref") or ""),
                str(item.get("goal_id_ref") or ""),
                normalize_evidence_set(item.get("retrieval_evidence") or []),
                normalize_evidence_set(item.get("answer_evidence") or []),
            )
            groups[key].append(
                {
                    "episode": ep_dir.name,
                    "spec_id": item.get("spec_id"),
                    "question": item.get("question"),
                    "expected_answer": item.get("expected_answer"),
                    "cue_summary": item.get("cue_summary"),
                    "reason": item.get("reason"),
                    "retrieval_cue": item.get("retrieval_cue"),
                    "object_id_ref": item.get("object_id_ref"),
                    "goal_id_ref": item.get("goal_id_ref"),
                    "retrieval_evidence": item.get("retrieval_evidence") or [],
                    "answer_evidence": item.get("answer_evidence") or [],
                }
            )
    return groups


def summarize_groups(name: str, groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]], sample_limit: int) -> None:
    total_items = sum(len(v) for v in groups.values())
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}
    dup_items = sum(len(v) for v in dup_groups.values())
    print(f"== {name}")
    print(f"total_items: {total_items}")
    print(f"unique_groups: {len(groups)}")
    print(f"duplicate_groups: {len(dup_groups)}")
    print(f"duplicate_items: {dup_items}")
    for idx, (key, rows) in enumerate(sorted(dup_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:sample_limit], start=1):
        print(f"-- sample {idx}: count={len(rows)}")
        print(f"key={key}")
        for row in rows[:5]:
            if "instruction_en" in row:
                print(f"  NAV {row['episode']} {row['spec_id']}: {row['instruction_en']}")
            else:
                print(f"  QA  {row['episode']} {row['spec_id']}: {row['question']} -> {row['expected_answer']}")


def materialize_duplicate_payload(groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    out = []
    for key, rows in groups.items():
        if len(rows) <= 1:
            continue
        out.append(
            {
                "count": len(rows),
                "key": key,
                "items": rows,
            }
        )
    out.sort(key=lambda x: (-x["count"], repr(x["key"])))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report within-episode duplicate Nav/QA items under evidence-combination keys.",
        epilog=(
            "Example:\n"
            "  python tools/navchat_evidence_duplicate_report.py \\\n"
            "    --benchmark_dir data/navchat_/path/to/benchmark \\\n"
            "    --write_json\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--benchmark_dir",
        default="data/navchat_/path/to/benchmark",
        help="Path to NavChat memory benchmark root",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=10,
        help="How many duplicate groups to print",
    )
    parser.add_argument(
        "--write_json",
        action="store_true",
        help="Write duplicate groups to JSON files next to the benchmark root",
    )
    args = parser.parse_args()

    root = Path(args.benchmark_dir)
    nav_groups = collect_nav_duplicates(root)
    qa_groups = collect_qa_duplicates(root)

    summarize_groups("NAV within-episode evidence-key duplicates", nav_groups, args.sample_limit)
    summarize_groups("QA within-episode evidence-key duplicates", qa_groups, args.sample_limit)

    if args.write_json:
        nav_payload = materialize_duplicate_payload(nav_groups)
        qa_payload = materialize_duplicate_payload(qa_groups)
        nav_out = root / "_nav_evidence_duplicates_within_episode.json"
        qa_out = root / "_qa_evidence_duplicates_within_episode.json"
        nav_out.write_text(json.dumps(nav_payload, indent=2), encoding="utf-8")
        qa_out.write_text(json.dumps(qa_payload, indent=2), encoding="utf-8")
        print(f"wrote: {nav_out}")
        print(f"wrote: {qa_out}")


if __name__ == "__main__":
    main()
