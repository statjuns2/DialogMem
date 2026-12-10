#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Tuple


def normalize_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def iter_episode_dirs(root: Path) -> Iterable[Path]:
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "qa.json").exists() and (path / "navigation_instructions.json").exists():
            yield path


def object_category(object_id: str) -> str:
    object_id = str(object_id or "")
    if "_" not in object_id:
        return object_id
    return object_id.rsplit("_", 1)[0]


def evidence_text_set(evidence: Iterable[Dict[str, Any]]) -> Tuple[str, ...]:
    return tuple(sorted(normalize_text(ev.get("evidence_text") or "") for ev in (evidence or [])))


def collect_nav_ambiguous(ep_dir: Path) -> List[Dict[str, Any]]:
    items = json.loads((ep_dir / "navigation_instructions.json").read_text(encoding="utf-8"))["instructions"]
    groups: DefaultDict[Tuple[str, Tuple[str, ...]], List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        key = (
            object_category(item.get("object_id") or ""),
            evidence_text_set(item.get("evidence") or []),
        )
        groups[key].append(item)

    out = []
    for (category, evidence_set), rows in groups.items():
        object_ids = sorted({str(row.get("object_id") or "") for row in rows})
        if len(object_ids) <= 1:
            continue
        out.append(
            {
                "episode": ep_dir.name,
                "category": category,
                "evidence_texts": list(evidence_set),
                "object_ids": object_ids,
                "items": [
                    {
                        "spec_id": row.get("spec_id"),
                        "instruction_en": row.get("instruction_en"),
                        "object_id": row.get("object_id"),
                        "goal_id": row.get("goal_id"),
                    }
                    for row in rows
                ],
            }
        )
    out.sort(key=lambda row: (-len(row["items"]), row["episode"], row["category"], tuple(row["evidence_texts"])))
    return out


def collect_qa_ambiguous(ep_dir: Path) -> List[Dict[str, Any]]:
    items = json.loads((ep_dir / "qa.json").read_text(encoding="utf-8"))["qa"]
    groups: DefaultDict[Tuple[str, Tuple[str, ...], Tuple[str, ...]], List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        key = (
            object_category(item.get("object_id_ref") or ""),
            evidence_text_set(item.get("retrieval_evidence") or []),
            evidence_text_set(item.get("answer_evidence") or []),
        )
        groups[key].append(item)

    out = []
    for (category, retrieval_evidence_set, answer_evidence_set), rows in groups.items():
        object_ids = sorted({str(row.get("object_id_ref") or "") for row in rows})
        if len(object_ids) <= 1:
            continue
        out.append(
            {
                "episode": ep_dir.name,
                "category": category,
                "retrieval_evidence_texts": list(retrieval_evidence_set),
                "answer_evidence_texts": list(answer_evidence_set),
                "object_ids": object_ids,
                "items": [
                    {
                        "spec_id": row.get("spec_id"),
                        "question": row.get("question"),
                        "object_id_ref": row.get("object_id_ref"),
                        "goal_id_ref": row.get("goal_id_ref"),
                    }
                    for row in rows
                ],
            }
        )
    out.sort(
        key=lambda row: (
            -len(row["items"]),
            row["episode"],
            row["category"],
            tuple(row["retrieval_evidence_texts"]),
            tuple(row["answer_evidence_texts"]),
        )
    )
    return out


def build_report(root: Path) -> Dict[str, Any]:
    nav_groups = []
    qa_groups = []
    for ep_dir in iter_episode_dirs(root):
        nav_groups.extend(collect_nav_ambiguous(ep_dir))
        qa_groups.extend(collect_qa_ambiguous(ep_dir))
    return {
        "nav_ambiguous_groups": nav_groups,
        "qa_ambiguous_groups": qa_groups,
    }


def summarize(report: Dict[str, Any], sample_limit: int) -> None:
    nav_groups = report["nav_ambiguous_groups"]
    qa_groups = report["qa_ambiguous_groups"]
    print("== Full evidence-set collision report")
    print(f"nav_ambiguous_groups: {len(nav_groups)}")
    print(f"nav_ambiguous_items: {sum(len(group['items']) for group in nav_groups)}")
    print(f"nav_episodes_affected: {len({group['episode'] for group in nav_groups})}")
    print(f"qa_ambiguous_groups: {len(qa_groups)}")
    print(f"qa_ambiguous_items: {sum(len(group['items']) for group in qa_groups)}")
    print(f"qa_episodes_affected: {len({group['episode'] for group in qa_groups})}")

    print("-- NAV samples")
    for idx, group in enumerate(nav_groups[:sample_limit], start=1):
        print(f"sample {idx}: episode={group['episode']} category={group['category']} count={len(group['items'])}")
        print(f"  evidence_texts={group['evidence_texts']}")
        print(f"  object_ids={group['object_ids']}")

    print("-- QA samples")
    for idx, group in enumerate(qa_groups[:sample_limit], start=1):
        print(f"sample {idx}: episode={group['episode']} category={group['category']} count={len(group['items'])}")
        print(f"  retrieval_evidence_texts={group['retrieval_evidence_texts']}")
        print(f"  answer_evidence_texts={group['answer_evidence_texts']}")
        print(f"  object_ids={group['object_ids']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Detect within-episode ambiguous Nav/QA items where different objects of the same category "
            "share the same full evidence-text set. Nav uses full evidence; QA uses retrieval+answer evidence."
        )
    )
    parser.add_argument(
        "--benchmark_dir",
        default="data/navchat_/path/to/benchmark",
        help="Path to benchmark root",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=10,
        help="How many sample groups per task to print",
    )
    parser.add_argument(
        "--write_json",
        action="store_true",
        help="Write full report JSON next to the benchmark root",
    )
    args = parser.parse_args()

    root = Path(args.benchmark_dir)
    report = build_report(root)
    summarize(report, args.sample_limit)

    if args.write_json:
        out_path = root / "_full_evidence_set_collision_report.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote: {out_path}")


if __name__ == "__main__":
    main()
