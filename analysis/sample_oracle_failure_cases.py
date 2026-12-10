#!/usr/bin/env python3
"""Sample oracle failure cases for manual inspection."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa_csv", required=True, type=Path)
    parser.add_argument("--nav_csv", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--per_group", type=int, default=8)
    parser.add_argument("--seed", type=int, default=77)
    return parser.parse_args()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sample_by_group(rows: List[Dict[str, str]], group_key: str, per_group: int, seed: int) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key) or "unknown")].append(row)

    rng = random.Random(seed)
    out: Dict[str, List[Dict[str, str]]] = {}
    for group, group_rows in sorted(grouped.items()):
        picked = list(group_rows)
        rng.shuffle(picked)
        out[group] = picked[:per_group]
    return out


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, qa_samples: Dict[str, List[Dict[str, str]]], nav_samples: Dict[str, List[Dict[str, str]]]) -> None:
    lines: List[str] = []
    lines.append("# Oracle Failure Samples")
    lines.append("")
    lines.append("## QA")
    lines.append("")
    for group, rows in qa_samples.items():
        lines.append(f"### {group}")
        lines.append("")
        for row in rows:
            lines.append(f"- `{row['episode']} / {row['spec_id']}`")
            lines.append(f"  - Q: {row.get('question','')}")
            lines.append(f"  - GT: {row.get('expected_answer','')}")
            lines.append(f"  - Pred: {row.get('prediction','')}")
            lines.append(f"  - Taxonomy: {row.get('failure_taxonomy','')}")
        lines.append("")

    lines.append("## Navigation")
    lines.append("")
    for group, rows in nav_samples.items():
        lines.append(f"### {group}")
        lines.append("")
        for row in rows:
            lines.append(f"- `{row['episode']} / {row['spec_id']}`")
            lines.append(f"  - Instruction: {row.get('instruction','')}")
            lines.append(f"  - Response: {row.get('raw_model_response','').splitlines()[0]}")
            lines.append(f"  - Taxonomy: {row.get('failure_taxonomy','')}")
            lines.append(f"  - selection_made={row.get('selection_made','')} selection_success={row.get('selection_success','')} navigation_success={row.get('navigation_success','')}")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    qa_rows = load_csv(args.qa_csv)
    nav_rows = load_csv(args.nav_csv)

    qa_filtered = [
        row
        for row in qa_rows
        if row.get("failure_group") in {
            "same_object_wrong_fact",
            "answer_extraction_or_composition_failure",
            "unanswered_despite_memory",
        }
    ]
    nav_filtered = [
        row
        for row in nav_rows
        if row.get("failure_group") in {
            "instance_matching_failure",
            "pose_proxy_failure",
        }
    ]

    qa_samples = sample_by_group(qa_filtered, "failure_group", args.per_group, args.seed)
    nav_samples = sample_by_group(nav_filtered, "failure_group", args.per_group, args.seed)

    flat_qa = [row for rows in qa_samples.values() for row in rows]
    flat_nav = [row for rows in nav_samples.values() for row in rows]

    write_csv(args.output_dir / "qa_failure_samples.csv", flat_qa)
    write_csv(args.output_dir / "nav_failure_samples.csv", flat_nav)
    write_markdown(args.output_dir / "failure_samples.md", qa_samples, nav_samples)


if __name__ == "__main__":
    main()
