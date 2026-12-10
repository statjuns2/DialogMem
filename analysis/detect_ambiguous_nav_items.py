#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


def iter_episode_dirs(root: Path) -> Iterable[Path]:
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "navigation_instructions.json").exists():
            yield path


def collect_ambiguous_groups(root: Path) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    for ep_dir in iter_episode_dirs(root):
        nav_path = ep_dir / "navigation_instructions.json"
        items = json.loads(nav_path.read_text(encoding="utf-8"))["instructions"]
        by_instruction: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in items:
            by_instruction[str(item.get("instruction_en") or "")].append(item)

        for instruction_en, rows in by_instruction.items():
            object_ids = sorted({str(row.get("object_id") or "") for row in rows})
            if len(rows) <= 1 or len(object_ids) <= 1:
                continue
            groups.append(
                {
                    "episode": ep_dir.name,
                    "instruction_en": instruction_en,
                    "count": len(rows),
                    "object_ids": object_ids,
                    "spec_ids": [row.get("spec_id") for row in rows],
                    "goal_ids": sorted({str(row.get("goal_id") or "") for row in rows}),
                    "evidence_texts": sorted(
                        {
                            str(ev.get("evidence_text") or "")
                            for row in rows
                            for ev in (row.get("evidence") or [])
                        }
                    ),
                    "items": rows,
                }
            )
    groups.sort(key=lambda g: (-g["count"], g["episode"], g["instruction_en"]))
    return groups


def print_summary(groups: List[Dict[str, Any]], sample_limit: int) -> None:
    print("== Ambiguous Nav Instruction Groups")
    print(f"ambiguous_groups: {len(groups)}")
    print(f"ambiguous_items: {sum(group['count'] for group in groups)}")
    print(f"episodes_with_ambiguous_nav: {len({group['episode'] for group in groups})}")
    for idx, group in enumerate(groups[:sample_limit], start=1):
        print(f"-- sample {idx}: count={group['count']}")
        print(f"episode={group['episode']}")
        print(f"instruction_en={group['instruction_en']}")
        print(f"object_ids={group['object_ids']}")
        print(f"spec_ids={group['spec_ids']}")
        print(f"goal_ids={group['goal_ids']}")
        print(f"evidence_texts={group['evidence_texts']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Detect ambiguous navigation items where the same instruction_en within an episode "
            "refers to multiple object_ids."
        ),
        epilog=(
            "Example:\n"
            "  python tools/detect_ambiguous_nav_items.py \\\n"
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
        default=15,
        help="How many ambiguous groups to print",
    )
    parser.add_argument(
        "--write_json",
        action="store_true",
        help="Write ambiguous groups to a JSON file next to the benchmark root",
    )
    args = parser.parse_args()

    root = Path(args.benchmark_dir)
    groups = collect_ambiguous_groups(root)
    print_summary(groups, args.sample_limit)

    if args.write_json:
        out_path = root / "_ambiguous_nav_instruction_groups.json"
        out_path.write_text(json.dumps(groups, indent=2), encoding="utf-8")
        print(f"wrote: {out_path}")


if __name__ == "__main__":
    main()
