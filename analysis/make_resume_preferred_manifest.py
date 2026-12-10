#!/usr/bin/env python3
"""Create a smaller manifest that prefers already-completed items.

Typical use:
  python 3D-Mem/tools/make_resume_preferred_manifest.py \
    --base_manifest 3D-Mem/results_analysis/navchat_openai_subset_small/subset_items.json \
    --result_dir 3D-Mem/results_smoke/exp_eval_navchat_memory_suite_dialogue_openai \
    --output_manifest 3D-Mem/results_analysis/navchat_openai_resume_subset/dialogue_openai_qa60_nav30.json \
    --target_qa 60 \
    --target_nav 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple


ItemKey = Tuple[str, str]


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _item_key(item: Dict[str, object]) -> ItemKey:
    return str(item.get("episode")), str(item.get("spec_id"))


def _result_keys(result_dir: Path, filename: str) -> Set[ItemKey]:
    path = result_dir / filename
    if not path.is_file():
        return set()
    data = _load_json(path)
    out: Set[ItemKey] = set()
    if isinstance(data, list):
        for row in data:
            if isinstance(row, dict):
                out.add((str(row.get("episode")), str(row.get("spec_id"))))
    return out


def _completed_union(result_dirs: Sequence[Path], filename: str) -> Set[ItemKey]:
    out: Set[ItemKey] = set()
    for result_dir in result_dirs:
        out |= _result_keys(result_dir, filename)
    return out


def _select_items(
    base_items: List[Dict[str, object]],
    completed: Set[ItemKey],
    target_count: int,
) -> List[Dict[str, object]]:
    preferred = [item for item in base_items if _item_key(item) in completed]
    remaining = [item for item in base_items if _item_key(item) not in completed]
    selected = preferred[:target_count]
    if len(selected) < target_count:
        selected.extend(remaining[: target_count - len(selected)])
    return selected


def _count_overlap(items: Iterable[Dict[str, object]], completed: Set[ItemKey]) -> int:
    return sum(1 for item in items if _item_key(item) in completed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_manifest", required=True)
    parser.add_argument("--result_dir", action="append", default=[])
    parser.add_argument("--output_manifest", required=True)
    parser.add_argument("--target_qa", type=int, default=60)
    parser.add_argument("--target_nav", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_manifest = _load_json(Path(args.base_manifest))
    base_qa = list(base_manifest.get("qa", []))
    base_nav = list(base_manifest.get("nav", []))

    result_dirs = [Path(p) for p in args.result_dir]
    completed_qa = _completed_union(result_dirs, "navchat_qa_results.json")
    completed_nav = _completed_union(result_dirs, "navchat_nav_results.json")

    selected_qa = _select_items(base_qa, completed_qa, args.target_qa)
    selected_nav = _select_items(base_nav, completed_nav, args.target_nav)

    output = {
        "source_manifest": args.base_manifest,
        "result_dirs": [str(p) for p in result_dirs],
        "qa": selected_qa,
        "nav": selected_nav,
        "summary": {
            "base_qa": len(base_qa),
            "base_nav": len(base_nav),
            "target_qa": args.target_qa,
            "target_nav": args.target_nav,
            "selected_qa": len(selected_qa),
            "selected_nav": len(selected_nav),
            "qa_precompleted_included": _count_overlap(selected_qa, completed_qa),
            "nav_precompleted_included": _count_overlap(selected_nav, completed_nav),
        },
    }

    out_path = Path(args.output_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
