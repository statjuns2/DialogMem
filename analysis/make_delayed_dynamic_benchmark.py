#!/usr/bin/env python3
"""Create a delayed-correction variant of a NavChat memory benchmark.

The structured facts are preserved.  For each dialogue correction pair
represented as adjacent correction_candidate turns:

    misbelief turn i
    correction turn i + 1

the correction turn is moved later in the same dialogue, increasing the gap
between the initial incorrect statement and the correction.  QA/navigation
files are copied unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _turn_key(turn: Dict[str, Any]) -> Tuple[str, str, str]:
    """A loose identity key for aligning structured_turns and turns."""

    return (
        str(turn.get("speaker") or ""),
        str(turn.get("turn_kind") or turn.get("turn_type") or ""),
        str(turn.get("goal_id") or ""),
    )


def _dynamic_refs(turn: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        ref
        for ref in turn.get("fact_refs") or []
        if ref.get("kind") == "dynamic" or ref.get("type") in {"dynamic", "correction_candidate"}
    ]


def _correction_role(turn: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    for ref in turn.get("fact_refs") or []:
        if ref.get("type") != "correction_candidate":
            continue
        role = ref.get("dynamic_utterance_role")
        if role in {"misbelief", "correction"}:
            return str(ref.get("id") or ""), str(role)
    return None


def _is_correction_candidate_turn(turn: Dict[str, Any]) -> bool:
    return any(ref.get("type") == "correction_candidate" for ref in turn.get("fact_refs") or [])


def _find_adjacent_pairs(turns: Sequence[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
    pairs = []
    for idx in range(len(turns) - 1):
        left = _correction_role(turns[idx])
        right = _correction_role(turns[idx + 1])
        if not left or not right:
            continue
        left_id, left_role = left
        right_id, right_role = right
        if left_id and left_id == right_id and left_role == "misbelief" and right_role == "correction":
            pairs.append((idx, idx + 1, left_id))
    return pairs


def _choose_insert_index(
    turns_after_pop: Sequence[Dict[str, Any]],
    *,
    misbelief_idx: int,
    target_gap: int,
    max_gap: int,
    avoid_correction_turns: bool,
) -> Optional[int]:
    """Return insertion index in the list after the correction turn is removed."""

    start = min(len(turns_after_pop), misbelief_idx + target_gap)
    end = min(len(turns_after_pop), misbelief_idx + max_gap)
    if start > len(turns_after_pop):
        return None
    if end < start:
        end = start

    candidates = list(range(start, end + 1))
    if not candidates:
        return None
    if not avoid_correction_turns:
        return candidates[0]

    for idx in candidates:
        prev_turn = turns_after_pop[idx - 1] if idx - 1 >= 0 else None
        next_turn = turns_after_pop[idx] if idx < len(turns_after_pop) else None
        if prev_turn and _is_correction_candidate_turn(prev_turn):
            continue
        if next_turn and _is_correction_candidate_turn(next_turn):
            continue
        return idx

    return candidates[0]


def _apply_moves_to_turns(
    turns: List[Dict[str, Any]],
    *,
    target_gap: int,
    max_gap: int,
    avoid_correction_turns: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Move correction turns and return new turns plus move records."""

    turns = list(turns)
    moves: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(turns) - 1:
        left = _correction_role(turns[idx])
        right = _correction_role(turns[idx + 1])
        if not left or not right:
            idx += 1
            continue
        left_id, left_role = left
        right_id, right_role = right
        if not (left_id and left_id == right_id and left_role == "misbelief" and right_role == "correction"):
            idx += 1
            continue

        correction = turns.pop(idx + 1)
        insert_idx = _choose_insert_index(
            turns,
            misbelief_idx=idx,
            target_gap=target_gap,
            max_gap=max_gap,
            avoid_correction_turns=avoid_correction_turns,
        )
        if insert_idx is None or insert_idx - idx < target_gap:
            turns.insert(idx + 1, correction)
            earlier_idx = max(0, idx - target_gap + 1)
            if earlier_idx < idx:
                misbelief = turns.pop(idx)
                turns.insert(earlier_idx, misbelief)
                new_correction_idx = idx + 1
                moves.append(
                    {
                        "correction_id": left_id,
                        "move_strategy": "move_misbelief_earlier",
                        "old_misbelief_index": idx,
                        "new_misbelief_index": earlier_idx,
                        "correction_index": new_correction_idx,
                        "old_gap": 1,
                        "new_gap": new_correction_idx - earlier_idx,
                    }
                )
                idx = earlier_idx + 1
                continue
            idx += 2
            continue
        turns.insert(insert_idx, correction)
        moves.append(
            {
                "correction_id": left_id,
                "move_strategy": "move_correction_later",
                "misbelief_index": idx,
                "old_correction_index": idx + 1,
                "new_correction_index": insert_idx,
                "old_gap": 1,
                "new_gap": insert_idx - idx,
            }
        )
        idx += 1
    return turns, moves


def _reorder_surface_turns_like_structured(
    old_structured: List[Dict[str, Any]],
    old_surface: List[Dict[str, Any]],
    new_structured: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Best-effort alignment for the parallel turns list.

    In this dataset structured_turns and turns have the same length and order.
    We align by object identity using the index of each structured turn in the
    old list, then apply that index order to turns.
    """

    if len(old_structured) != len(old_surface) or len(old_structured) != len(new_structured):
        return old_surface

    old_id_to_idx = {id(turn): idx for idx, turn in enumerate(old_structured)}
    # Object identity is lost if callers deep-copy before this function.  Fall
    # back to a stable sequential match by key and occurrence count.
    if all(id(turn) in old_id_to_idx for turn in new_structured):
        order = [old_id_to_idx[id(turn)] for turn in new_structured]
        return [old_surface[idx] for idx in order]

    buckets: Dict[Tuple[str, str, str], List[int]] = {}
    for idx, turn in enumerate(old_structured):
        buckets.setdefault(_turn_key(turn), []).append(idx)
    order = []
    for turn in new_structured:
        bucket = buckets.get(_turn_key(turn)) or []
        if not bucket:
            return old_surface
        order.append(bucket.pop(0))
    return [old_surface[idx] for idx in order]


def process_dialogue(path: Path, *, target_gap: int, max_gap: int, avoid_correction_turns: bool) -> Dict[str, Any]:
    data = _load_json(path)
    structured = data.get("structured_turns") or []
    surface = data.get("turns") or []
    if not isinstance(structured, list) or not structured:
        return {"episode": path.parent.name, "moved": 0, "pairs_before": 0}

    pairs_before = _find_adjacent_pairs(structured)
    old_structured = list(structured)
    new_structured, moves = _apply_moves_to_turns(
        structured,
        target_gap=target_gap,
        max_gap=max_gap,
        avoid_correction_turns=avoid_correction_turns,
    )
    if moves:
        data["structured_turns"] = new_structured
        if isinstance(surface, list) and len(surface) == len(old_structured):
            data["turns"] = _reorder_surface_turns_like_structured(old_structured, surface, new_structured)
        repair_meta = data.setdefault("delayed_dynamic_reorder", {})
        repair_meta.update(
            {
                "target_gap": target_gap,
                "max_gap": max_gap,
                "avoid_correction_turns": avoid_correction_turns,
                "moves": moves,
            }
        )
        _dump_json(path, data)
        _write_dialogue_txt(path.parent, data)
    return {
        "episode": path.parent.name,
        "pairs_before": len(pairs_before),
        "moved": len(moves),
        "moves": moves,
    }


def _write_dialogue_txt(ep_dir: Path, data: Dict[str, Any]) -> None:
    turns = data.get("turns") or data.get("structured_turns") or []
    if not isinstance(turns, list):
        return
    lines = []
    for turn in turns:
        speaker = turn.get("speaker") or turn.get("role") or "unknown"
        text = turn.get("text") or turn.get("utterance") or turn.get("content") or ""
        lines.append(f"{speaker}: {text}".rstrip())
    txt_path = ep_dir / f"{ep_dir.name}_dialogue.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--target_gap", type=int, default=4)
    parser.add_argument("--max_gap", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--in_place",
        action="store_true",
        help="Modify input_dir in place. output_dir is used only for reports and may equal input_dir.",
    )
    parser.add_argument(
        "--allow_next_to_correction_turns",
        action="store_true",
        help="Allow inserted correction turns next to other correction_candidate turns.",
    )
    args = parser.parse_args()

    if args.in_place:
        args.output_dir = args.input_dir
    else:
        if args.output_dir.exists():
            if not args.overwrite:
                raise SystemExit(f"Output exists: {args.output_dir}. Use --overwrite to replace it.")
            shutil.rmtree(args.output_dir)
        shutil.copytree(args.input_dir, args.output_dir)

    if (args.output_dir / "dialogue_metadata.json").is_file():
        episode_dirs = [args.output_dir]
    else:
        episode_dirs = sorted(path for path in args.output_dir.iterdir() if path.is_dir())

    reports = []
    for ep_dir in episode_dirs:
        dialogue_path = ep_dir / "dialogue_metadata.json"
        if not dialogue_path.is_file():
            continue
        reports.append(
            process_dialogue(
                dialogue_path,
                target_gap=args.target_gap,
                max_gap=args.max_gap,
                avoid_correction_turns=not args.allow_next_to_correction_turns,
            )
        )

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "target_gap": args.target_gap,
        "max_gap": args.max_gap,
        "episodes": len(reports),
        "correction_pairs_before": sum(row.get("pairs_before", 0) for row in reports),
        "correction_pairs_moved": sum(row.get("moved", 0) for row in reports),
    }
    report_dir = args.output_dir / "_delayed_dynamic_report"
    report_dir.mkdir(exist_ok=True)
    _dump_json(report_dir / "summary.json", summary)
    _dump_json(report_dir / "moves.json", reports)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
