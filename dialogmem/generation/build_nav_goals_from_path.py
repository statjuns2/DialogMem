#!/usr/bin/env python3
"""
Build navchat navigation goals and instructions from path-only episodes.

Reads the memory-side paths produced by build_memory_benchmark.py (episode_info.json + facts_table.json),
selects Phase2 goals, generates memory instructions, writes final.json and objects.json,
and augments episode_info for navchat evaluation.

Usage:
  python build_nav_goals_from_path.py --episode_dir memory_paths/5cdEh9F2hJL_2 --phase2_goals_count 3
  python build_nav_goals_from_path.py --path_dir memory_paths [--phase2_goals_count 3]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_memory_benchmark import (
    make_final_entry,
    make_objects_entry,
    position_3d_to_2d_grid,
    generate_phase2_instruction,
)


def load_path_episode(ep_dir: Path) -> Dict[str, Any]:
    """Load episode_info.json from a path episode directory."""
    p = ep_dir / "episode_info.json"
    if not p.exists():
        raise FileNotFoundError(f"episode_info.json not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def build_nav_goals_for_episode(
    ep_dir: Path,
    ep_info: Dict[str, Any],
    phase2_goals_count: int,
    seed: int = 42,
) -> bool:
    """From path episode_info, sample phase2 goals, generate instructions, write final.json, objects.json, episode_info (full)."""
    phase1_goals = ep_info.get("phase1_goals") or []
    observed_list = ep_info.get("observed_list") or []
    phase2_goal_candidates = ep_info.get("phase2_goal_candidates") or []
    start_position = ep_info.get("start_position") or [0, 0, 0]
    phase1_goal_ids = ep_info.get("phase1_goal_ids") or [f"phase1_{i}" for i in range(len(phase1_goals))]

    if len(phase2_goal_candidates) < phase2_goals_count:
        return False

    rng = random.Random(seed)
    shuffled = list(phase2_goal_candidates)
    rng.shuffle(shuffled)
    phase2_goals = shuffled[:phase2_goals_count]

    final_entries = {"room_info": {}}
    objects_entries = {}
    goal_order = []
    goal_id_to_object_id = {}
    goal_positions_3d = {}
    used_categories = set()
    phase2_instruction_match_counts = {}

    for i, g in enumerate(phase1_goals):
        phase_key = f"phase1_{i}"
        oid = g["object_id"]
        pos = g.get("position", [0, 0, 0])
        center_2d = position_3d_to_2d_grid(pos)
        name = oid.rsplit("_", 1)[0] if "_" in oid else "object"
        final_entries[phase_key] = make_final_entry(
            center_2d,
            same_goal_tuple=(oid,),
            category_name=name,
            lang_desc=g.get("label", ""),
            phase=1,
        )
        objects_entries[phase_key] = make_objects_entry(oid, center_2d)
        goal_order.append(phase_key)
        goal_id_to_object_id[phase_key] = oid
        goal_positions_3d[phase_key] = pos

    for i, obs in enumerate(phase2_goals):
        phase_key = f"phase2_{i}"
        oid = obs["object_id"]
        pos = obs.get("position", [0, 0, 0])
        center_2d = position_3d_to_2d_grid(pos)
        name = oid.rsplit("_", 1)[0] if "_" in oid else "object"
        memory_instruction, memory_category, match_count = generate_phase2_instruction(
            obs,
            phase1_goals,
            phase1_goal_ids,
            observed_list,
            start_position,
            rng,
            used_categories=used_categories,
        )
        used_categories.add(memory_category)
        phase2_instruction_match_counts[phase_key] = int(match_count)
        final_entries[phase_key] = make_final_entry(
            center_2d,
            same_goal_tuple=(oid,),
            category_name=name,
            lang_desc=obs.get("label", ""),
            memory_instruction=memory_instruction,
            memory_category=memory_category,
            phase=2,
        )
        objects_entries[phase_key] = make_objects_entry(oid, center_2d)
        goal_order.append(phase_key)
        goal_id_to_object_id[phase_key] = oid
        goal_positions_3d[phase_key] = pos

    phase2_goal_ids = [f"phase2_{i}" for i in range(len(phase2_goals))]

    episode_info_full = dict(ep_info)
    episode_info_full["phase2_goal_ids"] = phase2_goal_ids
    episode_info_full["goal_order"] = goal_order
    episode_info_full["goal_id_to_object_id"] = goal_id_to_object_id
    episode_info_full["goal_positions_3d"] = goal_positions_3d
    episode_info_full["phase2_instruction_match_counts"] = phase2_instruction_match_counts

    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "final.json").write_text(json.dumps(final_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    (ep_dir / "objects.json").write_text(json.dumps(objects_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    (ep_dir / "episode_info.json").write_text(
        json.dumps(episode_info_full, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Build navchat goals (final.json, objects.json) from path-only episodes"
    )
    parser.add_argument("--episode_dir", type=str, help="Single path episode directory")
    parser.add_argument("--path_dir", type=str, help="Directory containing path episode subdirs")
    parser.add_argument("--phase2_goals_count", type=int, default=3, help="Number of phase2 goals to sample")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.episode_dir:
        ep_dirs = [Path(args.episode_dir).resolve()]
    elif args.path_dir:
        path_dir = Path(args.path_dir).resolve()
        ep_dirs = sorted(
            [d for d in path_dir.iterdir() if d.is_dir() and (d / "episode_info.json").exists()]
        )
    else:
        parser.error("--episode_dir or --path_dir required")

    n_ok = 0
    for ep_dir in ep_dirs:
        try:
            ep_info = load_path_episode(ep_dir)
        except FileNotFoundError as e:
            print(f"Skip {ep_dir}: {e}", file=sys.stderr)
            continue
        if build_nav_goals_for_episode(ep_dir, ep_info, args.phase2_goals_count, seed=args.seed):
            n_ok += 1
            print(f"Goals written: {ep_dir}")
        else:
            print(f"Skip (not enough phase2 candidates): {ep_dir}", file=sys.stderr)
    print(f"Done. Wrote goals for {n_ok}/{len(ep_dirs)} episodes.")


if __name__ == "__main__":
    main()
