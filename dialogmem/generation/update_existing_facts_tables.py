#!/usr/bin/env python3
"""
Update existing memory_benchmark/*/facts_table.json using the latest build_facts_table() logic
in build_memory_benchmark.py, WITHOUT rerunning Habitat simulation.

It reads each episode directory's:
  - episode_info.json (observed_list, path_waypoints_3d, phase1_goals, goal_id_to_object_id, ...)
  - facts_table.json  (will be overwritten unless --dry_run)

It writes:
  - facts_table.json (updated)
  - episode_info.json (updated episode_info["facts_table"] to match)

Usage:
  cd .../goals
  python update_existing_facts_tables.py --benchmark_dir ./memory_benchmark
  python update_existing_facts_tables.py --episode_dir ./memory_benchmark/zt1RVoi7PcG_2_7g
  python update_existing_facts_tables.py --benchmark_dir ./memory_benchmark --dry_run
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from build_memory_benchmark import build_facts_table


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _phase1_final_entries_from_episode_info(ep_info: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    build_facts_table optionally uses final_entries[goal_id].object_desc/explain for description.
    Existing episode_info.json does not store final_entries, so we synthesize minimal ones from phase1_goals labels.
    """
    out: Dict[str, Dict[str, Any]] = {}
    phase1_goals = ep_info.get("phase1_goals")
    phase1_goal_ids = ep_info.get("phase1_goal_ids")
    if not isinstance(phase1_goals, list) or not isinstance(phase1_goal_ids, list):
        return out
    for i, gid in enumerate(phase1_goal_ids):
        if not isinstance(gid, str) or not gid:
            continue
        label = None
        if i < len(phase1_goals) and isinstance(phase1_goals[i], dict):
            label = phase1_goals[i].get("label")
        if not isinstance(label, str) or not label.strip():
            continue
        out[gid] = {"object_desc": label.strip()}
    return out


def _goal_positions_from_episode_info(ep_info: Dict[str, Any]) -> Dict[str, list]:
    gp = ep_info.get("goal_positions_3d")
    if isinstance(gp, dict):
        out = {}
        for k, v in gp.items():
            if isinstance(k, str) and isinstance(v, list) and len(v) >= 3:
                out[k] = v
        if out:
            return out
    # Fallback: build from phase1_goals list
    out: Dict[str, list] = {}
    phase1_goals = ep_info.get("phase1_goals")
    phase1_goal_ids = ep_info.get("phase1_goal_ids")
    if isinstance(phase1_goals, list) and isinstance(phase1_goal_ids, list):
        for i, gid in enumerate(phase1_goal_ids):
            if i >= len(phase1_goals) or not isinstance(phase1_goals[i], dict):
                continue
            pos = phase1_goals[i].get("position")
            if isinstance(gid, str) and isinstance(pos, list) and len(pos) >= 3:
                out[gid] = pos
    return out


def discover_episode_dirs(benchmark_dir: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(benchmark_dir.iterdir()):
        if not p.is_dir():
            continue
        if (p / "episode_info.json").is_file() and (p / "facts_table.json").is_file():
            out.append(p)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Update existing facts_table.json from episode_info.json (no sim)")
    p.add_argument("--benchmark_dir", type=str, default="./memory_benchmark")
    p.add_argument("--episode_dir", type=str, default=None, help="Only update this episode directory")
    p.add_argument("--dry_run", action="store_true", help="Compute and report, but do not write files")
    p.add_argument("--max_episodes", type=int, default=0, help="0 = all (only when episode_dir unset)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    benchmark_dir = Path(args.benchmark_dir).resolve()

    if args.episode_dir:
        episode_dirs = [Path(args.episode_dir).resolve()]
    else:
        episode_dirs = discover_episode_dirs(benchmark_dir)
        if args.max_episodes > 0:
            episode_dirs = episode_dirs[: args.max_episodes]

    updated = skipped = failed = 0
    for ep_dir in episode_dirs:
        ep_info_path = ep_dir / "episode_info.json"
        facts_path = ep_dir / "facts_table.json"
        if not ep_info_path.is_file() or not facts_path.is_file():
            skipped += 1
            continue

        try:
            ep_info = _read_json(ep_info_path)
        except Exception:
            failed += 1
            continue

        observed_list = ep_info.get("observed_list")
        path_waypoints_3d = ep_info.get("path_waypoints_3d")
        phase1_goal_ids = ep_info.get("phase1_goal_ids")
        goal_id_to_object_id = ep_info.get("goal_id_to_object_id")

        if not isinstance(observed_list, list) or not isinstance(phase1_goal_ids, list) or not isinstance(goal_id_to_object_id, dict):
            failed += 1
            continue

        final_entries = _phase1_final_entries_from_episode_info(ep_info)
        goal_positions_3d = _goal_positions_from_episode_info(ep_info)
        n_waypoints = len(path_waypoints_3d) if isinstance(path_waypoints_3d, list) else 0
        min_cov = ep_info.get("min_coverage_ratio", 0.0)
        if not isinstance(min_cov, (int, float)):
            min_cov = 0.0

        try:
            new_facts = build_facts_table(
                observed_list=observed_list,
                path_waypoints_3d=path_waypoints_3d if isinstance(path_waypoints_3d, list) else None,
                phase1_goal_ids=phase1_goal_ids,
                goal_id_to_object_id={str(k): str(v) for k, v in goal_id_to_object_id.items() if isinstance(k, str) and isinstance(v, str)},
                goal_order=phase1_goal_ids,
                final_entries=final_entries,
                n_waypoints=n_waypoints,
                goal_positions_3d=goal_positions_3d,
                min_coverage_ratio=float(min_cov),
            )
        except Exception:
            failed += 1
            continue

        if args.dry_run:
            updated += 1
            continue

        _write_json(facts_path, {"facts": new_facts})
        ep_info["facts_table"] = new_facts
        ep_info["facts_table_updated_at"] = datetime.now(timezone.utc).isoformat()
        ep_info["facts_table_updated_by"] = "update_existing_facts_tables.py"
        _write_json(ep_info_path, ep_info)
        updated += 1

    print(f"Done. updated={updated} skipped={skipped} failed={failed}")


if __name__ == "__main__":
    main()

