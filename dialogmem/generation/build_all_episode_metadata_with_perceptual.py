#!/usr/bin/env python3
"""
For every episode folder under memory_benchmark/, build a combined JSON like
episode_object_social_metadata_v5_with_perceptual.json:

  1) augment_object_social_metadata_with_episode.py  → social + episodic (+ episodic_facts)
  2) merge_perceptual_facts_into_episode_social_metadata.merge_perceptual_into_episode
     → add perceptual_facts from scene_memory_profiles/<scene_id>/object_perceptual_facts.json

Writes per episode:
  <episode_dir>/episode_object_social_metadata_with_episode.json   (intermediate)
  <episode_dir>/episode_object_social_metadata_with_perceptual.json (final)

If object_perceptual_facts.json is missing for that scene, perceptual_facts are [] and
merge_info.perceptual_file_missing is true.

episode_info.json (memory benchmark) may include sparse observation fields written by
build_memory_benchmark.py: observed_path_pose_indices, observed_coverage_samples,
min_observation_coverage, min_coverage_ratio. augment_object_social_metadata_with_episode.py
propagates these into episodic metadata when present.

Usage:
  cd .../goals
  python build_all_episode_metadata_with_perceptual.py \\
    --benchmark_dir ./memory_benchmark \\
    --profiles_dir ./scene_memory_profiles

  python build_all_episode_metadata_with_perceptual.py ... --max_episodes 5
  python build_all_episode_metadata_with_perceptual.py ... --episode_dir ./memory_benchmark/zt1RVoi7PcG_2_7g
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_GOALS = Path(__file__).resolve().parent
if str(_GOALS) not in sys.path:
    sys.path.insert(0, str(_GOALS))

from merge_perceptual_facts_into_episode_social_metadata import merge_perceptual_into_episode


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def discover_episode_dirs(benchmark_dir: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(benchmark_dir.iterdir()):
        if not p.is_dir():
            continue
        if (p / "episode_info.json").is_file() and (p / "facts_table.json").is_file():
            out.append(p)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build episode_object_social_metadata_with_perceptual.json for all benchmark episodes"
    )
    p.add_argument("--benchmark_dir", type=str, default="./memory_benchmark")
    p.add_argument("--profiles_dir", type=str, default="./scene_memory_profiles")
    p.add_argument("--episode_dir", type=str, default=None, help="Process only this episode folder")
    p.add_argument("--max_episodes", type=int, default=0, help="0 = all (only when episode_dir unset)")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite episode_object_social_metadata_with_perceptual.json if it already exists",
    )
    p.add_argument(
        "--intermediate_name",
        type=str,
        default="episode_object_social_metadata_with_episode.json",
        help="Augment output filename inside each episode_dir",
    )
    p.add_argument(
        "--final_name",
        type=str,
        default="episode_object_social_metadata_with_perceptual.json",
        help="Final merged output filename inside each episode_dir",
    )
    p.add_argument(
        "--write_index",
        type=str,
        default=None,
        help="Optional path to write a JSON index of all runs (default: <benchmark_dir>/episode_metadata_with_perceptual_index.json)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    goals_dir = _GOALS
    benchmark_dir = Path(args.benchmark_dir).resolve()
    profiles_dir = Path(args.profiles_dir).resolve()
    augment_script = goals_dir / "augment_object_social_metadata_with_episode.py"

    if args.episode_dir:
        ep = Path(args.episode_dir).resolve()
        if not ep.is_dir():
            raise SystemExit(f"Not a directory: {ep}")
        episode_dirs = [ep]
    else:
        episode_dirs = discover_episode_dirs(benchmark_dir)
        if args.max_episodes > 0:
            episode_dirs = episode_dirs[: args.max_episodes]

    if not augment_script.is_file():
        raise SystemExit(f"Missing {augment_script}")

    index_path = (
        Path(args.write_index).resolve()
        if args.write_index
        else benchmark_dir / "episode_metadata_with_perceptual_index.json"
    )

    items: List[Dict[str, Any]] = []
    ok = failed = skipped = 0

    for ep_dir in episode_dirs:
        final_path = ep_dir / args.final_name
        if final_path.is_file() and not args.overwrite:
            items.append({"episode_dir": str(ep_dir), "status": "skipped_existing_final"})
            skipped += 1
            continue

        row: Dict[str, Any] = {"episode_dir": str(ep_dir), "status": "unknown"}

        r = subprocess.run(
            [
                sys.executable,
                str(augment_script),
                "--profiles_dir",
                str(profiles_dir),
                "--episode_dir",
                str(ep_dir),
                "--out_name",
                args.intermediate_name,
            ],
            cwd=str(goals_dir),
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            row["status"] = "augment_failed"
            row["stderr"] = (r.stderr or "")[-2000:]
            items.append(row)
            failed += 1
            continue

        mid_path = ep_dir / args.intermediate_name
        if not mid_path.is_file():
            row["status"] = "missing_intermediate"
            items.append(row)
            failed += 1
            continue

        try:
            episode_payload = _read_json(mid_path)
        except Exception as e:
            row["status"] = "read_intermediate_failed"
            row["error"] = str(e)
            items.append(row)
            failed += 1
            continue

        scene_id = episode_payload.get("scene_id")
        perc_path: Optional[Path] = None
        perceptual: Optional[Dict[str, Any]] = None
        if isinstance(scene_id, str) and scene_id:
            cand = profiles_dir / scene_id / "object_perceptual_facts.json"
            if cand.is_file():
                perc_path = cand
                try:
                    perceptual = _read_json(cand)
                except Exception as e:
                    row["status"] = "read_perceptual_failed"
                    row["error"] = str(e)
                    items.append(row)
                    failed += 1
                    continue

        try:
            merged = merge_perceptual_into_episode(
                episode_payload,
                perceptual,
                perceptual_path=perc_path,
                require_same_scene=bool(perceptual is not None),
            )
        except ValueError as e:
            row["status"] = "merge_failed"
            row["error"] = str(e)
            items.append(row)
            failed += 1
            continue

        merged["build_pipeline"] = {
            "intermediate_json": str(mid_path),
            "final_json": str(final_path),
            "built_at": datetime.now(timezone.utc).isoformat(),
        }

        _write_json(final_path, merged)
        mi = merged.get("merge_info") or {}
        row["status"] = "ok"
        row["scene_id"] = scene_id
        row["objects_count"] = merged.get("objects_count")
        row["perceptual_file_missing"] = mi.get("perceptual_file_missing")
        row["objects_with_perceptual_facts"] = mi.get("objects_with_perceptual_facts")
        row["final_path"] = str(final_path)
        items.append(row)
        ok += 1

    index_payload = {
        "benchmark_dir": str(benchmark_dir),
        "profiles_dir": str(profiles_dir),
        "intermediate_name": args.intermediate_name,
        "final_name": args.final_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "counts": {"ok": ok, "failed": failed, "skipped": skipped, "total": len(items)},
        "items": items,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(index_path, index_payload)
    print(
        f"Done. ok={ok} failed={failed} skipped={skipped} index={index_path}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
