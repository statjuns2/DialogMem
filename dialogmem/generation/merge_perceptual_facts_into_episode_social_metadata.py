#!/usr/bin/env python3
"""
Merge object_perceptual_facts.json (from generate_object_perceptual_facts.py) into
episode_object_social_metadata*.json by object_id.

- Adds objects[].perceptual_facts (list; [] if no match in perceptual file).
- Copies top-level perceptual_fact_type_definitions and perceptual_schema_version from the perceptual file.
- Records perceptual source path and perceptual file scene_id under merge_info.

Usage:
  python merge_perceptual_facts_into_episode_social_metadata.py \\
    --episode_json ./memory_benchmark/zt1RVoi7PcG_2_7g/episode_object_social_metadata_v5.json \\
    --perceptual_json ./scene_memory_profiles/zt1RVoi7PcG/object_perceptual_facts.json \\
    --out_json ./memory_benchmark/zt1RVoi7PcG_2_7g/episode_object_social_metadata_v5_with_perceptual.json

  # Fail if episode scene_id != perceptual scene_id:
  python merge_perceptual_facts_into_episode_social_metadata.py ... --require_same_scene

Batch (all episodes): see build_all_episode_metadata_with_perceptual.py
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def merge_perceptual_into_episode(
    episode: Dict[str, Any],
    perceptual: Optional[Dict[str, Any]],
    *,
    perceptual_path: Optional[Path] = None,
    require_same_scene: bool = False,
) -> Dict[str, Any]:
    """
    Return a new episode dict with objects[].perceptual_facts merged from perceptual file data.
    If perceptual is None or missing objects[], every object gets perceptual_facts: [].
    """
    ep_scene = episode.get("scene_id")
    if perceptual is None:
        perc_scene = None
        schema_ver = None
        type_defs = None
        objs_p: List[Any] = []
    else:
        perc_scene = perceptual.get("scene_id")
        schema_ver = perceptual.get("schema_version")
        type_defs = perceptual.get("perceptual_fact_type_definitions")
        objs_p = perceptual.get("objects") if isinstance(perceptual.get("objects"), list) else []

    if require_same_scene and perceptual is not None:
        if ep_scene != perc_scene:
            raise ValueError(
                f"scene_id mismatch: episode={ep_scene!r} perceptual={perc_scene!r} "
                f"(drop require_same_scene to merge by object_id only)"
            )

    by_oid: Dict[str, List[Any]] = {}
    for row in objs_p:
        if not isinstance(row, dict):
            continue
        oid = row.get("object_id")
        if not isinstance(oid, str) or not oid:
            continue
        pf = row.get("perceptual_facts")
        by_oid[oid] = copy.deepcopy(pf) if isinstance(pf, list) else []

    objs_ep = episode.get("objects")
    if not isinstance(objs_ep, list):
        raise ValueError("episode_json: missing objects[]")

    matched = 0
    out_objs: List[Dict[str, Any]] = []
    for row in objs_ep:
        if not isinstance(row, dict):
            out_objs.append(row)
            continue
        oid = row.get("object_id")
        new_row = dict(row)
        if isinstance(oid, str) and oid in by_oid:
            new_row["perceptual_facts"] = by_oid[oid]
            if by_oid[oid]:
                matched += 1
        else:
            new_row["perceptual_facts"] = []
        out_objs.append(new_row)

    out = dict(episode)
    out["objects"] = out_objs
    if perceptual is not None:
        out["perceptual_schema_version"] = schema_ver
        if isinstance(type_defs, dict):
            out["perceptual_fact_type_definitions"] = copy.deepcopy(type_defs)
    out["merge_info"] = {
        "perceptual_facts_path": str(perceptual_path) if perceptual_path else None,
        "perceptual_facts_scene_id": perc_scene,
        "episode_scene_id": ep_scene,
        "scene_ids_match": ep_scene == perc_scene,
        "perceptual_file_missing": perceptual is None,
        "objects_with_perceptual_facts": matched,
        "episode_objects_count": len(out_objs),
    }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge object_perceptual_facts.json into episode social metadata")
    p.add_argument("--episode_json", type=str, required=True)
    p.add_argument("--perceptual_json", type=str, required=True)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument(
        "--require_same_scene",
        action="store_true",
        help="Exit with error if episode scene_id != perceptual file scene_id",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ep_path = Path(args.episode_json).resolve()
    perc_path = Path(args.perceptual_json).resolve()
    out_path = Path(args.out_json).resolve()

    episode = _read_json(ep_path)
    perceptual = _read_json(perc_path)
    try:
        out = merge_perceptual_into_episode(
            episode,
            perceptual,
            perceptual_path=perc_path,
            require_same_scene=args.require_same_scene,
        )
    except ValueError as e:
        raise SystemExit(str(e))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, out)
    mi = out.get("merge_info") or {}
    print(f"Wrote: {out_path}")
    print(
        f"merge_info: scene_ids_match={mi.get('scene_ids_match')} "
        f"objects_with_nonempty_perceptual_facts={mi.get('objects_with_perceptual_facts')} / {mi.get('episode_objects_count')}"
    )


if __name__ == "__main__":
    main()
