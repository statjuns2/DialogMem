#!/usr/bin/env python3
"""
Augment scene-level object_social_metadata.json with episodic observation info
from a specific memory_benchmark episode folder (episode_info.json + facts_table.json).

This does NOT call LLM and does NOT regenerate social facts. It only joins:
- scene_memory_profiles/<scene_id>/object_social_metadata.json  (social facts)
- memory_benchmark/<episode_dir>/episode_info.json + facts_table.json (episodic signals)

Outputs:
  - Default: writes a new file under the episode directory:
      <episode_dir>/episode_object_social_metadata.json
    containing ONLY objects that appear in facts_table (i.e., observed along the episode path),
    each with an added `episodic` block and `episodic_facts` (typed slices for dialogue turns).

  `episodic_facts[]` (same order every object, then anchors, then relative_order):
    - type "order" (exactly 1): when this object first appears along the path (rank + waypoint window).
    - type "frequency" (exactly 1): how often / how strongly it was seen (segments, coverage, validity).
    - type "episodic_anchor" (0+): links to phase1 goals — is_goal or co_observed_in_goal_segment
      (from facts_table.relations; near_* is segment co-observation, not Euclidean distance).
    - type "relative_order" (0..8): this object vs a reference object_id by first_seen_rank delta.

  Full field semantics are emitted under top-level `episodic_fact_type_definitions`.

  - Optional: --inplace_scene will also write back to the scene profile JSON by attaching
    per-episode stats into each object row under `episodic_by_episode[episode_key]`.

Usage:
  python augment_object_social_metadata_with_episode.py \\
    --profiles_dir ./scene_memory_profiles \\
    --episode_dir ./memory_benchmark/zt1RVoi7PcG_2_7g

  python augment_object_social_metadata_with_episode.py \\
    --profiles_dir ./scene_memory_profiles \\
    --episode_dir ./memory_benchmark/zt1RVoi7PcG_2_7g \\
    --inplace_scene

  To build social + episodic + perceptual for every benchmark episode, use
  build_all_episode_metadata_with_perceptual.py (calls this script then merges perceptual facts).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sanitize_for_id(s: str) -> str:
    out = []
    for ch in s:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    # Collapse repeats a bit
    res = "".join(out).strip("_")
    while "__" in res:
        res = res.replace("__", "_")
    return res or "x"


def _episode_key_from_dir(ep_dir: Path, scene_id: str, episode_id: Any) -> str:
    # Prefer directory name suffix if it matches; else fallback to scene_id + episode_id
    name = ep_dir.name
    if name.startswith(scene_id + "_"):
        return name
    return f"{scene_id}_{episode_id}"


def _pose_indices_from_observed_row(o: Dict[str, Any]) -> List[int]:
    """Sparse path_pose indices for one observed_list row; legacy rows use inclusive [first, last]."""
    raw = o.get("observed_path_pose_indices")
    if isinstance(raw, list) and raw:
        return sorted({int(x) for x in raw})
    fw = o.get("first_waypoint_idx")
    lw = o.get("last_waypoint_idx")
    if isinstance(fw, int) and isinstance(lw, int) and fw <= lw:
        return list(range(fw, lw + 1))
    return []


def _coverage_samples_from_row(o: Dict[str, Any]) -> List[Dict[str, Any]]:
    s = o.get("observed_coverage_samples")
    if isinstance(s, list) and s:
        return [dict(x) for x in s if isinstance(x, dict)]
    legacy = o.get("coverage_along_interval")
    if isinstance(legacy, list) and legacy:
        return [dict(x) for x in legacy if isinstance(x, dict)]
    return []


def _merge_coverage_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_i: Dict[int, float] = {}
    for x in samples:
        if not isinstance(x, dict) or x.get("path_pose_index") is None:
            continue
        i = int(x["path_pose_index"])
        c = float(x.get("coverage") or 0.0)
        by_i[i] = max(by_i.get(i, 0.0), c)
    return [{"path_pose_index": i, "coverage": by_i[i]} for i in sorted(by_i)]


def _aggregate_observed_list(observed_list: Any) -> Dict[str, Dict[str, Any]]:
    """
    episode_info.observed_list is per-segment entries. Aggregate to object_id level.
    Unions observed_path_pose_indices across rows; merges observed_coverage_samples by path_pose_index.
    """
    if not isinstance(observed_list, list):
        return {}
    by_oid: Dict[str, Dict[str, Any]] = {}
    for o in observed_list:
        if not isinstance(o, dict):
            continue
        oid = o.get("object_id")
        if not isinstance(oid, str) or not oid:
            continue
        cur = by_oid.get(oid)
        seg = o.get("segment_idx")
        fw = o.get("first_waypoint_idx")
        lw = o.get("last_waypoint_idx")
        cmax = o.get("coverage_max")
        cmean = o.get("coverage_mean")
        valid = bool(o.get("valid_observation", False))
        frames_dir = o.get("first_observed_frames_dir")
        row_poses = _pose_indices_from_observed_row(o)
        row_samples = _coverage_samples_from_row(o)

        if cur is None:
            cur = {
                "object_id": oid,
                "segment_indices": set(),
                "_pose_union": set(row_poses),
                "_coverage_samples_acc": list(row_samples),
                "first_waypoint_idx": fw if isinstance(fw, int) else None,
                "last_waypoint_idx": lw if isinstance(lw, int) else None,
                "coverage_max": float(cmax) if isinstance(cmax, (int, float)) else None,
                "coverage_mean_values": [],
                "valid_observation_any": valid,
                "first_observed_frames_dir": frames_dir if isinstance(frames_dir, str) else None,
            }
            by_oid[oid] = cur

        if isinstance(seg, int):
            cur["segment_indices"].add(seg)
        cur["_pose_union"].update(row_poses)
        cur["_coverage_samples_acc"].extend(row_samples)
        if isinstance(fw, int):
            cur["first_waypoint_idx"] = fw if cur["first_waypoint_idx"] is None else min(cur["first_waypoint_idx"], fw)
        if isinstance(lw, int):
            cur["last_waypoint_idx"] = lw if cur["last_waypoint_idx"] is None else max(cur["last_waypoint_idx"], lw)
        if isinstance(cmax, (int, float)):
            cur["coverage_max"] = float(cmax) if cur["coverage_max"] is None else max(cur["coverage_max"], float(cmax))
        if isinstance(cmean, (int, float)):
            cur["coverage_mean_values"].append(float(cmean))
        cur["valid_observation_any"] = bool(cur["valid_observation_any"] or valid)
        if cur.get("first_observed_frames_dir") is None and isinstance(frames_dir, str):
            cur["first_observed_frames_dir"] = frames_dir

    # finalize sets + mean + sparse poses
    out: Dict[str, Dict[str, Any]] = {}
    for oid, cur in by_oid.items():
        means = cur.pop("coverage_mean_values", [])
        segs = sorted(list(cur.pop("segment_indices", set())))
        pose_union = sorted(cur.pop("_pose_union", set()))
        samples_merged = _merge_coverage_samples(cur.pop("_coverage_samples_acc", []))
        if pose_union:
            cur["observed_path_pose_indices"] = pose_union
            cur["first_waypoint_idx"] = pose_union[0]
            cur["last_waypoint_idx"] = pose_union[-1]
        if samples_merged:
            cur["observed_coverage_samples"] = samples_merged
        out[oid] = {
            **cur,
            "segment_indices": segs,
            "n_observation_entries": sum(1 for o in observed_list if isinstance(o, dict) and o.get("object_id") == oid),
            "coverage_mean_avg": (sum(means) / len(means)) if means else None,
        }
    return out


def _facts_table_map(facts_table: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    facts = facts_table.get("facts")
    if not isinstance(facts, list):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for f in facts:
        if not isinstance(f, dict):
            continue
        oid = f.get("object_id")
        if not isinstance(oid, str) or not oid:
            continue
        out[oid] = {
            "object_id": oid,
            "category": f.get("category"),
            "room_id": f.get("room_id"),
            "waypoint_start": f.get("waypoint_start"),
            "waypoint_end": f.get("waypoint_end"),
            "time_window": f.get("time_window"),
            "relations": f.get("relations"),
            "first_seen_rank": f.get("first_seen_rank"),
            "is_phase1_goal": f.get("is_phase1_goal"),
            "goal_id": f.get("goal_id"),
            "valid_observation": f.get("valid_observation"),
            "observed_path_pose_indices": f.get("observed_path_pose_indices"),
        }
    return out


def _goal_id_to_object_id(episode_info: Dict[str, Any]) -> Dict[str, str]:
    """
    Build goal_id -> object_id mapping from episode_info.
    build_memory_benchmark.py writes goal_id_to_object_id for phase1 goals.
    Fallback to phase1_goals list if mapping missing.
    """
    out: Dict[str, str] = {}
    m = episode_info.get("goal_id_to_object_id")
    if isinstance(m, dict):
        for k, v in m.items():
            if isinstance(k, str) and isinstance(v, str) and k and v:
                out[k] = v
    if out:
        return out
    phase1_goals = episode_info.get("phase1_goals")
    phase1_goal_ids = episode_info.get("phase1_goal_ids")
    if isinstance(phase1_goal_ids, list) and isinstance(phase1_goals, list):
        # Some episodes keep these aligned by index.
        for i, gid in enumerate(phase1_goal_ids):
            if not isinstance(gid, str) or i >= len(phase1_goals):
                continue
            g = phase1_goals[i]
            if isinstance(g, dict) and isinstance(g.get("object_id"), str):
                out[gid] = g["object_id"]
    return out


def _anchor_facts_from_relations(relations: Any, goal_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Extract anchor candidates from facts_table.relations strings like:
      - is_goal_phase1_2
      - near_phase1_0
    """
    if not isinstance(relations, list):
        return []
    out: List[Dict[str, Any]] = []
    for r in relations:
        if not isinstance(r, str):
            continue
        if r.startswith("is_goal_"):
            gid = r.replace("is_goal_", "")
            oid = goal_map.get(gid)
            out.append({"relation": "is_goal", "anchor_goal_id": gid, "anchor_object_id": oid})
        elif r.startswith("near_"):
            gid = r.replace("near_", "")
            oid = goal_map.get(gid)
            # NOTE: build_memory_benchmark's "near_<goal_id>" is NOT a distance-based 'near'.
            # It means co-observed in at least one of the same phase1 segments as that goal.
            out.append({"relation": "co_observed_in_goal_segment", "anchor_goal_id": gid, "anchor_object_id": oid})
    # Dedup
    seen = set()
    dedup: List[Dict[str, Any]] = []
    for a in out:
        key = (a.get("relation"), a.get("anchor_goal_id"), a.get("anchor_object_id"))
        if key in seen:
            continue
        seen.add(key)
        dedup.append(a)
    return dedup


def _relative_order_facts(
    oid: str,
    first_seen_rank: Any,
    ref_oids: List[str],
    by_oid_fact: Dict[str, Dict[str, Any]],
    episode_key: str,
    episode_id: Any,
    limit: int = 6,
) -> List[Dict[str, Any]]:
    if not isinstance(first_seen_rank, int):
        return []
    out: List[Dict[str, Any]] = []
    for ref in ref_oids:
        if ref == oid:
            continue
        ref_rank = by_oid_fact.get(ref, {}).get("first_seen_rank")
        if not isinstance(ref_rank, int):
            continue
        delta = first_seen_rank - ref_rank
        if delta == 0:
            rel = "same"
        elif delta > 0:
            rel = "after"
        else:
            rel = "before"
        out.append(
            {
                "type": "relative_order",
                "episode_key": episode_key,
                "episode_id": episode_id,
                "reference_object_id": ref,
                "reference_first_seen_rank": ref_rank,
                "delta_first_seen_rank": delta,
                "relation": rel,
            }
        )
        if len(out) >= limit:
            break
    return out


def build_episodic_facts(
    oid: str,
    episode_key: str,
    episode_id: Any,
    ep_dir: Path,
    fact: Dict[str, Any],
    obs: Dict[str, Any],
    goal_map: Dict[str, str],
    by_oid_fact: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Produce type-based episodic facts for one object.
    Types:
      - order: rank among observed objects (first_seen_rank) + waypoint/time window
      - frequency: how many observation entries + segments + coverage summary
      - episodic_anchor: which phase1 goals it was 'near' or 'is_goal' for (from relations)
      - relative_order: delta vs some reference objects (goals + a few early objects)
    """
    episodic_facts: List[Dict[str, Any]] = []

    poses = obs.get("observed_path_pose_indices")
    if not isinstance(poses, list):
        poses = None

    episodic_facts.append(
        {
            "type": "order",
            "episode_key": episode_key,
            "episode_id": episode_id,
            "first_seen_rank": fact.get("first_seen_rank"),
            "time_window": fact.get("time_window"),
            "waypoint_start": fact.get("waypoint_start"),
            "waypoint_end": fact.get("waypoint_end"),
            "first_waypoint_idx": obs.get("first_waypoint_idx"),
            "last_waypoint_idx": obs.get("last_waypoint_idx"),
            "observed_path_pose_indices": poses,
        }
    )

    episodic_facts.append(
        {
            "type": "frequency",
            "episode_key": episode_key,
            "episode_id": episode_id,
            "n_observation_entries": obs.get("n_observation_entries"),
            "n_distinct_observation_poses": len(poses) if poses is not None else None,
            "segment_indices": obs.get("segment_indices"),
            "coverage_max": obs.get("coverage_max"),
            "coverage_mean_avg": obs.get("coverage_mean_avg"),
            "observed_path_pose_indices": poses,
            "observed_coverage_samples": obs.get("observed_coverage_samples"),
            "valid_observation": fact.get("valid_observation"),
            "valid_observation_any": obs.get("valid_observation_any"),
            "first_observed_frames_dir": obs.get("first_observed_frames_dir"),
        }
    )

    anchors = _anchor_facts_from_relations(fact.get("relations"), goal_map)
    for a in anchors:
        episodic_facts.append(
            {
                "type": "episodic_anchor",
                "episode_key": episode_key,
                "episode_id": episode_id,
                **a,
            }
        )

    # Reference objects for relative order: all phase1 goal object_ids (if present),
    # plus a few earliest observed objects as general anchors.
    goal_oids = [v for v in goal_map.values() if isinstance(v, str) and v]
    earliest = sorted(
        [x for x in by_oid_fact.values() if isinstance(x.get("first_seen_rank"), int)],
        key=lambda x: x["first_seen_rank"],
    )[:6]
    earliest_oids = [x["object_id"] for x in earliest if isinstance(x.get("object_id"), str)]
    ref_oids = []
    for x in goal_oids + earliest_oids:
        if x not in ref_oids:
            ref_oids.append(x)

    episodic_facts.extend(
        _relative_order_facts(
            oid,
            fact.get("first_seen_rank"),
            ref_oids,
            by_oid_fact,
            episode_key=episode_key,
            episode_id=episode_id,
            limit=8,
        )
    )

    # Attach stable episodic_fact_id per object within this episode.
    # We keep ids stable for a given (episode_key, object_id, emitted order).
    oid_s = _sanitize_for_id(oid)
    ep_s = _sanitize_for_id(episode_key)
    for i, ef in enumerate(episodic_facts):
        ef["episodic_fact_id"] = f"{ep_s}_ef_{oid_s}_{i}"
    return episodic_facts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Augment object_social_metadata with episodic observation info")
    p.add_argument("--profiles_dir", type=str, default="./scene_memory_profiles")
    p.add_argument("--episode_dir", type=str, required=True, help="Path to memory_benchmark/<scene>_<episode>_<variant>/")
    p.add_argument("--out_name", type=str, default="episode_object_social_metadata.json")
    p.add_argument("--inplace_scene", action="store_true", help="Also write episodic_by_episode into scene profile JSON")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    profiles_dir = Path(args.profiles_dir).resolve()
    ep_dir = Path(args.episode_dir).resolve()

    episode_info_path = ep_dir / "episode_info.json"
    facts_table_path = ep_dir / "facts_table.json"
    if not episode_info_path.exists():
        raise SystemExit(f"Missing {episode_info_path}")
    if not facts_table_path.exists():
        raise SystemExit(f"Missing {facts_table_path}")

    episode_info = _read_json(episode_info_path)
    facts_table = _read_json(facts_table_path)
    goal_map = _goal_id_to_object_id(episode_info)

    scene_id = episode_info.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id:
        raise SystemExit("episode_info.json missing scene_id")
    episode_id = episode_info.get("episode_id")
    episode_key = _episode_key_from_dir(ep_dir, scene_id, episode_id)

    scene_social_path = profiles_dir / scene_id / "object_social_metadata.json"
    if not scene_social_path.exists():
        raise SystemExit(f"Missing scene social metadata: {scene_social_path}")
    scene_social = _read_json(scene_social_path)
    scene_objects = scene_social.get("objects")
    if not isinstance(scene_objects, list):
        raise SystemExit("scene object_social_metadata.json missing objects[]")

    scene_by_oid: Dict[str, Dict[str, Any]] = {}
    for row in scene_objects:
        if isinstance(row, dict) and isinstance(row.get("object_id"), str):
            scene_by_oid[row["object_id"]] = row

    by_oid_obs = _aggregate_observed_list(episode_info.get("observed_list"))
    by_oid_fact = _facts_table_map(facts_table)
    ep_min_cov = episode_info.get("min_observation_coverage")
    ep_min_ratio = episode_info.get("min_coverage_ratio")

    # Union keys:
    # - facts_table entries (observed objects + possibly phase1 goals even if not valid_observation)
    # - phase1 goals from episode_info (ensure phase1 goal objects are present even if facts_table is sparse)
    observed_oids: List[str] = []
    for oid in by_oid_fact.keys():
        if oid not in observed_oids:
            observed_oids.append(oid)
    phase1_goal_oids = [v for v in goal_map.values() if isinstance(v, str) and v]
    for oid in phase1_goal_oids:
        if oid not in observed_oids:
            observed_oids.append(oid)
    # For convenience, allow stable ordering.
    observed_oids = sorted(observed_oids)

    oid_to_goal_id = {v: k for k, v in goal_map.items() if isinstance(k, str) and isinstance(v, str) and v}

    augmented_rows: List[Dict[str, Any]] = []
    for oid in observed_oids:
        social = scene_by_oid.get(oid)
        if not social:
            # If social metadata doesn't include this oid (filtering mismatch), skip.
            continue
        fact = by_oid_fact.get(oid, {})
        obs = by_oid_obs.get(oid, {})

        episodic = {
            "episode_key": episode_key,
            "episode_id": episode_id,
            "episode_dir": str(ep_dir),
            "min_observation_coverage": ep_min_cov,
            "min_coverage_ratio": ep_min_ratio,
            # Order / timing
            "first_seen_rank": fact.get("first_seen_rank"),
            "time_window": fact.get("time_window"),
            "waypoint_start": fact.get("waypoint_start"),
            "waypoint_end": fact.get("waypoint_end"),
            "first_waypoint_idx": obs.get("first_waypoint_idx"),
            "last_waypoint_idx": obs.get("last_waypoint_idx"),
            "observed_path_pose_indices": obs.get("observed_path_pose_indices"),
            "observed_coverage_samples": obs.get("observed_coverage_samples"),
            "observed_path_pose_indices_facts_table": fact.get("observed_path_pose_indices"),
            # Frequency / repetition
            "n_observation_entries": obs.get("n_observation_entries"),
            "segment_indices": obs.get("segment_indices"),
            "coverage_max": obs.get("coverage_max"),
            "coverage_mean_avg": obs.get("coverage_mean_avg"),
            # Validity flags
            "valid_observation": fact.get("valid_observation"),
            "valid_observation_any": obs.get("valid_observation_any"),
            # Context
            "room_id": fact.get("room_id"),
            "category": fact.get("category"),
            "is_phase1_goal": fact.get("is_phase1_goal"),
            "goal_id": fact.get("goal_id"),
            "relations": fact.get("relations"),
            "first_observed_frames_dir": obs.get("first_observed_frames_dir"),
        }
        # If this object is a phase1 goal but facts_table omitted the fields, fill from goal_map.
        if episodic.get("goal_id") is None and isinstance(oid, str) and oid in oid_to_goal_id:
            episodic["goal_id"] = oid_to_goal_id[oid]
        if episodic.get("is_phase1_goal") is None and isinstance(oid, str) and oid in oid_to_goal_id:
            episodic["is_phase1_goal"] = True
        episodic_facts = build_episodic_facts(
            oid=oid,
            episode_key=episode_key,
            episode_id=episode_id,
            ep_dir=ep_dir,
            fact=fact,
            obs=obs,
            goal_map=goal_map,
            by_oid_fact=by_oid_fact,
        )

        out_row = dict(social)
        out_row["episodic"] = episodic
        out_row["episodic_facts"] = episodic_facts
        augmented_rows.append(out_row)

    episodic_fact_type_definitions = {
        "order": {
            "definition": (
                "Exactly one fact per object: where this object sits in the temporal/path order for this episode. "
                "Use in dialogue when the agent or user refers to 'first thing we saw', 'early vs late', or "
                "'between waypoints X and Y'."
            ),
            "cardinality_per_object": "exactly 1",
            "source_data": "facts_table row + episode_info.observed_list aggregated for this object_id",
            "fields": {
                "type": "literal 'order'",
                "episodic_fact_id": "string (stable: <episode_key>_ef_<object_id>_<index>)",
                "episode_key": "string (e.g. zt1RVoi7PcG_2_7g)",
                "episode_id": "int | null (episode index from episode_info)",
                "first_seen_rank": "int | null — 1 = first among all objects in facts_table for this episode; larger = later",
                "time_window": "[int, int] | null — inclusive global waypoint indices spanning facts_table time span for this object",
                "waypoint_start": "int | null — same episode coordinate system as time_window[0] (from facts_table)",
                "waypoint_end": "int | null — same as time_window[1] when both present",
                "first_waypoint_idx": "int | null — min of observed_path_pose_indices when sparse; else legacy inclusive span",
                "last_waypoint_idx": "int | null — max of observed_path_pose_indices when sparse; not every index between was observed",
                "observed_path_pose_indices": "int[] | null — global path pose indices where visibility passed (sparse)",
            },
            "field_meanings": {
                "first_seen_rank": "Ordinal 'when did we first rank this object among observed set'. Lower = encountered earlier in episode ordering.",
                "time_window": "Coarse span from benchmark table; may equal full path if object is tracked throughout.",
                "waypoint_start/end": "From facts_table; path-index bounds associated with the fact row.",
                "first_waypoint_idx/last_waypoint_idx": "From raw observations; with sparse indices, equals min/max of observed_path_pose_indices only.",
                "observed_path_pose_indices": "Only these indices had passing visibility; gaps mean not observed there.",
            },
        },
        "frequency": {
            "definition": (
                "Exactly one fact per object: how many times / in which segments / how strong the observation was. "
                "Use in dialogue for 'we passed it twice', 'barely visible', 'invalid detection', etc."
            ),
            "cardinality_per_object": "exactly 1",
            "source_data": "episode_info.observed_list (aggregated) + facts_table.valid_observation",
            "fields": {
                "type": "literal 'frequency'",
                "episodic_fact_id": "string",
                "episode_key": "string",
                "episode_id": "int | null",
                "n_observation_entries": "int | null — count of observed_list dicts for this object_id (often one per segment visit)",
                "n_distinct_observation_poses": "int | null — len(observed_path_pose_indices) when present",
                "segment_indices": "int[] | null — sorted unique segment_idx values where the object appeared",
                "observed_path_pose_indices": "int[] | null — sparse global path indices with passing visibility",
                "observed_coverage_samples": "[{path_pose_index, coverage}] | null — merged across observed_list rows",
                "coverage_max": "float | null — max pixel coverage ratio seen in any observation entry",
                "coverage_mean_avg": "float | null — mean of coverage_mean across entries (if any)",
                "valid_observation": "bool | null — facts_table flag for this object row",
                "valid_observation_any": "bool | null — true if any observed_list entry had valid_observation",
                "first_observed_frames_dir": "string | null — path under episode_dir to first frame dump (e.g. observed_frames/bed_198)",
            },
            "field_meanings": {
                "n_observation_entries": "Higher means more separate observation records (not necessarily more seconds).",
                "n_distinct_observation_poses": "How many global path poses had passing visibility for this object.",
                "segment_indices": "Which navigation segments along the path included this object in observed_list.",
                "observed_coverage_samples": "Per-pose coverage after merging rows; same keys as episode_info observed_coverage_samples.",
                "coverage_max/coverage_mean_avg": "Image-space visibility strength from GOAT-style coverage stats.",
                "valid_observation vs valid_observation_any": "Table-level vs any-segment validity; both false suggests weak/noisy sighting.",
            },
        },
        "episodic_anchor": {
            "definition": (
                "Zero or more facts per object: ties this object to phase1 navigation goals. "
                "Emitted from facts_table.relations tokens is_goal_<goal_id> and near_<goal_id>. "
                "IMPORTANT: near_<goal_id> is stored as relation 'co_observed_in_goal_segment' — it means "
                "the object shared at least one phase1 segment with that goal's object, NOT physical distance."
            ),
            "cardinality_per_object": "0 to (number of matching relations)",
            "source_data": "facts_table.relations strings + episode_info.goal_id_to_object_id (or phase1_goals)",
            "fields": {
                "type": "literal 'episodic_anchor'",
                "episodic_fact_id": "string",
                "episode_key": "string",
                "episode_id": "int | null",
                "relation": "string — 'is_goal' | 'co_observed_in_goal_segment' (legacy files may still say 'near')",
                "anchor_goal_id": "string — goal id from token, e.g. phase1_0",
                "anchor_object_id": "string | null — object_id of that goal from goal map; null if unmapped",
            },
            "relation_values": {
                "is_goal": "This object is the phase1 goal for anchor_goal_id (from is_goal_<id> in relations).",
                "co_observed_in_goal_segment": "From near_<goal_id>: same segment index overlap as that goal's object during phase1.",
            },
        },
        "relative_order": {
            "definition": (
                "Up to 8 facts per object: compares this object's first_seen_rank to reference object_ids "
                "(phase1 goal objects first, then earliest-seen objects). "
                "Use in dialogue for 'before/after we saw the couch' style contrasts."
            ),
            "cardinality_per_object": "0 up to 8 (fewer if references missing ranks)",
            "source_data": "facts_table first_seen_rank for this object and each reference",
            "fields": {
                "type": "literal 'relative_order'",
                "episodic_fact_id": "string",
                "episode_key": "string",
                "episode_id": "int | null",
                "reference_object_id": "string — another object_id in this episode's facts_table",
                "reference_first_seen_rank": "int — that reference's first_seen_rank",
                "delta_first_seen_rank": "int — this_object_rank - reference_rank; sign tells before/after",
                "relation": "string — 'before' | 'after' | 'same' (derived from delta)",
            },
            "field_meanings": {
                "delta_first_seen_rank": "Negative ⇒ this object was encountered earlier (lower rank) than the reference. Positive ⇒ later.",
                "relation": "Redundant human-readable label: before = this earlier than reference; after = later; same = tied rank.",
            },
        },
    }

    out_payload = {
        "schema_version": 1,
        "scene_id": scene_id,
        "episode_key": episode_key,
        "episode_id": episode_id,
        "objects_count": len(augmented_rows),
        "objects": augmented_rows,
        "episodic_fact_type_definitions": episodic_fact_type_definitions,
        "sources": {
            "scene_social_metadata": str(scene_social_path),
            "episode_info": str(episode_info_path),
            "facts_table": str(facts_table_path),
        },
    }

    out_path = ep_dir / args.out_name
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote: {out_path}")

    if args.inplace_scene:
        touched = False
        for row in scene_objects:
            if not isinstance(row, dict):
                continue
            oid = row.get("object_id")
            if not isinstance(oid, str):
                continue
            if oid not in observed_oids:
                continue
            fact = by_oid_fact.get(oid, {})
            obs = by_oid_obs.get(oid, {})
            ep_stats = {
                "episode_key": episode_key,
                "episode_id": episode_id,
                "min_observation_coverage": ep_min_cov,
                "min_coverage_ratio": ep_min_ratio,
                "first_seen_rank": fact.get("first_seen_rank"),
                "time_window": fact.get("time_window"),
                "waypoint_start": fact.get("waypoint_start"),
                "waypoint_end": fact.get("waypoint_end"),
                "first_waypoint_idx": obs.get("first_waypoint_idx"),
                "last_waypoint_idx": obs.get("last_waypoint_idx"),
                "observed_path_pose_indices": obs.get("observed_path_pose_indices"),
                "observed_coverage_samples": obs.get("observed_coverage_samples"),
                "observed_path_pose_indices_facts_table": fact.get("observed_path_pose_indices"),
                "n_observation_entries": obs.get("n_observation_entries"),
                "segment_indices": obs.get("segment_indices"),
                "coverage_max": obs.get("coverage_max"),
                "coverage_mean_avg": obs.get("coverage_mean_avg"),
                "valid_observation": fact.get("valid_observation"),
                "valid_observation_any": obs.get("valid_observation_any"),
                "first_observed_frames_dir": obs.get("first_observed_frames_dir"),
            }
            ep_stats["episodic_facts"] = build_episodic_facts(
                oid=oid,
                episode_key=episode_key,
                episode_id=episode_id,
                ep_dir=ep_dir,
                fact=fact,
                obs=obs,
                goal_map=goal_map,
                by_oid_fact=by_oid_fact,
            )
            epi = row.get("episodic_by_episode")
            if not isinstance(epi, dict):
                row["episodic_by_episode"] = {}
                epi = row["episodic_by_episode"]
            epi[episode_key] = ep_stats
            touched = True
        if touched:
            scene_social_path.write_text(json.dumps(scene_social, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Updated inplace: {scene_social_path}")


if __name__ == "__main__":
    main()

