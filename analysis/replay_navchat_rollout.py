"""Replay navigation rollout for stored NavChat nav results without re-running VLM inference.

The stored nav results contain the VLM's destination choice per item:
- RawFrameChoice rows store choice_frame_image_id -> frame pose recovered from the
  phase1 cache's raw_frames list; rollout via _rollout_to_point (navmesh only).
- SnapShot rows do not store the chosen snapshot id, so the choice is recovered by
  matching the stored selected_distance_to_target (float64) against the XZ distance
  from each candidate center (snapshot cluster means and single-object centers) to
  the item's GT target position; rollout via _rollout_navigation (TSDF planner),
  which requires the light phase1 replay to rebuild the TSDF map.
- Frontier / None rows get rollout_success=None, matching the original semantics
  (the original evaluation only rolled out SnapShot and RawFrameChoice).

Usage example (snapshot-based method):
  python tools/replay_navchat_rollout.py \
    --cfg_file cfg/navchat_memory_suite/eval_navchat_memory_suite_3dmem_no_dialogue.yaml \
    --results_dir results_smoke/exp_eval_navchat_memory_suite_3dmem_no_dialogue \
    --benchmark_dir /path/to/benchmark \
    --mode snapshot \
    --output_file results_analysis/rollout_replay/3dmem_no_dialogue_shard0.json \
    --shard_count 3 --shard_index 0
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from omegaconf import OmegaConf  # noqa: E402

import run_navchat_memory_evaluation as rne  # noqa: E402
from src.query_vlm_navchat import RawFrameChoice  # noqa: E402
from src.tsdf_planner import SnapShot  # noqa: E402

# The phase1 caches were pickled while the eval script ran as __main__.
import __main__ as _main_mod  # noqa: E402
_main_mod._BBoxProxy = rne._BBoxProxy


def _snapshot_center(snap, objects):
    centers = [
        np.asarray(objects[o]["bbox"].center, dtype=float)
        for o in snap.cluster
        if o in objects
    ]
    if not centers:
        return None
    return centers[0] if len(centers) == 1 else np.mean(np.stack(centers), axis=0)


def _build_candidates(scene):
    """(label, SnapShot instance, center) for real snapshots and single objects."""
    cands = []
    for sid, snap in scene.snapshots.items():
        center = _snapshot_center(snap, scene.objects)
        if center is not None:
            cands.append((f"snapshot:{sid}", snap, center))
    for obj_id, obj in scene.objects.items():
        center = np.asarray(obj["bbox"].center, dtype=float)
        synth = SnapShot(
            image=f"object_{obj_id}",
            color=(0.0, 0.0, 0.0),
            obs_point=np.zeros(3),
            cluster=[obj_id],
        )
        cands.append((f"object:{obj_id}", synth, center))
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg_file", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--benchmark_dir", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--cache_dir", default="results_cache/phase1_snapshots_lowlevel")
    ap.add_argument("--mode", choices=["raw", "snapshot"], required=True)
    ap.add_argument("--max_episodes", type=int, default=0)
    ap.add_argument("--shard_count", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--match_tol", type=float, default=1e-3,
                    help="max |candidate_dist - stored_dist| (m) to accept a match")
    ap.add_argument("--nav_mode", choices=["tsdf", "navmesh"], default="tsdf",
                    help="snapshot rollout executor: 'tsdf' replicates the TSDF planner "
                         "agent_step (state-sensitive); 'navmesh' walks the shortest path "
                         "to the chosen candidate center (robust, planner-agnostic, same "
                         "walker as raw-frame methods; no TSDF replay needed)")
    ap.add_argument("--max_steps", type=int, default=0,
                    help="override nav_rollout_max_steps (0 = use cfg value)")
    ap.add_argument("--step_dist", type=float, default=0.0,
                    help="override planner.max_dist_from_cur_phase_2 (0 = use cfg value)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = OmegaConf.load(args.cfg_file)
    OmegaConf.resolve(cfg)
    if args.max_steps:
        cfg.nav_rollout_max_steps = args.max_steps
    if args.step_dist:
        cfg.planner.max_dist_from_cur_phase_2 = args.step_dist
    cfg_cg = OmegaConf.load(cfg.concept_graph_config_path)
    OmegaConf.resolve(cfg_cg)
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.output_dir = str(out_path.parent / "tmp_replay")
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    success_distance = float(rne._cfg_value(cfg, "nav_success_distance", 1.5))
    geo_success_distance = float(rne._cfg_value(cfg, "nav_success_geodesic_distance", 1.0))

    nav_rows = json.loads((Path(args.results_dir) / "navchat_nav_results.json").read_text())
    by_ep = {}
    for r in nav_rows:
        by_ep.setdefault(r["episode"], []).append(r)

    episodes = sorted(by_ep)
    episodes = [e for i, e in enumerate(episodes) if i % args.shard_count == args.shard_index]
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]

    out_rows = []
    if out_path.is_file():  # resume: episodes are written atomically per episode
        try:
            out_rows = json.loads(out_path.read_text())
        except Exception:
            out_rows = []
        done_eps = {r.get("episode") for r in out_rows}
        episodes = [e for e in episodes if e not in done_eps]
        logging.info("Resume: %d episodes already done, %d remaining", len(done_eps), len(episodes))
    logging.info("Replaying %d episodes (%d rows total in results)", len(episodes), len(nav_rows))

    stats = {"rollout_run": 0, "unmatched": 0, "no_target": 0, "skipped_choice": 0, "rollout_error": 0}
    for ep_idx, ep in enumerate(episodes, 1):
        t0 = time.time()
        ep_dir = Path(args.benchmark_dir) / ep
        bundle = rne.load_episode_bundle(ep_dir)
        items_by_spec = {it.get("spec_id"): it for it in bundle["navigation"]}
        cache_path = rne._phase1_cache_path(Path(args.cache_dir), ep, cfg)
        cache = rne._load_phase1_cache(cache_path)

        scene = None
        try:
            if args.mode == "raw" or args.nav_mode == "navmesh":
                # navmesh rollout needs only the pathfinder + cached memory contents
                hm3d_scene_id = rne.resolve_hm3d_scene_id(cfg.scene_data_path, bundle["scene_id"])
                scene = rne.Scene(hm3d_scene_id, cfg, cfg_cg, *rne._raw_scene_models())
                tsdf_planner = None
                if args.mode == "snapshot":
                    from src.conceptgraph.slam.slam_classes import MapObjectDict
                    obj_dict = MapObjectDict()
                    obj_dict.update(cache["objects"])
                    scene.objects = obj_dict
                    scene.snapshots.update(cache["snapshots"])
            else:
                scene, tsdf_planner, _, _, _, _ = rne.build_phase1_memory_from_cache(
                    bundle, cfg, cfg_cg, cache, Path(cfg.output_dir)
                )
            pts = np.asarray(cache["pts"], dtype=float)
            angle = float(cache["angle"])
            pos_by_image = {
                str(rf.get("image_id")): np.asarray(rf["position"], dtype=float)
                for rf in cache["raw_frames"]
            }
            candidates = _build_candidates(scene) if args.mode == "snapshot" else []

            for row in by_ep[ep]:
                item = items_by_spec.get(row.get("spec_id")) or {}
                target = (item.get("target_metadata") or {}).get("position_3d")
                out = {
                    "episode": ep,
                    "spec_id": row.get("spec_id"),
                    "choice_type": row.get("choice_type"),
                    "retrieval_cue": row.get("retrieval_cue"),
                    "orig_selection_success": row.get("selection_success"),
                    "orig_geodesic_success": row.get("geodesic_success"),
                    "replay_rollout_success": None,
                    "replay_planner_arrived": None,
                    "replay_final_distance": None,
                    "replay_final_geodesic": None,
                    "match_label": None,
                    "match_err": None,
                }
                choice_type = row.get("choice_type")
                if target is None:
                    stats["no_target"] += 1
                    out_rows.append(out)
                    continue
                target = np.asarray(target, dtype=float)

                choice = None
                if choice_type == "RawFrameChoice":
                    image_id = str(row.get("choice_frame_image_id"))
                    position = pos_by_image.get(image_id)
                    if position is None:
                        stats["unmatched"] += 1
                        out_rows.append(out)
                        continue
                    final_pts, _, arrived, traveled = rne._rollout_to_point(
                        position, scene, scene.pathfinder, pts.copy(), angle, cfg
                    )
                    out["match_label"] = f"frame:{image_id}"
                    out["replay_traveled"] = float(traveled)
                elif choice_type == "SnapShot":
                    stored_d = row.get("selected_distance_to_target")
                    if stored_d is None:
                        stats["unmatched"] += 1
                        out_rows.append(out)
                        continue
                    dists = [abs(float(np.linalg.norm((c - target)[[0, 2]])) - float(stored_d))
                             for (_, _, c) in candidates]
                    if not dists:
                        stats["unmatched"] += 1
                        out_rows.append(out)
                        continue
                    best = int(np.argmin(dists))
                    if dists[best] > args.match_tol:
                        stats["unmatched"] += 1
                        out["match_err"] = dists[best]
                        out_rows.append(out)
                        continue
                    label, choice, center = candidates[best]
                    out["match_label"] = label
                    out["match_err"] = dists[best]
                    try:
                        if args.nav_mode == "navmesh":
                            final_pts, _, arrived, traveled = rne._rollout_to_point(
                                center, scene, scene.pathfinder, pts.copy(), angle, cfg
                            )
                        else:
                            final_pts, _, arrived, traveled, _ = rne._rollout_navigation(
                                choice, scene, tsdf_planner, pts.copy(), angle, cfg, video_path=None
                            )
                        out["replay_traveled"] = float(traveled)
                    except Exception as e:
                        logging.warning("rollout error on %s/%s: %s", ep, row.get("spec_id"), e)
                        stats["rollout_error"] += 1
                        out["replay_rollout_success"] = False
                        out["replay_planner_arrived"] = False
                        out_rows.append(out)
                        continue
                else:
                    stats["skipped_choice"] += 1
                    out_rows.append(out)
                    continue

                final_dist = rne._xz_distance(final_pts, target)
                try:
                    out["l_star"] = rne._geodesic_distance(scene, pts, target)
                except Exception:
                    out["l_star"] = None
                out["replay_planner_arrived"] = bool(arrived)
                out["replay_final_distance"] = final_dist
                out["replay_rollout_success"] = bool(
                    final_dist is not None and final_dist <= success_distance
                )
                geo = rne._geodesic_distance(scene, final_pts, target)
                out["replay_final_geodesic"] = geo
                out["replay_final_geodesic_success"] = bool(
                    geo is not None and geo <= geo_success_distance
                )
                stats["rollout_run"] += 1
                out_rows.append(out)
        finally:
            if scene is not None:
                try:
                    scene.simulator.close()
                except Exception:
                    pass

        out_path.write_text(json.dumps(out_rows, indent=1))
        done = [r for r in out_rows if r["replay_rollout_success"] is not None]
        rate = (sum(r["replay_rollout_success"] for r in done) / len(done) * 100) if done else float("nan")
        logging.info(
            "Episode %d/%d %s done in %.1fs | rollouts=%d unmatched=%d | running rollout_success=%.2f%%",
            ep_idx, len(episodes), ep, time.time() - t0,
            stats["rollout_run"], stats["unmatched"], rate,
        )

    summary = {"stats": stats, "n_rows": len(out_rows)}
    done = [r for r in out_rows if r["replay_rollout_success"] is not None]
    if done:
        summary["rollout_success"] = sum(r["replay_rollout_success"] for r in done) / len(done)
        summary["planner_arrived"] = sum(bool(r["replay_planner_arrived"]) for r in done) / len(done)
    logging.info("SUMMARY %s", json.dumps(summary))
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
