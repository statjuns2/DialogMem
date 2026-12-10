#!/usr/bin/env python3
"""
Visualizes the agent's shortest path and goals for each memory-benchmark episode.

Uses the Habitat-Sim pathfinder (same as observable_objects_along_path.py) to compute
the actual shortest path and draws it on a top-down map.

Usage:
  # single episode (requires habitat_sim)
  python visualize_memory_episode.py --episode_dir memory_benchmark/4ok3usBNeis_0

  # whole benchmark
  python visualize_memory_episode.py --benchmark_dir memory_benchmark

  # increase the number of RGB frames (default 120)
  python visualize_memory_episode.py --benchmark_dir memory_benchmark --max_rgb_frames 200

  # dialogue panel: uses dialogue_metadata.json turns from the episode dir (falls back to dialogue.json)

  # set the HM3D path
  python visualize_memory_episode.py --benchmark_dir memory_benchmark --hm3d_root /path/to/hm3d/val

  path_visualization.png flips the vertical axis by default (world-to-topdown alignment). Disable with --no_flip_topdown

  Smooth path video (discrete 0.25m forward / 30-degree turns):
  python visualize_memory_episode.py --episode_dir ... --smooth_video --max_rgb_frames 400
"""

import argparse
import gzip
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

# Suppress Habitat/Magnum log
os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

SCRIPT_DIR = Path(__file__).resolve().parent
NAVCHAT_ROOT = SCRIPT_DIR.parent.parent.parent
WORKSPACE_ROOT = NAVCHAT_ROOT.parent
CELL_SIZE = 0.05
GRID_ORIGIN = 300


def grid_2d_to_3d(center_2d: list) -> list:
    """Navchat 2D grid (grd_x, grd_z) -> Habitat 3D (x, y, z) [m]. y=0 assumed."""
    gx, gz = center_2d[0], center_2d[1]
    x = (gx - GRID_ORIGIN) * CELL_SIZE
    z = (GRID_ORIGIN - gz) * CELL_SIZE
    return [x, 0.0, z]


def load_episode_data(ep_dir: Path) -> Tuple[list, list, dict, dict]:
    """Load episode_info; optionally objects, final. Return (path_positions_3d, goal_labels, episode_info, final)."""
    with open(ep_dir / "episode_info.json", "r", encoding="utf-8") as f:
        ep_info = json.load(f)

    objects = {}
    final = {}
    if (ep_dir / "objects.json").exists():
        with open(ep_dir / "objects.json", "r", encoding="utf-8") as f:
            objects = json.load(f)
    if (ep_dir / "final.json").exists():
        with open(ep_dir / "final.json", "r", encoding="utf-8") as f:
            final = json.load(f)

    start_3d = ep_info["start_position"]
    goal_order = ep_info.get("goal_order") or ep_info.get("phase1_goal_ids", [])
    goal_id_to_object_id = ep_info.get("goal_id_to_object_id", {})
    goal_positions_3d = ep_info.get("goal_positions_3d", {})
    path_waypoints_3d = ep_info.get("path_waypoints_3d")
    phase1_goals = ep_info.get("phase1_goals", [])

    if path_waypoints_3d and len(path_waypoints_3d) >= 2:
        path_positions_3d = list(path_waypoints_3d)
    else:
        path_positions_3d = [start_3d]
        for gid in goal_order:
            if gid in goal_positions_3d:
                path_positions_3d.append(goal_positions_3d[gid])
            elif gid in objects and "center" in objects[gid]:
                path_positions_3d.append(grid_2d_to_3d(objects[gid]["center"]))
            else:
                entry = final.get(gid, {})
                if "base" in entry:
                    base = json.loads(entry["base"])
                    path_positions_3d.append(grid_2d_to_3d(base["center"]))

    goal_labels = ["start"]
    if phase1_goals and goal_order:
        gid_to_label = {g["object_id"]: g.get("label", g["object_id"]) for g in phase1_goals}
        for gid in goal_order:
            oid = goal_id_to_object_id.get(gid, gid)
            label = gid_to_label.get(oid, oid)
            goal_labels.append(f"{gid} ({oid})" if oid != gid else gid)
    else:
        for gid in goal_order:
            oid = goal_id_to_object_id.get(gid, gid)
            goal_labels.append(f"{gid} ({oid})")

    return path_positions_3d, goal_labels, ep_info, final


def _dialogue_turn_frame_idx(t: Dict[str, Any]) -> Optional[int]:
    """Align dialogue turn to path pose / video frame (generate_metadata_dialogue / build_unified_timeline)."""
    for key in ("frame_idx", "frame_start", "path_pose_index_start"):
        v = t.get(key)
        if v is None:
            continue
        try:
            return int(v)
        except (TypeError, ValueError):
            continue
    return None


def load_dialogue_data(ep_dir: Path) -> Optional[dict]:
    """Load per-frame dialogue for video overlay.

    Prefers ``dialogue_metadata.json`` (``turns`` from generate_metadata_dialogue.py),
    then falls back to legacy ``dialogue.json``.
    """
    dm = ep_dir / "dialogue_metadata.json"
    if dm.is_file():
        try:
            data = json.loads(dm.read_text(encoding="utf-8"))
            turns = data.get("turns")
            if isinstance(turns, list) and turns:
                normalized: List[Dict[str, Any]] = []
                for t in turns:
                    if not isinstance(t, dict):
                        continue
                    fi = _dialogue_turn_frame_idx(t)
                    if fi is None:
                        continue
                    nt = dict(t)
                    nt["frame_idx"] = fi
                    normalized.append(nt)
                if normalized:
                    return {
                        "turns": normalized,
                        "source": "dialogue_metadata.json",
                        "timeline_fps": (data.get("timeline") or {}).get("fps"),
                    }
        except Exception:
            pass

    p = ep_dir / "dialogue.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def index_dialogue_turns_by_frame_idx(dialogue: Optional[dict]) -> Dict[int, list]:
    """Map {frame_idx -> [turn, ...]} for fast lookup during rendering."""
    if not dialogue:
        return {}
    out: Dict[int, list] = {}
    turns = dialogue.get("turns") or []
    for t in turns:
        if not isinstance(t, dict):
            continue
        idx = _dialogue_turn_frame_idx(t)
        if idx is None:
            continue
        out.setdefault(idx, []).append(t)
    return out


def get_accumulated_dialogue_up_to_frame(dialogue: Optional[dict], max_frame_idx: int) -> List[dict]:
    """Return all turns with frame index <= max_frame_idx in path order (for cumulative display)."""
    if not dialogue:
        return []
    turns = dialogue.get("turns") or []
    bucket: List[Tuple[int, int, Dict[str, Any]]] = []
    for i, t in enumerate(turns):
        if not isinstance(t, dict):
            continue
        idx = _dialogue_turn_frame_idx(t)
        if idx is None:
            continue
        if idx <= max_frame_idx:
            bucket.append((idx, i, t))
    bucket.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in bucket]


def find_scene_files(scene_id: str, hm3d_root: Path) -> Optional[Tuple[Path, Path, str]]:
    """Find scene_glb, semantic_txt, scene_id_in_dataset. Returns None if not found."""
    scene_dirs = list(hm3d_root.glob(f"*-{scene_id}"))
    if not scene_dirs:
        scene_dirs = list(hm3d_root.glob(f"*{scene_id}*"))
    if not scene_dirs:
        return None
    scene_dir = scene_dirs[0]
    scene_glb = scene_dir / f"{scene_id}.basis.glb"
    if not scene_glb.exists():
        scene_glb = scene_dir / f"{scene_dir.name}.basis.glb"
    semantic_txt = scene_dir / f"{scene_id}.semantic.txt"
    if not semantic_txt.exists():
        semantic_txt = scene_dir / f"{scene_dir.name}.semantic.txt"
    if not scene_glb.exists() or not semantic_txt.exists():
        return None
    scene_id_in_dataset = f"{scene_dir.name}/{scene_glb.name}"
    return (scene_glb, semantic_txt, scene_id_in_dataset)


def compute_multi_segment_path(
    pathfinder,
    start_pos: list,
    goal_positions: list,
) -> List[Tuple[float, float, float]]:
    """Compute shortest path through start -> goal1 -> goal2 -> ... Snap to navigable."""
    import numpy as np

    all_points = []
    current = np.array(start_pos, dtype=np.float32)
    if not pathfinder.is_navigable(current):
        current = np.array(pathfinder.snap_point(current), dtype=np.float32)

    for goal_pos in goal_positions:
        target = np.array(goal_pos, dtype=np.float32)
        if not pathfinder.is_navigable(target):
            target = np.array(pathfinder.snap_point(target), dtype=np.float32)
        path = __import__("habitat_sim").ShortestPath()
        path.requested_start = current
        path.requested_end = target
        found = pathfinder.find_path(path)
        if found and path.points:
            pts = list(path.points)
            if all_points and len(pts) > 1:
                all_points.extend(pts[1:])
            else:
                all_points.extend(pts)
            current = np.array(pts[-1], dtype=np.float32)
        else:
            # No path: add straight line as fallback (may not be on navmesh)
            all_points.append(tuple(target))
            current = target

    return all_points


def sample_waypoints(path_points: list, max_waypoints: int = 30) -> list:
    """Subsample path to at most max_waypoints (include start and end)."""
    import numpy as np
    if len(path_points) <= max_waypoints:
        return path_points
    indices = np.linspace(0, len(path_points) - 1, max_waypoints, dtype=int)
    return [path_points[i] for i in indices]


def _frame_to_rgb_uint8(f, bgr_to_rgb: bool = False) -> "np.ndarray":
    """Convert frame to (H, W, 3) uint8 RGB. Habitat-Sim usually returns RGB; if frames look blue/green, try --bgr_convert."""
    import numpy as np
    arr = np.asarray(f).squeeze()
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    arr = arr[:, :, :3].copy()
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.1 else np.clip(arr, 0, 255).astype(np.uint8)
    if bgr_to_rgb:
        try:
            import cv2
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        except (ImportError, Exception):
            pass
    return arr


def _quat_to_rotation_matrix_3x3(q: list) -> np.ndarray:
    """Quaternion [x, y, z, w] -> 3x3 rotation matrix (Habitat convention)."""
    import numpy as np
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


def _quat_normalize_xyzw(q: np.ndarray) -> np.ndarray:
    import numpy as np

    v = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return v / n


def _quat_mul_xyzw(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Hamilton product, both [x, y, z, w]."""
    import numpy as np

    ax, ay, az, aw = [float(x) for x in qa.reshape(4)]
    bx, by, bz, bw = [float(x) for x in qb.reshape(4)]
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_yaw_world_y(delta_yaw: float) -> np.ndarray:
    """World-space rotation about +Y by delta_yaw (radians), xyzw."""
    import numpy as np

    h = float(delta_yaw) * 0.5
    return np.array([0.0, np.sin(h), 0.0, np.cos(h)], dtype=np.float64)


def _agent_forward_xz_from_quat_xyzw(rot: list) -> np.ndarray:
    """Unit forward in XZ from Habitat agent quaternion (local forward [0,0,-1])."""
    import numpy as np

    R = _quat_to_rotation_matrix_3x3(rot)
    f = R @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    f[1] = 0.0
    n = float(np.linalg.norm(f))
    if n < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return f / n


def _horizontal_signed_angle(from_xz: np.ndarray, to_xz: np.ndarray) -> float:
    """Signed yaw from `from` to `to` in XZ (Y-up), radians."""
    import numpy as np

    a = np.asarray(from_xz, dtype=np.float64).reshape(3)
    b = np.asarray(to_xz, dtype=np.float64).reshape(3)
    a[1] = b[1] = 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    a = a / na
    b = b / nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    cross_y = float(a[0] * b[2] - a[2] * b[0])
    return float(np.arctan2(cross_y, dot))


def expand_keyframe_poses_low_level(
    keyframes: List[Dict[str, Any]],
    pathfinder: Any,
    *,
    forward_m: float = 0.25,
    turn_deg: float = 30.0,
    position_tol: float = 0.12,
    max_steps_per_segment: int = 20000,
    stagnation_limit: int = 80,
) -> List[Dict[str, Any]]:
    """Insert intermediate poses: move forward ``forward_m`` or turn ``turn_deg`` toward next keyframe.

    Uses Habitat agent convention (forward = local -Z projected to XZ). Each output pose includes
    ``_path_pose_idx`` = index of the latest original keyframe reached (for dialogue / overlay sync).
    """
    import numpy as np

    if not keyframes:
        return []

    can_snap = pathfinder is not None and getattr(pathfinder, "is_loaded", False)

    def _snap(pos3: np.ndarray) -> np.ndarray:
        p = np.array(pos3, dtype=np.float64).reshape(3)
        if can_snap:
            try:
                sp = pathfinder.snap_point(np.array(p, dtype=np.float32))
                if sp is not None:
                    return np.array(sp, dtype=np.float64)
            except Exception:
                pass
        return p

    turn_rad = float(np.radians(float(turn_deg)))
    out: List[Dict[str, Any]] = []

    def _append_pose(pos: np.ndarray, rot_xyzw: list, kidx: int) -> None:
        rot4 = list(rot_xyzw)
        if len(rot4) != 4:
            rot4 = [0.0, 0.0, 0.0, 1.0]
        entry = {
            "position": [float(pos[0]), float(pos[1]), float(pos[2])],
            "rotation": [float(rot4[0]), float(rot4[1]), float(rot4[2]), float(rot4[3])],
            "_path_pose_idx": int(kidx),
        }
        if out:
            prev = out[-1]
            same_p = all(
                abs(float(entry["position"][j]) - float(prev["position"][j])) < 1e-4 for j in range(3)
            )
            same_r = all(
                abs(float(entry["rotation"][j]) - float(prev["rotation"][j])) < 1e-4 for j in range(4)
            )
            if same_p and same_r:
                return
        out.append(entry)

    k0 = keyframes[0]
    r0 = k0.get("rotation") or [0.0, 0.0, 0.0, 1.0]
    if len(r0) != 4:
        r0 = [0.0, 0.0, 0.0, 1.0]
    p0 = _snap(np.array(k0["position"][:3], dtype=np.float64))
    _append_pose(p0, r0, 0)

    for seg_i in range(len(keyframes) - 1):
        goal = keyframes[seg_i + 1]
        gpos = np.array(goal["position"][:3], dtype=np.float64)
        grot = goal.get("rotation") or [0.0, 0.0, 0.0, 1.0]
        if len(grot) != 4:
            grot = [0.0, 0.0, 0.0, 1.0]

        cur_pos = np.array(out[-1]["position"][:3], dtype=np.float64)
        cur_rot = list(out[-1]["rotation"])
        if len(cur_rot) != 4:
            cur_rot = [0.0, 0.0, 0.0, 1.0]
        cur_rot_np = _quat_normalize_xyzw(np.array(cur_rot, dtype=np.float64))

        steps = 0
        stagn = 0
        last_dist = float("inf")

        while steps < max_steps_per_segment:
            steps += 1
            cur_pos = _snap(cur_pos)
            to_g = gpos - cur_pos
            to_g[1] = 0.0
            dist = float(np.linalg.norm(to_g))
            if dist <= float(position_tol):
                break
            if dist >= last_dist - 1e-5:
                stagn += 1
            else:
                stagn = 0
            last_dist = dist
            if stagn >= stagnation_limit:
                break

            to_dir = to_g / max(dist, 1e-8)
            fwd = _agent_forward_xz_from_quat_xyzw(cur_rot_np.tolist())
            angle = _horizontal_signed_angle(fwd, to_dir)

            if abs(angle) > float(np.radians(2.0)):
                step_turn = float(np.sign(angle)) * min(abs(angle), turn_rad)
                dq = _quat_yaw_world_y(step_turn)
                cur_rot_np = _quat_normalize_xyzw(_quat_mul_xyzw(dq, cur_rot_np))
                cur_rot = cur_rot_np.tolist()
                _append_pose(cur_pos, cur_rot, seg_i)
                continue

            step_lin = min(float(forward_m), max(dist - float(position_tol) * 0.5, 0.0))
            if step_lin < 1e-6:
                break
            new_pos = cur_pos + fwd * step_lin
            new_pos[1] = float(cur_pos[1])
            cur_pos = _snap(new_pos)
            _append_pose(cur_pos, cur_rot, seg_i)

        gpos_snapped = _snap(gpos)
        _append_pose(gpos_snapped, grot, seg_i + 1)

    return out


def encode_path_poses_as_low_level_actions(
    keyframes: List[Dict[str, Any]],
    pathfinder: Any = None,
    *,
    forward_m: float = 0.25,
    turn_deg: float = 30.0,
    position_tol: float = 0.12,
    max_steps_per_segment: int = 20000,
    stagnation_limit: int = 80,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Discrete actions between consecutive ``path_poses`` keyframes (same kinematics as ``expand_keyframe_poses_low_level``).

    Each action is ``{"action": "forward", "meters": ...}`` or
    ``{"action": "turn_left"|"turn_right", "degrees": ...}``.
    After each segment the internal state snaps to the next keyframe (position/rotation); that snap is not emitted as an action.
    """
    if not keyframes:
        return [], {
            "schema_version": 1,
            "forward_m": forward_m,
            "turn_deg": turn_deg,
            "position_tol": position_tol,
            "num_actions": 0,
            "stagnation_segments": [],
            "max_steps_exceeded_segments": [],
        }

    can_snap = pathfinder is not None and getattr(pathfinder, "is_loaded", False)

    def _snap(pos3: np.ndarray) -> np.ndarray:
        p = np.array(pos3, dtype=np.float64).reshape(3)
        if can_snap:
            try:
                sp = pathfinder.snap_point(np.array(p, dtype=np.float32))
                if sp is not None:
                    return np.array(sp, dtype=np.float64)
            except Exception:
                pass
        return p

    turn_rad = float(np.radians(float(turn_deg)))
    actions: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "schema_version": 1,
        "forward_m": float(forward_m),
        "turn_deg": float(turn_deg),
        "position_tol": float(position_tol),
        "stagnation_segments": [],
        "max_steps_exceeded_segments": [],
    }

    k0 = keyframes[0]
    r0 = k0.get("rotation") or [0.0, 0.0, 0.0, 1.0]
    if len(r0) != 4:
        r0 = [0.0, 0.0, 0.0, 1.0]
    cur_pos = _snap(np.array(k0["position"][:3], dtype=np.float64))
    cur_rot_np = _quat_normalize_xyzw(np.array(r0, dtype=np.float64))

    for seg_i in range(len(keyframes) - 1):
        goal = keyframes[seg_i + 1]
        gpos = np.array(goal["position"][:3], dtype=np.float64)
        grot = goal.get("rotation") or [0.0, 0.0, 0.0, 1.0]
        if len(grot) != 4:
            grot = [0.0, 0.0, 0.0, 1.0]

        steps = 0
        stagn = 0
        last_dist = float("inf")

        while steps < max_steps_per_segment:
            steps += 1
            cur_pos = _snap(cur_pos)
            to_g = gpos - cur_pos
            to_g[1] = 0.0
            dist = float(np.linalg.norm(to_g))
            if dist <= float(position_tol):
                break
            if dist >= last_dist - 1e-5:
                stagn += 1
            else:
                stagn = 0
            last_dist = dist
            if stagn >= stagnation_limit:
                meta["stagnation_segments"].append(int(seg_i))
                break

            to_dir = to_g / max(dist, 1e-8)
            fwd = _agent_forward_xz_from_quat_xyzw(cur_rot_np.tolist())
            angle = _horizontal_signed_angle(fwd, to_dir)

            if abs(angle) > float(np.radians(2.0)):
                step_turn = float(np.sign(angle)) * min(abs(angle), turn_rad)
                dq = _quat_yaw_world_y(step_turn)
                cur_rot_np = _quat_normalize_xyzw(_quat_mul_xyzw(dq, cur_rot_np))
                deg_mag = float(np.degrees(abs(step_turn)))
                if deg_mag >= 1e-4:
                    act = "turn_left" if step_turn > 0 else "turn_right"
                    actions.append({"action": act, "degrees": round(deg_mag, 6)})
                continue

            step_lin = min(float(forward_m), max(dist - float(position_tol) * 0.5, 0.0))
            if step_lin < 1e-6:
                break
            new_pos = cur_pos + fwd * step_lin
            new_pos[1] = float(cur_pos[1])
            cur_pos = _snap(new_pos)
            actions.append({"action": "forward", "meters": float(round(step_lin, 6))})
        else:
            meta["max_steps_exceeded_segments"].append(int(seg_i))

        gpos_snapped = _snap(gpos)
        cur_pos = gpos_snapped
        cur_rot_np = _quat_normalize_xyzw(np.array(grot, dtype=np.float64))

    meta["num_actions"] = len(actions)
    return actions, meta


def _filter_semantic_mask_by_depth(
    mask: np.ndarray,
    depth: np.ndarray,
    obj_pos_3d: list,
    cam_pos: list,
    cam_rot_quat: list,
    h: int = 480,
    w: int = 640,
    hfov_deg: float = 90,
    max_dist_to_obj: float = 0.6,
    sensor_offset: tuple = (0.0, 0.88, 0.0),
) -> np.ndarray:
    """Keep only mask pixels whose unprojected 3D position is near obj_pos_3d (excludes mirrors/walls)."""
    fx = w / (2 * np.tan(np.radians(hfov_deg) / 2))
    fy = fx
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    R = _quat_to_rotation_matrix_3x3(cam_rot_quat)
    offset = np.array(sensor_offset, dtype=np.float64)
    cam_origin = R @ offset + np.array(cam_pos, dtype=np.float64)
    obj = np.array(obj_pos_3d, dtype=np.float64)
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    d = np.asarray(depth[ys, xs], dtype=np.float64)
    valid = np.isfinite(d) & (d > 0)
    if not np.any(valid):
        return np.zeros_like(mask, dtype=np.uint8)
    u = xs.astype(np.float64)
    v = ys.astype(np.float64)
    p_cam_x = (u - cx) * d / fx
    p_cam_y = (v - cy) * d / fy
    p_cam_z = -d
    p_cam = np.stack([p_cam_x, p_cam_y, p_cam_z], axis=1)
    p_world = (R @ p_cam.T).T + cam_origin
    dist = np.linalg.norm(p_world - obj, axis=1)
    keep = valid & (dist <= max_dist_to_obj)
    out = np.zeros_like(mask, dtype=np.uint8)
    out[ys[keep], xs[keep]] = 1
    return out


# BGR colors distinguishing speakers (bright, easily separable palette)
_SPEAKER_COLORS_BGR = [
    (255, 180, 100),   # e.g., Nora: blue family
    (180, 255, 140),   # e.g., Elijah: green
    (255, 140, 255),   # e.g., Ava: magenta
    (140, 255, 255),   # e.g., robot: yellow/cyan
    (200, 200, 255),   # light purple
    (255, 220, 180),   # light orange
]


def _speaker_to_color(speaker: str) -> tuple:
    """Consistent BGR color per speaker (by name hash)."""
    key = (speaker or "?").strip().lower()
    idx = hash(key) % len(_SPEAKER_COLORS_BGR)
    return _SPEAKER_COLORS_BGR[idx]


def _find_dialogue_font_path(*, bold: bool = False) -> Optional[str]:
    """Find a TrueType/OpenType font with broad Unicode coverage for dialogue text."""
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/local/share/fonts/NotoSansCJK-Bold.ttc" if bold else "/usr/local/share/fonts/NotoSansCJK-Regular.ttc",
    ]
    for p in candidates:
        if p and Path(p).is_file():
            return p
    return None


def _make_dialogue_panel_image(
    h: int,
    ref_w: int,
    accumulated_turns: list,
    scale: float = 0.5,
    dy: int = 22,
    panel_width: Optional[int] = None,
) -> "np.ndarray":
    """Create a standalone dialogue panel image (h x panel_w x 3). Speaker-colored text, improved visibility."""
    try:
        import numpy as np
    except ImportError:
        return np.zeros((h, 200, 3), dtype=np.uint8)
    try:
        import cv2
    except ImportError:
        cv2 = None

    # OpenCV Hershey fonts render many Unicode punctuation/codepoints as '?'.
    # Use PIL + TrueType for the dialogue panel when available; keep cv2 as fallback.
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        Image = ImageDraw = ImageFont = None

    font = cv2.FONT_HERSHEY_SIMPLEX if cv2 is not None else None
    panel_w = int(panel_width) if panel_width and panel_width > 0 else min(900, max(520, int(0.8 * ref_w)))
    x0 = 10
    text_right_pad = 12
    text_max_w = max(120, panel_w - x0 - text_right_pad)
    line_height = max(18, int(dy * 0.95))
    header_h = line_height + 8
    thick = max(1, int(round(scale * 2)))
    text_scale = max(0.5, scale * 0.9)
    max_visible_lines = max(1, (h - header_h - 20) // line_height)

    pil_font = None
    pil_header_font = None
    if ImageFont is not None:
        font_size = max(14, int(round(text_scale * 28)))
        header_font_size = max(15, int(round(scale * 30)))
        font_path = _find_dialogue_font_path()
        bold_font_path = _find_dialogue_font_path(bold=True) or font_path
        try:
            if font_path:
                pil_font = ImageFont.truetype(font_path, font_size)
            if bold_font_path:
                pil_header_font = ImageFont.truetype(bold_font_path, header_font_size)
        except Exception:
            pil_font = None
            pil_header_font = None

    if pil_font is not None and pil_header_font is not None and Image is not None and ImageDraw is not None:
        def _text_width(s: str) -> int:
            # textbbox handles Unicode and TrueType metrics.
            bbox = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), s, font=pil_font)
            return int(bbox[2] - bbox[0])

        def _wrap_text_to_panel(text: str) -> List[str]:
            """Word-wrap by actual rendered pixel width so turns are not clipped."""
            words = str(text or "").split()
            if not words:
                return []
            lines: List[str] = []
            cur = ""
            for word in words:
                candidate = word if not cur else f"{cur} {word}"
                if _text_width(candidate) <= text_max_w:
                    cur = candidate
                    continue
                if cur:
                    lines.append(cur)
                    cur = ""
                if _text_width(word) <= text_max_w:
                    cur = word
                else:
                    piece = ""
                    for ch in word:
                        candidate_piece = piece + ch
                        if piece and _text_width(candidate_piece) > text_max_w:
                            lines.append(piece)
                            piece = ch
                        else:
                            piece = candidate_piece
                    cur = piece
            if cur:
                lines.append(cur)
            return lines

        img = Image.new("RGB", (panel_w, h), (38, 38, 48))
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, panel_w, header_h + 4), fill=(55, 55, 70))
        draw.text(
            (x0, max(2, header_h - line_height + 2)),
            "Dialogue",
            font=pil_header_font,
            fill=(255, 255, 255),
        )

        turn_groups: List[List[Tuple[str, str]]] = []
        for t in accumulated_turns:
            if not isinstance(t, dict):
                continue
            speaker = str(t.get("speaker", "?")).strip()
            text = str(t.get("text", "")).replace("\n", " ").strip()
            if not text:
                continue
            wrapped = _wrap_text_to_panel(f"{speaker}: {text}")
            if wrapped:
                turn_groups.append([(line, speaker) for line in wrapped])

        lines_with_speaker: List[Tuple[str, str]] = []
        used_lines = 0
        omitted = 0
        for group in reversed(turn_groups):
            group_len = len(group)
            if group_len > max_visible_lines:
                lines_with_speaker = group[-max_visible_lines:]
                omitted = len(turn_groups) - 1
                used_lines = len(lines_with_speaker)
                break
            if used_lines + group_len > max_visible_lines:
                omitted += 1
                continue
            lines_with_speaker = group + lines_with_speaker
            used_lines += group_len
        if omitted > 0 and lines_with_speaker:
            marker = f"... ({omitted} earlier turn{'s' if omitted != 1 else ''})"
            lines_with_speaker = [(marker, "")] + lines_with_speaker
            if len(lines_with_speaker) > max_visible_lines:
                lines_with_speaker = [lines_with_speaker[0]] + lines_with_speaker[-max_visible_lines + 1 :]

        y = header_h + 10
        neutral_color = (200, 200, 210)
        for line, speaker in lines_with_speaker:
            if y + line_height > h - 10:
                break
            bgr = _speaker_to_color(speaker) if speaker else neutral_color
            rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
            draw.text(
                (x0, y - max(0, int(line_height * 0.75))),
                line,
                font=pil_font,
                fill=rgb,
                stroke_width=max(1, thick),
                stroke_fill=(20, 20, 20),
            )
            y += line_height
        return np.asarray(img, dtype=np.uint8)[:, :, ::-1].copy()

    if cv2 is None or font is None:
        return np.full((h, panel_w, 3), (38, 38, 48), dtype=np.uint8)

    def _text_width(s: str) -> int:
        return int(cv2.getTextSize(s, font, text_scale, thick)[0][0])

    def _wrap_text_to_panel(text: str) -> List[str]:
        """Word-wrap by actual rendered pixel width so turns are not clipped."""
        words = str(text or "").split()
        if not words:
            return []
        lines: List[str] = []
        cur = ""
        for word in words:
            candidate = word if not cur else f"{cur} {word}"
            if _text_width(candidate) <= text_max_w:
                cur = candidate
                continue
            if cur:
                lines.append(cur)
                cur = ""
            # Long unbroken token: split conservatively by characters.
            if _text_width(word) <= text_max_w:
                cur = word
            else:
                piece = ""
                for ch in word:
                    candidate_piece = piece + ch
                    if piece and _text_width(candidate_piece) > text_max_w:
                        lines.append(piece)
                        piece = ch
                    else:
                        piece = candidate_piece
                cur = piece
        if cur:
            lines.append(cur)
        return lines

    # panel background: darker for better text contrast
    panel = np.full((h, panel_w, 3), (38, 38, 48), dtype=np.uint8)
    # slightly separate the header area
    cv2.rectangle(panel, (0, 0), (panel_w, header_h + 4), (55, 55, 70), -1)
    cv2.putText(panel, "Dialogue", (x0, header_h), font, scale, (255, 255, 255), thick)

    # Keep turns as groups so truncation never shows a partial turn.
    turn_groups: List[List[Tuple[str, str]]] = []
    for t in accumulated_turns:
        if not isinstance(t, dict):
            continue
        speaker = str(t.get("speaker", "?")).strip()
        text = str(t.get("text", "")).replace("\n", " ").strip()
        if not text:
            continue
        wrapped = _wrap_text_to_panel(f"{speaker}: {text}")
        if wrapped:
            turn_groups.append([(line, speaker) for line in wrapped])

    lines_with_speaker: List[Tuple[str, str]] = []
    used_lines = 0
    omitted = 0
    for group in reversed(turn_groups):
        group_len = len(group)
        if group_len > max_visible_lines:
            # Current/last turn can be taller than the panel. Show as much as possible,
            # but keep wrapping rather than clipping horizontally.
            lines_with_speaker = group[-max_visible_lines:]
            omitted = len(turn_groups) - 1
            used_lines = len(lines_with_speaker)
            break
        if used_lines + group_len > max_visible_lines:
            omitted += 1
            continue
        lines_with_speaker = group + lines_with_speaker
        used_lines += group_len
    if omitted > 0 and lines_with_speaker:
        marker = f"... ({omitted} earlier turn{'s' if omitted != 1 else ''})"
        lines_with_speaker = [(marker, "")] + lines_with_speaker
        if len(lines_with_speaker) > max_visible_lines:
            lines_with_speaker = [lines_with_speaker[0]] + lines_with_speaker[-max_visible_lines + 1 :]

    y = header_h + 10
    neutral_color = (200, 200, 210)
    for line, speaker in lines_with_speaker:
        if y + line_height > h - 10:
            break
        color = _speaker_to_color(speaker) if speaker else neutral_color
        # readability: draw a black outline first, then the colored text
        cv2.putText(panel, line, (x0, y), font, text_scale, (20, 20, 20), thick + 1)
        cv2.putText(panel, line, (x0, y), font, text_scale, color, thick)
        y += line_height
    return panel


def _observed_row_covers_waypoint_window(o: dict, low: int, high: int) -> bool:
    """True if this observed_list row actually matches a path pose index in [low, high]."""
    raw = o.get("observed_path_pose_indices")
    if isinstance(raw, list) and raw:
        for i in raw:
            ii = int(i)
            if low <= ii <= high:
                return True
        return False
    lo = int(o.get("first_waypoint_idx", -1))
    hi = int(o.get("last_waypoint_idx", -1))
    return lo <= high and hi >= low


def _draw_goals_observed_overlay(
    frame: np.ndarray,
    waypoint_idx: int,
    ep_info: dict,
    semantic_frame: Optional["np.ndarray"] = None,
    depth_frame: Optional["np.ndarray"] = None,
    camera_pose: Optional[dict] = None,
    waypoint_display_radius: Optional[int] = None,
    draw_coverage_mask: bool = False,
) -> None:
    """Draw goals and observed objects on frame (RGB). Dialogue is drawn as a separate panel in save_path_video.

    waypoint_display_radius: when the video subsamples the path, widen the interval and show observed objects overlapping it.
    draw_coverage_mask: if True, overlays the semantic masks used for coverage computation in translucent color.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return
    phase1_goals = ep_info.get("phase1_goals", [])
    observed_list = ep_info.get("observed_list", [])
    # observed objects are filtered to the agent path's floor. path_ref_y is the path's floor Y (not a goal's Y)
    path_ref_y = None
    if camera_pose and camera_pose.get("position") and len(camera_pose["position"]) >= 2:
        path_ref_y = float(camera_pose["position"][1])
    elif ep_info.get("path_waypoints_3d") and len(ep_info["path_waypoints_3d"]) > 0 and len(ep_info["path_waypoints_3d"][0]) >= 2:
        path_ref_y = float(ep_info["path_waypoints_3d"][0][1])
    elif phase1_goals and phase1_goals[0].get("position") and len(phase1_goals[0]["position"]) >= 2:
        path_ref_y = float(phase1_goals[0]["position"][1])
    floor_tolerance = 0.6
    radius = waypoint_display_radius if waypoint_display_radius is not None and waypoint_display_radius > 0 else 0
    low = waypoint_idx - radius
    high = waypoint_idx + radius
    # observed objects: only when actually observed path_pose indices overlap [low, high] (no contiguity assumed)
    visible_here = [
        o for o in observed_list
        if _observed_row_covers_waypoint_window(o, low, high)
        and (path_ref_y is None or (o.get("position") and len(o["position"]) >= 2 and abs(float(o["position"][1]) - path_ref_y) <= floor_tolerance))
    ]

    # goals (G): waypoint index where the path reaches each goal
    path_wp = ep_info.get("path_waypoints_3d") or []
    goal_visit_waypoint_idx = []
    goal_visit_dist_m = 3.0
    for g in phase1_goals:
        pos = g.get("position")
        if not pos or len(pos) < 3:
            goal_visit_waypoint_idx.append(len(path_wp))
            continue
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        found = len(path_wp)
        for k, pt in enumerate(path_wp):
            if len(pt) < 3:
                continue
            d2 = (pt[0] - px) ** 2 + (pt[1] - py) ** 2 + (pt[2] - pz) ** 2
            if d2 < goal_visit_dist_m * goal_visit_dist_m:
                found = k
                break
        goal_visit_waypoint_idx.append(found)

    # show only the current goal: the first goal not yet reached (or being reached).
    current_goal_idx = next(
        (gi for gi, visit_idx in enumerate(goal_visit_waypoint_idx) if waypoint_idx <= visit_idx),
        None,
    )
    current_goal = (
        phase1_goals[current_goal_idx]
        if current_goal_idx is not None and current_goal_idx < len(phase1_goals)
        else None
    )

    h, w = frame.shape[0], frame.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, min(0.7, w / 800))
    thick = max(1, int(round(scale * 2)))
    dy = int(22 * scale)
    x0, y0 = 8, dy + 8

    cam_pos = camera_pose.get("position", []) if camera_pose else []
    cam_rot = camera_pose.get("rotation", []) if camera_pose else []
    has_cam = len(cam_pos) >= 3 and len(cam_rot) >= 4
    if has_cam:
        fx = w / (2 * np.tan(np.radians(90) / 2))
        fy = fx
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        R = _quat_to_rotation_matrix_3x3(cam_rot)
        cam_origin = R @ np.array([0.0, 0.88, 0.0], dtype=np.float64) + np.array(cam_pos, dtype=np.float64)

    def _project_to_2d(pos):
        """Project an object's 3D position into 2D (iu, iv) with the current camera. Returns (iu, iv) when on-screen, else None."""
        if not has_cam or not pos or len(pos) < 3:
            return None
        p_world = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
        p_cam = R.T @ (p_world - cam_origin)
        if p_cam[2] >= -0.05:
            return None
        u = cx + fx * p_cam[0] / (-p_cam[2])
        v = cy + fy * p_cam[1] / (-p_cam[2])
        iu, iv = int(round(u)), int(round(v))
        if 0 <= iu < w and 0 <= iv < h:
            return (iu, iv)
        return None

    # translucent overlay of coverage semantic masks (draw_coverage_mask=True): shows both observed_list objects and goals
    # excludes other instances with the same semantic_id: only fill the connected component containing the 2D projection point
    objects_for_mask = list(visible_here) if visible_here else []
    oid_to_semantic_id = {o["object_id"]: o["semantic_id"] for o in observed_list if o.get("semantic_id") is not None}
    for g in phase1_goals:
        oid = g.get("object_id")
        if not oid:
            continue
        sid = g.get("semantic_id") or oid_to_semantic_id.get(oid)
        if sid is None:
            continue
        if not any(obj.get("object_id") == oid for obj in objects_for_mask):
            objects_for_mask.append({**g, "semantic_id": int(sid)})
    if draw_coverage_mask and objects_for_mask and semantic_frame is not None:
        sem = np.asarray(semantic_frame).squeeze()
        if sem.ndim == 2:
            if sem.shape[0] != h or sem.shape[1] != w:
                yy = np.linspace(0, sem.shape[0] - 1, h).astype(np.intp)
                xx = np.linspace(0, sem.shape[1] - 1, w).astype(np.intp)
                sem = np.asarray(sem)[np.ix_(yy, xx)]
            mask_combined = np.zeros((h, w), dtype=bool)
            for o in objects_for_mask:
                sid = o.get("semantic_id")
                if sid is None:
                    continue
                sid = int(sid)
                obj_mask = (sem == sid)
                if not obj_mask.any():
                    continue
                seed_uv = _project_to_2d(o.get("position"))
                if seed_uv is not None:
                    iu, iv = seed_uv
                    if obj_mask[iv, iu]:
                        num_labels, labels = cv2.connectedComponents(obj_mask.astype(np.uint8))
                        seed_label = labels[iv, iu]
                        if seed_label != 0:
                            mask_combined |= (labels == seed_label)
                            continue
                # if no camera or the projection point is not that sid: use the whole sid mask (previous behavior)
                mask_combined |= obj_mask
            if mask_combined.any():
                overlay = np.zeros_like(frame)
                overlay[mask_combined] = [0, 255, 255]
                frame[:] = (frame.astype(np.float32) * 0.65 + overlay.astype(np.float32) * 0.35).clip(0, 255).astype(np.uint8)

    # goals (phase1): project only the current goal 3D -> 2D and draw circle + marker + label
    if has_cam and current_goal is not None:
        for gi, g in ((current_goal_idx, current_goal),):
            pos = g.get("position")
            if not pos or len(pos) < 3:
                continue
            p_world = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
            p_cam = R.T @ (p_world - cam_origin)
            if p_cam[2] >= -0.05:
                continue
            u = cx + fx * p_cam[0] / (-p_cam[2])
            v = cy + fy * p_cam[1] / (-p_cam[2])
            if 0 <= u < w and 0 <= v < h:
                iu, iv = int(round(u)), int(round(v))
                color_goal = (100, 255, 100)
                cv2.circle(frame, (iu, iv), 18, color_goal, 2)
                cv2.putText(frame, f"G{gi}", (iu - 12, iv + 6), font, 0.6, color_goal, thick)
                short = (g.get("label") or g.get("object_id", ""))[:18]
                if short:
                    cv2.putText(frame, short, (iu - 30, iv - 22), font, 0.4, color_goal, 1)

        for oi, o in enumerate(visible_here):
            pos = o.get("position")
            if not pos or len(pos) < 3:
                continue
            p_world = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
            p_cam = R.T @ (p_world - cam_origin)
            if p_cam[2] >= -0.05:
                continue
            u = cx + fx * p_cam[0] / (-p_cam[2])
            v = cy + fy * p_cam[1] / (-p_cam[2])
            if 0 <= u < w and 0 <= v < h:
                iu, iv = int(round(u)), int(round(v))
                color_obs = (255, 255, 0)  # bright cyan in BGR
                r = 22
                cv2.circle(frame, (iu, iv), r + 2, (0, 0, 0), 4)   # black outline for visibility
                cv2.circle(frame, (iu, iv), r, color_obs, 4)
                cv2.putText(frame, f"O{oi}", (iu - 12, iv + 6), font, 0.7, (0, 0, 0), 2)
                cv2.putText(frame, f"O{oi}", (iu - 12, iv + 6), font, 0.7, color_obs, 1)
                short = (o.get("label") or o.get("object_id", "?"))[:18]
                if short:
                    cv2.putText(frame, short, (iu - 30, iv - 26), font, 0.5, (0, 0, 0), 2)
                    cv2.putText(frame, short, (iu - 30, iv - 26), font, 0.5, color_obs, 1)

    # top strip: only the current goal and the objects observed here
    n_lines = 3 + min(10, max(1, len(visible_here)))
    strip_h = min(h // 2, max(80, n_lines * dy + 20))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, strip_h), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    # Current goal only.
    cv2.putText(frame, "Current goal:", (x0, y0), font, scale, (255, 255, 200), thick)
    y0 += dy
    if current_goal is not None:
        label = (current_goal.get("label") or current_goal.get("object_id", ""))[:55]
        if len((current_goal.get("label") or "")) > 55:
            label += "..."
    else:
        label = "(all phase1 goals reached)"
    cv2.putText(frame, label, (x0, y0), font, scale * 0.85, (200, 255, 200), thick)
    y0 += dy
    y0 += 4
    cv2.putText(frame, "Observed here:", (x0, y0), font, scale, (255, 255, 0), thick)
    y0 += dy
    for o in visible_here[:8]:
        lab = (o.get("label") or o.get("object_id", "?"))
        lab = (lab[:42] + "...") if len(lab) > 42 else lab
        cv2.putText(frame, lab, (x0, y0), font, scale * 0.85, (255, 255, 0), thick)
        y0 += dy
    if len(visible_here) > 8:
        cv2.putText(frame, f"... +{len(visible_here) - 8} more", (x0, y0), font, scale * 0.85, (200, 255, 255), thick)
    return


def _colorize_semantic_frame_all_ids(semantic_frame: Optional["np.ndarray"], h: int, w: int) -> "np.ndarray":
    """Color every semantic id of the semantic frame differently; returns RGB (h,w,3) uint8. id=0 is black."""
    import colorsys
    sem = np.asarray(semantic_frame).squeeze() if semantic_frame is not None else None
    if sem is None or sem.ndim != 2:
        return np.zeros((h, w, 3), dtype=np.uint8)
    if sem.shape[0] != h or sem.shape[1] != w:
        yy = np.linspace(0, sem.shape[0] - 1, h).astype(np.intp)
        xx = np.linspace(0, sem.shape[1] - 1, w).astype(np.intp)
        sem = np.asarray(sem)[np.ix_(yy, xx)]
    unique_ids = np.unique(sem)
    unique_ids = unique_ids[unique_ids != 0]
    if len(unique_ids) == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)
    # separate hues per id by the golden angle for distinguishable colors
    id_to_rgb = {}
    for k, sid in enumerate(unique_ids):
        hue = ((int(sid) * 137.5) % 360) / 360.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
        id_to_rgb[int(sid)] = (int(r * 255), int(g * 255), int(b * 255))
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for sid, rgb in id_to_rgb.items():
        out[sem == sid] = rgb
    return out


def _colorize_depth_frame(
    depth_frame: Optional["np.ndarray"],
    h: int,
    w: int,
    *,
    near_percentile: float = 2.0,
    far_percentile: float = 98.0,
) -> "np.ndarray":
    """Depth(m) frame -> RGB uint8 visualization. Nearer pixels are brighter/warmer."""
    depth = np.asarray(depth_frame).squeeze() if depth_frame is not None else None
    if depth is None or depth.ndim != 2:
        return np.zeros((h, w, 3), dtype=np.uint8)
    if depth.shape[0] != h or depth.shape[1] != w:
        yy = np.linspace(0, depth.shape[0] - 1, h).astype(np.intp)
        xx = np.linspace(0, depth.shape[1] - 1, w).astype(np.intp)
        depth = np.asarray(depth)[np.ix_(yy, xx)]

    d = depth.astype(np.float32)
    valid = np.isfinite(d) & (d > 0)
    if not np.any(valid):
        return np.zeros((h, w, 3), dtype=np.uint8)

    lo = float(np.percentile(d[valid], near_percentile))
    hi = float(np.percentile(d[valid], far_percentile))
    if hi <= lo + 1e-6:
        hi = lo + 1.0
    norm = np.zeros_like(d, dtype=np.float32)
    norm[valid] = 1.0 - np.clip((d[valid] - lo) / (hi - lo), 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)

    try:
        import cv2
        # TURBO gives good contrast; convert BGR from OpenCV to RGB.
        cm = cv2.COLORMAP_TURBO if hasattr(cv2, "COLORMAP_TURBO") else cv2.COLORMAP_JET
        colored = cv2.applyColorMap(gray, cm)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        colored[~valid] = 0
        return colored
    except Exception:
        out = np.stack([gray, gray, gray], axis=-1)
        out[~valid] = 0
        return out


def _get_semantic_mask_frame(
    h: int,
    w: int,
    semantic_frame: Optional["np.ndarray"],
    waypoint_idx: int,
    ep_info: dict,
    camera_pose: Optional[dict],
    waypoint_display_radius: Optional[int],
) -> Optional["np.ndarray"]:
    """Return only the goal/observed-object semantic masks as cyan on black (RGB), (h,w,3) uint8. Black frame if no mask."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if semantic_frame is None:
        return np.zeros((h, w, 3), dtype=np.uint8)
    phase1_goals = ep_info.get("phase1_goals", [])
    observed_list = ep_info.get("observed_list", [])
    path_ref_y = None
    if camera_pose and camera_pose.get("position") and len(camera_pose["position"]) >= 2:
        path_ref_y = float(camera_pose["position"][1])
    elif ep_info.get("path_waypoints_3d") and len(ep_info["path_waypoints_3d"]) > 0:
        path_ref_y = float(ep_info["path_waypoints_3d"][0][1])
    elif phase1_goals and phase1_goals[0].get("position") and len(phase1_goals[0]["position"]) >= 2:
        path_ref_y = float(phase1_goals[0]["position"][1])
    floor_tolerance = 0.6
    radius = waypoint_display_radius if waypoint_display_radius else 0
    low, high = waypoint_idx - radius, waypoint_idx + radius
    visible_here = [
        o for o in observed_list
        if _observed_row_covers_waypoint_window(o, low, high)
        and (path_ref_y is None or (o.get("position") and len(o["position"]) >= 2 and abs(float(o["position"][1]) - path_ref_y) <= floor_tolerance))
    ]
    objects_for_mask = list(visible_here) if visible_here else []
    oid_to_semantic_id = {o["object_id"]: o["semantic_id"] for o in observed_list if o.get("semantic_id") is not None}
    for g in phase1_goals:
        oid = g.get("object_id")
        if not oid:
            continue
        sid = g.get("semantic_id") or oid_to_semantic_id.get(oid)
        if sid is not None and not any(obj.get("object_id") == oid for obj in objects_for_mask):
            objects_for_mask.append({**g, "semantic_id": int(sid)})
    if not objects_for_mask:
        return np.zeros((h, w, 3), dtype=np.uint8)
    sem = np.asarray(semantic_frame).squeeze()
    if sem.ndim != 2:
        return np.zeros((h, w, 3), dtype=np.uint8)
    if sem.shape[0] != h or sem.shape[1] != w:
        yy = np.linspace(0, sem.shape[0] - 1, h).astype(np.intp)
        xx = np.linspace(0, sem.shape[1] - 1, w).astype(np.intp)
        sem = np.asarray(sem)[np.ix_(yy, xx)]
    cam_pos = camera_pose.get("position", []) if camera_pose else []
    cam_rot = camera_pose.get("rotation", []) if camera_pose else []
    has_cam = len(cam_pos) >= 3 and len(cam_rot) >= 4
    if has_cam:
        fx = w / (2 * np.tan(np.radians(90) / 2))
        fy = fx
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        R = _quat_to_rotation_matrix_3x3(cam_rot)
        cam_origin = R @ np.array([0.0, 0.88, 0.0], dtype=np.float64) + np.array(cam_pos, dtype=np.float64)

    def _project_to_2d(pos):
        if not has_cam or not pos or len(pos) < 3:
            return None
        p_world = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
        p_cam = R.T @ (p_world - cam_origin)
        if p_cam[2] >= -0.05:
            return None
        u = cx + fx * p_cam[0] / (-p_cam[2])
        v = cy + fy * p_cam[1] / (-p_cam[2])
        iu, iv = int(round(u)), int(round(v))
        if 0 <= iu < w and 0 <= iv < h:
            return (iu, iv)
        return None

    mask_combined = np.zeros((h, w), dtype=bool)
    for o in objects_for_mask:
        sid = o.get("semantic_id")
        if sid is None:
            continue
        sid = int(sid)
        obj_mask = (sem == sid)
        if not obj_mask.any():
            continue
        seed_uv = _project_to_2d(o.get("position"))
        if seed_uv is not None:
            iu, iv = seed_uv
            if obj_mask[iv, iu]:
                num_labels, labels = cv2.connectedComponents(obj_mask.astype(np.uint8))
                seed_label = labels[iv, iu]
                if seed_label != 0:
                    mask_combined |= (labels == seed_label)
                    continue
        mask_combined |= obj_mask
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[mask_combined] = [0, 255, 255]
    return out


def _build_topdown_video_overlay_context(
    pathfinder: Any,
    path_points: list,
    start_pos: list,
    goal_positions: list,
    ep_info: Optional[dict],
    *,
    flip_topdown: bool = True,
    meters_per_pixel: float = 0.05,
) -> Optional[Dict[str, Any]]:
    """Build reusable same-floor top-down map data for per-frame agent-position panel."""
    try:
        import cv2  # noqa: F401
        import numpy as np
    except ImportError:
        return None
    if pathfinder is None or not getattr(pathfinder, "is_loaded", False):
        return None

    ys = [float(pt[1]) for pt in (path_points or []) if len(pt) >= 2]
    if not ys and start_pos and len(start_pos) >= 2:
        ys = [float(start_pos[1])]
    path_floor_y = float(np.median(ys)) if ys else 0.0
    try:
        top_down = pathfinder.get_topdown_view(
            meters_per_pixel=float(meters_per_pixel),
            height=path_floor_y,
        ).astype(np.uint8)
    except Exception:
        top_down = None
    if top_down is None:
        return None

    lower, upper = pathfinder.get_bounds()
    h_img, w_img = top_down.shape
    x_range = max(float(upper[0] - lower[0]), 1e-6)
    z_range = max(float(upper[2] - lower[2]), 1e-6)

    def _to_px_py(x: float, z: float, use_one_minus_nz: bool) -> Tuple[int, int]:
        nx = (float(x) - float(lower[0])) / x_range
        nz = (float(z) - float(lower[2])) / z_range
        px = int(np.clip(nx * (w_img - 1), 0, w_img - 1))
        if use_one_minus_nz:
            py = int(np.clip((1.0 - nz) * (h_img - 1), 0, h_img - 1))
        else:
            py = int(np.clip(nz * (h_img - 1), 0, h_img - 1))
        return px, py

    check_pts = []
    if start_pos and len(start_pos) >= 3:
        check_pts.append((start_pos[0], start_pos[2]))
    check_pts.extend((pt[0], pt[2]) for pt in (path_points or []) if len(pt) >= 3)
    if check_pts:
        on_white_1minus = sum(
            1 for x, z in check_pts
            if top_down[_to_px_py(x, z, True)[1], _to_px_py(x, z, True)[0]] > 0
        )
        on_white_nz = sum(
            1 for x, z in check_pts
            if top_down[_to_px_py(x, z, False)[1], _to_px_py(x, z, False)[0]] > 0
        )
        use_one_minus_nz = on_white_1minus >= on_white_nz
    else:
        use_one_minus_nz = True
    # Keep the orientation that places the actual path on navigable cells.
    # Older code flipped after this auto-check, which could put the path in black cells.
    _ = flip_topdown

    def world_to_img(x: float, z: float) -> Tuple[int, int]:
        return _to_px_py(x, z, use_one_minus_nz)

    base = np.zeros((h_img, w_img, 3), dtype=np.uint8)
    base[top_down > 0] = (230, 230, 230)
    base[top_down <= 0] = (35, 35, 35)

    path_px = [world_to_img(pt[0], pt[2]) for pt in (path_points or []) if len(pt) >= 3]
    if len(path_px) >= 2:
        cv2.polylines(base, [np.array(path_px, dtype=np.int32)], False, (60, 170, 255), 2, cv2.LINE_AA)
    if path_px:
        cv2.circle(base, path_px[0], 5, (0, 255, 0), -1, cv2.LINE_AA)

    goal_order = (ep_info or {}).get("goal_order") or (ep_info or {}).get("phase1_goal_ids") or []
    for gi, g in enumerate(goal_positions or []):
        if len(g) < 3:
            continue
        gx, gy = world_to_img(g[0], g[2])
        color = (70, 230, 120) if gi < len(goal_order) else (60, 60, 230)
        cv2.circle(base, (gx, gy), 6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(base, (gx, gy), 5, color, -1, cv2.LINE_AA)
        cv2.putText(base, str(gi + 1), (gx + 6, gy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    return {
        "base": base,
        "world_to_img": world_to_img,
    }


def _make_topdown_agent_panel(
    topdown_ctx: Optional[Dict[str, Any]],
    pose: Optional[dict],
    *,
    out_h: int,
    out_w: int,
) -> Optional[np.ndarray]:
    """Return top-down panel with current agent location and heading."""
    if not topdown_ctx or not pose or not pose.get("position"):
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    base = topdown_ctx.get("base")
    world_to_img = topdown_ctx.get("world_to_img")
    if base is None or world_to_img is None:
        return None
    pos = pose.get("position") or []
    rot = pose.get("rotation") or [0.0, 0.0, 0.0, 1.0]
    if len(pos) < 3:
        return None

    td = np.array(base, copy=True)
    ax, ay = world_to_img(float(pos[0]), float(pos[2]))
    fwd = _agent_forward_xz_from_quat_xyzw(rot if len(rot) == 4 else [0.0, 0.0, 0.0, 1.0])
    hx, hy = world_to_img(float(pos[0]) + float(fwd[0]) * 0.7, float(pos[2]) + float(fwd[2]) * 0.7)

    cv2.circle(td, (ax, ay), 9, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(td, (ax, ay), 7, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(td, (ax, ay), (hx, hy), (0, 255, 255), 3, cv2.LINE_AA, tipLength=0.35)

    panel = cv2.resize(td, (int(out_w), int(out_h)), interpolation=cv2.INTER_AREA)
    cv2.rectangle(panel, (0, 0), (int(out_w) - 1, int(out_h) - 1), (255, 255, 255), 2)
    cv2.putText(panel, "Top-down", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(panel, "Top-down", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 10, 10), 1, cv2.LINE_AA)
    return panel


def save_path_video(
    sim,
    path_points: list,
    start_pos: list,
    goal_positions: list,
    out_path: Path,
    fps: float = 4.0,
    bgr_to_rgb: bool = False,
    max_rgb_frames: int = 120,
    path_poses: Optional[list] = None,
    save_depth: bool = True,
    ep_info: Optional[dict] = None,
    flip_vertical: bool = False,
    draw_coverage_mask: bool = False,
    dialogue: Optional[dict] = None,
    *,
    smooth_low_level: bool = False,
    smooth_forward_m: float = 0.25,
    smooth_turn_deg: float = 30.0,
    smooth_video_fps: Optional[float] = None,
    show_topdown_agent: bool = True,
    flip_topdown: bool = True,
    dialogue_panel_width: int = 720,
    raw_rgb_video: bool = False,
) -> bool:
    """Capture RGB (and optionally depth) frames along path and save as video + per-frame files.

    If path_poses is provided (list of {"position": [x,y,z], "rotation": [x,y,z,w]}), use them
    for exact Habitat replay; otherwise compute heading via rotation_to_face along path_points.
    If ep_info is provided, overlays phase1 goals and observed objects (at each waypoint) on frames.
    flip_vertical: if True, vertically flip all frames (keep False when only occasional frames are flipped).
    draw_coverage_mask: if True, show observed objects' coverage semantic masks in translucent cyan.
    With a navmesh, poses are snapped to avoid entering geometry, reducing black/broken frames.

    smooth_low_level: split keyframe gaps into forward moves (smooth_forward_m) and in-place turns (smooth_turn_deg)
    for a smooth video (more frames). Dialogue/overlay sync keeps the original path_pose index via ``_path_pose_idx``.
    raw_rgb_video: if True, save path_video.mp4 as raw RGB without annotation/dialogue/depth/top-down.
    """
    import numpy as np
    import habitat_sim

    agent = sim.get_agent(0)
    pathfinder = getattr(sim, "pathfinder", None)
    use_poses = path_poses and len(path_poses) >= 2
    frame_to_waypoint_idx: Optional[List[int]] = None

    def _subsample_poses(
        poses: List[Dict[str, Any]], wp_idx: List[int]
    ) -> Tuple[List[Dict[str, Any]], List[int]]:
        if len(poses) <= max_rgb_frames:
            return poses, wp_idx
        idx = np.linspace(0, len(poses) - 1, max_rgb_frames, dtype=int)
        return [poses[int(i)] for i in idx], [wp_idx[int(i)] for i in idx]

    if use_poses:
        if smooth_low_level:
            expanded = expand_keyframe_poses_low_level(
                path_poses,
                pathfinder,
                forward_m=float(smooth_forward_m),
                turn_deg=float(smooth_turn_deg),
            )
            poses_to_use = expanded
            frame_to_waypoint_idx = [int(p.get("_path_pose_idx", 0)) for p in expanded]
            poses_to_use, frame_to_waypoint_idx = _subsample_poses(
                poses_to_use, frame_to_waypoint_idx
            )
        else:
            if len(path_poses) <= max_rgb_frames:
                poses_to_use = path_poses
                frame_to_waypoint_idx = list(range(len(path_poses)))
            else:
                indices = np.linspace(0, len(path_poses) - 1, max_rgb_frames, dtype=int)
                poses_to_use = [path_poses[i] for i in indices]
                frame_to_waypoint_idx = [int(i) for i in indices]
    else:
        try:
            from orion.user_simulator.goals.observable_objects_along_path import (
                rotation_to_face,
                _quat_to_flat_xyzw,
            )
        except ImportError:
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "obs", SCRIPT_DIR / "observable_objects_along_path.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            rotation_to_face = mod.rotation_to_face
            _quat_to_flat_xyzw = mod._quat_to_flat_xyzw

        if smooth_low_level and path_points and len(path_points) >= 2:
            poses_key: List[Dict[str, Any]] = []
            pts = [np.array(p, dtype=np.float32) for p in path_points]
            for i, pos in enumerate(pts):
                if i + 1 < len(pts):
                    next_pt = pts[i + 1]
                else:
                    next_pt = (
                        np.array(goal_positions[-1], dtype=np.float32)
                        if goal_positions
                        else pos
                    )
                quat = rotation_to_face(next_pt, pos)
                try:
                    r = _quat_to_flat_xyzw(quat).tolist()
                except Exception:
                    r = [0.0, 0.0, 0.0, 1.0]
                poses_key.append({"position": pos.tolist(), "rotation": r})
            expanded = expand_keyframe_poses_low_level(
                poses_key,
                pathfinder,
                forward_m=float(smooth_forward_m),
                turn_deg=float(smooth_turn_deg),
            )
            poses_to_use = expanded
            frame_to_waypoint_idx = [int(p.get("_path_pose_idx", 0)) for p in expanded]
            poses_to_use, frame_to_waypoint_idx = _subsample_poses(
                poses_to_use, frame_to_waypoint_idx
            )
        else:
            waypoints = sample_waypoints(path_points, max_waypoints=max_rgb_frames)
            poses_to_use = []
            for i, pt in enumerate(waypoints):
                pos = np.array(pt, dtype=np.float32)
                if i + 1 < len(waypoints):
                    next_pt = np.array(waypoints[i + 1])
                else:
                    next_pt = (
                        np.array(goal_positions[-1], dtype=np.float32)
                        if goal_positions
                        else pos
                    )
                quat = rotation_to_face(next_pt, pos)
                try:
                    r = _quat_to_flat_xyzw(quat).tolist()
                except Exception:
                    r = [0.0, 0.0, 0.0, 1.0]
                poses_to_use.append({"position": pos.tolist(), "rotation": r})
            frame_to_waypoint_idx = list(range(len(poses_to_use)))

    video_fps = float(fps)
    if smooth_low_level:
        video_fps = float(smooth_video_fps) if smooth_video_fps is not None else max(float(fps), 12.0)

    # why some frames are cut off black at the top/bottom (mitigated by correction on re-render):
    # 1) camera position: poses overlapping or very close to geometry cause near-plane clipping / partial renders.
    # 2) viewport/framebuffer: headless Habitat-Sim renders can mismatch framebuffer vs viewport, leaving empty regions.
    # 3) path replay differences: path_poses come from build time; scene loading/snapping can differ at visualization time.
    def _is_frame_edge_black(rgb_arr: np.ndarray, edge_ratio: float = 0.5, dark_thresh_uint8: float = 15) -> bool:
        """Whether the top or bottom is cut off black: True if the mean brightness of the top/bottom edge_ratio band is below threshold."""
        arr = np.asarray(rgb_arr).squeeze()
        if arr.ndim < 2 or arr.size == 0:
            return True
        h = arr.shape[0]
        edge_h = max(1, int(h * edge_ratio))
        is_float = float(np.nanmax(arr)) <= 1.1
        thresh = dark_thresh_uint8 / 255.0 if is_float else dark_thresh_uint8
        top_region = arr[:edge_h, :].astype(np.float64)
        bottom_region = arr[-edge_h:, :].astype(np.float64)
        top_mean = float(np.mean(top_region)) if top_region.size else 0.0
        bottom_mean = float(np.mean(bottom_region)) if bottom_region.size else 0.0
        return top_mean < thresh or bottom_mean < thresh

    rgb_frames = []
    depth_frames = []
    semantic_frames = [] if ep_info else None
    need_depth_for_overlay = ep_info is not None
    can_snap = pathfinder is not None and getattr(pathfinder, "is_loaded", False)
    for pose in poses_to_use:
        pos = np.array(pose["position"], dtype=np.float32)
        if can_snap:
            try:
                pos = np.array(pathfinder.snap_point(pos), dtype=np.float32)
            except Exception:
                pass
        rot = pose["rotation"]
        if len(rot) != 4:
            rot = [0.0, 0.0, 0.0, 1.0]
        agent.set_state(habitat_sim.AgentState(position=pos, rotation=rot))
        obs = sim.get_sensor_observations(0)
        if "rgb" in obs:
            rgb = np.asarray(obs["rgb"]).copy()
            if flip_vertical and rgb.ndim >= 2:
                rgb = np.flipud(rgb)
            # if a frame is cut off black at top/bottom, nudge the position and re-render once
            if _is_frame_edge_black(rgb) and can_snap:
                for nudge in ([0.03, 0, 0], [-0.03, 0, 0], [0, 0, 0.03], [0, 0, -0.03]):
                    try:
                        pos2 = pos + np.array(nudge, dtype=np.float32)
                        pos2 = np.array(pathfinder.snap_point(pos2), dtype=np.float32)
                        agent.set_state(habitat_sim.AgentState(position=pos2, rotation=rot))
                        obs2 = sim.get_sensor_observations(0)
                        if "rgb" not in obs2:
                            continue
                        rgb2 = np.asarray(obs2["rgb"]).copy()
                        if flip_vertical and rgb2.ndim >= 2:
                            rgb2 = np.flipud(rgb2)
                        if not _is_frame_edge_black(rgb2):
                            rgb = rgb2
                            obs = obs2
                            break
                    except Exception:
                        continue
            rgb_frames.append(rgb)
        if (save_depth or need_depth_for_overlay) and "depth" in obs:
            depth = np.asarray(obs["depth"]).squeeze().copy()
            if flip_vertical and depth.ndim >= 2:
                depth = np.flipud(depth)
            depth_frames.append(depth)
        if semantic_frames is not None and "semantic" in obs:
            sem = np.asarray(obs["semantic"]).squeeze().copy()
            if flip_vertical and sem.ndim >= 2:
                sem = np.flipud(sem)
            semantic_frames.append(sem)

    if not rgb_frames:
        return False

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_abs = str(out_path.resolve())

    raw_stack = np.stack([_frame_to_rgb_uint8(f, bgr_to_rgb=bgr_to_rgb) for f in rgb_frames])

    # path_rgb_frames — raw RGB (no annotations) for memory building
    frames_dir = out_path.parent / "path_rgb_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    try:
        import imageio
        for i, frame in enumerate(raw_stack):
            fp = frames_dir / f"frame_{i:04d}.png"
            if hasattr(imageio, "v3"):
                imageio.v3.imwrite(str(fp), frame[:, :, :3])
            else:
                imageio.imwrite(str(fp), frame[:, :, :3])
    except Exception:
        try:
            import matplotlib.pyplot as plt
            for i, frame in enumerate(raw_stack):
                plt.imsave(frames_dir / f"frame_{i:04d}.png", frame[:, :, :3])
        except Exception:
            pass

    stack = raw_stack.copy()
    depth_vis_stack = None
    if depth_frames and len(depth_frames) == len(raw_stack):
        depth_vis_stack = np.stack([
            _colorize_depth_frame(depth_frames[i], raw_stack.shape[1], raw_stack.shape[2])
            for i in range(len(depth_frames))
        ])

    if raw_rgb_video and show_topdown_agent:
        topdown_ctx = _build_topdown_video_overlay_context(
            pathfinder,
            path_points,
            start_pos,
            goal_positions,
            ep_info,
            flip_topdown=flip_topdown,
        )
        rgb_h, rgb_w = stack.shape[1], stack.shape[2]
        raw_with_topdown = []
        for i in range(len(stack)):
            pose = poses_to_use[i] if i < len(poses_to_use) else None
            topdown_panel = _make_topdown_agent_panel(
                topdown_ctx,
                pose,
                out_h=rgb_h,
                out_w=rgb_w,
            )
            if topdown_panel is None:
                topdown_panel = np.zeros((rgb_h, rgb_w, 3), dtype=np.uint8)
            raw_with_topdown.append(np.concatenate([stack[i], topdown_panel], axis=1))
        if raw_with_topdown:
            stack = np.stack(raw_with_topdown)

    if not raw_rgb_video:
        # Annotated copy: goals / observed objects / accumulated dialogue / bottom-row depth+top-down.
        topdown_ctx = (
            _build_topdown_video_overlay_context(
                pathfinder,
                path_points,
                start_pos,
                goal_positions,
                ep_info,
                flip_topdown=flip_topdown,
            )
            if show_topdown_agent
            else None
        )

        waypoint_display_radius = 0
        if ep_info and frame_to_waypoint_idx and len(frame_to_waypoint_idx) == len(stack):
            n_path = len(ep_info.get("path_poses", []))
            n_frames = len(poses_to_use)
            if n_path > n_frames and n_frames > 1:
                waypoint_display_radius = max(1, (n_path - 1) // (n_frames - 1))

        if ep_info and frame_to_waypoint_idx is not None and len(frame_to_waypoint_idx) == len(stack):
            for i in range(len(stack)):
                sem = semantic_frames[i] if semantic_frames and i < len(semantic_frames) else None
                depth = depth_frames[i] if depth_frames and i < len(depth_frames) else None
                pose = poses_to_use[i] if i < len(poses_to_use) else None
                _draw_goals_observed_overlay(
                    stack[i], frame_to_waypoint_idx[i], ep_info,
                    semantic_frame=sem,
                    depth_frame=depth,
                    camera_pose=pose,
                    waypoint_display_radius=waypoint_display_radius,
                    draw_coverage_mask=draw_coverage_mask,
                )

        # original RGB frame size (after dialogue compositing the stack widens, so semantic masks etc. use this size)
        rgb_h, rgb_w = stack.shape[1], stack.shape[2]

        # Top row: [RGB | Dialogue(optional)]. Bottom row: [Depth | Top-down].
        if frame_to_waypoint_idx is not None and len(frame_to_waypoint_idx) == len(stack):
            scale = max(0.4, min(0.7, rgb_w / 800))
            dy = int(22 * scale)
            composite_list = []
            for i in range(len(stack)):
                waypoint_idx = frame_to_waypoint_idx[i]
                top_parts = [stack[i]]
                side_panel_w = rgb_w
                if dialogue:
                    accumulated = get_accumulated_dialogue_up_to_frame(dialogue, waypoint_idx)
                    panel = _make_dialogue_panel_image(
                        rgb_h,
                        rgb_w,
                        accumulated,
                        scale=scale,
                        dy=dy,
                        panel_width=dialogue_panel_width,
                    )
                    if panel.shape[0] != rgb_h:
                        panel = np.asarray(panel)[:rgb_h, :, :3]
                    top_parts.append(panel)
                    side_panel_w = panel.shape[1]
                top_row = np.concatenate(top_parts, axis=1)

                depth_panel = (
                    depth_vis_stack[i]
                    if depth_vis_stack is not None and i < len(depth_vis_stack)
                    else np.zeros((rgb_h, rgb_w, 3), dtype=np.uint8)
                )
                pose = poses_to_use[i] if i < len(poses_to_use) else None
                topdown_panel = _make_topdown_agent_panel(
                    topdown_ctx,
                    pose,
                    out_h=rgb_h,
                    out_w=side_panel_w,
                ) if show_topdown_agent else None
                if topdown_panel is None:
                    topdown_panel = np.zeros((rgb_h, side_panel_w, 3), dtype=np.uint8)
                bottom_row = np.concatenate([depth_panel, topdown_panel], axis=1)
                if bottom_row.shape[1] != top_row.shape[1]:
                    try:
                        import cv2
                        bottom_row = cv2.resize(bottom_row, (top_row.shape[1], rgb_h), interpolation=cv2.INTER_AREA)
                    except Exception:
                        bottom_row = bottom_row[:, :top_row.shape[1], :]
                composite_list.append(np.concatenate([top_row, bottom_row], axis=0))
            if composite_list:
                stack = np.stack(composite_list)

        # path_rgb_frames_annotated — RGB (and optional dialogue panel) with goals/observed overlay
        ann_dir = out_path.parent / "path_rgb_frames_annotated"
        ann_dir.mkdir(parents=True, exist_ok=True)
        try:
            import imageio
            for i, frame in enumerate(stack):
                fp = ann_dir / f"frame_{i:04d}.png"
                if hasattr(imageio, "v3"):
                    imageio.v3.imwrite(str(fp), frame[:, :, :3])
                else:
                    imageio.imwrite(str(fp), frame[:, :, :3])
        except Exception:
            try:
                import matplotlib.pyplot as plt
                for i, frame in enumerate(stack):
                    plt.imsave(ann_dir / f"frame_{i:04d}.png", frame[:, :, :3])
            except Exception:
                pass

    rgb_h, rgb_w = raw_stack.shape[1], raw_stack.shape[2]

    # path_depth_frames (depth in meters, float32) — only when save_depth=True
    if save_depth and depth_frames and len(depth_frames) == len(rgb_frames):
        depth_dir = out_path.parent / "path_depth_frames"
        depth_dir.mkdir(parents=True, exist_ok=True)
        for i, d in enumerate(depth_frames):
            np.save(depth_dir / f"frame_{i:04d}.npy", d.astype(np.float32))

        if depth_vis_stack is not None:
            depth_stack = depth_vis_stack
            depth_video_path = out_path.parent / "path_depth_video.mp4"
            depth_abs = str(depth_video_path.resolve())
            try:
                import imageio
                writer = imageio.get_writer(depth_abs, fps=video_fps, format="FFMPEG", codec="libx264")
                for i in range(len(depth_stack)):
                    writer.append_data(depth_stack[i])
                writer.close()
            except Exception:
                try:
                    import cv2
                    out_depth = cv2.VideoWriter(
                        depth_abs,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        video_fps,
                        (depth_stack.shape[2], depth_stack.shape[1]),
                    )
                    for i in range(len(depth_stack)):
                        out_depth.write(cv2.cvtColor(depth_stack[i], cv2.COLOR_RGB2BGR))
                    out_depth.release()
                except Exception:
                    pass

            depth_vis_dir = out_path.parent / "path_depth_frames_vis"
            try:
                depth_vis_dir.mkdir(parents=True, exist_ok=True)
                import imageio
                for i, frame in enumerate(depth_stack):
                    fp = depth_vis_dir / f"frame_{i:04d}.png"
                    if hasattr(imageio, "v3"):
                        imageio.v3.imwrite(str(fp), frame[:, :, :3])
                    else:
                        imageio.imwrite(str(fp), frame[:, :, :3])
            except Exception:
                pass

    # save the video
    try:
        import imageio
        writer = imageio.get_writer(out_abs, fps=video_fps, format="FFMPEG", codec="libx264")
        for i in range(len(stack)):
            writer.append_data(stack[i])
        writer.close()
    except Exception:
        pass
    if not out_path.exists():
        try:
            import cv2
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            h, w = stack.shape[1], stack.shape[2]
            out = cv2.VideoWriter(out_abs, fourcc, video_fps, (w, h))
            for i in range(len(stack)):
                out.write(cv2.cvtColor(stack[i], cv2.COLOR_RGB2BGR))
            out.release()
        except ImportError:
            pass

    # semantic mask video: uses the original RGB resolution (regardless of dialogue-panel compositing)
    if semantic_frames and len(semantic_frames) == len(stack):
        mask_video_path = out_path.parent / "path_semantic_mask_video.mp4"
        mask_frames_list = [
            _colorize_semantic_frame_all_ids(semantic_frames[i] if i < len(semantic_frames) else None, rgb_h, rgb_w)
            for i in range(len(stack))
        ]
        mask_stack = np.stack(mask_frames_list)
        mask_abs = str(mask_video_path.resolve())
        try:
            import imageio
            writer = imageio.get_writer(mask_abs, fps=video_fps, format="FFMPEG", codec="libx264")
            for i in range(len(mask_stack)):
                writer.append_data(mask_stack[i])
            writer.close()
        except Exception:
            try:
                import cv2
                out_mask = cv2.VideoWriter(
                    mask_abs, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (mask_stack.shape[2], mask_stack.shape[1])
                )
                for i in range(len(mask_stack)):
                    out_mask.write(cv2.cvtColor(mask_stack[i], cv2.COLOR_RGB2BGR))
                out_mask.release()
            except Exception:
                pass
        mask_frames_dir = out_path.parent / "path_semantic_mask_frames"
        if mask_stack.size > 0:
            try:
                mask_frames_dir.mkdir(parents=True, exist_ok=True)
                import imageio
                for i, frame in enumerate(mask_stack):
                    fp = mask_frames_dir / f"frame_{i:04d}.png"
                    if hasattr(imageio, "v3"):
                        imageio.v3.imwrite(str(fp), frame[:, :, :3])
                    else:
                        imageio.imwrite(str(fp), frame[:, :, :3])
            except Exception:
                pass

    return out_path.exists()


def plot_path_and_goals(
    pathfinder,
    path_points: list,
    start_pos: list,
    goal_positions: list,
    goal_labels: list,
    ep_info: dict,
    out_path: Path,
    *,
    flip_topdown: bool = True,
):
    """Draw top-down map with path and goals. Marks Phase1 vs Phase2."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as e:
        raise ImportError("matplotlib, numpy required") from e

    phase1_goal_ids = ep_info.get("phase1_goal_ids", [])
    n_phase1 = len(phase1_goal_ids)

    # Use the path floor only. Unioning multiple heights mixes floors and makes the
    # white navigable area disagree with the agent's actual floor.
    ys = [float(pt[1]) for pt in path_points if len(pt) >= 2]
    if not ys and start_pos and len(start_pos) >= 2:
        ys = [float(start_pos[1])]
    path_floor_y = float(np.median(ys)) if ys else 0.0
    top_down = pathfinder.get_topdown_view(meters_per_pixel=0.02, height=path_floor_y).astype(np.uint8)

    h_img, w_img = top_down.shape
    lower, upper = pathfinder.get_bounds()
    x_range = max(upper[0] - lower[0], 1e-6)
    z_range = max(upper[2] - lower[2], 1e-6)

    def _to_px_py(x, z, use_one_minus_nz):
        nx = (float(x) - lower[0]) / x_range
        nz = (float(z) - lower[2]) / z_range
        px = int(np.clip(nx * (w_img - 1), 0, w_img - 1))
        if use_one_minus_nz:
            py = int(np.clip((1 - nz) * (h_img - 1), 0, h_img - 1))
        else:
            py = int(np.clip(nz * (h_img - 1), 0, h_img - 1))
        return px, py

    check_pts = [(start_pos[0], start_pos[2])]
    for pt in path_points:
        check_pts.append((pt[0], pt[2]))
    on_white_1minus = sum(1 for x, z in check_pts if top_down[_to_px_py(x, z, True)[1], _to_px_py(x, z, True)[0]] > 0)
    on_white_nz = sum(1 for x, z in check_pts if top_down[_to_px_py(x, z, False)[1], _to_px_py(x, z, False)[0]] > 0)
    use_one_minus_nz = on_white_1minus >= on_white_nz
    # Keep the orientation that maximizes path overlap with navigable cells.
    # Older behavior flipped this again by default, which could draw the path on black cells.
    _ = flip_topdown

    def world_to_img(x, z):
        return _to_px_py(x, z, use_one_minus_nz)

    def _goal_position_for_marker(gpos: list) -> list:
        """goal_positions_3d are GOAT object centers and may lie inside furniture/walls; snap to the navmesh for display only."""
        if len(gpos) < 3:
            return gpos
        p = np.array(gpos[:3], dtype=np.float32)
        if pathfinder.is_navigable(p):
            return [float(p[0]), float(p[1]), float(p[2])]
        sp = pathfinder.snap_point(p)
        if sp is None:
            return [float(p[0]), float(p[1]), float(p[2])]
        return [float(sp[0]), float(sp[1]), float(sp[2])]

    # Segment boundaries: for each goal, path point index closest to that goal (monotonic)
    goal_order = ep_info.get("goal_order", [])
    segment_end_indices = []
    prev_idx = -1
    for gpos in goal_positions:
        if len(gpos) < 3:
            segment_end_indices.append(len(path_points) - 1)
            continue
        g = np.array(gpos[:3])
        best_i = prev_idx + 1
        best_d = float("inf")
        for i in range(prev_idx + 1, len(path_points)):
            pt = path_points[i]
            d = np.sqrt((pt[0] - g[0]) ** 2 + (pt[2] - g[2]) ** 2)
            if d < best_d:
                best_d, best_i = d, i
        segment_end_indices.append(min(best_i, len(path_points) - 1))
        prev_idx = segment_end_indices[-1]
    # Ensure monotonic
    for i in range(1, len(segment_end_indices)):
        if segment_end_indices[i] <= segment_end_indices[i - 1]:
            segment_end_indices[i] = min(segment_end_indices[i - 1] + 1, len(path_points) - 1)

    # One color per segment (phase1_0, phase1_1, phase1_2, phase2_0, phase2_1, phase2_2)
    SEGMENT_COLORS = [
        "#1a5276",  # phase1_0: dark blue
        "#27ae60",  # phase1_1: green
        "#f39c12",  # phase1_2: orange
        "#8e44ad",  # phase2_0: purple
        "#e74c3c",  # phase2_1: red
        "#16a085",  # phase2_2: teal
    ]

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    ax.imshow(top_down, cmap="gray", origin="upper")

    z_top = 10
    path_x = [world_to_img(pt[0], pt[2])[0] for pt in path_points]
    path_y = [world_to_img(pt[0], pt[2])[1] for pt in path_points]
    # Draw each segment in its own color (start -> goal0, goal0 -> goal1, ...)
    seg_start = 0
    for seg_i in range(len(segment_end_indices)):
        seg_end_idx = segment_end_indices[seg_i]
        if seg_end_idx < seg_start:
            continue
        end_slice = min(seg_end_idx + 1, len(path_points))
        seg_x = path_x[seg_start:end_slice]
        seg_y = path_y[seg_start:end_slice]
        if len(seg_x) >= 2:
            color = SEGMENT_COLORS[seg_i % len(SEGMENT_COLORS)]
            label = goal_order[seg_i] if seg_i < len(goal_order) else f"seg_{seg_i}"
            ax.plot(seg_x, seg_y, "-", color=color, linewidth=2.5, alpha=0.9, label=label, zorder=z_top - 2)
            ax.plot(seg_x, seg_y, "o", color=color, markersize=4, markeredgecolor="white", markeredgewidth=0.8, zorder=z_top)
        seg_start = seg_end_idx

    # Start
    sx, sy = world_to_img(start_pos[0], start_pos[2])
    ax.plot(sx, sy, "o", color="lime", markersize=14, markeredgecolor="darkgreen",
            markeredgewidth=2, label="Start", zorder=z_top + 1)

    # Phase1 goals: circular markers, green family (labeled gid + oid)
    for i in range(min(n_phase1, len(goal_positions), len(goal_labels) - 1)):
        gpos, glabel = goal_positions[i], goal_labels[i + 1]
        if len(gpos) < 3:
            continue
        gplot = _goal_position_for_marker(gpos)
        gx, gy = world_to_img(gplot[0], gplot[2])
        ax.plot(gx, gy, "o", color="#2ecc71", markersize=12, markeredgecolor="darkgreen",
                markeredgewidth=2, zorder=z_top + 1)
        ax.annotate(f"P1:{glabel}", (gx, gy), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, fontweight="bold", color="darkgreen")

    # Phase2 goals: triangular markers, red family (labeled gid + oid)
    for i in range(n_phase1, len(goal_positions)):
        if i >= len(goal_labels) - 1:
            break
        gpos, glabel = goal_positions[i], goal_labels[i + 1]
        if len(gpos) < 3:
            continue
        gplot = _goal_position_for_marker(gpos)
        gx, gy = world_to_img(gplot[0], gplot[2])
        ax.plot(gx, gy, "v", color="#e74c3c", markersize=12, markeredgecolor="darkred",
                markeredgewidth=2, zorder=z_top + 1)
        ax.annotate(f"P2:{glabel}", (gx, gy), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, fontweight="bold", color="darkred")

    scene_id = ep_info.get("scene_id", "")
    ep_id = ep_info.get("episode_id", 0)
    ax.set_title(f"{scene_id}_{ep_id}  |  Phase1 (○) → Phase2 (△)")
    ax.legend(loc="upper left", fontsize=8)
    text = "Phase1 (○): " + ", ".join(ep_info.get("phase1_goal_ids", [])) + "\n"
    text += "Phase2 (△): " + ", ".join(ep_info.get("phase2_goal_ids", []))
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=8,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def visualize_episode_with_habitat(
    ep_dir: Path,
    scene_glb: Path,
    semantic_txt: Path,
    scene_dataset_config: str,
    scene_id_in_dataset: str,
    out_path: Path,
    bgr_to_rgb: bool = True,
    max_rgb_frames: int = 120,
    save_depth: bool = True,
    flip_vertical: bool = False,
    flip_topdown: bool = True,
    draw_coverage_mask: bool = False,
    smooth_low_level: bool = False,
    smooth_forward_m: float = 0.25,
    smooth_turn_deg: float = 30.0,
    smooth_video_fps: Optional[float] = None,
    show_topdown_agent: bool = True,
    dialogue_panel_width: int = 720,
    raw_rgb_video: bool = False,
) -> bool:
    """Use Habitat-Sim to compute path and visualize. Returns True on success."""
    path_positions_3d, goal_labels, ep_info, _ = load_episode_data(ep_dir)
    if len(path_positions_3d) < 2:
        return False

    dialogue = load_dialogue_data(ep_dir)

    start_pos = path_positions_3d[0]
    # segments/legend follow actual goals (phase1_0, phase1_1, ...) only; with dense path_waypoints_3d, path_positions_3d[1:] contains all waypoints and segments would explode.
    goal_order = ep_info.get("goal_order") or ep_info.get("phase1_goal_ids", [])
    goal_positions_3d_dict = ep_info.get("goal_positions_3d", {})
    goal_positions = [goal_positions_3d_dict[gid] for gid in goal_order if gid in goal_positions_3d_dict]
    if not goal_positions:
        goal_positions = path_positions_3d[1:]

    try:
        from orion.user_simulator.goals.observable_objects_along_path import (
            create_sim_with_semantic,
        )
    except ImportError:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "observable_objects_along_path",
            SCRIPT_DIR / "observable_objects_along_path.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        create_sim_with_semantic = mod.create_sim_with_semantic

    sim = create_sim_with_semantic(
        str(scene_glb),
        scene_dataset_config_file=scene_dataset_config,
        scene_id_in_dataset=scene_id_in_dataset,
    )
    pathfinder = sim.pathfinder
    if not pathfinder.is_loaded:
        sim.close()
        return False

    # Use saved path from benchmark build (wandering path) when present
    path_waypoints_3d = ep_info.get("path_waypoints_3d")
    if path_waypoints_3d and len(path_waypoints_3d) >= 2:
        path_points = [tuple(p) for p in path_waypoints_3d]
    else:
        path_points = compute_multi_segment_path(pathfinder, start_pos, goal_positions)
    plot_path_and_goals(
        pathfinder=pathfinder,
        path_points=path_points,
        start_pos=start_pos,
        goal_positions=goal_positions,
        goal_labels=goal_labels,
        ep_info=ep_info,
        out_path=out_path,
        flip_topdown=flip_topdown,
    )
    # save the agent path video (with path_poses, RGB-D is replayed exactly from stored poses)
    video_path = out_path.parent / "path_video.mp4"
    path_poses = ep_info.get("path_poses")
    save_path_video(
        sim, path_points, start_pos, goal_positions, video_path,
        bgr_to_rgb=bgr_to_rgb, max_rgb_frames=max_rgb_frames,
        path_poses=path_poses,
        save_depth=save_depth,
        ep_info=ep_info,
        flip_vertical=flip_vertical,
        draw_coverage_mask=draw_coverage_mask,
        dialogue=dialogue,
        smooth_low_level=smooth_low_level,
        smooth_forward_m=smooth_forward_m,
        smooth_turn_deg=smooth_turn_deg,
        smooth_video_fps=smooth_video_fps,
        show_topdown_agent=show_topdown_agent,
        flip_topdown=flip_topdown,
        dialogue_panel_width=dialogue_panel_width,
        raw_rgb_video=raw_rgb_video,
    )
    sim.close()
    return True


def visualize_episode_fallback(ep_dir: Path, out_path: Path) -> bool:
    """Fallback: simple 2D grid plot without Habitat (no pathfinder)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False

    path_positions_3d, goal_labels, ep_info, _ = load_episode_data(ep_dir)
    if len(path_positions_3d) < 2:
        return False

    # Use 2D grid coordinates for simple plot
    def to_grid(p):
        x, z = p[0], p[2]
        gx = int(round(x / CELL_SIZE + GRID_ORIGIN))
        gz = int(round(GRID_ORIGIN - z / CELL_SIZE))
        return gx, gz

    # Use saved path (wandering) when present so visualization matches build
    path_waypoints_3d = ep_info.get("path_waypoints_3d")
    if path_waypoints_3d and len(path_waypoints_3d) >= 2:
        xs = [to_grid(p)[0] for p in path_waypoints_3d]
        ys = [to_grid(p)[1] for p in path_waypoints_3d]
        use_full_path = True
    else:
        xs = [to_grid(p)[0] for p in path_positions_3d]
        ys = [to_grid(p)[1] for p in path_positions_3d]
        use_full_path = False
    goal_order = ep_info.get("goal_order", [])
    phase1_goal_ids = set(ep_info.get("phase1_goal_ids", []))
    # phase1_end_idx: index of the last phase1 goal in path_positions_3d (0=start, 1=first goal, ...)
    phase1_end_idx = 0
    for i, gid in enumerate(goal_order):
        if gid in phase1_goal_ids:
            phase1_end_idx = i + 1

    SEGMENT_COLORS = ["#1a5276", "#27ae60", "#f39c12", "#8e44ad", "#e74c3c", "#16a085"]
    goal_positions_3d = ep_info.get("goal_positions_3d", {})
    goal_positions_list = [goal_positions_3d[gid] for gid in goal_order if gid in goal_positions_3d]

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(0, 600)
    ax.set_ylim(600, 0)
    ax.set_aspect("equal")
    ax.set_facecolor("#f5f5f5")
    ax.grid(True, alpha=0.3)
    # path line: per-segment colors (phase1_0, ...) or single/two-tone
    if use_full_path and len(path_waypoints_3d) >= 2 and goal_positions_list:
        seg_ends = []
        prev = -1
        for gpos in goal_positions_list:
            if len(gpos) < 3:
                seg_ends.append(len(xs) - 1)
                continue
            best_i, best_d = prev + 1, 1e9
            for i in range(prev + 1, len(path_waypoints_3d)):
                p = path_waypoints_3d[i]
                d = (p[0] - gpos[0]) ** 2 + (p[2] - gpos[2]) ** 2
                if d < best_d:
                    best_d, best_i = d, i
            seg_ends.append(min(best_i, len(xs) - 1))
            prev = seg_ends[-1]
        for i in range(1, len(seg_ends)):
            if seg_ends[i] <= seg_ends[i - 1]:
                seg_ends[i] = min(seg_ends[i - 1] + 1, len(xs) - 1)
        seg_start = 0
        for seg_i, seg_end_idx in enumerate(seg_ends):
            end_slice = min(seg_end_idx + 1, len(xs))
            if end_slice - seg_start >= 2:
                c = SEGMENT_COLORS[seg_i % len(SEGMENT_COLORS)]
                lbl = goal_order[seg_i] if seg_i < len(goal_order) else f"seg_{seg_i}"
                ax.plot(xs[seg_start:end_slice], ys[seg_start:end_slice], "-", color=c, linewidth=2.5, alpha=0.9, label=lbl)
            seg_start = seg_end_idx
    elif use_full_path:
        ax.plot(xs, ys, "-", color="#3498db", linewidth=2, alpha=0.9, label="Path")
    else:
        if phase1_end_idx > 0:
            ax.plot(xs[: phase1_end_idx + 1], ys[: phase1_end_idx + 1], "-", color="#27ae60", linewidth=2, alpha=0.9, label="Phase 1")
        if phase1_end_idx < len(xs) - 1:
            ax.plot(xs[phase1_end_idx:], ys[phase1_end_idx:], "-", color="#e74c3c", linewidth=4, alpha=0.9, label="Phase 2")
    # Goal markers (from path_positions_3d)
    gx = [to_grid(p)[0] for p in path_positions_3d]
    gy = [to_grid(p)[1] for p in path_positions_3d]
    ax.plot(gx[0], gy[0], "o", color="lime", markersize=12, markeredgecolor="darkgreen", label="Start")
    for i in range(1, len(gx)):
        gid = goal_order[i - 1] if i - 1 < len(goal_order) else ""
        glabel = goal_labels[i] if i < len(goal_labels) else gid
        c = "#2ecc71" if gid.startswith("phase1_") else "#e74c3c"
        ax.plot(gx[i], gy[i], "o" if gid.startswith("phase1_") else "v", color=c, markersize=10, markeredgecolor="white")
        ax.annotate(glabel, (gx[i], gy[i]), xytext=(6, 6), textcoords="offset points", fontsize=7)
    ax.set_title(f"{ep_info.get('scene_id','')}_{ep_info.get('episode_id',0)}  |  Phase1 (○) → Phase2 (△)")
    text = "Phase1 (○): " + ", ".join(ep_info.get("phase1_goal_ids", [])) + "\n"
    text += "Phase2 (△): " + ", ".join(ep_info.get("phase2_goal_ids", []))
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=8,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return True


def main():
    parser = argparse.ArgumentParser(description="Visualize memory benchmark episode paths")
    parser.add_argument("--episode_dir", type=str, help="single episode directory")
    parser.add_argument("--benchmark_dir", type=str, help="whole benchmark directory")
    parser.add_argument("--out_dir", type=str, default=None, help="output directory")
    parser.add_argument("--hm3d_root", type=str, default=None,
                        help="HM3D val root (default: navchat/data/scene_datasets/hm3d_v0.2/val)")
    parser.add_argument("--scene_dataset_config", type=str, default=None)
    parser.add_argument("--no_habitat", action="store_true",
                        help="Simple 2D plot without Habitat (straight-line paths)")
    parser.add_argument("--bgr_convert", action="store_true",
                        help="Apply BGR->RGB conversion (use when frames look blue/green)")
    parser.add_argument("--max_rgb_frames", type=int, default=300,
                        help="Number of RGB frames to save (default 300; the whole path is used if shorter)")
    parser.add_argument(
        "--smooth_video",
        action="store_true",
        help="Split keyframe gaps of path_poses (or path_waypoints) into forward/turn-only steps for a smooth video (recommended: --max_rgb_frames 300-600)",
    )
    parser.add_argument("--smooth_forward_m", type=float, default=0.25, help="forward step per move for smooth_video (m)")
    parser.add_argument("--smooth_turn_deg", type=float, default=30.0, help="turn per step for smooth_video (deg)")
    parser.add_argument(
        "--smooth_video_fps",
        type=float,
        default=None,
        help="video FPS for smooth_video (defaults to max(4, 12) when unset)",
    )
    parser.add_argument("--no_save_depth", action="store_true",
                        help="Skip the path_depth_frames directory and .npy files (default: depth is saved)")
    parser.add_argument("--flip_vertical", action="store_true",
                        help="Vertically flip only path_video.mp4 / path_rgb_frames RGB, depth, semantic (not the top-down PNG)")
    parser.add_argument(
        "--no_flip_topdown",
        action="store_true",
        help="legacy flag kept for compatibility; top-down orientation is now auto-aligned to the actual path",
    )
    parser.add_argument("--show_coverage_mask", action="store_true", default=True,
                        help="Show observed objects' coverage semantic masks in the video as translucent cyan (default: on)")
    parser.add_argument("--no_show_coverage_mask", action="store_true",
                        help="Disable the semantic pixel overlay")
    parser.add_argument(
        "--no_topdown_agent",
        action="store_true",
        help="Disable the bottom top-down agent panel in path_video.mp4",
    )
    parser.add_argument(
        "--raw_rgb_video",
        action="store_true",
        help="Save path_video.mp4 as raw RGB only, without annotation/dialogue/depth/top-down",
    )
    parser.add_argument(
        "--dialogue_panel_width",
        type=int,
        default=720,
        help="Width (px) of the right dialogue panel in path_video.mp4. Larger values wrap long dialogue less (default 720)",
    )
    args = parser.parse_args()

    hm3d_root = Path(args.hm3d_root) if args.hm3d_root else None
    if hm3d_root is None:
        for candidate in [
            NAVCHAT_ROOT / "data" / "scene_datasets" / "hm3d_v0.2" / "val",
            WORKSPACE_ROOT / "data" / "scene_datasets" / "hm3d_v0.2" / "val",
            Path("/path/to/workspace/data/scene_datasets/hm3d_v0.2/val"),
        ]:
            if candidate.exists():
                hm3d_root = candidate
                break
        if hm3d_root is None:
            hm3d_root = NAVCHAT_ROOT / "data" / "scene_datasets" / "hm3d_v0.2" / "val"

    scene_config = args.scene_dataset_config
    if not scene_config or not Path(scene_config).exists():
        for candidate in [
            hm3d_root.parent / "hm3d_annotated_basis.scene_dataset_config.json",
            hm3d_root / "hm3d_annotated_val_basis.scene_dataset_config.json",
            NAVCHAT_ROOT / "data" / "scene_datasets" / "hm3d_v0.2" / "hm3d_annotated_basis.scene_dataset_config.json",
        ]:
            if candidate.exists():
                scene_config = str(candidate)
                break

    if args.episode_dir:
        p = Path(args.episode_dir).resolve()
        ep_dirs = [p] if p.is_dir() else []
    elif args.benchmark_dir:
        bench = Path(args.benchmark_dir).resolve()
        ep_dirs = sorted([d for d in bench.iterdir() if d.is_dir() and (d / "episode_info.json").exists()])
    else:
        parser.error("--episode_dir or --benchmark_dir is required")

    out_base = Path(args.out_dir).resolve() if args.out_dir else None

    use_habitat = not args.no_habitat
    if use_habitat:
        try:
            import habitat_sim  # noqa: F401
        except ImportError:
            print("habitat_sim not found, using fallback visualization (--no_habitat)", file=sys.stderr)
            use_habitat = False

    for ep_dir in ep_dirs:
        if not (ep_dir / "episode_info.json").exists():
            print(f"Skip: {ep_dir}")
            continue

        ep_info = json.loads((ep_dir / "episode_info.json").read_text(encoding="utf-8"))
        scene_id = ep_info.get("scene_id", "")
        if out_base:
            out_path = out_base / f"{ep_dir.name}_path.png"
        else:
            out_path = ep_dir / "path_visualization.png"

        if not use_habitat or args.no_habitat:
            if visualize_episode_fallback(ep_dir, out_path):
                print(f"Saved (fallback): {out_path}")
            else:
                print(f"Error (fallback): {ep_dir}")
            continue

        scene_files = find_scene_files(scene_id, hm3d_root)
        if not scene_files:
            print(f"Scene not found for {scene_id}, using fallback")
            if visualize_episode_fallback(ep_dir, out_path):
                print(f"Saved (fallback): {out_path}")
            continue

        scene_glb, semantic_txt, scene_id_in_dataset = scene_files
        try:
            ok = visualize_episode_with_habitat(
                ep_dir=ep_dir,
                scene_glb=scene_glb,
                semantic_txt=semantic_txt,
                scene_dataset_config=scene_config or "",
                scene_id_in_dataset=scene_id_in_dataset,
                out_path=out_path,
                bgr_to_rgb=args.bgr_convert,
                max_rgb_frames=args.max_rgb_frames,
                save_depth=not args.no_save_depth,
                flip_vertical=args.flip_vertical,
                flip_topdown=not args.no_flip_topdown,
                draw_coverage_mask=args.show_coverage_mask and not args.no_show_coverage_mask,
                smooth_low_level=args.smooth_video,
                smooth_forward_m=args.smooth_forward_m,
                smooth_turn_deg=args.smooth_turn_deg,
                smooth_video_fps=args.smooth_video_fps,
                show_topdown_agent=not args.no_topdown_agent,
                dialogue_panel_width=args.dialogue_panel_width,
                raw_rgb_video=args.raw_rgb_video,
            )
            if ok:
                print(f"Saved: {out_path}")
                vid = out_path.parent / "path_video.mp4"
                frames_dir = out_path.parent / "path_rgb_frames"
                if vid.exists():
                    print(f"  Video: {vid}")
                if frames_dir.exists():
                    n = len(list(frames_dir.glob("frame_*.png")))
                    print(f"  Frames: {frames_dir}/ ({n} images)")
            else:
                if visualize_episode_fallback(ep_dir, out_path):
                    print(f"Saved (fallback): {out_path}")
        except Exception as e:
            print(f"Error {ep_dir}: {e}")
            if visualize_episode_fallback(ep_dir, out_path):
                print(f"Saved (fallback): {out_path}")


if __name__ == "__main__":
    main()
