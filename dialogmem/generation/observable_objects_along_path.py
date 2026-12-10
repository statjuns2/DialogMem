#!/usr/bin/env python3
"""
Computes and visualizes the objects observable along the path from a start position to a goal object in a scene.

Loads the scene with Habitat-Sim, computes the start-to-goal shortest path, then collects
semantic observations at the path waypoints to output the observable-object list and a top-down visualization.

Requirements: habitat-sim, numpy, matplotlib (optional for plot)

Usage:
  # use start + goal from a GOAT episode (goal is the first final.json entry or --goal_object_id)
  python observable_objects_along_path.py \\
    --scene_glb /path/to/4ok3usBNeis.basis.glb \\
    --semantic_txt /path/to/4ok3usBNeis.semantic.txt \\
    --episode_dir goat_episodes/val_seen/4ok3usBNeis_0 \\
    --goat_content_path /path/to/goat_bench/v1/val_seen/content/4ok3usBNeis.json.gz \\
    --out_dir ./observable_out

  # specify coordinates directly
  python observable_objects_along_path.py \\
    --scene_glb /path/to/4ok3usBNeis.basis.glb \\
    --semantic_txt /path/to/4ok3usBNeis.semantic.txt \\
    --start_position 0.27 -0.58 5.32 \\
    --goal_position 1.2 -0.58 4.0 \\
    --out_dir ./observable_out

  Scene files are usually data/scene_datasets/hm3d_v0.2/val/<scene_id>/<scene_id>.basis.glb,
  with semantics in <scene_id>.semantic.txt in the same folder

  Run with navchat conda env (from navchat repo root):
    conda activate navchat
    cd /path/to/navchat
    python dialogmem/generation/observable_objects_along_path.py \\
      --scene_glb data/scene_datasets/hm3d_v0.2/val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb \\
      --semantic_txt data/scene_datasets/hm3d_v0.2/val/00877-4ok3usBNeis/4ok3usBNeis.semantic.txt \\
      --episode_dir /path/to/goat_episodes/val_unseen/4ok3usBNeis_0 \\
      --goat_content_path /path/to/goat-bench/data/datasets/goat_bench/v1/val_unseen/content/4ok3usBNeis.json.gz \\
      --out_dir /path/to/observable_out

  Note: If the simulator loads the scene without semantic mesh (e.g. only .basis.glb),
  observable objects may be 0. HM3D scenes may require a scene_dataset_config that
  includes the semantic mesh for semantic sensor to return non-background IDs.
"""

import argparse
import gzip
import json
import os
import sys
from pathlib import Path
from typing import Optional

# Suppress Habitat/Magnum log output (must be set before importing habitat_sim)
os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import numpy as np

try:
    from scipy.ndimage import label as ndlabel
except ImportError:
    ndlabel = None

# habitat_sim
try:
    import habitat_sim
    from habitat_sim.utils.common import quat_from_two_vectors
    import quaternion
except ImportError:
    print("habitat_sim not found. Install: pip install habitat-sim", file=sys.stderr)
    sys.exit(1)

# visualization
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# video writing (optional)
try:
    import imageio
    _HAS_IMAGEIO = True
except ImportError:
    _HAS_IMAGEIO = False
try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    



def _frame_to_rgb_uint8(f) -> np.ndarray:
    """Convert a single frame to (H, W, 3) uint8. Returns None if invalid."""
    arr = np.asarray(f).squeeze()
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    arr = arr[:, :, :3].copy()
    if arr.dtype != np.uint8:
        if arr.max() <= 1.1 and (arr.min() >= -0.01):
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def save_rgb_video(frames: list, out_path: Path, fps: float = 3.0) -> bool:
    """Write list of RGB frames to video (H,W,3 or H,W,4; uint8 or 0-1 float). Returns True if saved."""
    if not frames:
        return False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_abs = str(out_path.resolve())

    stack_list = []
    for f in frames:
        arr = _frame_to_rgb_uint8(f)
        if arr is not None:
            stack_list.append(arr)
    if not stack_list:
        return False
    stack = np.stack(stack_list)
    h, w = stack.shape[1], stack.shape[2]

    def check_exists():
        if Path(out_abs).exists():
            return True
        alt = Path.cwd() / out_path.name
        if alt.exists():
            alt.rename(out_abs)
            return True
        return False

    if _HAS_CV2:
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(out_abs, fourcc, fps, (w, h))
            for i in range(len(stack)):
                out.write(cv2.cvtColor(stack[i], cv2.COLOR_RGB2BGR))
            out.release()
            if check_exists():
                return True
        except Exception:
            pass

    if _HAS_IMAGEIO:
        try:
            if hasattr(imageio, "v3"):
                imageio.v3.imwrite(out_abs, stack, fps=fps)
            else:
                writer = imageio.get_writer(out_abs, fps=fps)
                for i in range(len(stack)):
                    writer.append_data(stack[i])
                writer.close()
            if check_exists():
                return True
        except Exception as e:
            print(f"Video write failed: {e!r}", file=sys.stderr)
    return False


def load_semantic_labels(semantic_txt_path: str) -> dict:
    """Load semantic_id -> label from HM3D .semantic.txt.
    HM3D format: obj_id, hex_color, "label", room_region_id (4th column = room).
    """
    id_to_label = {}
    with open(semantic_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if line == "HM3D Semantic Annotations" or not line:
                continue
            parts = line.split(",")
            if len(parts) >= 4:
                obj_id = int(parts[0])
                label = parts[2].strip('"')
                id_to_label[obj_id] = label
    return id_to_label


def load_semantic_labels_and_rooms(semantic_txt_path: str) -> tuple:
    """Load semantic_id -> label and semantic_id -> room_region_id from HM3D .semantic.txt.
    Returns (id_to_label, id_to_room). Room is the 4th column (region index per object).
    """
    id_to_label = {}
    id_to_room = {}
    with open(semantic_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if line == "HM3D Semantic Annotations" or not line:
                continue
            parts = line.split(",")
            if len(parts) >= 4:
                obj_id = int(parts[0])
                label = parts[2].strip('"')
                room_id = parts[3].strip()
                id_to_label[obj_id] = label
                id_to_room[obj_id] = room_id
    return id_to_label, id_to_room


def create_sim_with_semantic(
    scene_glb: str,
    agent_height: float = 0.88,
    scene_dataset_config_file: str = None,
    scene_id_in_dataset: str = None,
) -> habitat_sim.Simulator:
    """Create Habitat sim with RGB + Semantic sensors.

    To get semantic annotations (non-zero object IDs), the scene must be loaded via
    scene_dataset_config_file so that semantic_asset (.semantic.glb) and
    semantic_descriptor (.semantic.txt) from the config are used. Otherwise only
    the .basis.glb is loaded and the semantic sensor returns 0 (background) only.
    """
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.enable_physics = False

    if scene_dataset_config_file and scene_id_in_dataset:
        # Load via dataset config → semantic mesh and descriptor are loaded
        sim_cfg.scene_dataset_config_file = str(Path(scene_dataset_config_file).resolve())
        sim_cfg.scene_id = scene_id_in_dataset
        if hasattr(sim_cfg, "load_semantic_mesh"):
            sim_cfg.load_semantic_mesh = True
    else:
        # Direct .glb path → no semantic mesh, semantic sensor will be all 0
        sim_cfg.scene_id = scene_glb

    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "rgb"
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_spec.resolution = [480, 640]
    rgb_spec.hfov = 90
    rgb_spec.position = [0.0, agent_height, 0.0]

    semantic_spec = habitat_sim.CameraSensorSpec()
    semantic_spec.uuid = "semantic"
    semantic_spec.sensor_type = habitat_sim.SensorType.SEMANTIC
    semantic_spec.resolution = [480, 640]
    semantic_spec.hfov = 90
    semantic_spec.position = [0.0, agent_height, 0.0]

    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [480, 640]
    depth_spec.hfov = 90
    depth_spec.position = [0.0, agent_height, 0.0]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.height = agent_height
    agent_cfg.radius = 0.18
    agent_cfg.sensor_specifications = [rgb_spec, semantic_spec, depth_spec]

    cfg = habitat_sim.Configuration(sim_cfg, [agent_cfg])
    return habitat_sim.Simulator(cfg)


def rotation_to_face(target_pos: np.ndarray, from_pos: np.ndarray):
    """Return unit quat (quaternion.quaternion) so agent at from_pos faces target_pos (y ignored)."""
    d = target_pos - from_pos
    d[1] = 0
    if np.linalg.norm(d) < 1e-6:
        return quaternion.quaternion(1, 0, 0, 0)
    d = d / np.linalg.norm(d)
    front = np.array([0, 0, -1.0])  # Habitat default forward
    q = quat_from_two_vectors(front, d)
    arr = np.array(quaternion.as_float_array(q), dtype=np.float64)
    n = np.linalg.norm(arr)
    if n > 1e-8:
        arr = arr / n
    return quaternion.quaternion(arr[0], arr[1], arr[2], arr[3])


def get_visible_semantic_ids(sim: habitat_sim.Simulator, agent_id: int = 0) -> set:
    """Get set of non-zero semantic object ids visible in current observation (camera FOV)."""
    obs = sim.get_sensor_observations(agent_id)
    if "semantic" not in obs:
        return set()
    sem = obs["semantic"].squeeze()
    unique = np.unique(sem)
    return set(int(x) for x in unique if x != 0)


def get_semantic_id_from_scene_by_position(
    sim: "habitat_sim.Simulator",
    position_3d: np.ndarray,
    max_dist: float = 2.0,
) -> Optional[int]:
    """Return the semantic_id of the semantic_scene object at the given 3D position.

    Uses the semantic_id of the closest semantic_scene object whose AABB center is within
    max_dist of position_3d. Taking the id directly from the scene definition (instead of
    pixel-based estimation) reduces per-object mapping errors.
    """
    sem_scene = getattr(sim, "semantic_scene", None)
    if sem_scene is None:
        return None
    objs = getattr(sem_scene, "objects", None)
    if objs is None or len(objs) == 0:
        return None
    pos = np.asarray(position_3d).flatten()
    if pos.size < 3:
        return None
    pos = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
    best_sid = None
    best_dist = float("inf")
    for i in range(len(objs)):
        try:
            obj = objs[i]
            aabb = getattr(obj, "aabb", None)
            if aabb is None:
                continue
            c = aabb.center
            if hasattr(c, "__getitem__"):
                pt = np.array([float(c[0]), float(c[1]), float(c[2])], dtype=np.float64)
            else:
                pt = np.array([float(c.x), float(c.y), float(c.z)], dtype=np.float64)
            dist = float(np.linalg.norm(pt - pos))
            if dist < best_dist and dist <= max_dist:
                sid = getattr(obj, "semantic_id", None)
                if sid is None:
                    sid = getattr(obj, "id", i)
                if sid is not None:
                    best_dist = dist
                    best_sid = int(sid)
        except (TypeError, ValueError, AttributeError):
            continue
    return best_sid


def sample_waypoints(path_points: list, max_waypoints: int = 20) -> list:
    """Subsample path to at most max_waypoints (include start and end)."""
    if len(path_points) <= max_waypoints:
        return path_points
    indices = np.linspace(0, len(path_points) - 1, max_waypoints, dtype=int)
    return [path_points[i] for i in indices]


def _quat_to_flat_xyzw(q) -> np.ndarray:
    """Convert any quaternion-like (array or object) to flat [x, y, z, w] float64 array."""
    a = np.asarray(q).flatten()
    if a.size >= 4:
        return np.array([float(a[0]), float(a[1]), float(a[2]), float(a[3])], dtype=np.float64)
    if hasattr(q, "x") and hasattr(q, "y") and hasattr(q, "z") and hasattr(q, "w"):
        return np.array([float(q.x), float(q.y), float(q.z), float(q.w)], dtype=np.float64)
    raise ValueError(f"Cannot convert quat to [x,y,z,w]: {type(q)}")


def _quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to 3x3 rotation matrix."""
    q = np.asarray(q).flatten()
    if q.size >= 4 and hasattr(q, "__getitem__"):
        x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    else:
        x, y, z, w = q[0], q[1], q[2], q[3]
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


def _is_goal_observed_at_waypoint(
    sim,
    agent_pos: np.ndarray,
    agent_rot_quat: np.ndarray,
    goal_pos_3d: np.ndarray,
    h: int = 480,
    w: int = 640,
    hfov_deg: float = 90,
    depth_tolerance: float = 1,
    debug: bool = False,
    sample_radius: int = 5,
    min_visible_ratio: float = 0.25,
    expected_semantic_id: Optional[int] = None,
    min_observation_coverage: float = 0.0,
):
    """Return (visible, semantic_id, coverage) if goal projects in view and is not fully occluded.

    expected_semantic_id: the object's exact semantic_id (e.g., looked up from semantic_scene). If given,
      coverage/visibility is computed with this id instead of pixel values, reducing mapping errors.
    min_observation_coverage: reject observations whose semantic coverage (fraction of image pixels with this id)
      is below this value (0 passes with any coverage>0). The benchmark uses 0.008 (about 0.8%).

    - visible: True if coverage >= min_observation_coverage (and >0), or depth-consistency check passes and final coverage passes the same floor when set.
    - semantic_id: prefers expected_semantic_id when returning; falls back to the pixel value.
    - coverage: fraction of image pixels occupied by that semantic_id (0..1), or None.
    """
    min_cov = float(min_observation_coverage)
    obs = sim.get_sensor_observations(0)
    if "depth" not in obs:
        return False, None, None
    depth = np.asarray(obs["depth"]).squeeze()
    if depth.ndim != 2:
        return False, None, None
    fx = w / (2 * np.tan(np.radians(hfov_deg) / 2))
    fy = fx
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    sensor_offset = np.array([0.0, 0.88, 0.0])
    R = _quat_to_rotation_matrix(np.array(agent_rot_quat))
    cam_origin = R @ sensor_offset + np.array(agent_pos)
    p_world = np.array(goal_pos_3d, dtype=np.float64)
    p_cam = R.T @ (p_world - cam_origin)
    if p_cam[2] >= -0.05:
        return False, None, None
    x_ndc = p_cam[0] / (-p_cam[2])
    y_ndc = p_cam[1] / (-p_cam[2])
    u = cx + fx * x_ndc
    v = cy + fy * y_ndc
    if u < 0 or u >= w or v < 0 or v >= h:
        return False, None, None
    iv, iu = int(np.round(v)), int(np.round(u))
    dist_to_goal = float(np.linalg.norm(p_world - cam_origin))

    # with coverage, the semantic sensor already saw the object -> counted as observed without the depth check
    # coverage = pixel fraction of the connected component containing the projection point (excludes other instances with the same semantic_id)
    semantic_id = None
    coverage = None
    if "semantic" in obs:
        sem = np.asarray(obs["semantic"]).squeeze()
        if sem.ndim == 2 and 0 <= iv < sem.shape[0] and 0 <= iu < sem.shape[1]:
            # if expected_semantic_id was looked up from the scene, compute coverage with it (avoids pixel mis-mapping)
            sid = int(expected_semantic_id) if expected_semantic_id is not None else int(sem[iv, iu])
            if sid != 0:
                semantic_id = sid
                total_pixels = sem.shape[0] * sem.shape[1]
                obj_mask = (sem == sid)
                if ndlabel is not None:
                    labeled, ncomp = ndlabel(obj_mask.astype(np.uint8))
                    seed_label = labeled[iv, iu]
                    if seed_label != 0:
                        count = int((labeled == seed_label).sum())
                    else:
                        # the projection point is occluded so that pixel lacks the sid -> use the largest connected component of the sid for coverage (reflects the visible region)
                        count = 0
                        if ncomp >= 1:
                            sizes = [int((labeled == l).sum()) for l in range(1, ncomp + 1)]
                            count = max(sizes) if sizes else 0
                else:
                    count = int(obj_mask.sum())
                coverage = count / total_pixels if total_pixels else 0.0
                if coverage > 0 and coverage >= min_cov:
                    if debug:
                        print(f"  [obs check] u={u:.1f} v={v:.1f} coverage={coverage:.4f} -> visible (skip depth)", file=sys.stderr)
                    return True, (expected_semantic_id if expected_semantic_id is not None else semantic_id), coverage

    # only when there is no coverage, use depth agreement to decide occlusion (uses depth_tolerance)
    pass_count = 0
    valid_count = 0
    for dj in range(-sample_radius, sample_radius + 1):
        for di in range(-sample_radius, sample_radius + 1):
            iu_ = iu + di
            iv_ = iv + dj
            if iu_ < 0 or iu_ >= w or iv_ < 0 or iv_ >= h:
                continue
            d = float(depth[iv_, iu_])
            if not np.isfinite(d) or d <= 0:
                continue
            valid_count += 1
            if abs(d - dist_to_goal) <= depth_tolerance:
                pass_count += 1
    if valid_count == 0:
        return False, None, None
    visible = (pass_count / valid_count) >= min_visible_ratio
    if visible and semantic_id is None and "semantic" in obs:
        sem = np.asarray(obs["semantic"]).squeeze()
        if sem.ndim == 2 and 0 <= iv < sem.shape[0] and 0 <= iu < sem.shape[1]:
            sid = int(expected_semantic_id) if expected_semantic_id is not None else int(sem[iv, iu])
            if sid != 0:
                semantic_id = sid
                total_pixels = sem.shape[0] * sem.shape[1]
                obj_mask = (sem == sid)
                if ndlabel is not None:
                    labeled, ncomp = ndlabel(obj_mask.astype(np.uint8))
                    seed_label = labeled[iv, iu]
                    if seed_label != 0:
                        count = int((labeled == seed_label).sum())
                    else:
                        count = 0
                        if ncomp >= 1:
                            sizes = [int((labeled == l).sum()) for l in range(1, ncomp + 1)]
                            count = max(sizes) if sizes else 0
                else:
                    count = int(obj_mask.sum())
                coverage = count / total_pixels if total_pixels else 0.0
    if visible and expected_semantic_id is not None and semantic_id is None:
        semantic_id = int(expected_semantic_id)
    if visible and min_cov > 0 and coverage is not None and float(coverage) < min_cov:
        visible = False
    if debug:
        print(f"  [obs check] u={u:.1f} v={v:.1f} dist_goal={dist_to_goal:.3f} pass={pass_count}/{valid_count} ratio={pass_count/valid_count:.2f} visible={visible}", file=sys.stderr)
    return visible, semantic_id, coverage


def _estimate_positions_from_depth(
    sim,
    waypoints: list,
    goal_pos: np.ndarray,
    all_visible_ids: set,
    id_to_label: dict,
    pathfinder,
) -> list:
    """Estimate (label, x, z) for each visible object from depth + semantic at waypoints."""
    agent = sim.get_agent(0)
    h, w = 480, 640
    hfov_deg = 90
    fx = w / (2 * np.tan(np.radians(hfov_deg) / 2))
    fy = fx
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

    sid_to_pts = {sid: [] for sid in all_visible_ids}

    for i, pt in enumerate(waypoints):
        pos = np.array(pt, dtype=np.float32)
        if i + 1 < len(waypoints):
            next_pt = waypoints[i + 1]
        else:
            next_pt = goal_pos
        quat = rotation_to_face(np.array(next_pt), pos)
        state = habitat_sim.AgentState(position=pos, rotation=quat)
        agent.set_state(state)
        obs = sim.get_sensor_observations(0)
        if "depth" not in obs or "semantic" not in obs:
            continue
        depth = np.asarray(obs["depth"]).squeeze()
        semantic = np.asarray(obs["semantic"]).squeeze().astype(np.int64)
        if depth.shape != semantic.shape:
            continue
        R = _quat_to_rotation_matrix(np.array(agent.get_state().rotation))
        t = np.array(agent.get_state().position)
        sensor_offset = np.array([0.0, 0.88, 0.0])
        cam_origin_world = R @ sensor_offset + t

        for sid in all_visible_ids:
            mask = semantic == sid
            if not np.any(mask):
                continue
            us, vs = np.where(mask)
            ds = depth[us, vs]
            ds = ds[np.isfinite(ds) & (ds > 0.01) & (ds < 10.0)]
            if len(ds) < 3:
                continue
            u_med, v_med = int(np.median(us)), int(np.median(vs))
            d_med = float(np.median(ds))
            x_c = (v_med - cx) * d_med / fx
            y_c = (u_med - cy) * d_med / fy
            z_c = d_med
            p_cam = np.array([x_c, y_c, z_c])
            p_world = R @ (sensor_offset + p_cam) + t
            sid_to_pts[sid].append(p_world)

    out = []
    for sid in all_visible_ids:
        pts = sid_to_pts[sid]
        if not pts:
            continue
        pts = np.array(pts)
        x_med = float(np.median(pts[:, 0]))
        z_med = float(np.median(pts[:, 2]))
        out.append((id_to_label.get(sid, f"id_{sid}"), x_med, z_med))
    return out


def run_observable_objects(
    scene_glb: str,
    semantic_txt: str,
    start_position: list,
    goal_position: list,
    max_waypoints: int = 20,
    out_dir: str = None,
    scene_dataset_config_file: str = None,
    scene_id_in_dataset: str = None,
    multi_heading: bool = False,
    goal_candidates: list = None,
    depth_tolerance: float = 0.35,
) -> set:
    """
    From start_position to goal_position, compute path and collect observable objects.

    - goal_candidates: if provided (from GOAT content goals), observable-object **candidates** are
      restricted to this list; only those actually observed along the path are included,
      and positions come from the GOAT goal positions.
    - if goal_candidates is None, all semantic ids seen along the path are used as before.
    """
    start_pos = np.array(start_position, dtype=np.float32)
    goal_pos = np.array(goal_position, dtype=np.float32)

    sim = create_sim_with_semantic(
        scene_glb,
        scene_dataset_config_file=scene_dataset_config_file,
        scene_id_in_dataset=scene_id_in_dataset,
    )
    pathfinder = sim.pathfinder

    if not pathfinder.is_loaded:
        print("Pathfinder not loaded; navmesh may be missing for this scene.", file=sys.stderr)
        sim.close()
        return set()

    # Snap to navigable
    if not pathfinder.is_navigable(start_pos):
        start_pos = np.array(pathfinder.snap_point(start_pos), dtype=np.float32)
    if not pathfinder.is_navigable(goal_pos):
        goal_pos = np.array(pathfinder.snap_point(goal_pos), dtype=np.float32)

    # Shortest path
    path = habitat_sim.ShortestPath()
    path.requested_start = start_pos
    path.requested_end = goal_pos
    found = pathfinder.find_path(path)
    if not found:
        print("No path found from start to goal.", file=sys.stderr)
        sim.close()
        return set()

    points = list(path.points)
    
    print("len(path.points) =", len(path.points))
    
    waypoints = sample_waypoints(points, max_waypoints)
    
    print("len(waypoints) =", len(waypoints))

    all_visible_ids = set()
    rgb_frames = []  # collect RGB at each waypoint for video
    agent = sim.get_agent(0)
    result_goals = set()
    plot_positions = []  # (label, x, z) for goals observed by projection
    debug_observable = os.environ.get("DEBUG_OBSERVABLE") == "1"

    for i, pt in enumerate(waypoints):
        pos = np.array(pt, dtype=np.float32)
        # Face toward next waypoint or goal (direction of travel)
        if i + 1 < len(waypoints):
            next_pt = np.array(waypoints[i + 1])
        else:
            next_pt = goal_pos
        quat = rotation_to_face(next_pt, pos)
        agent.set_state(habitat_sim.AgentState(position=pos, rotation=quat))
        # GOAT goals: observe by projection (depth check) at this waypoint
        if goal_candidates:
            for g in goal_candidates:
                if (g["object_id"], g["label"]) in result_goals:
                    continue
                try:
                    quat_arr = _quat_to_flat_xyzw(agent.get_state().rotation)
                except (ValueError, TypeError):
                    quat_arr = _quat_to_flat_xyzw(quat)
                visible_goal, _, _ = _is_goal_observed_at_waypoint(
                    sim, pos, quat_arr, np.array(g["position"], dtype=np.float64),
                    depth_tolerance=depth_tolerance,
                    debug=(debug_observable and len(result_goals) == 0),
                )
                if visible_goal:
                    if debug_observable and len(result_goals) == 0:
                        print(f"  [first observed] waypoint={i} goal={g['label']!r}", file=sys.stderr)
                    result_goals.add((g["object_id"], g["label"]))
                    gp = g["position"]
                    plot_positions.append((g["label"], float(gp[0]), float(gp[2])))
        visible = get_visible_semantic_ids(sim)
        all_visible_ids.update(visible)
        # Optional: also looking left/right at each position makes the "observable while moving" list more conservative
        if multi_heading:
            d = next_pt - pos
            d[1] = 0
            n = np.linalg.norm(d)
            if n > 1e-6:
                d = d / n
                left_pt = pos + np.array([-d[2], 0, d[0]], dtype=np.float32)
                agent.set_state(habitat_sim.AgentState(position=pos, rotation=rotation_to_face(left_pt, pos)))
                all_visible_ids.update(get_visible_semantic_ids(sim))
                right_pt = pos + np.array([d[2], 0, -d[0]], dtype=np.float32)
                agent.set_state(habitat_sim.AgentState(position=pos, rotation=rotation_to_face(right_pt, pos)))
                all_visible_ids.update(get_visible_semantic_ids(sim))
        if out_dir:
            agent.set_state(habitat_sim.AgentState(position=pos, rotation=quat))
            obs = sim.get_sensor_observations(0)
            if "rgb" in obs:
                rgb_frames.append(np.asarray(obs["rgb"]).copy())

    id_to_label = load_semantic_labels(semantic_txt)
    result = set()
    for sid in all_visible_ids:
        label = id_to_label.get(sid, f"id_{sid}")
        result.add((sid, label))

    # Get 3D positions of observed objects (for plot and, if goal_candidates, for matching)
    observable_positions = []  # list of (label, x, z) for top-down plot
    sem_scene = getattr(sim, "semantic_scene", None)
    if sem_scene is not None:
        objs = getattr(sem_scene, "objects", None)
        if objs is not None:
            # Build semantic_id -> (x, y, z); scene objects have .semantic_id (pixel value) or use index
            id_to_center = {}
            n_objs = len(objs)
            for i in range(n_objs):
                try:
                    obj = objs[i]
                    aabb = getattr(obj, "aabb", None)
                    if aabb is None:
                        continue
                    c = aabb.center
                    # center can be numpy array or magnum Vector3
                    if hasattr(c, "__getitem__"):
                        pt = (float(c[0]), float(c[1]), float(c[2]))
                    else:
                        pt = (float(c.x), float(c.y), float(c.z))
                    sid_key = getattr(obj, "semantic_id", i)
                    if sid_key is not None:
                        id_to_center[int(sid_key)] = pt
                except (TypeError, ValueError, AttributeError):
                    continue
            for sid in all_visible_ids:
                if sid in id_to_center:
                    x, _y, z = id_to_center[sid]
                    observable_positions.append((id_to_label.get(sid, f"id_{sid}"), x, z))

    # Fallback: estimate positions from depth + semantic at waypoints (semantic_scene aabb often empty in HM3D)
    if not observable_positions and all_visible_ids:
        try:
            obs = sim.get_sensor_observations(0)
            if "depth" in obs:
                observable_positions = _estimate_positions_from_depth(
                    sim, waypoints, goal_pos, all_visible_ids, id_to_label, pathfinder
                )
        except Exception:
            pass

    # When using GOAT goal candidates, result/plot come from projection check in the loop
    if goal_candidates:
        result = result_goals
        observable_positions = plot_positions

    if out_dir and observable_positions:
        print(f"Plotting {len(observable_positions)} observable object positions on map.", file=sys.stderr)
    elif out_dir and all_visible_ids and not observable_positions:
        print("Warning: could not get 3D positions for observable objects (semantic_scene missing or id mismatch).", file=sys.stderr)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        # Visualize (include object positions on map)
        plot_path_and_observable(
            pathfinder=pathfinder,
            start_pos=start_pos,
            goal_pos=goal_pos,
            path_points=points,
            observable_labels=sorted(set(l for _, l in result)),
            observable_positions=observable_positions,
            semantic_txt=semantic_txt,
            out_dir=out_dir,
        )
        # Save list
        out_path = Path(out_dir) / "observable_objects.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("Observable object labels along path (start -> goal):\n")
            for sid, label in sorted(result, key=lambda x: (x[1], x[0])):
                f.write(f"  {sid}: {label}\n")

        # Save RGB views along path as video
        if out_dir and not rgb_frames:
            print("No RGB frames collected (sensor key may differ).", file=sys.stderr)
        if rgb_frames:
            video_path = Path(out_dir) / "path_rgb.mp4"
            if save_rgb_video(rgb_frames, video_path, fps=3.0):
                print(f"RGB video saved to {video_path} ({len(rgb_frames)} frames)", file=sys.stderr)
            else:
                # Fallback: save as image sequence
                frames_dir = Path(out_dir) / "path_rgb_frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                for i, f in enumerate(rgb_frames):
                    arr = np.asarray(f).squeeze()
                    if arr.dtype != np.uint8:
                        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.1 else arr.astype(np.uint8)
                    else:
                        arr = arr.astype(np.uint8)
                    if arr.ndim == 2:
                        arr = np.stack([arr] * 3, axis=-1)
                    elif arr.ndim == 3 and arr.shape[2] == 4:
                        arr = arr[:, :, :3]
                    if arr.ndim == 3 and arr.shape[2] >= 3:
                        if _HAS_IMAGEIO:
                            imageio.v3.imwrite(str(frames_dir / f"frame_{i:04d}.png"), arr[:, :, :3])
                        elif plt is not None:
                            plt.imsave(frames_dir / f"frame_{i:04d}.png", arr[:, :, :3])
                print(f"RGB video write failed; saved {len(rgb_frames)} frames to {frames_dir}", file=sys.stderr)
        elif not _HAS_IMAGEIO and not _HAS_CV2:
            print("Install imageio or opencv-python to save RGB video.", file=sys.stderr)

    sim.close()
    return result


def plot_path_and_observable(
    pathfinder,
    start_pos: np.ndarray,
    goal_pos: np.ndarray,
    path_points: list,
    observable_labels: list,
    semantic_txt: str,
    out_dir: str,
    observable_positions: list = None,
):
    """Draw top-down map with start, goal, path, observable object list and their positions.

    observable_positions: optional list of (label, x, z) in world coords for each observed object.
    """
    if plt is None:
        return
    try:
        # Collect all Y (heights) along path so we can show navigable area across the path's vertical range.
        ys = [float(start_pos[1]), float(goal_pos[1])]
        if path_points:
            for pt in path_points:
                ys.append(float(pt[1]))
        ys = np.unique(np.clip(ys, -1e6, 1e6))
        if len(ys) == 0:
            ys = np.array([0.0])
        # Sample up to 8 heights in the path's Y range so the combined map has navigable (white) where path lives.
        n_heights = min(8, max(1, len(ys)))
        heights = np.linspace(float(np.min(ys)), float(np.max(ys)), n_heights)
        top_down = None
        for h in heights:
            slice_view = pathfinder.get_topdown_view(
                meters_per_pixel=0.02, height=float(h)
            ).astype(np.uint8)
            if top_down is None:
                top_down = slice_view.copy()
            else:
                # Union: white (navigable) if navigable at any height in range
                top_down = np.maximum(top_down, slice_view)
        if top_down is None:
            return
    except Exception:
        return
    h, w = top_down.shape
    lower, upper = pathfinder.get_bounds()
    x_range = max(upper[0] - lower[0], 1e-6)
    z_range = max(upper[2] - lower[2], 1e-6)

    # Check if row order matches: py = (1-nz) assumes row 0 = max Z; py = nz assumes row 0 = min Z.
    # Count how many path+start+goal pixels land on white (top_down > 0) with each formula.
    def _to_px_py(x, z, use_one_minus_nz):
        nx = (float(x) - lower[0]) / x_range
        nz = (float(z) - lower[2]) / z_range
        px = int(np.clip(nx * (w - 1), 0, w - 1))
        if use_one_minus_nz:
            py = int(np.clip((1 - nz) * (h - 1), 0, h - 1))
        else:
            py = int(np.clip(nz * (h - 1), 0, h - 1))
        return px, py

    check_pts = [(start_pos[0], start_pos[2]), (goal_pos[0], goal_pos[2])]
    for pt in path_points:
        check_pts.append((pt[0], pt[2]))
    on_white_1minus = 0
    on_white_nz = 0
    for x, z in check_pts:
        px1, py1 = _to_px_py(x, z, True)
        px2, py2 = _to_px_py(x, z, False)
        if top_down[py1, px1] > 0:
            on_white_1minus += 1
        if top_down[py2, px2] > 0:
            on_white_nz += 1
    use_one_minus_nz = on_white_1minus >= on_white_nz
    if on_white_nz > on_white_1minus:
        print(f"Top-down row order: using py=nz (row 0 = min Z); on_white (1-nz)={on_white_1minus} vs nz={on_white_nz}", file=sys.stderr)

    def world_to_img(x, z):
        return _to_px_py(x, z, use_one_minus_nz)

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    
    ax.imshow(top_down, cmap="gray", origin="upper")

    z_top = 10
    # Path: blue circles, clearly visible
    path_x, path_y = [], []
    for pt in path_points:
        px, py = world_to_img(pt[0], pt[2])
        path_x.append(px)
        path_y.append(py)
    ax.plot(path_x, path_y, "o", color="blue", markersize=8, markeredgecolor="white",
            markeredgewidth=1.5, label="Path", zorder=z_top)

    # Start / Goal on top (larger, distinct)
    sx, sy = world_to_img(start_pos[0], start_pos[2])
    gx, gy = world_to_img(goal_pos[0], goal_pos[2])
    ax.plot(sx, sy, "o", color="lime", markersize=14, markeredgecolor="darkgreen",
            markeredgewidth=2, label="Start", zorder=z_top + 1)
    ax.plot(gx, gy, "*", color="red", markersize=18, markeredgecolor="darkred",
            markeredgewidth=1, label="Goal", zorder=z_top + 1)

    # Observable object positions: orange circles, clearly visible
    if observable_positions:
        ox_list, oy_list = [], []
        for _label, wx, wz in observable_positions:
            px, py = world_to_img(wx, wz)
            ox_list.append(px)
            oy_list.append(py)
        ax.plot(ox_list, oy_list, "o", color="darkorange", markersize=10,
                markeredgecolor="black", markeredgewidth=1.5, label="Observable objects", zorder=z_top + 1)

    ax.set_title("Top-down: Start → Goal path")
    ax.legend(loc="upper left")
    text = "Observable objects:\n" + "\n".join(observable_labels[:30])
    if len(observable_labels) > 30:
        text += f"\n... and {len(observable_labels) - 30} more"
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=8,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "path_and_observable.png", dpi=120, bbox_inches="tight")
    plt.close()


def parse_args():
    p = argparse.ArgumentParser(description="Compute observable objects along start→goal path in a scene")
    p.add_argument("--scene_glb", type=str, required=True, help="Path to scene .glb (e.g. .../4ok3usBNeis.basis.glb)")
    p.add_argument("--semantic_txt", type=str, required=True, help="Path to scene .semantic.txt")
    p.add_argument("--scene_dataset_config", type=str, default=None,
                   help="Path to .scene_dataset_config.json (required for semantic annotations; e.g. data/scene_datasets/hm3d_v0.2/val/hm3d_annotated_val_basis.scene_dataset_config.json)")
    p.add_argument("--scene_id", type=str, default=None,
                   help="Scene handle in dataset (e.g. 00877-4ok3usBNeis/4ok3usBNeis.basis.glb). If not set but --scene_dataset_config is, inferred from --scene_glb.")
    p.add_argument("--episode_dir", type=str, default=None,
                   help="Path to goat_episodes/{scene_id}_{ep_id} to read start from episode_info.json and goal from final.json")
    p.add_argument("--goat_content_path", type=str, default=None,
                   help="Path to GOAT content .json.gz for this scene (to resolve goal position from object_id)")
    p.add_argument("--start_position", type=float, nargs=3, default=None, help="x y z in meters")
    p.add_argument("--goal_position", type=float, nargs=3, default=None, help="x y z in meters (or use episode_dir)")
    p.add_argument("--goal_object_id", type=str, default=None,
                   help="If with episode_dir+goat_content_path, use this object_id position as goal")
    p.add_argument("--max_waypoints", type=int, default=20, help="Max waypoints to sample for visibility")
    p.add_argument("--out_dir", type=str, default="./observable_out", help="Output directory for plot and list")
    p.add_argument("--multi_heading", action="store_true", help="At each waypoint also look left/right 90° for a more complete observable list")
    p.add_argument("--depth_tolerance", type=float, default=0.35, help="Depth occlusion check tolerance in meters (larger = more goals may count as observable)")
    return p.parse_args()


def load_goal_candidates_from_content(content_path: str) -> list:
    """Load goal objects that have lang_desc from GOAT content. Returns list of dicts with object_id, position, label (from lang_desc)."""
    with gzip.open(content_path, "rt", encoding="utf-8") as f:
        content = json.load(f)
    goals = content.get("goals", {})
    candidates = []
    seen_ids = set()
    for key, instances in goals.items():
        if not isinstance(instances, list):
            instances = [instances] if isinstance(instances, dict) and instances.get("position") else []
        for inst in instances:
            lang_desc = inst.get("lang_desc")
            if not lang_desc or not isinstance(lang_desc, str) or not lang_desc.strip():
                continue
            oid = inst.get("object_id")
            if oid is None or oid in seen_ids:
                continue
            seen_ids.add(oid)
            pos = inst.get("position")
            if pos is None or len(pos) < 3:
                continue
            label = lang_desc.strip()
            if len(label) > 60:
                label = label[:57] + "..."
            candidates.append({"object_id": oid, "position": pos, "label": label})
    return candidates


def get_goal_position_from_content(content_path: str, object_id: str) -> list:
    """Get 3D position for object_id from GOAT content."""
    with gzip.open(content_path, "rt", encoding="utf-8") as f:
        content = json.load(f)
    goals = content.get("goals", {})
    for key, instances in goals.items():
        if not isinstance(instances, list):
            continue
        for inst in instances:
            if inst.get("object_id") == object_id:
                return inst.get("position")
    return None


def main():
    args = parse_args()

    start_position = args.start_position
    goal_position = args.goal_position

    if args.episode_dir:
        ep_dir = Path(args.episode_dir)
        episode_info_path = ep_dir / "episode_info.json"
        final_path = ep_dir / "final.json"
        if not episode_info_path.exists():
            print(f"Missing {episode_info_path}", file=sys.stderr)
            sys.exit(1)
        with open(episode_info_path, "r") as f:
            ep_info = json.load(f)
        start_position = start_position or ep_info.get("start_position")
        if goal_position is None and final_path.exists() and args.goat_content_path:
            with open(final_path, "r") as f:
                final_data = json.load(f)
            goal_id = args.goal_object_id
            if not goal_id:
                for k in final_data:
                    if k != "room_info":
                        goal_id = k
                        break
            if goal_id:
                goal_position = get_goal_position_from_content(args.goat_content_path, goal_id)
            if goal_position is None:
                print("Could not resolve goal 3D position from content; use --goal_position x y z", file=sys.stderr)
                sys.exit(1)

    if start_position is None or goal_position is None:
        print("Provide either --episode_dir and --goat_content_path, or --start_position and --goal_position.", file=sys.stderr)
        sys.exit(1)

    # Infer scene_id for dataset from scene_glb (e.g. .../val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb -> 00877-4ok3usBNeis/4ok3usBNeis.basis.glb)
    scene_id_in_dataset = args.scene_id
    if args.scene_dataset_config and not scene_id_in_dataset and args.scene_glb:
        parts = Path(args.scene_glb).parts
        if len(parts) >= 2:
            scene_id_in_dataset = f"{parts[-2]}/{parts[-1]}"

    goal_candidates = None
    if args.goat_content_path and Path(args.goat_content_path).exists():
        goal_candidates = load_goal_candidates_from_content(args.goat_content_path)
        if goal_candidates:
            print(f"Loaded {len(goal_candidates)} goal candidates from GOAT content.", file=sys.stderr)

    result = run_observable_objects(
        scene_glb=args.scene_glb,
        semantic_txt=args.semantic_txt,
        start_position=start_position,
        goal_position=goal_position,
        max_waypoints=args.max_waypoints,
        out_dir=args.out_dir,
        scene_dataset_config_file=args.scene_dataset_config,
        scene_id_in_dataset=scene_id_in_dataset,
        multi_heading=args.multi_heading,
        goal_candidates=goal_candidates,
        depth_tolerance=args.depth_tolerance,
    )

    print("Observable object labels along path:")
    for sid, label in sorted(result, key=lambda x: (x[1], x[0])):
        print(f"  {sid}: {label}")
    print(f"\nTotal: {len(result)} observable objects. Output saved to {args.out_dir}")


if __name__ == "__main__":
    main()
