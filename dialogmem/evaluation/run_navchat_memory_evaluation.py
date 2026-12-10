import os

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HABITAT_SIM_LOG"] = "quiet"
os.environ["MAGNUM_LOG"] = "quiet"

import argparse
import hashlib
import json
import logging
import math
import pickle
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import habitat_sim
import numpy as np
import open_clip
import torch
from habitat_sim.utils.common import quat_from_coeffs, quat_to_angle_axis
from omegaconf import OmegaConf
from ultralytics import SAM, YOLOWorld

from src.geom import get_cam_intr, get_scene_bnds
from src.habitat import pose_habitat_to_tsdf
from src.dialogue_grounding_filter import (
    dialogue_turn_rows_for_item_evidence,
    filter_dialogue_grounded_qa_items,
)
from src.navchat_memory_dataset import (
    answer_match,
    iter_episode_dirs,
    load_episode_bundle,
    resolve_hm3d_scene_id,
)
from src.navchat_qa_judge import get_qa_llm_match_score
from src.object_memory_oracle import build_object_memory_oracle
from src.object_memory_simple import (
    build_object_memory_simple,
    object_memory_cache_payload,
)
from src.query_vlm_navchat import (
    oracle_entry_metadata_text,
    RawFrameChoice,
    query_navchat_navigation,
    query_navchat_navigation_conceptgraph,
    query_navchat_navigation_object_memory,
    query_navchat_navigation_object_memory_oracle,
    query_navchat_navigation_raw,
    query_navchat_qa,
    query_navchat_qa_conceptgraph,
    query_navchat_qa_object_memory,
    query_navchat_qa_object_memory_oracle,
    query_navchat_qa_raw,
)
from src.scene_goatbench import Scene
from src.tsdf_planner import Frontier, SnapShot, TSDFPlanner
from src.utils import resize_image


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    return getattr(cfg, name, default) if cfg is not None else default


def _raw_frame_prompt_size(cfg) -> Tuple[int, int]:
    """Return the image size used for raw-frame VLM inputs."""
    height = int(_cfg_value(cfg, "raw_frame_image_h", _cfg_value(cfg, "prompt_h", 360)))
    width = int(_cfg_value(cfg, "raw_frame_image_w", _cfg_value(cfg, "prompt_w", 360)))
    return max(1, height), max(1, width)


def _resize_raw_frame(rgb: np.ndarray, cfg) -> np.ndarray:
    height, width = _raw_frame_prompt_size(cfg)
    return resize_image(rgb[..., :3], height, width)


def _memory_backend(cfg) -> str:
    return str(_cfg_value(cfg, "memory_backend", "3dmem")).strip().lower()

def _raw_backend(memory_backend: str) -> bool:
    return memory_backend in {
        "frames_dialogue",
        "frames+dialogue",
        "rawframes_dialogue",
        "frames",
        "rawframes",
        "raw_frames",
        "dialogue",
        "dialogue_only",
        "blind",
    }


def _object_memory_backend(memory_backend: str) -> bool:
    return memory_backend in {
        "object_memory_simple",
        "object_memory",
        "object_memory_dialogue",
        "object_memory_oracle",
        "object_memory_oracle_gt_pose",
    }


def _oracle_object_memory_backend(memory_backend: str) -> bool:
    return memory_backend in {
        "object_memory_oracle",
        "object_memory_oracle_gt_pose",
    }


def _oracle_retrieval_only_enabled(cfg) -> bool:
    return bool(_cfg_value(cfg, "oracle_retrieval_only", False))


def _exclude_non_dialogue_grounded_social_answers_enabled(cfg) -> bool:
    return bool(_cfg_value(cfg, "exclude_non_dialogue_grounded_social_answers", True))


def _filter_qa_items_for_dialogue_grounding(bundle: Dict[str, Any], items: List[Dict[str, Any]], cfg) -> List[Dict[str, Any]]:
    if not _exclude_non_dialogue_grounded_social_answers_enabled(cfg):
        return items
    return filter_dialogue_grounded_qa_items(items, bundle.get("dialogue_data") or {})


def _normalize_evidence_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _object_category(object_id: str) -> str:
    object_id = str(object_id or "")
    if "_" not in object_id:
        return object_id
    return object_id.rsplit("_", 1)[0]


def _evidence_text_set(rows: Any) -> Tuple[str, ...]:
    if not isinstance(rows, list):
        return ()
    return tuple(
        sorted(
            {
                normalized
                for row in rows
                if isinstance(row, dict)
                for normalized in [_normalize_evidence_text(row.get("evidence_text") or "")]
                if normalized
            }
        )
    )


def _qa_ambiguity_key(item: Dict[str, Any], mode: str) -> Tuple[Any, ...]:
    object_id = str(item.get("object_id_ref") or "")
    if mode == "exact_text":
        return (_normalize_evidence_text(item.get("question") or ""),)
    if mode == "retrieval_cue":
        return (
            _object_category(object_id),
            _evidence_text_set(item.get("retrieval_evidence") or []),
        )
    if mode == "full_evidence":
        return (
            _object_category(object_id),
            _evidence_text_set(item.get("retrieval_evidence") or []),
            _evidence_text_set(item.get("answer_evidence") or []),
        )
    raise ValueError(f"Unknown QA ambiguity mode: {mode}")


def _nav_ambiguity_key(item: Dict[str, Any], mode: str) -> Tuple[Any, ...]:
    object_id = str(item.get("object_id") or "")
    if mode == "exact_text":
        return (_normalize_evidence_text(item.get("instruction_en") or ""),)
    if mode in {"retrieval_cue", "full_evidence"}:
        return (
            _object_category(object_id),
            _evidence_text_set(item.get("evidence") or []),
        )
    raise ValueError(f"Unknown navigation ambiguity mode: {mode}")


def _ambiguity_filter_mode(cfg, task: str) -> str:
    specific = _cfg_value(cfg, f"{task}_ambiguity_filter", None)
    mode = specific if specific is not None else _cfg_value(cfg, "ambiguity_filter", "retrieval_cue")
    mode = str(mode or "none").strip().lower()
    aliases = {
        "off": "none",
        "false": "none",
        "disabled": "none",
        "cue": "retrieval_cue",
        "retrieval": "retrieval_cue",
        "text": "exact_text",
        "exact": "exact_text",
        "full": "full_evidence",
    }
    return aliases.get(mode, mode)


def _keep_one_per_ambiguity_group(items: List[Dict[str, Any]], cfg, task: str) -> List[Dict[str, Any]]:
    mode = _ambiguity_filter_mode(cfg, task)
    if mode == "none":
        return items
    if task == "qa":
        key_fn = _qa_ambiguity_key
        object_id_key = "object_id_ref"
    elif task == "nav":
        key_fn = _nav_ambiguity_key
        object_id_key = "object_id"
    else:
        raise ValueError(f"Unknown task: {task}")

    groups: Dict[Tuple[Any, ...], Set[str]] = {}
    for item in items:
        key = key_fn(item, mode)
        groups.setdefault(key, set()).add(str(item.get(object_id_key) or ""))
    ambiguous_keys = {key for key, object_ids in groups.items() if len(object_ids) > 1}
    if not ambiguous_keys:
        return items

    kept_keys: Set[Tuple[Any, ...]] = set()
    filtered: List[Dict[str, Any]] = []
    dropped = 0
    for item in items:
        key = key_fn(item, mode)
        if key in ambiguous_keys:
            if key in kept_keys:
                dropped += 1
                continue
            kept_keys.add(key)
        filtered.append(item)
    logging.info(
        "Ambiguity filter (%s/%s): kept %d/%d items, collapsed %d ambiguous groups, dropped %d duplicates",
        task,
        mode,
        len(filtered),
        len(items),
        len(ambiguous_keys),
        dropped,
    )
    return filtered


def _item_retrieval_evidence(item: Dict[str, Any], task: str) -> List[Dict[str, Any]]:
    if task == "qa":
        rows = item.get("retrieval_evidence")
        if isinstance(rows, list) and rows:
            return rows
    rows = item.get("evidence")
    return rows if isinstance(rows, list) else []


def _item_answer_evidence(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = item.get("answer_evidence")
    return rows if isinstance(rows, list) else []


def _item_target_semantic_id(item: Dict[str, Any]) -> Optional[int]:
    target = item.get("target_metadata") or item.get("target_object") or {}
    semantic_id = target.get("semantic_id")
    if semantic_id is None:
        metadata = target.get("metadata") if isinstance(target.get("metadata"), dict) else {}
        semantic_id = metadata.get("semantic_id")
    try:
        return int(semantic_id) if semantic_id is not None else None
    except Exception:
        return None


def _item_observed_pose_indices(item: Dict[str, Any]) -> Set[int]:
    target = item.get("target_metadata") or item.get("target_object") or {}
    metadata = target.get("metadata") if isinstance(target.get("metadata"), dict) else {}
    indices = (
        target.get("observed_path_pose_indices")
        or metadata.get("observed_path_pose_indices")
        or []
    )
    out: Set[int] = set()
    for idx in indices:
        try:
            out.add(int(idx))
        except Exception:
            continue
    return out


def _filter_raw_frames_for_oracle_retrieval(
    raw_frames: List[Dict[str, Any]], item: Dict[str, Any], task: str
) -> List[Dict[str, Any]]:
    semantic_id = _item_target_semantic_id(item)
    observed_pose_indices = _item_observed_pose_indices(item)
    filtered: List[Dict[str, Any]] = []
    for frame in raw_frames:
        keep = False
        if semantic_id is not None:
            counts = frame.get("semantic_counts") or {}
            try:
                keep = int(counts.get(int(semantic_id), 0)) > 0
            except Exception:
                keep = False
        if not keep and observed_pose_indices:
            frame_pose_idx = frame.get("source_path_pose_index", frame.get("path_pose_index"))
            try:
                keep = int(frame_pose_idx) in observed_pose_indices
            except Exception:
                keep = False
        if keep:
            filtered.append(frame)
    return filtered or raw_frames


def _filter_dialogue_for_oracle_retrieval(
    dialogue_text: str,
    dialogue_turns: List[str],
    item: Dict[str, Any],
    task: str,
    dialogue_data: Dict[str, Any],
) -> Tuple[str, List[str]]:
    kept = dialogue_turn_rows_for_item_evidence(item, task, dialogue_data or {})
    if not kept:
        return "", []
    return "\n".join(kept), kept


def _oracle_raw_context(
    item: Dict[str, Any],
    task: str,
    raw_frames: List[Dict[str, Any]],
    dialogue_text: str,
    dialogue_turns: List[str],
    dialogue_data: Dict[str, Any],
    cfg,
) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    if not _oracle_retrieval_only_enabled(cfg):
        return raw_frames, dialogue_text, dialogue_turns
    filtered_frames = _filter_raw_frames_for_oracle_retrieval(raw_frames, item, task)
    filtered_dialogue_text, filtered_dialogue_turns = _filter_dialogue_for_oracle_retrieval(
        dialogue_text, dialogue_turns, item, task, dialogue_data
    )
    logging.info(
        "Oracle retrieval-only %s context: frames %d -> %d, dialogue turns %d -> %d",
        task,
        len(raw_frames),
        len(filtered_frames),
        len(dialogue_turns),
        len(filtered_dialogue_turns),
    )
    return filtered_frames, filtered_dialogue_text, filtered_dialogue_turns


def _stable_int_seed(*parts: Any) -> int:
    text = "::".join(str(part) for part in parts)
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def _cue_values(item: Dict[str, Any], field: str) -> Tuple[str, ...]:
    cue = item.get("retrieval_cue") or {}
    values = cue.get(field) or []
    if isinstance(values, str):
        values = [values]
    return tuple(sorted(str(value) for value in values if value))


def _stratification_key(item: Dict[str, Any], task: str) -> Tuple[Any, ...]:
    cue = item.get("retrieval_cue") or {}
    domains = _cue_values(item, "domains")
    types = _cue_values(item, "types")
    compositional = bool(cue.get("compositional", False))
    difficulty = item.get("reasoning_difficulty") or "unknown"
    if task == "qa":
        answer_kind = item.get("answer_domain") or item.get("answer_type") or "unknown"
    else:
        answer_kind = item.get("target_object_category") or item.get("object_category") or "unknown"
    return domains, types, compositional, difficulty, answer_kind


def _select_episode_items(
    items: List[Dict[str, Any]],
    *,
    max_items: int,
    mode: str,
    seed: int,
    episode: str,
    task: str,
) -> List[Dict[str, Any]]:
    if not max_items or max_items <= 0 or len(items) <= max_items:
        selected = list(enumerate(items))
    else:
        mode = (mode or "head").strip().lower()
        if mode == "head":
            selected = list(enumerate(items[:max_items]))
        elif mode == "random":
            rng = random.Random(_stable_int_seed(seed, episode, task))
            indices = list(range(len(items)))
            rng.shuffle(indices)
            selected = sorted((idx, items[idx]) for idx in indices[:max_items])
        elif mode == "stratified":
            rng = random.Random(_stable_int_seed(seed, episode, task))
            groups: Dict[Tuple[Any, ...], List[int]] = {}
            for idx, item in enumerate(items):
                groups.setdefault(_stratification_key(item, task), []).append(idx)
            for group_indices in groups.values():
                rng.shuffle(group_indices)
            ordered_keys = sorted(groups, key=lambda key: (-len(groups[key]), repr(key)))
            picked: List[int] = []
            while ordered_keys and len(picked) < max_items:
                next_keys = []
                for key in ordered_keys:
                    if len(picked) >= max_items:
                        break
                    if groups[key]:
                        picked.append(groups[key].pop())
                    if groups[key]:
                        next_keys.append(key)
                ordered_keys = next_keys
            selected = sorted((idx, items[idx]) for idx in picked)
        else:
            raise ValueError(f"Unknown item sampling mode: {mode}")

    sampled_items = []
    for sample_rank, (original_index, item) in enumerate(selected):
        item_copy = dict(item)
        item_copy["_episode_item_index"] = original_index
        item_copy["_sample_rank"] = sample_rank
        item_copy["_sampled_from_count"] = len(items)
        item_copy["_item_sampling_mode"] = mode
        sampled_items.append(item_copy)
    return sampled_items


def _rotation_to_angle(rotation: List[float]) -> float:
    quat = quat_from_coeffs(rotation)
    angle, axis = quat_to_angle_axis(quat)
    return float(angle * axis[1] / np.abs(axis[1]))


def _load_models(cfg):
    detection_model = YOLOWorld(cfg.yolo_model_name)
    logging.info("Loaded YOLO model %s", cfg.yolo_model_name)

    sam_predictor = SAM(cfg.sam_model_name)
    logging.info("Loaded SAM model %s", cfg.sam_model_name)

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", "laion2b_s34b_b79k"
    )
    clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
    logging.info("Loaded CLIP model")
    return detection_model, sam_predictor, clip_model, clip_preprocess, clip_tokenizer


class _NoopDetectionModel:
    def set_classes(self, classes):
        self.classes = classes


class _NoopClipModel:
    def to(self, device):
        return self


def _raw_scene_models():
    return _NoopDetectionModel(), None, _NoopClipModel(), None, None


def _semantic_counts(semantic_obs: Optional[np.ndarray]) -> Dict[int, int]:
    if semantic_obs is None:
        return {}
    values, counts = np.unique(semantic_obs, return_counts=True)
    out: Dict[int, int] = {}
    for value, count in zip(values, counts):
        value = int(value)
        if value <= 0:
            continue
        out[value] = int(count)
    return out


def _semantic_total_pixels(semantic_obs: Optional[np.ndarray]) -> Optional[int]:
    if semantic_obs is None:
        return None
    return int(np.asarray(semantic_obs).size)


def _phase1_observation_mode(cfg) -> str:
    return str(_cfg_value(cfg, "phase1_observation_mode", "keyframe")).strip().lower()


def _quat_to_rotation_matrix_3x3(q: List[float]) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def _quat_normalize_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def _quat_mul_xyzw(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = [float(x) for x in np.asarray(qa, dtype=np.float64).reshape(4)]
    bx, by, bz, bw = [float(x) for x in np.asarray(qb, dtype=np.float64).reshape(4)]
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
    half = float(delta_yaw) * 0.5
    return np.array([0.0, np.sin(half), 0.0, np.cos(half)], dtype=np.float64)


def _agent_forward_xz_from_quat_xyzw(rot: List[float]) -> np.ndarray:
    forward = _quat_to_rotation_matrix_3x3(rot) @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    forward[1] = 0.0
    norm = float(np.linalg.norm(forward))
    if norm < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return forward / norm


def _horizontal_signed_angle(from_xz: np.ndarray, to_xz: np.ndarray) -> float:
    src = np.asarray(from_xz, dtype=np.float64).reshape(3)
    dst = np.asarray(to_xz, dtype=np.float64).reshape(3)
    src[1] = 0.0
    dst[1] = 0.0
    src_norm = float(np.linalg.norm(src))
    dst_norm = float(np.linalg.norm(dst))
    if src_norm < 1e-8 or dst_norm < 1e-8:
        return 0.0
    src = src / src_norm
    dst = dst / dst_norm
    dot = float(np.clip(np.dot(src, dst), -1.0, 1.0))
    cross_y = float(src[0] * dst[2] - src[2] * dst[0])
    return float(np.arctan2(cross_y, dot))


def _expand_keyframe_poses_low_level(
    keyframes: List[Dict[str, Any]],
    pathfinder,
    cfg,
) -> List[Dict[str, Any]]:
    if not keyframes:
        return []

    forward_m = float(_cfg_value(cfg, "phase1_lowlevel_forward_m", 0.25))
    turn_deg = float(_cfg_value(cfg, "phase1_lowlevel_turn_deg", 30.0))
    position_tol = float(_cfg_value(cfg, "phase1_lowlevel_position_tol", 0.12))
    max_steps_per_segment = int(_cfg_value(cfg, "phase1_lowlevel_max_steps_per_segment", 20000))
    stagnation_limit = int(_cfg_value(cfg, "phase1_lowlevel_stagnation_limit", 80))
    turn_rad = float(np.radians(turn_deg))
    can_snap = pathfinder is not None and getattr(pathfinder, "is_loaded", False)

    def snap(pos3: np.ndarray) -> np.ndarray:
        pos = np.asarray(pos3, dtype=np.float64).reshape(3)
        if can_snap:
            try:
                snapped = pathfinder.snap_point(np.asarray(pos, dtype=np.float32))
                if snapped is not None:
                    return np.asarray(snapped, dtype=np.float64)
            except Exception:
                pass
        return pos

    out: List[Dict[str, Any]] = []

    def append_pose(pos: np.ndarray, rot_xyzw: List[float], source_idx: int) -> None:
        rot = list(rot_xyzw) if len(rot_xyzw) == 4 else [0.0, 0.0, 0.0, 1.0]
        entry = {
            "position": [float(pos[0]), float(pos[1]), float(pos[2])],
            "rotation": [float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])],
            "path_pose_index": int(source_idx),
            "source_path_pose_index": int(source_idx),
            "lowlevel_frame_idx": len(out),
            "observation_mode": "lowlevel",
        }
        if out:
            prev = out[-1]
            same_position = all(
                abs(entry["position"][idx] - float(prev["position"][idx])) < 1e-4
                for idx in range(3)
            )
            same_rotation = all(
                abs(entry["rotation"][idx] - float(prev["rotation"][idx])) < 1e-4
                for idx in range(4)
            )
            if same_position and same_rotation:
                return
        out.append(entry)

    first = keyframes[0]
    first_rot = first.get("rotation") or [0.0, 0.0, 0.0, 1.0]
    first_pos = snap(np.asarray(first["position"][:3], dtype=np.float64))
    append_pose(first_pos, first_rot, 0)

    for segment_idx in range(len(keyframes) - 1):
        goal = keyframes[segment_idx + 1]
        goal_pos = np.asarray(goal["position"][:3], dtype=np.float64)
        goal_rot = goal.get("rotation") or [0.0, 0.0, 0.0, 1.0]
        current_pos = np.asarray(out[-1]["position"], dtype=np.float64)
        current_rot = _quat_normalize_xyzw(np.asarray(out[-1]["rotation"], dtype=np.float64))
        steps = 0
        stagnation = 0
        last_dist = float("inf")

        while steps < max_steps_per_segment:
            steps += 1
            current_pos = snap(current_pos)
            to_goal = goal_pos - current_pos
            to_goal[1] = 0.0
            dist = float(np.linalg.norm(to_goal))
            if dist <= position_tol:
                break
            if dist >= last_dist - 1e-5:
                stagnation += 1
            else:
                stagnation = 0
            last_dist = dist
            if stagnation >= stagnation_limit:
                logging.warning(
                    "Low-level phase1 expansion stagnated at segment %d after %d steps",
                    segment_idx,
                    steps,
                )
                break

            to_dir = to_goal / max(dist, 1e-8)
            forward = _agent_forward_xz_from_quat_xyzw(current_rot.tolist())
            angle = _horizontal_signed_angle(forward, to_dir)
            if abs(angle) > np.radians(2.0):
                step_turn = float(np.sign(angle)) * min(abs(angle), turn_rad)
                current_rot = _quat_normalize_xyzw(
                    _quat_mul_xyzw(_quat_yaw_world_y(step_turn), current_rot)
                )
                append_pose(current_pos, current_rot.tolist(), segment_idx)
                continue

            step_linear = min(forward_m, max(dist - position_tol * 0.5, 0.0))
            if step_linear < 1e-6:
                break
            current_pos = snap(current_pos + forward * step_linear)
            append_pose(current_pos, current_rot.tolist(), segment_idx)
        else:
            logging.warning(
                "Low-level phase1 expansion hit max steps at segment %d",
                segment_idx,
            )

        append_pose(snap(goal_pos), goal_rot, segment_idx + 1)

    return out


def _phase1_replay_poses(path_poses: List[Dict[str, Any]], pathfinder, cfg) -> List[Dict[str, Any]]:
    if _phase1_observation_mode(cfg) == "lowlevel":
        poses = _expand_keyframe_poses_low_level(path_poses, pathfinder, cfg)
        logging.info(
            "Expanded phase1 path to %d low-level observation frames from %d keyframes",
            len(poses),
            len(path_poses),
        )
        return poses

    stride = max(1, int(_cfg_value(cfg, "phase1_pose_stride", 1)))
    max_poses = int(_cfg_value(cfg, "phase1_max_poses", 0) or 0)
    selected = []
    for frame_idx, pose in enumerate(path_poses[::stride]):
        path_pose_index = frame_idx * stride
        selected.append(
            {
                **pose,
                "path_pose_index": path_pose_index,
                "source_path_pose_index": path_pose_index,
                "lowlevel_frame_idx": None,
                "observation_mode": "keyframe",
            }
        )
    if max_poses > 0:
        selected = selected[:max_poses]
    return selected


# ---------------------------------------------------------------------------
# Phase-1 snapshot cache
# ---------------------------------------------------------------------------

def _obs_cache_key(cfg) -> str:
    """Stable hash of observation params that determine which frames are rendered."""
    obs_mode = _phase1_observation_mode(cfg)
    params: Dict[str, Any] = {
        "obs_mode": obs_mode,
        "img_height": int(_cfg_value(cfg, "img_height", 1280)),
        "img_width": int(_cfg_value(cfg, "img_width", 1280)),
        "hfov": float(_cfg_value(cfg, "hfov", 120)),
        "prompt_h": int(_cfg_value(cfg, "prompt_h", 360)),
        "prompt_w": int(_cfg_value(cfg, "prompt_w", 360)),
        "pose_stride": int(_cfg_value(cfg, "phase1_pose_stride", 1)),
        "max_poses": int(_cfg_value(cfg, "phase1_max_poses", 0)),
    }
    if obs_mode == "lowlevel":
        params.update({
            "forward_m": float(_cfg_value(cfg, "phase1_lowlevel_forward_m", 0.25)),
            "turn_deg": float(_cfg_value(cfg, "phase1_lowlevel_turn_deg", 30.0)),
            "position_tol": float(_cfg_value(cfg, "phase1_lowlevel_position_tol", 0.12)),
            "max_steps": int(_cfg_value(cfg, "phase1_lowlevel_max_steps_per_segment", 20000)),
            "stagnation": int(_cfg_value(cfg, "phase1_lowlevel_stagnation_limit", 80)),
        })
    return hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]


def _phase1_cache_path(cache_dir: Path, episode: str, cfg) -> Path:
    return cache_dir / episode / f"phase1_{_obs_cache_key(cfg)}.pkl"


def _object_memory_cache_key(cfg) -> str:
    backend = _memory_backend(cfg)
    params = {
        "base": _obs_cache_key(cfg),
        "backend": backend,
        "turn_linker": str(_cfg_value(cfg, "object_memory_turn_linker", "lexical_v1")),
        "turn_context_window": int(_cfg_value(cfg, "object_memory_turn_context_window", 2)),
        "max_links_per_turn": int(_cfg_value(cfg, "object_memory_max_links_per_turn", 2)),
        "max_events_per_object": int(_cfg_value(cfg, "object_memory_max_events_per_object", 6)),
    }
    if backend in {"object_memory_oracle", "object_memory_oracle_gt_pose"}:
        params["oracle_schema_version"] = 2
        params["oracle_include_speaker_attribution"] = bool(
            _cfg_value(cfg, "oracle_include_speaker_attribution", False)
        )
    return hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]


def _object_memory_cache_path(cache_dir: Path, episode: str, cfg) -> Path:
    return cache_dir / episode / f"object_memory_{_object_memory_cache_key(cfg)}.pkl"


class _BBoxProxy:
    """Lightweight stand-in for open3d OrientedBoundingBox — stores only .center."""
    __slots__ = ("center",)

    def __init__(self, center: np.ndarray):
        self.center = np.asarray(center, dtype=float)


def _sanitize_objects_for_cache(objects: dict) -> dict:
    """Replace non-picklable open3d objects with serializable equivalents."""
    import torch
    sanitized = {}
    for obj_id, obj in objects.items():
        s = {}
        for k, v in obj.items():
            if k == "pcd":
                # PointCloud not used in eval — drop it.
                continue
            elif k == "bbox" and v is not None:
                # Store only the center as a lightweight proxy.
                try:
                    s[k] = _BBoxProxy(v.center)
                except Exception:
                    s[k] = v
            elif isinstance(v, torch.Tensor):
                s[k] = v.detach().cpu()
            else:
                s[k] = v
        sanitized[obj_id] = s
    return sanitized


def _save_phase1_cache(
    cache_path: Path,
    scene,
    raw_frames: List[Dict[str, Any]],
    recent_views: List[Any],
    pts: Any,
    angle: float,
    cfg,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_h = int(_cfg_value(cfg, "prompt_h", 360))
    prompt_w = int(_cfg_value(cfg, "prompt_w", 360))
    # Store observations at prompt resolution to keep cache size manageable.
    obs_resized = {
        k: resize_image(v, prompt_h, prompt_w)
        for k, v in scene.all_observations.items()
    }
    cache = {
        "objects": _sanitize_objects_for_cache(scene.objects),
        "snapshots": dict(scene.snapshots),
        "frames": dict(scene.frames),
        "all_observations": obs_resized,
        "raw_frames": raw_frames,
        "recent_views": recent_views,
        "pts": list(pts),
        "angle": float(angle),
    }
    tmp_path = cache_path.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.rename(cache_path)
    logging.info("Saved phase1 cache (%d objects, %d snapshots): %s",
                 len(cache["objects"]), len(cache["snapshots"]), cache_path)


def _load_phase1_cache(cache_path: Path) -> Dict[str, Any]:
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def _save_object_memory_cache(cache_path: Path, object_memory: List[Dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = object_memory_cache_payload(object_memory)
    tmp_path = cache_path.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.rename(cache_path)
    logging.info("Saved object-memory cache (%d objects): %s", len(payload), cache_path)


def _load_object_memory_cache(cache_path: Path) -> List[Dict[str, Any]]:
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def _load_or_build_object_memory(
    bundle: Dict[str, Any],
    scene,
    raw_frames: List[Dict[str, Any]],
    cfg,
    snapshot_cache_dir: Optional[Path],
) -> List[Dict[str, Any]]:
    cache_path = None
    if snapshot_cache_dir is not None:
        cache_path = _object_memory_cache_path(snapshot_cache_dir, bundle["episode"], cfg)
        if cache_path.is_file():
            try:
                logging.info("Loading object-memory cache: %s", cache_path)
                return _load_object_memory_cache(cache_path)
            except Exception as e:
                logging.warning("Failed to load object-memory cache (%s), rebuilding: %s", cache_path, e)
    if _memory_backend(cfg) in {"object_memory_oracle", "object_memory_oracle_gt_pose"}:
        object_memory = build_object_memory_oracle(
            bundle=bundle,
            raw_frames=raw_frames,
            cfg=cfg,
        )
    else:
        object_memory = build_object_memory_simple(
            scene=scene,
            raw_frames=raw_frames,
            dialogue_data=bundle.get("dialogue_data") or {},
            dialogue_turns=bundle.get("dialogue_turns") or [],
            cfg=cfg,
        )
    if cache_path is not None:
        try:
            _save_object_memory_cache(cache_path, object_memory)
        except Exception as e:
            logging.warning("Failed to save object-memory cache: %s", e)
    return object_memory


def _target_oracle_object_entry(
    item: Dict[str, Any],
    object_memory: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    target = item.get("target_metadata") or {}
    object_id = (
        item.get("object_id")
        or item.get("object_id_ref")
        or target.get("object_id")
    )
    semantic_id = target.get("semantic_id")
    for entry in object_memory or []:
        if object_id and str(entry.get("object_id")) == str(object_id):
            return entry
        try:
            if semantic_id is not None and int(entry.get("obj_id")) == int(semantic_id):
                return entry
        except Exception:
            pass
    return None


def _diag_target_metadata_enabled(cfg) -> bool:
    return bool(_cfg_value(cfg, "diag_target_metadata", False)) or bool(
        _cfg_value(cfg, "diag_target_frame", False)
    )


def _diag_oracle_memory(bundle, raw_frames, cfg, memory_backend):
    """Oracle object entries for the +Metadata/+Frame diagnostic probes on the 3dmem backend."""
    if memory_backend != "3dmem" or not _diag_target_metadata_enabled(cfg):
        return None
    entries = build_object_memory_oracle(bundle=bundle, raw_frames=raw_frames, cfg=cfg)
    logging.info(
        "Diag +Metadata probe: %d oracle entries for %s", len(entries), bundle.get("episode")
    )
    return entries


def _snapshot_links_for(scene, bundle, cfg, memory_backend):
    """Build (once per episode, cached on scene) the snapshot<-dialogue links for
    the 'linked' dialogue mode. No-op unless memory_backend==3dmem and mode=linked."""
    if memory_backend != "3dmem":
        return None
    if str(_cfg_value(cfg, "three_d_mem_dialogue_mode", "append")).strip().lower() != "linked":
        return None
    cached = getattr(scene, "_snapshot_dialogue_links", None)
    if cached is not None:
        return cached
    from src.snapshot_dialogue_link import build_snapshot_dialogue_links, build_snapshot_metadata
    # "oracle metadata on every snapshot" probe reuses the same per-snapshot
    # injection path but attaches object metadata instead of dialogue turns.
    if str(_cfg_value(cfg, "three_d_mem_dialogue_link", "clip")).strip().lower() == "metadata_oracle":
        meta = build_snapshot_metadata(scene, bundle, cfg)
        links = {rid: [{"_block": block}] for rid, block in meta.items()}
    else:
        links = build_snapshot_dialogue_links(scene, bundle, cfg)
    try:
        scene._snapshot_dialogue_links = links
    except Exception:
        pass
    return links


def _diag_target_kwargs(item, diag_oracle_memory, cfg):
    if diag_oracle_memory is None:
        return {}
    entry = _target_oracle_object_entry(item, diag_oracle_memory)
    if entry is None:
        return {}
    kwargs = {}
    if bool(_cfg_value(cfg, "diag_target_metadata", False)):
        kwargs["target_metadata_text"] = oracle_entry_metadata_text(entry, cfg)
    if bool(_cfg_value(cfg, "diag_target_frame", False)) and entry.get("image") is not None:
        kwargs["target_frame"] = entry["image"]
    return kwargs


def build_phase1_memory_from_cache(
    bundle: Dict[str, Any],
    cfg,
    cfg_cg,
    cache_data: Dict[str, Any],
    output_dir: Path,
):
    """Light replay: render depth + rebuild TSDF only (no YOLO/SAM/CLIP).

    The expensive scene-graph construction is replaced by injecting the cached
    objects/snapshots/observations directly into the Scene object.
    """
    from src.conceptgraph.slam.slam_classes import MapObjectDict

    episode_info = bundle["episode_info"]
    hm3d_scene_id = resolve_hm3d_scene_id(cfg.scene_data_path, bundle["scene_id"])
    # Use noop detection models — we skip update_scene_graph entirely.
    scene = Scene(hm3d_scene_id, cfg, cfg_cg, *_raw_scene_models())

    # Inject cached scene state.
    obj_dict = MapObjectDict()
    obj_dict.update(cache_data["objects"])
    scene.objects = obj_dict
    scene.snapshots.update(cache_data["snapshots"])
    scene.frames.update(cache_data.get("frames") or {})
    scene.all_observations.update(cache_data["all_observations"])

    path_poses = episode_info.get("path_poses") or []
    if not path_poses:
        path_poses = [{"position": episode_info["start_position"],
                       "rotation": episode_info["start_rotation"]}]

    start_position = np.asarray(path_poses[0]["position"], dtype=float)
    tsdf_bnds, _ = get_scene_bnds(scene.pathfinder, floor_height=start_position[1])
    tsdf_planner = TSDFPlanner(
        vol_bnds=tsdf_bnds,
        voxel_size=cfg.tsdf_grid_size,
        floor_height=start_position[1],
        floor_height_offset=0,
        pts_init=start_position,
        init_clearance=cfg.init_clearance * 2,
        save_visualization=cfg.save_visualization,
    )

    img_height = cfg.img_height
    img_width = cfg.img_width
    cam_intr = get_cam_intr(cfg.hfov, img_height, img_width)
    selected_poses = _phase1_replay_poses(path_poses, scene.pathfinder, cfg)

    pts = start_position
    angle = _rotation_to_angle(path_poses[0]["rotation"])
    for frame_idx, pose in enumerate(selected_poses):
        pts = np.asarray(pose["position"], dtype=float)
        rotation = quat_from_coeffs(pose["rotation"])
        angle = _rotation_to_angle(pose["rotation"])
        obs, cam_pose = scene.get_observation(pts, rotation=rotation)
        depth = obs["depth_sensor"]
        rgb = obs["color_sensor"]

        # Integrate depth into TSDF (fast — no YOLO/SAM/CLIP).
        tsdf_planner.integrate(
            color_im=rgb,
            depth_im=depth,
            cam_intr=cam_intr,
            cam_pose=pose_habitat_to_tsdf(cam_pose),
            obs_weight=1.0,
            margin_h=int(cfg.margin_h_ratio * img_height),
            margin_w=int(cfg.margin_w_ratio * img_width),
            explored_depth=cfg.explored_depth,
        )
        tsdf_planner.update_frontier_map(
            pts=pts,
            cfg=cfg.planner,
            scene=scene,
            cnt_step=frame_idx,
            save_frontier_image=False,
            eps_frontier_dir=str(output_dir / "frontiers"),
            prompt_img_size=(cfg.prompt_h, cfg.prompt_w),
        )

    logging.info(
        "Loaded phase1 from cache for %s: %d objects, %d snapshots",
        bundle["episode"],
        len(scene.objects),
        len(scene.snapshots),
    )
    return (
        scene,
        tsdf_planner,
        pts,
        angle,
        cache_data["recent_views"],
        cache_data["raw_frames"],
    )


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------

def _load_existing_results(output_dir: Path, task: str, *, shard_count: int = 1, shard_index: int = 0):
    """Load qa/nav results for the current output target (for local append/write)."""
    qa_results: List[Dict[str, Any]] = []
    nav_results: List[Dict[str, Any]] = []
    paths = _output_paths(output_dir, shard_count=shard_count, shard_index=shard_index)
    qa_path = paths["qa_results"]
    nav_path = paths["nav_results"]
    if task in {"qa", "both"} and qa_path.is_file():
        qa_results = json.loads(qa_path.read_text(encoding="utf-8"))
        logging.info("Resume: loaded %d existing QA results", len(qa_results))
    if task in {"nav", "both"} and nav_path.is_file():
        nav_results = json.loads(nav_path.read_text(encoding="utf-8"))
        logging.info("Resume: loaded %d existing nav results", len(nav_results))
    return qa_results, nav_results


def _all_result_files(output_dir: Path, stem: str) -> List[Path]:
    paths: List[Path] = []
    canonical = output_dir / f"{stem}.json"
    if canonical.is_file():
        paths.append(canonical)
    paths.extend(sorted(output_dir.glob(f"{stem}_shard_*.json")))
    return paths


def _load_existing_results_any_shard(output_dir: Path, task: str):
    """Load qa/nav results across all shard layouts in output_dir (for global done-set resume)."""
    qa_results: List[Dict[str, Any]] = []
    nav_results: List[Dict[str, Any]] = []

    if task in {"qa", "both"}:
        for qa_path in _all_result_files(output_dir, "navchat_qa_results"):
            try:
                qa_results.extend(json.loads(qa_path.read_text(encoding="utf-8")))
            except Exception as e:
                logging.warning("Resume: failed to load QA results from %s: %s", qa_path, e)
        if qa_results:
            logging.info("Resume: loaded %d QA results across all shard layouts", len(qa_results))

    if task in {"nav", "both"}:
        for nav_path in _all_result_files(output_dir, "navchat_nav_results"):
            try:
                nav_results.extend(json.loads(nav_path.read_text(encoding="utf-8")))
            except Exception as e:
                logging.warning("Resume: failed to load nav results from %s: %s", nav_path, e)
        if nav_results:
            logging.info("Resume: loaded %d nav results across all shard layouts", len(nav_results))

    return qa_results, nav_results


def _done_spec_ids(results: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """Return {episode: {spec_id, ...}} for results already computed."""
    done: Dict[str, Set[str]] = {}
    for r in results:
        ep = r.get("episode")
        sid = r.get("spec_id")
        if ep and sid:
            done.setdefault(ep, set()).add(sid)
    return done


def _load_item_manifest(path: str) -> Dict[str, Dict[str, Set[str]]]:
    """Load a fixed subset manifest as {task: {episode: {spec_id, ...}}}."""
    out: Dict[str, Dict[str, Set[str]]] = {"qa": {}, "nav": {}}
    if not path:
        return out
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for task in ("qa", "nav"):
        for row in data.get(task) or []:
            episode = row.get("episode")
            spec_id = row.get("spec_id")
            if episode and spec_id:
                out[task].setdefault(str(episode), set()).add(str(spec_id))
    return out


def _filter_results_to_manifest(
    results: List[Dict[str, Any]],
    allowed_by_episode: Optional[Dict[str, Set[str]]],
) -> List[Dict[str, Any]]:
    if not allowed_by_episode:
        return list(results)
    filtered: List[Dict[str, Any]] = []
    for row in results:
        episode = row.get("episode")
        spec_id = row.get("spec_id")
        if episode is None or spec_id is None:
            continue
        allowed = allowed_by_episode.get(str(episode))
        if allowed and str(spec_id) in allowed:
            filtered.append(row)
    return filtered


def _persist_seed_results(
    output_paths: Dict[str, Path],
    *,
    task: str,
    qa_results: List[Dict[str, Any]],
    nav_results: List[Dict[str, Any]],
) -> None:
    if task in {"qa", "both"}:
        output_paths["qa_results"].write_text(
            json.dumps(qa_results, indent=2), encoding="utf-8"
        )
    if task in {"nav", "both"}:
        output_paths["nav_results"].write_text(
            json.dumps(nav_results, indent=2), encoding="utf-8"
        )


def _episode_in_shard(episode: str, shard_count: int, shard_index: int) -> bool:
    if shard_count <= 1:
        return True
    key = str(episode).encode("utf-8")
    bucket = int(hashlib.md5(key).hexdigest()[:12], 16) % shard_count
    return bucket == shard_index


def _filter_spec_ids_for_shard(
    episode: str,
    task: str,
    spec_ids: Set[str],
    *,
    shard_count: int,
    shard_index: int,
) -> Set[str]:
    if shard_count <= 1:
        return set(spec_ids)
    if not _episode_in_shard(episode, shard_count, shard_index):
        return set()
    return set(spec_ids)


def _shard_suffix(shard_count: int, shard_index: int) -> str:
    if shard_count <= 1:
        return ""
    width = max(2, len(str(max(0, shard_count - 1))))
    return f"_shard_{shard_index:0{width}d}of{shard_count:0{width}d}"


def _output_paths(output_dir: Path, *, shard_count: int, shard_index: int) -> Dict[str, Path]:
    suffix = _shard_suffix(shard_count, shard_index)
    return {
        "qa_results": output_dir / f"navchat_qa_results{suffix}.json",
        "nav_results": output_dir / f"navchat_nav_results{suffix}.json",
        "summary": output_dir / f"navchat_summary{suffix}.json",
        "resolved_manifest": output_dir / f"navchat_resolved_manifest{suffix}.json",
        "run_config": output_dir / f"run_config{suffix}.json",
        "log": output_dir / f"log_navchat_memory{suffix}.log",
    }


def _selected_episode_spec_ids(
    bundle: Dict[str, Any],
    *,
    cfg,
    task: str,
    max_items: Optional[int],
    sampling_mode: str,
    sampling_seed: int,
    allowed_spec_ids: Optional[Set[str]] = None,
) -> Set[str]:
    """Return the spec_ids that this run would evaluate for one episode/task."""
    if task == "qa":
        source_items = bundle["qa"]
        source_items = _filter_qa_items_for_dialogue_grounding(bundle, source_items, cfg)
        source_items = _keep_one_per_ambiguity_group(source_items, cfg, "qa")
    elif task == "nav":
        source_items = bundle["navigation"]
        source_items = _keep_one_per_ambiguity_group(source_items, cfg, "nav")
    else:
        raise ValueError(f"Unknown task: {task}")

    if allowed_spec_ids is not None:
        items = [it for it in source_items if it.get("spec_id") in allowed_spec_ids]
    else:
        items = _select_episode_items(
            source_items,
            max_items=max_items or 0,
            mode=sampling_mode,
            seed=sampling_seed,
            episode=bundle["episode"],
            task=task,
        )
    return {str(it.get("spec_id")) for it in items if it.get("spec_id")}


def build_phase1_memory(
    bundle: Dict[str, Any],
    cfg,
    cfg_cg,
    models,
    output_dir: Path,
    snapshot_cache_dir: Optional[Path] = None,
) -> Tuple[Scene, TSDFPlanner, np.ndarray, float, List[np.ndarray], List[Dict[str, Any]]]:
    """Replay NavChat phase-1 poses and build 3D-Mem scene memory."""
    detection_model, sam_predictor, clip_model, clip_preprocess, clip_tokenizer = models
    episode_info = bundle["episode_info"]
    hm3d_scene_id = resolve_hm3d_scene_id(cfg.scene_data_path, bundle["scene_id"])

    scene = Scene(
        hm3d_scene_id,
        cfg,
        cfg_cg,
        detection_model,
        sam_predictor,
        clip_model,
        clip_preprocess,
        clip_tokenizer,
    )

    path_poses = episode_info.get("path_poses") or []
    if not path_poses:
        path_poses = [
            {
                "position": episode_info["start_position"],
                "rotation": episode_info["start_rotation"],
            }
        ]

    start_position = np.asarray(path_poses[0]["position"], dtype=float)
    tsdf_bnds, _ = get_scene_bnds(scene.pathfinder, floor_height=start_position[1])
    tsdf_planner = TSDFPlanner(
        vol_bnds=tsdf_bnds,
        voxel_size=cfg.tsdf_grid_size,
        floor_height=start_position[1],
        floor_height_offset=0,
        pts_init=start_position,
        init_clearance=cfg.init_clearance * 2,
        save_visualization=cfg.save_visualization,
    )

    img_height = cfg.img_height
    img_width = cfg.img_width
    cam_intr = get_cam_intr(cfg.hfov, img_height, img_width)
    selected_poses = _phase1_replay_poses(path_poses, scene.pathfinder, cfg)

    snapshot_dir = output_dir / "phase1_snapshots" / bundle["episode"]
    if cfg.save_visualization:
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    recent_views: List[np.ndarray] = []
    raw_frames: List[Dict[str, Any]] = []
    pts = start_position
    angle = _rotation_to_angle(path_poses[0]["rotation"])
    for frame_idx, pose in enumerate(selected_poses):
        path_pose_index = int(pose.get("path_pose_index", frame_idx))
        lowlevel_frame_idx = pose.get("lowlevel_frame_idx")
        pts = np.asarray(pose["position"], dtype=float)
        rotation = quat_from_coeffs(pose["rotation"])
        angle = _rotation_to_angle(pose["rotation"])

        obs, cam_pose = scene.get_observation(pts, rotation=rotation)
        rgb = obs["color_sensor"]
        depth = obs["depth_sensor"]
        obs_file_name = f"phase1_{frame_idx:04d}.png"

        with torch.no_grad():
            annotated_rgb, added_obj_ids, _ = scene.update_scene_graph(
                image_rgb=rgb[..., :3],
                depth=depth,
                intrinsics=cam_intr,
                cam_pos=cam_pose,
                pts=pts,
                pts_voxel=tsdf_planner.habitat2voxel(pts),
                img_path=obs_file_name,
                frame_idx=frame_idx,
                semantic_obs=None,
                gt_target_obj_ids=None,
            )
            scene.all_observations[obs_file_name] = rgb
        raw_frames.append(
            {
                "image_id": obs_file_name,
                "image": _resize_raw_frame(rgb, cfg),
                "position": pts.tolist(),
                "angle": float(angle),
                "frame_idx": frame_idx,
                "path_pose_index": path_pose_index,
                "source_path_pose_index": int(pose.get("source_path_pose_index", path_pose_index)),
                "lowlevel_frame_idx": lowlevel_frame_idx,
                "observation_mode": pose.get("observation_mode", _phase1_observation_mode(cfg)),
                "semantic_counts": _semantic_counts(obs.get("semantic_sensor")),
                "semantic_total_pixels": _semantic_total_pixels(obs.get("semantic_sensor")),
            }
        )
        recent_views.append(resize_image(rgb, cfg.prompt_h, cfg.prompt_w))
        recent_views = recent_views[-max(1, int(_cfg_value(cfg, "num_recent_views", 3))) :]
        if cfg.save_visualization:
            plt.imsave(snapshot_dir / obs_file_name, annotated_rgb)

        scene.periodic_cleanup_objects(frame_idx=frame_idx, pts=pts)

        tsdf_planner.integrate(
            color_im=rgb,
            depth_im=depth,
            cam_intr=cam_intr,
            cam_pose=pose_habitat_to_tsdf(cam_pose),
            obs_weight=1.0,
            margin_h=int(cfg.margin_h_ratio * img_height),
            margin_w=int(cfg.margin_w_ratio * img_width),
            explored_depth=cfg.explored_depth,
        )

        added_obj_ids = [obj_id for obj_id in added_obj_ids if obj_id in scene.objects]
        for obj_id, obj in scene.objects.items():
            if (
                np.linalg.norm(obj["bbox"].center[[0, 2]] - pts[[0, 2]])
                < cfg.scene_graph.obj_include_dist + 0.5
            ):
                added_obj_ids.append(obj_id)
        scene.update_snapshots(obj_ids=set(added_obj_ids), min_detection=cfg.min_detection)

        tsdf_planner.update_frontier_map(
            pts=pts,
            cfg=cfg.planner,
            scene=scene,
            cnt_step=frame_idx,
            save_frontier_image=False,
            eps_frontier_dir=str(output_dir / "frontiers"),
            prompt_img_size=(cfg.prompt_h, cfg.prompt_w),
        )

    logging.info(
        "Built memory for %s: %d frames, %d objects, %d snapshots",
        bundle["episode"],
        len(selected_poses),
        len(scene.objects),
        len(scene.snapshots),
    )
    if snapshot_cache_dir is not None:
        try:
            _save_phase1_cache(
                _phase1_cache_path(snapshot_cache_dir, bundle["episode"], cfg),
                scene, raw_frames, recent_views, pts, angle, cfg,
            )
        except Exception as e:
            logging.warning("Failed to save phase1 cache: %s", e)
    return scene, tsdf_planner, pts, angle, recent_views, raw_frames


def build_phase1_raw_observations(
    bundle: Dict[str, Any],
    cfg,
    cfg_cg,
    output_dir: Path,
) -> Tuple[Scene, None, np.ndarray, float, List[np.ndarray], List[Dict[str, Any]]]:
    """Replay phase-1 poses and store only raw RGB frames plus poses."""
    episode_info = bundle["episode_info"]
    hm3d_scene_id = resolve_hm3d_scene_id(cfg.scene_data_path, bundle["scene_id"])
    scene = Scene(hm3d_scene_id, cfg, cfg_cg, *_raw_scene_models())

    path_poses = episode_info.get("path_poses") or []
    if not path_poses:
        path_poses = [
            {
                "position": episode_info["start_position"],
                "rotation": episode_info["start_rotation"],
            }
        ]

    selected_poses = _phase1_replay_poses(path_poses, scene.pathfinder, cfg)

    raw_dir = output_dir / "phase1_raw_frames" / bundle["episode"]
    if cfg.save_visualization:
        raw_dir.mkdir(parents=True, exist_ok=True)

    recent_views: List[np.ndarray] = []
    raw_frames: List[Dict[str, Any]] = []
    pts = np.asarray(selected_poses[0]["position"], dtype=float)
    angle = _rotation_to_angle(selected_poses[0]["rotation"])
    for frame_idx, pose in enumerate(selected_poses):
        path_pose_index = int(pose.get("path_pose_index", frame_idx))
        lowlevel_frame_idx = pose.get("lowlevel_frame_idx")
        pts = np.asarray(pose["position"], dtype=float)
        rotation = quat_from_coeffs(pose["rotation"])
        angle = _rotation_to_angle(pose["rotation"])
        obs, _ = scene.get_observation(pts, rotation=rotation)
        rgb = obs["color_sensor"]
        obs_file_name = f"phase1_{frame_idx:04d}.png"
        resized = _resize_raw_frame(rgb, cfg)
        scene.all_observations[obs_file_name] = rgb
        raw_frames.append(
            {
                "image_id": obs_file_name,
                "image": resized,
                "position": pts.tolist(),
                "angle": float(angle),
                "frame_idx": frame_idx,
                "path_pose_index": path_pose_index,
                "source_path_pose_index": int(pose.get("source_path_pose_index", path_pose_index)),
                "lowlevel_frame_idx": lowlevel_frame_idx,
                "observation_mode": pose.get("observation_mode", _phase1_observation_mode(cfg)),
                "semantic_counts": _semantic_counts(obs.get("semantic_sensor")),
                "semantic_total_pixels": _semantic_total_pixels(obs.get("semantic_sensor")),
            }
        )
        recent_views.append(resized)
        recent_views = recent_views[-max(1, int(_cfg_value(cfg, "num_recent_views", 3))) :]
        if cfg.save_visualization:
            plt.imsave(raw_dir / obs_file_name, rgb)

    logging.info(
        "Built raw frame memory for %s: %d frames",
        bundle["episode"],
        len(raw_frames),
    )
    return scene, None, pts, angle, recent_views, raw_frames


def evaluate_qa_items(
    bundle,
    scene,
    recent_views,
    raw_frames,
    object_memory,
    cfg,
    max_items: Optional[int],
    sampling_mode: str,
    sampling_seed: int,
    done_spec_ids: Optional[Set[str]] = None,
    allowed_spec_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    source_items = bundle["qa"]
    filtered_source_items = _filter_qa_items_for_dialogue_grounding(bundle, source_items, cfg)
    excluded_count = len(source_items) - len(filtered_source_items)
    source_items = _keep_one_per_ambiguity_group(filtered_source_items, cfg, "qa")
    ambiguity_excluded_count = len(filtered_source_items) - len(source_items)
    if allowed_spec_ids is not None:
        source_items = [it for it in source_items if it.get("spec_id") in allowed_spec_ids]
        items = _select_episode_items(
            source_items,
            max_items=0,
            mode="manifest",
            seed=sampling_seed,
            episode=bundle["episode"],
            task="qa",
        )
    else:
        items = _select_episode_items(
            source_items,
            max_items=max_items or 0,
            mode=sampling_mode,
            seed=sampling_seed,
            episode=bundle["episode"],
            task="qa",
        )
    if done_spec_ids:
        before = len(items)
        items = [it for it in items if it.get("spec_id") not in done_spec_ids]
        logging.info("Resume: skipped %d already-done QA items", before - len(items))
    logging.info(
        "Selected %d/%d QA items for %s using %s sampling",
        len(items),
        len(source_items),
        bundle["episode"],
        "manifest" if allowed_spec_ids is not None else sampling_mode,
    )
    if excluded_count:
        logging.info(
            "Excluded %d QA items for %s because answer-side social evidence is not dialogue-grounded",
            excluded_count,
            bundle["episode"],
        )
    if ambiguity_excluded_count:
        logging.info(
            "Excluded %d QA items for %s by ambiguity filtering",
            ambiguity_excluded_count,
            bundle["episode"],
        )
    results = []
    use_llm_match = bool(_cfg_value(cfg, "qa_llm_match", False))
    memory_backend = _memory_backend(cfg)
    diag_oracle_memory = _diag_oracle_memory(bundle, raw_frames, cfg, memory_backend)
    for item in items:
        if _raw_backend(memory_backend):
            oracle_raw_frames, oracle_dialogue_text, oracle_dialogue_turns = _oracle_raw_context(
                item,
                "qa",
                raw_frames,
                bundle.get("dialogue_text") or "",
                bundle.get("dialogue_turns") or [],
                bundle.get("dialogue_data") or {},
                cfg,
            )
            prediction, n_memory_items, raw_model_response = query_navchat_qa_raw(
                question=item["question"],
                raw_frames=oracle_raw_frames,
                dialogue_text=oracle_dialogue_text,
                dialogue_turns=oracle_dialogue_turns,
                cfg=cfg,
                memory_backend=memory_backend,
                verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
            )
            n_snapshots = 0
        elif _object_memory_backend(memory_backend):
            if memory_backend in {"object_memory_oracle", "object_memory_oracle_gt_pose"}:
                prediction, n_memory_items, raw_model_response = query_navchat_qa_object_memory_oracle(
                    question=item["question"],
                    target_entry=_target_oracle_object_entry(item, object_memory or []),
                    item=item,
                    cfg=cfg,
                    verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
                )
            else:
                prediction, n_memory_items, raw_model_response = query_navchat_qa_object_memory(
                    question=item["question"],
                    object_memory=object_memory or [],
                    cfg=cfg,
                    verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
                )
            n_snapshots = 0
        elif memory_backend == "conceptgraph":
            raw_model_response = None
            prediction, n_memory_items = query_navchat_qa_conceptgraph(
                question=item["question"],
                scene=scene,
                rgb_egocentric_views=recent_views,
                dialogue_text=bundle.get("dialogue_text") or "",
                cfg=cfg,
                verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
            )
            n_snapshots = 0
        else:
            raw_model_response = None
            prediction, n_snapshots = query_navchat_qa(
                question=item["question"],
                scene=scene,
                rgb_egocentric_views=recent_views,
                dialogue_text=bundle.get("dialogue_text") or "",
                cfg=cfg,
                verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
                snapshot_links=_snapshot_links_for(scene, bundle, cfg, memory_backend),
                **_diag_target_kwargs(item, diag_oracle_memory, cfg),
            )
            n_memory_items = n_snapshots
        match = answer_match(prediction, item.get("expected_answer"))
        llm_match = None
        if use_llm_match:
            llm_match = get_qa_llm_match_score(
                question=item.get("question") or "",
                answer=item.get("expected_answer") or "",
                prediction=prediction or "",
                cfg=cfg,
            )
        results.append(
            {
                "episode": bundle["episode"],
                "scene_id": bundle["scene_id"],
                "spec_id": item.get("spec_id"),
                "question": item.get("question"),
                "expected_answer": item.get("expected_answer"),
                "prediction": prediction,
                "raw_model_response": raw_model_response,
                "match": match,
                "llm_match": llm_match,
                "reasoning_difficulty": item.get("reasoning_difficulty"),
                "retrieval_cue": item.get("retrieval_cue"),
                "answer_domain": item.get("answer_domain"),
                "answer_cue_type": item.get("answer_cue_type"),
                "episode_item_index": item.get("_episode_item_index"),
                "sample_rank": item.get("_sample_rank"),
                "sampled_from_count": item.get("_sampled_from_count"),
                "item_sampling_mode": item.get("_item_sampling_mode"),
                "memory_backend": memory_backend,
                "n_memory_items": n_memory_items,
                "n_snapshots": n_snapshots,
            }
        )
        logging.info(
            "QA %s: exact=%s contains=%s f1=%.3f llm=%s",
            item.get("spec_id"),
            match["exact"],
            match["contains"],
            match["token_f1"],
            None if llm_match is None else llm_match.get("score_0_100"),
        )
    return results


def _distance_to_target(choice: SnapShot, scene: Scene, target_position: List[float]) -> Optional[float]:
    if not isinstance(choice, SnapShot):
        return None
    target = np.asarray(target_position, dtype=float)
    distances = []
    for obj_id in choice.cluster:
        if obj_id not in scene.objects:
            continue
        center = np.asarray(scene.objects[obj_id]["bbox"].center, dtype=float)
        distances.append(float(np.linalg.norm(center[[0, 2]] - target[[0, 2]])))
    return min(distances) if distances else None


def _xz_distance(start: np.ndarray, end: np.ndarray) -> Optional[float]:
    if start is None or end is None:
        return None
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        return None
    return float(np.linalg.norm(start[[0, 2]] - end[[0, 2]]))


def _selected_target_center(choice: SnapShot, scene: Scene) -> Optional[np.ndarray]:
    if isinstance(choice, RawFrameChoice):
        return np.asarray(choice.position, dtype=float)
    if not isinstance(choice, SnapShot):
        return None
    centers = []
    for obj_id in choice.cluster:
        if obj_id not in scene.objects:
            continue
        centers.append(np.asarray(scene.objects[obj_id]["bbox"].center, dtype=float))
    if not centers:
        return None
    return centers[0] if len(centers) == 1 else np.mean(np.stack(centers), axis=0)


def _choice_category(choice: Any) -> str:
    if isinstance(choice, Frontier):
        return "frontier"
    if isinstance(choice, RawFrameChoice):
        return "raw_frame"
    if isinstance(choice, SnapShot):
        return "snapshot"
    return "none"


def _find_observed_object_entry(bundle: Dict[str, Any], object_id: Optional[str]) -> Dict[str, Any]:
    if not object_id:
        return {}
    episode_info = bundle.get("episode_info") or {}
    for section in ("observed_list", "phase2_goal_candidates", "phase1_goals", "facts_table"):
        for entry in episode_info.get(section) or []:
            if entry.get("object_id") == object_id:
                return entry
    return {}


def _raw_choice_target_visibility(
    choice,
    raw_frames: List[Dict[str, Any]],
    item: Dict[str, Any],
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    out = {
        "selected_frame_path_pose_index": None,
        "selected_frame_source_path_pose_index": None,
        "selected_frame_lowlevel_index": None,
        "selected_frame_observation_mode": None,
        "target_observed_from_selected_frame": None,
        "target_observed_path_pose_indices": None,
        "selected_frame_target_coverage": None,
        "target_visible_from_selected_frame_semantic": None,
        "selected_frame_target_pixel_count": None,
        "selected_frame_target_pixel_ratio": None,
        "target_semantic_id": None,
    }
    if not isinstance(choice, RawFrameChoice):
        return out

    selected_frame = None
    for frame in raw_frames:
        if str(frame.get("image_id")) == str(choice.image_id):
            selected_frame = frame
            break
    if selected_frame is None:
        return out

    path_pose_index = selected_frame.get("path_pose_index", selected_frame.get("frame_idx"))
    if path_pose_index is not None:
        path_pose_index = int(path_pose_index)
    out["selected_frame_path_pose_index"] = path_pose_index
    out["selected_frame_source_path_pose_index"] = selected_frame.get(
        "source_path_pose_index", path_pose_index
    )
    out["selected_frame_lowlevel_index"] = selected_frame.get("lowlevel_frame_idx")
    out["selected_frame_observation_mode"] = selected_frame.get("observation_mode")

    target_metadata = item.get("target_metadata") or {}
    object_id = item.get("object_id") or target_metadata.get("object_id")
    object_entry = _find_observed_object_entry(bundle, object_id)

    observed_indices = (
        target_metadata.get("observed_path_pose_indices")
        or object_entry.get("observed_path_pose_indices")
        or []
    )
    observed_indices = [int(idx) for idx in observed_indices]
    out["target_observed_path_pose_indices"] = observed_indices
    if path_pose_index is not None:
        out["target_observed_from_selected_frame"] = path_pose_index in set(observed_indices)

    coverage_samples = (
        target_metadata.get("observed_coverage_samples")
        or object_entry.get("observed_coverage_samples")
        or []
    )
    for sample in coverage_samples:
        if int(sample.get("path_pose_index", -1)) == path_pose_index:
            out["selected_frame_target_coverage"] = sample.get("coverage")
            break

    semantic_id = target_metadata.get("semantic_id") or object_entry.get("semantic_id")
    if semantic_id is None and object_id:
        match = re.search(r"_(\d+)$", str(object_id))
        semantic_id = int(match.group(1)) if match else None
    if semantic_id is None:
        return out

    semantic_id = int(semantic_id)
    out["target_semantic_id"] = semantic_id
    semantic_counts = selected_frame.get("semantic_counts") or {}
    pixel_count = int(semantic_counts.get(semantic_id, 0))
    total_pixels = selected_frame.get("semantic_total_pixels")
    out["target_visible_from_selected_frame_semantic"] = pixel_count > 0
    out["selected_frame_target_pixel_count"] = pixel_count
    if total_pixels:
        out["selected_frame_target_pixel_ratio"] = pixel_count / float(total_pixels)
    return out


def _geodesic_distance(scene: Scene, start: np.ndarray, end: np.ndarray) -> Optional[float]:
    if start is None or end is None:
        return None
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        return None

    try:
        start_nav = scene.pathfinder.snap_point(start)
        end_nav = scene.pathfinder.snap_point(end)
    except Exception:
        return None
    if not np.all(np.isfinite(start_nav)) or not np.all(np.isfinite(end_nav)):
        return None

    path = habitat_sim.ShortestPath()
    path.requested_start = start_nav
    path.requested_end = end_nav
    try:
        found_path = scene.pathfinder.find_path(path)
    except Exception:
        return None
    if not found_path:
        return None
    return float(path.geodesic_distance)


def _sanitize_filename(value: Any) -> str:
    value = str(value or "item")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("._") or "item"


def _fig_to_rgb(fig) -> Optional[np.ndarray]:
    if fig is None:
        return None
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    return frame.reshape((h, w, 3))


def _compose_rollout_frame(
    rgb: np.ndarray,
    topdown: Optional[np.ndarray],
    cfg,
    include_topdown: bool = False,
) -> np.ndarray:
    rgb = resize_image(rgb[..., :3], cfg.prompt_h, cfg.prompt_w)
    if not include_topdown:
        return rgb
    if topdown is None:
        topdown = np.zeros_like(rgb) + 255
    else:
        topdown = resize_image(topdown[..., :3], cfg.prompt_h, cfg.prompt_w)
    return np.concatenate([rgb, topdown], axis=1)


def _write_video(video_path: Path, frames: List[np.ndarray], fps: int) -> bool:
    if not frames:
        return False
    if len(frames) == 1:
        frames = frames + [frames[0].copy()]
    video_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.asarray(frame, dtype=np.uint8) for frame in frames]
    try:
        import imageio

        imageio.mimwrite(video_path, frames, fps=fps)
        return True
    except Exception as imageio_error:
        try:
            import cv2

            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h),
            )
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            return True
        except Exception as cv2_error:
            logging.warning(
                "Failed to save rollout video %s: imageio=%s cv2=%s",
                video_path,
                imageio_error,
                cv2_error,
            )
            return False


def _rollout_to_point(
    target_point: np.ndarray,
    scene,
    pathfinder,
    pts: np.ndarray,
    angle: float,
    cfg,
) -> Tuple[np.ndarray, float, bool, float]:
    target_point = np.asarray(target_point, dtype=float)
    traveled = 0.0
    max_steps = int(_cfg_value(cfg, "nav_rollout_max_steps", 30))
    for _ in range(max_steps):
        path = habitat_sim.ShortestPath()
        path.requested_start = scene.pathfinder.snap_point(pts)
        path.requested_end = scene.pathfinder.snap_point(target_point)
        if not pathfinder.find_path(path) or not path.points:
            return pts, angle, False, traveled
        if path.geodesic_distance <= float(_cfg_value(cfg, "nav_success_geodesic_distance", 1.0)):
            return pts, angle, True, traveled
        path_points = [np.asarray(p, dtype=float) for p in path.points]
        dist_to_travel = float(cfg.planner.max_dist_from_cur_phase_2)
        next_pts = path_points[-1]
        for idx in range(len(path_points) - 1):
            seg = path_points[idx + 1] - path_points[idx]
            seg_len = float(np.linalg.norm(seg[[0, 2]]))
            if seg_len < 1e-6:
                continue
            if seg_len < dist_to_travel:
                dist_to_travel -= seg_len
                continue
            next_pts = path_points[idx] + seg * (dist_to_travel / seg_len)
            break
        direction = next_pts - pts
        if np.linalg.norm(direction[[0, 2]]) > 1e-6:
            angle = float(np.arctan2(direction[0], direction[2]))
        traveled += float(np.linalg.norm(next_pts[[0, 2]] - pts[[0, 2]]))
        pts = next_pts
    return pts, angle, False, traveled


def _rollout_navigation(
    choice,
    scene,
    tsdf_planner,
    pts: np.ndarray,
    angle: float,
    cfg,
    video_path: Optional[Path] = None,
) -> Tuple[np.ndarray, float, bool, float, Optional[str]]:
    if not isinstance(choice, SnapShot):
        return pts, angle, False, 0.0, None
    tsdf_planner.max_point = None
    tsdf_planner.target_point = None
    ok = tsdf_planner.set_next_navigation_point(
        choice=choice,
        pts=pts,
        objects=scene.objects,
        cfg=cfg.planner,
        pathfinder=scene.pathfinder,
    )
    if not ok:
        return pts, angle, False, 0.0, None

    traveled = 0.0
    max_steps = int(_cfg_value(cfg, "nav_rollout_max_steps", 30))
    save_video = bool(video_path) and bool(_cfg_value(cfg, "save_rollout_video", False))
    include_topdown = bool(_cfg_value(cfg, "rollout_video_include_topdown", True))
    if include_topdown and getattr(tsdf_planner, "_obstacle_vol_cpu", None) is None:
        # Topdown rendering needs the obstacle volume, which is only allocated
        # when cfg.save_visualization is true.
        include_topdown = False
    repeat_frames = max(1, int(_cfg_value(cfg, "rollout_video_frame_repeat", 1)))
    video_frames: List[np.ndarray] = []
    for _ in range(max_steps):
        return_values = tsdf_planner.agent_step(
            pts=pts,
            angle=angle,
            objects=scene.objects,
            snapshots=scene.snapshots,
            pathfinder=scene.pathfinder,
            cfg=cfg.planner,
            path_points=None,
            save_visualization=save_video and include_topdown,
        )
        if return_values[0] is None:
            saved_path = None
            if save_video:
                fps = int(_cfg_value(cfg, "rollout_video_fps", 4))
                saved_path = str(video_path) if _write_video(Path(video_path), video_frames, fps) else None
            return pts, angle, False, traveled, saved_path
        new_pts, angle, _, _, _, target_arrived = return_values
        if save_video:
            # agent_step visualizes the planner state for the current step. Store one
            # consistent frame per step to avoid alternating blank/top-down panels.
            topdown = _fig_to_rgb(return_values[3])
            if return_values[3] is not None:
                plt.close(return_values[3])
            obs, _ = scene.get_observation(new_pts, angle=angle)
            frame = _compose_rollout_frame(
                obs["color_sensor"],
                topdown if include_topdown else None,
                cfg,
                include_topdown=include_topdown,
            )
            video_frames.extend([frame.copy() for _ in range(repeat_frames)])
        traveled += float(np.linalg.norm(new_pts[[0, 2]] - pts[[0, 2]]))
        pts = new_pts
        if target_arrived:
            saved_path = None
            if save_video:
                fps = int(_cfg_value(cfg, "rollout_video_fps", 4))
                saved_path = str(video_path) if _write_video(Path(video_path), video_frames, fps) else None
            return pts, angle, True, traveled, saved_path
    saved_path = None
    if save_video:
        fps = int(_cfg_value(cfg, "rollout_video_fps", 4))
        saved_path = str(video_path) if _write_video(Path(video_path), video_frames, fps) else None
    return pts, angle, False, traveled, saved_path


def evaluate_nav_items(
    bundle,
    scene,
    tsdf_planner,
    pts,
    angle,
    recent_views,
    raw_frames,
    object_memory,
    cfg,
    max_items,
    sampling_mode: str,
    sampling_seed: int,
    output_dir: Path,
    done_spec_ids: Optional[Set[str]] = None,
    allowed_spec_ids: Optional[Set[str]] = None,
):
    source_items = _keep_one_per_ambiguity_group(bundle["navigation"], cfg, "nav")
    ambiguity_excluded_count = len(bundle["navigation"]) - len(source_items)
    if allowed_spec_ids is not None:
        source_items = [it for it in source_items if it.get("spec_id") in allowed_spec_ids]
        items = _select_episode_items(
            source_items,
            max_items=0,
            mode="manifest",
            seed=sampling_seed,
            episode=bundle["episode"],
            task="nav",
        )
    else:
        items = _select_episode_items(
            source_items,
            max_items=max_items or 0,
            mode=sampling_mode,
            seed=sampling_seed,
            episode=bundle["episode"],
            task="nav",
        )
    if done_spec_ids:
        before = len(items)
        items = [it for it in items if it.get("spec_id") not in done_spec_ids]
        logging.info("Resume: skipped %d already-done nav items", before - len(items))
    logging.info(
        "Selected %d/%d navigation items for %s using %s sampling",
        len(items),
        len(source_items),
        bundle["episode"],
        "manifest" if allowed_spec_ids is not None else sampling_mode,
    )
    if ambiguity_excluded_count:
        logging.info(
            "Excluded %d navigation items for %s by ambiguity filtering",
            ambiguity_excluded_count,
            bundle["episode"],
        )
    results = []
    success_distance = float(_cfg_value(cfg, "nav_success_distance", 1.5))
    run_rollout = bool(_cfg_value(cfg, "run_navigation_rollout", False))
    geodesic_success_distance = float(
        _cfg_value(cfg, "nav_success_geodesic_distance", success_distance)
    )
    memory_backend = _memory_backend(cfg)
    diag_oracle_memory = _diag_oracle_memory(bundle, raw_frames, cfg, memory_backend)
    for item in items:
        if _raw_backend(memory_backend):
            oracle_raw_frames, oracle_dialogue_text, oracle_dialogue_turns = _oracle_raw_context(
                item,
                "nav",
                raw_frames,
                bundle.get("dialogue_text") or "",
                bundle.get("dialogue_turns") or [],
                bundle.get("dialogue_data") or {},
                cfg,
            )
            response = query_navchat_navigation_raw(
                instruction=item["instruction_en"],
                raw_frames=oracle_raw_frames,
                dialogue_text=oracle_dialogue_text,
                dialogue_turns=oracle_dialogue_turns,
                cfg=cfg,
                memory_backend=memory_backend,
                verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
            )
        elif _object_memory_backend(memory_backend):
            if memory_backend in {"object_memory_oracle", "object_memory_oracle_gt_pose"}:
                response = query_navchat_navigation_object_memory_oracle(
                    instruction=item["instruction_en"],
                    target_entry=_target_oracle_object_entry(item, object_memory or []),
                    target_position=(item.get("target_metadata") or {}).get("position_3d"),
                    item=item,
                    cfg=cfg,
                    verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
                )
            else:
                response = query_navchat_navigation_object_memory(
                    instruction=item["instruction_en"],
                    object_memory=object_memory or [],
                    scene=scene,
                    cfg=cfg,
                    verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
                )
        elif memory_backend == "conceptgraph":
            response = query_navchat_navigation_conceptgraph(
                instruction=item["instruction_en"],
                scene=scene,
                tsdf_planner=tsdf_planner,
                rgb_egocentric_views=recent_views,
                dialogue_text=bundle.get("dialogue_text") or "",
                cfg=cfg,
                verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
            )
        else:
            _snapshot_links_for(scene, bundle, cfg, memory_backend)  # cache links on scene (linked mode)
            response = query_navchat_navigation(
                instruction=item["instruction_en"],
                scene=scene,
                tsdf_planner=tsdf_planner,
                rgb_egocentric_views=recent_views,
                dialogue_text=bundle.get("dialogue_text") or "",
                cfg=cfg,
                verbose=bool(_cfg_value(cfg, "verbose_vlm", False)),
                **_diag_target_kwargs(item, diag_oracle_memory, cfg),
            )
        choice = None
        raw_model_response = None
        n_filtered_snapshots = 0
        n_memory_items = 0
        if response is not None:
            if len(response) == 3:
                choice, n_memory_items, raw_model_response = response
            else:
                choice, n_memory_items = response
            n_filtered_snapshots = 0 if memory_backend == "conceptgraph" else n_memory_items

        target_position = (item.get("target_metadata") or {}).get("position_3d")
        selection_made = isinstance(choice, (SnapShot, RawFrameChoice))
        if isinstance(choice, RawFrameChoice) and target_position is not None:
            selected_distance = _xz_distance(choice.position, target_position)
        else:
            selected_distance = (
                _distance_to_target(choice, scene, target_position)
                if target_position is not None
                else None
            )
        selection_success = (
            selection_made
            and selected_distance is not None
            and selected_distance <= success_distance
        )
        target_visibility = _raw_choice_target_visibility(choice, raw_frames, item, bundle)

        rollout_success = None
        final_distance = None
        geodesic_distance = None
        geodesic_success = None
        geodesic_source = "selected_target"
        distance_source = "selected_target"
        rollout_video_path = None
        planner_arrived = None
        traveled = 0.0
        if run_rollout and isinstance(choice, SnapShot) and target_position is not None:
            video_path = None
            if bool(_cfg_value(cfg, "save_rollout_video", False)):
                video_name = (
                    f"{_sanitize_filename(bundle['episode'])}_"
                    f"{_sanitize_filename(item.get('spec_id'))}.mp4"
                )
                video_path = output_dir / "rollout_videos" / video_name
            final_pts, _, arrived, traveled, rollout_video_path = _rollout_navigation(
                choice, scene, tsdf_planner, pts.copy(), angle, cfg, video_path=video_path
            )
            planner_arrived = bool(arrived)
            final_distance = _xz_distance(final_pts, np.asarray(target_position, dtype=float))
            rollout_success = (
                final_distance is not None and final_distance <= success_distance
            )
            geodesic_source = "agent_final"
            distance_source = "agent_final"
            geodesic_distance = _geodesic_distance(
                scene, final_pts, np.asarray(target_position, dtype=float)
            )
        elif run_rollout and isinstance(choice, RawFrameChoice) and target_position is not None:
            final_pts, _, planner_arrived, traveled = _rollout_to_point(
                choice.position, scene, scene.pathfinder, pts.copy(), angle, cfg
            )
            final_distance = _xz_distance(final_pts, np.asarray(target_position, dtype=float))
            rollout_success = (
                final_distance is not None and final_distance <= success_distance
            )
            geodesic_source = "agent_final"
            distance_source = "agent_final"
            geodesic_distance = _geodesic_distance(
                scene, final_pts, np.asarray(target_position, dtype=float)
            )
        elif target_position is not None:
            selected_center = _selected_target_center(choice, scene)
            if selected_center is None:
                selected_center = pts
                selected_distance = _xz_distance(selected_center, target_position)
                if run_rollout:
                    final_distance = selected_distance
                    planner_arrived = False
                    rollout_success = False
                geodesic_source = "agent_phase1_final"
                distance_source = "agent_phase1_final"
            geodesic_distance = _geodesic_distance(scene, selected_center, target_position)

        if geodesic_distance is not None:
            geodesic_success = geodesic_distance <= geodesic_success_distance
        navigation_success = bool(selection_made and geodesic_success is True)

        results.append(
            {
                "episode": bundle["episode"],
                "scene_id": bundle["scene_id"],
                "spec_id": item.get("spec_id"),
                "instruction": item.get("instruction_en"),
                "target_object_id": item.get("object_id"),
                "choice_type": type(choice).__name__ if choice is not None else None,
                "choice_category": _choice_category(choice),
                "selected_snapshot": isinstance(choice, SnapShot),
                "selected_frontier": isinstance(choice, Frontier),
                "selected_raw_frame": isinstance(choice, RawFrameChoice),
                "choice_frame_idx": choice.frame_idx if isinstance(choice, RawFrameChoice) else None,
                "choice_frame_image_id": choice.image_id if isinstance(choice, RawFrameChoice) else None,
                **target_visibility,
                "raw_model_response": raw_model_response,
                "selection_made": selection_made,
                "selected_distance_to_target": selected_distance,
                "distance_source": distance_source,
                "selection_success": selection_success,
                "geodesic_distance_to_target": geodesic_distance,
                "geodesic_success": geodesic_success,
                "geodesic_source": geodesic_source,
                "navigation_success": navigation_success,
                "planner_arrived": planner_arrived,
                "rollout_success": rollout_success,
                "final_distance_to_target": final_distance,
                "rollout_traveled_distance": traveled,
                "rollout_video_path": rollout_video_path,
                "reasoning_difficulty": item.get("reasoning_difficulty"),
                "retrieval_cue": item.get("retrieval_cue"),
                "episode_item_index": item.get("_episode_item_index"),
                "sample_rank": item.get("_sample_rank"),
                "sampled_from_count": item.get("_sampled_from_count"),
                "item_sampling_mode": item.get("_item_sampling_mode"),
                "memory_backend": memory_backend,
                "n_memory_items": n_memory_items,
                "n_filtered_snapshots": n_filtered_snapshots,
            }
        )
        logging.info(
            "NAV %s: choice=%s selected_dist=%s success=%s",
            item.get("spec_id"),
            type(choice).__name__ if choice is not None else None,
            selected_distance,
            selection_success,
        )
    return results


def summarize_results(results: List[Dict[str, Any]], task: str) -> Dict[str, Any]:
    memory_backends = sorted({r.get("memory_backend") for r in results if r.get("memory_backend")})
    if task == "qa":
        n = len(results)
        llm_scores = [
            r["llm_match"]["score_0_100"]
            for r in results
            if r.get("llm_match") and r["llm_match"].get("score_0_100") is not None
        ]
        return {
            "num_items": n,
            "exact": float(np.mean([r["match"]["exact"] for r in results])) if n else 0.0,
            "contains": float(np.mean([r["match"]["contains"] for r in results])) if n else 0.0,
            "token_f1": float(np.mean([r["match"]["token_f1"] for r in results])) if n else 0.0,
            "llm_match_score": float(np.mean(llm_scores)) if llm_scores else None,
            "num_llm_match_scored": len(llm_scores),
            "memory_backends": memory_backends,
        }
    n = len(results)
    rollout_values = [
        r["rollout_success"] for r in results if r.get("rollout_success") is not None
    ]
    geodesic_values = [
        r["geodesic_success"] for r in results if r.get("geodesic_success") is not None
    ]
    return {
        "num_items": n,
        "navigation_success": float(np.mean([r["navigation_success"] for r in results])) if n else 0.0,
        "selection_success": float(np.mean([r["selection_success"] for r in results])) if n else 0.0,
        "geodesic_success": float(np.mean(geodesic_values)) if geodesic_values else None,
        "rollout_success": float(np.mean(rollout_values)) if rollout_values else None,
        "memory_backends": memory_backends,
    }


def score_existing_qa_results(
    results_path: Path,
    cfg,
    output_dir: Path,
    *,
    shard_count: int = 1,
    shard_index: int = 0,
) -> Dict[str, Any]:
    results = json.loads(results_path.read_text(encoding="utf-8"))
    for idx, result in enumerate(results, 1):
        if result.get("llm_match") and result["llm_match"].get("score") is not None:
            continue
        result["llm_match"] = get_qa_llm_match_score(
            question=result.get("question") or "",
            answer=result.get("expected_answer") or "",
            prediction=result.get("prediction") or "",
            cfg=cfg,
        )
        logging.info(
            "Scored QA %d/%d %s: %s",
            idx,
            len(results),
            result.get("spec_id"),
            result["llm_match"].get("score_0_100"),
        )
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    summary = {"qa": summarize_results(results, "qa")}
    summary_path = _output_paths(output_dir, shard_count=shard_count, shard_index=shard_index)["summary"]
    if summary_path.is_file():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        existing_summary.update(summary)
        summary = existing_summary
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(cfg, args):
    output_dir = Path(cfg.output_dir)
    output_paths = _output_paths(
        output_dir,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
    )
    logging.info("Memory backend: %s", _memory_backend(cfg))
    if args.score_qa_results:
        summary = score_existing_qa_results(
            Path(args.score_qa_results),
            cfg,
            output_dir,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
        )
        logging.info("Summary: %s", summary)
        return

    cfg_cg = OmegaConf.load(cfg.concept_graph_config_path)
    OmegaConf.resolve(cfg_cg)

    memory_backend = _memory_backend(cfg)
    snapshot_cache_dir = Path(args.snapshot_cache_dir) if args.snapshot_cache_dir else None
    if snapshot_cache_dir:
        snapshot_cache_dir.mkdir(parents=True, exist_ok=True)
        logging.info("Phase1 snapshot cache dir: %s", snapshot_cache_dir)

    item_manifest = _load_item_manifest(args.item_manifest)
    use_item_manifest = bool(args.item_manifest)
    if use_item_manifest:
        n_qa_manifest = sum(len(v) for v in item_manifest["qa"].values())
        n_nav_manifest = sum(len(v) for v in item_manifest["nav"].values())
        logging.info(
            "Using item manifest %s: qa=%d nav=%d",
            args.item_manifest,
            n_qa_manifest,
            n_nav_manifest,
        )
    if args.shard_count > 1:
        logging.info(
            "Using deterministic episode sharding: shard %d / %d",
            args.shard_index,
            args.shard_count,
        )

    models = None if (_raw_backend(memory_backend) or _oracle_object_memory_backend(memory_backend)) else _load_models(cfg)
    ep_dirs = iter_episode_dirs(args.benchmark_dir)
    if use_item_manifest:
        needed_episodes: Set[str] = set()
        if args.task in {"qa", "both"}:
            needed_episodes.update(item_manifest["qa"])
        if args.task in {"nav", "both"}:
            needed_episodes.update(item_manifest["nav"])
        ep_dirs = [ep_dir for ep_dir in ep_dirs if ep_dir.name in needed_episodes]
    if args.episode_offset:
        ep_dirs = ep_dirs[args.episode_offset :]
    if args.max_episodes:
        ep_dirs = ep_dirs[: args.max_episodes]
    if args.shard_count > 1:
        ep_dirs = [
            ep_dir
            for ep_dir in ep_dirs
            if _episode_in_shard(ep_dir.name, args.shard_count, args.shard_index)
        ]
    logging.info("Loaded %d benchmark episodes (offset=%d)", len(ep_dirs), args.episode_offset)

    # Resume:
    # - local results: only the current output target, so writes stay shard-local
    # - global done-set: all canonical/sharded results in output_dir, so shard_count
    #   can be changed between runs without redoing completed items
    if args.resume:
        qa_results, nav_results = _load_existing_results(
            output_dir,
            args.task,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
        )
        qa_done_results, nav_done_results = _load_existing_results_any_shard(
            output_dir,
            args.task,
        )
    else:
        qa_results, nav_results = [], []
        qa_done_results, nav_done_results = [], []

    if use_item_manifest:
        if args.task in {"qa", "both"}:
            prev = len(qa_results)
            qa_results = _filter_results_to_manifest(qa_results, item_manifest["qa"])
            if len(qa_results) != prev:
                logging.info(
                    "Resume: filtered local QA results to current manifest: %d -> %d",
                    prev,
                    len(qa_results),
                )
            prev_done = len(qa_done_results)
            qa_done_results = _filter_results_to_manifest(
                qa_done_results, item_manifest["qa"]
            )
            if len(qa_done_results) != prev_done:
                logging.info(
                    "Resume: filtered global QA done-set to current manifest: %d -> %d",
                    prev_done,
                    len(qa_done_results),
                )
        if args.task in {"nav", "both"}:
            prev = len(nav_results)
            nav_results = _filter_results_to_manifest(nav_results, item_manifest["nav"])
            if len(nav_results) != prev:
                logging.info(
                    "Resume: filtered local nav results to current manifest: %d -> %d",
                    prev,
                    len(nav_results),
                )
            prev_done = len(nav_done_results)
            nav_done_results = _filter_results_to_manifest(
                nav_done_results, item_manifest["nav"]
            )
            if len(nav_done_results) != prev_done:
                logging.info(
                    "Resume: filtered global nav done-set to current manifest: %d -> %d",
                    prev_done,
                    len(nav_done_results),
                )

    # Keep on-disk result files aligned with the current run scope from the start.
    # This prevents stale non-subset rows from remaining visible when a subset
    # manifest is used, regardless of whether --resume is enabled.
    if use_item_manifest or not args.resume:
        _persist_seed_results(
            output_paths,
            task=args.task,
            qa_results=qa_results,
            nav_results=nav_results,
        )

    done_qa = _done_spec_ids(qa_done_results)
    done_nav = _done_spec_ids(nav_done_results)

    qa_max_items = args.max_qa_items_per_episode or args.max_items_per_episode
    nav_max_items = args.max_nav_items_per_episode or args.max_items_per_episode
    resolved_manifest: Dict[str, List[Dict[str, str]]] = {"qa": [], "nav": []}
    for ep_idx, ep_dir in enumerate(ep_dirs, 1):
        episode = ep_dir.name
        ep_done_qa = done_qa.get(episode, set())
        ep_done_nav = done_nav.get(episode, set())

        qa_needed = args.task in {"qa", "both"}
        nav_needed = args.task in {"nav", "both"}
        ep_manifest_qa = item_manifest["qa"].get(episode) if use_item_manifest else None
        ep_manifest_nav = item_manifest["nav"].get(episode) if use_item_manifest else None
        if use_item_manifest:
            qa_needed = qa_needed and bool(ep_manifest_qa)
            nav_needed = nav_needed and bool(ep_manifest_nav)
            if not qa_needed and not nav_needed:
                logging.info("Episode %d/%d: %s — no manifest items, skipping", ep_idx, len(ep_dirs), episode)
                continue

        bundle = load_episode_bundle(ep_dir)
        qa_target_spec_ids: Set[str] = set()
        nav_target_spec_ids: Set[str] = set()
        if qa_needed:
            qa_target_spec_ids = _selected_episode_spec_ids(
                bundle,
                cfg=cfg,
                task="qa",
                max_items=qa_max_items,
                sampling_mode=args.item_sampling,
                sampling_seed=args.item_sampling_seed,
                allowed_spec_ids=ep_manifest_qa,
            )
            qa_target_spec_ids = _filter_spec_ids_for_shard(
                bundle["episode"],
                "qa",
                qa_target_spec_ids,
                shard_count=args.shard_count,
                shard_index=args.shard_index,
            )
            qa_needed = bool(qa_target_spec_ids)
        if nav_needed:
            nav_target_spec_ids = _selected_episode_spec_ids(
                bundle,
                cfg=cfg,
                task="nav",
                max_items=nav_max_items,
                sampling_mode=args.item_sampling,
                sampling_seed=args.item_sampling_seed,
                allowed_spec_ids=ep_manifest_nav,
            )
            nav_target_spec_ids = _filter_spec_ids_for_shard(
                bundle["episode"],
                "nav",
                nav_target_spec_ids,
                shard_count=args.shard_count,
                shard_index=args.shard_index,
            )
            nav_needed = bool(nav_target_spec_ids)

        if not qa_needed and not nav_needed:
            logging.info("Episode %d/%d: %s — no selected items, skipping", ep_idx, len(ep_dirs), episode)
            continue

        if qa_needed:
            resolved_manifest["qa"].extend(
                {"episode": bundle["episode"], "spec_id": spec_id}
                for spec_id in sorted(qa_target_spec_ids)
            )
        if nav_needed:
            resolved_manifest["nav"].extend(
                {"episode": bundle["episode"], "spec_id": spec_id}
                for spec_id in sorted(nav_target_spec_ids)
            )

        qa_fully_done = qa_needed and qa_target_spec_ids.issubset(ep_done_qa)
        nav_fully_done = nav_needed and nav_target_spec_ids.issubset(ep_done_nav)
        if qa_needed and nav_needed and qa_fully_done and nav_fully_done:
            logging.info("Episode %d/%d: %s — fully done, skipping", ep_idx, len(ep_dirs), episode)
            continue
        if qa_needed and not nav_needed and qa_fully_done:
            logging.info("Episode %d/%d: %s — QA done, skipping", ep_idx, len(ep_dirs), episode)
            continue
        if nav_needed and not qa_needed and nav_fully_done:
            logging.info("Episode %d/%d: %s — nav done, skipping", ep_idx, len(ep_dirs), episode)
            continue

        # --cache_only: skip episodes whose cache already exists.
        if args.cache_only and snapshot_cache_dir is not None:
            cache_path = _phase1_cache_path(snapshot_cache_dir, episode, cfg)
            if cache_path.is_file():
                logging.info("Episode %d/%d: %s — cache exists, skipping", ep_idx, len(ep_dirs), episode)
                continue

        logging.info("Episode %d/%d: %s", ep_idx, len(ep_dirs), episode)
        scene = None
        object_memory = None
        try:
            if _raw_backend(memory_backend) or _oracle_object_memory_backend(memory_backend):
                scene, tsdf_planner, pts, angle, recent_views, raw_frames = (
                    build_phase1_raw_observations(bundle, cfg, cfg_cg, output_dir)
                )
            else:
                # Try to load phase1 from cache (skips YOLO/SAM/CLIP).
                cache_loaded = False
                if snapshot_cache_dir is not None and not args.cache_only:
                    cache_path = _phase1_cache_path(snapshot_cache_dir, episode, cfg)
                    if cache_path.is_file():
                        try:
                            cache_data = _load_phase1_cache(cache_path)
                            logging.info("Loading phase1 from cache: %s", cache_path)
                            scene, tsdf_planner, pts, angle, recent_views, raw_frames = (
                                build_phase1_memory_from_cache(
                                    bundle, cfg, cfg_cg, cache_data, output_dir
                                )
                            )
                            cache_loaded = True
                        except Exception as e:
                            logging.warning(
                                "Failed to load phase1 cache (%s), rebuilding: %s", cache_path, e
                            )
                if not cache_loaded:
                    scene, tsdf_planner, pts, angle, recent_views, raw_frames = (
                        build_phase1_memory(
                            bundle, cfg, cfg_cg, models, output_dir,
                            snapshot_cache_dir=snapshot_cache_dir,
                        )
                    )
            if _object_memory_backend(memory_backend):
                object_memory = _load_or_build_object_memory(
                    bundle=bundle,
                    scene=scene,
                    raw_frames=raw_frames,
                    cfg=cfg,
                    snapshot_cache_dir=snapshot_cache_dir,
                )
            if args.cache_only:
                logging.info("Episode %d/%d: %s — cache saved, skipping inference", ep_idx, len(ep_dirs), episode)
                continue
            if qa_needed:
                qa_results.extend(
                    evaluate_qa_items(
                        bundle,
                        scene,
                        recent_views,
                        raw_frames,
                        object_memory,
                        cfg,
                        qa_max_items,
                        args.item_sampling,
                        args.item_sampling_seed,
                        done_spec_ids=ep_done_qa if args.resume else None,
                        allowed_spec_ids=ep_manifest_qa,
                    )
                )
            if nav_needed:
                nav_results.extend(
                    evaluate_nav_items(
                        bundle,
                        scene,
                        tsdf_planner,
                        pts,
                        angle,
                        recent_views,
                        raw_frames,
                        object_memory,
                        cfg,
                        nav_max_items,
                        args.item_sampling,
                        args.item_sampling_seed,
                        output_dir,
                        done_spec_ids=ep_done_nav if args.resume else None,
                        allowed_spec_ids=ep_manifest_nav,
                    )
                )
        finally:
            if scene is not None:
                try:
                    scene.simulator.close()
                except Exception:
                    pass

        if qa_results:
            output_paths["qa_results"].write_text(
                json.dumps(qa_results, indent=2), encoding="utf-8"
            )
        if nav_results:
            output_paths["nav_results"].write_text(
                json.dumps(nav_results, indent=2), encoding="utf-8"
            )

    summary = {}
    if qa_results:
        summary["qa"] = summarize_results(qa_results, "qa")
    if nav_results:
        summary["navigation"] = summarize_results(nav_results, "nav")
    summary["shard"] = {
        "mode": "episode",
        "shard_count": int(args.shard_count),
        "shard_index": int(args.shard_index),
        "item_sampling": str(args.item_sampling),
        "item_sampling_seed": int(args.item_sampling_seed),
        "item_manifest": str(args.item_manifest or ""),
        "resolved_manifest_counts": {
            "qa": len(resolved_manifest["qa"]),
            "nav": len(resolved_manifest["nav"]),
        },
    }
    output_paths["summary"].write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    output_paths["resolved_manifest"].write_text(
        json.dumps(resolved_manifest, indent=2), encoding="utf-8"
    )
    output_paths["run_config"].write_text(
        json.dumps(
            {
                "cfg_file": str(args.cfg_file),
                "benchmark_dir": str(args.benchmark_dir),
                "task": str(args.task),
                "resume": bool(args.resume),
                "item_manifest": str(args.item_manifest or ""),
                "snapshot_cache_dir": str(args.snapshot_cache_dir or ""),
                "shard_count": int(args.shard_count),
                "shard_index": int(args.shard_index),
                "item_sampling": str(args.item_sampling),
                "item_sampling_seed": int(args.item_sampling_seed),
                "max_episodes": int(args.max_episodes or 0),
                "episode_offset": int(args.episode_offset or 0),
                "max_items_per_episode": int(args.max_items_per_episode or 0),
                "max_qa_items_per_episode": int(args.max_qa_items_per_episode or 0),
                "max_nav_items_per_episode": int(args.max_nav_items_per_episode or 0),
                "ambiguity_filter": str(_cfg_value(cfg, "ambiguity_filter", "retrieval_cue")),
                "qa_ambiguity_filter": str(_cfg_value(cfg, "qa_ambiguity_filter", "")),
                "nav_ambiguity_filter": str(_cfg_value(cfg, "nav_ambiguity_filter", "")),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logging.info("Summary: %s", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--cfg_file", required=True)
    parser.add_argument("--benchmark_dir", required=True)
    parser.add_argument("--task", choices=("qa", "nav", "both"), default="both")
    parser.add_argument("--max_episodes", type=int, default=0)
    parser.add_argument(
        "--episode_offset",
        type=int,
        default=0,
        help="Skip the first N episodes (used to split episodes across parallel workers).",
    )
    parser.add_argument(
        "--max_items_per_episode",
        type=int,
        default=0,
        help="Backward-compatible limit applied to both QA and navigation items per episode.",
    )
    parser.add_argument(
        "--max_qa_items_per_episode",
        type=int,
        default=0,
        help="Limit QA items per episode. Overrides --max_items_per_episode for QA when > 0.",
    )
    parser.add_argument(
        "--max_nav_items_per_episode",
        type=int,
        default=0,
        help="Limit navigation items per episode. Overrides --max_items_per_episode for navigation when > 0.",
    )
    parser.add_argument(
        "--item_sampling",
        choices=("head", "random", "stratified"),
        default="head",
        help="How to select limited QA/navigation items within each episode.",
    )
    parser.add_argument(
        "--item_sampling_seed",
        type=int,
        default=77,
        help="Seed for random or stratified item sampling.",
    )
    parser.add_argument(
        "--item_manifest",
        type=str,
        default="",
        help="Path to a fixed subset manifest containing qa/nav episode+spec_id entries. "
             "When set, only listed items are evaluated and item sampling limits are ignored.",
    )
    parser.add_argument(
        "--shard_count",
        type=int,
        default=1,
        help="Deterministically split selected (task, episode, spec_id) items into this many shards. "
             "Applied after item sampling/manifest selection.",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="0-based shard index to execute when --shard_count > 1.",
    )
    parser.add_argument(
        "--score_qa_results",
        type=str,
        default="",
        help="Only add/update LLM-match scores for an existing navchat_qa_results.json",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing navchat_qa_results.json / navchat_nav_results.json in "
             "output_dir, skipping already-completed (episode, spec_id) pairs.",
    )
    parser.add_argument(
        "--cache_only",
        action="store_true",
        help="Build and save phase1 snapshot cache only — skip QA/Nav inference entirely. "
             "Requires --snapshot_cache_dir. Episodes whose cache already exists are skipped.",
    )
    parser.add_argument(
        "--snapshot_cache_dir",
        type=str,
        default="",
        help="Directory to save/load phase1 3D-Mem snapshots (objects + snapshots + "
             "observations). When a cache hit occurs the expensive YOLO/SAM/CLIP pass is "
             "skipped and only a fast depth-replay is performed for TSDF reconstruction. "
             "Different experiment configs that share the same observation params "
             "(obs_mode, hfov, lowlevel settings) will reuse the same cache.",
    )
    args = parser.parse_args()
    if args.shard_count < 1:
        raise ValueError("--shard_count must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.shard_count:
        raise ValueError("--shard_index must satisfy 0 <= shard_index < shard_count")

    cfg = OmegaConf.load(args.cfg_file)
    OmegaConf.resolve(cfg)
    cfg.output_dir = os.path.join(cfg.output_parent_dir, cfg.exp_name)
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Seed the global RNG so that stochastic VLM decoding (temperature sampling)
    # is reproducible per `seed`. Without this, generation draws from an
    # uncontrolled global RNG, so different `seed` values would not change
    # sampled outputs. Enables multi-seed variance studies.
    _seed_val = int(_cfg_value(cfg, "seed", 0) or 0)
    try:
        import torch as _torch
        random.seed(_seed_val)
        _torch.manual_seed(_seed_val)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(_seed_val)
        logging.info("Global RNG seeded with seed=%d", _seed_val)
    except Exception as _seed_exc:
        logging.warning("Failed to seed global RNG: %s", _seed_exc)

    logging_path = str(
        _output_paths(
            Path(cfg.output_dir),
            shard_count=args.shard_count,
            shard_index=args.shard_index,
        )["log"]
    )

    class ElapsedTimeFormatter(logging.Formatter):
        def __init__(self, fmt=None, datefmt=None):
            super().__init__(fmt, datefmt)
            self.start_time = time.time()

        def formatTime(self, record, datefmt=None):
            elapsed_seconds = record.created - self.start_time
            hours, remainder = divmod(elapsed_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"

    formatter = ElapsedTimeFormatter(fmt="%(asctime)s - %(message)s")
    log_mode = "a" if args.resume else "w"
    logging.basicConfig(
        force=True,  # libraries may pre-configure root logging; ensure our file+stream handlers apply

        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(logging_path, mode=log_mode),
            logging.StreamHandler(),
        ],
    )
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)

    logging.info("***** Running NavChat memory benchmark with 3D-Mem *****")
    main(cfg, args)
