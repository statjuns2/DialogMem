import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    return getattr(cfg, name, default) if cfg is not None else default


def _load_json(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _parse_semantic_id(object_id: Any) -> Optional[int]:
    match = re.search(r"_(\d+)$", str(object_id or "").strip())
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _resolve_speaker(speaker_id: Any, person_id_map: Optional[Dict[str, str]]) -> Optional[str]:
    if not speaker_id:
        return None
    sid = str(speaker_id).strip()
    if not sid:
        return None
    if person_id_map and sid in person_id_map:
        return str(person_id_map[sid]).strip() or sid
    return sid


def _fact_text(
    row: Dict[str, Any],
    object_desc_map: Optional[Dict[str, str]] = None,
    person_id_map: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    fact_type = str(row.get("type") or "").strip()
    value = str(row.get("value") or "").strip()
    role = str(row.get("role") or "").strip()
    old = str(row.get("old") or "").strip()
    new = str(row.get("new") or "").strip()
    target_fact_type = str(row.get("target_fact_type") or "").strip()

    include_speaker = person_id_map is not None
    speaker_name = _resolve_speaker(
        row.get("speaker_id") or row.get("person_id"), person_id_map
    ) if include_speaker else None
    shared_speakers = []
    if include_speaker:
        for pid in row.get("person_ids") or []:
            name = _resolve_speaker(pid, person_id_map)
            if name:
                shared_speakers.append(name)

    if fact_type == "alias" and value:
        if include_speaker and speaker_name:
            return f"alias (by {speaker_name}): {value}"
        return f"alias: {value}"
    if fact_type == "shared_alias" and value:
        if include_speaker and shared_speakers:
            return f"shared alias (by {', '.join(shared_speakers)}): {value}"
        return f"shared_alias: {value}"
    if fact_type == "routine_use" and value:
        if include_speaker and speaker_name:
            return f"routine use (by {speaker_name}): {value}"
        return f"routine_use: {value}"
    if fact_type == "significance" and value:
        if include_speaker and speaker_name:
            return f"significance (to {speaker_name}): {value}"
        return f"significance: {value}"
    if fact_type == "personal_association" and value:
        if include_speaker and speaker_name:
            return f"personal association (with {speaker_name}): {value}"
        return f"personal_association: {value}"
    if fact_type == "role" and role:
        return f"role: {role}"
    if fact_type == "owner":
        if include_speaker and speaker_name:
            return f"owner: {speaker_name}"
        return "owner fact available"
    if fact_type == "primary_user":
        if include_speaker and speaker_name:
            return f"primary user: {speaker_name}"
        return "primary user fact available"
    if fact_type == "shared_user":
        if include_speaker and shared_speakers:
            return f"shared users: {', '.join(shared_speakers)}"
        return "shared users fact available"
    if fact_type == "shared_reference":
        if include_speaker and shared_speakers:
            return f"shared reference (by {', '.join(shared_speakers)})"
        if include_speaker and speaker_name:
            return f"shared reference (by {speaker_name})"
        return "shared reference fact available"
    if fact_type == "order":
        rank = row.get("first_seen_rank")
        if rank is not None:
            return f"order: it was the {rank}th object noticed"
    if fact_type == "frequency":
        count = row.get("n_distinct_observation_poses") or row.get("n_observation_entries")
        if count is not None:
            return f"frequency: observed multiple times ({count})"
    if fact_type == "episodic_anchor":
        anchor_object_id = str(row.get("anchor_object_id") or "").strip()
        anchor_desc = ""
        if object_desc_map and anchor_object_id:
            anchor_desc = str(object_desc_map.get(anchor_object_id) or "").strip()
        relation = str(row.get("relation") or "").strip()
        if anchor_desc and relation:
            return f"episodic anchor: {relation} with {anchor_desc}"
        if anchor_desc:
            return f"episodic anchor: {anchor_desc}"
        anchor = row.get("anchor_goal_id") or relation
        if anchor:
            return f"episodic anchor: {anchor}"
    if row.get("type") in {"update_candidate", "correction_candidate"}:
        if old or new:
            bits = [bit for bit in [old, new] if bit]
            speaker_prefix = ""
            if include_speaker and speaker_name:
                speaker_prefix = f" (by {speaker_name})"
            return f"dynamic {target_fact_type or 'fact'}{speaker_prefix}: " + " -> ".join(bits)
    return None


def _build_person_id_map(dialogue_data: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not isinstance(dialogue_data, dict):
        return {}
    ctx = dialogue_data.get("household_person_context") or {}
    mapping = ctx.get("person_id_to_display_name") or {}
    return {str(k): str(v) for k, v in mapping.items() if k and v}


def _dialogue_grounded_fact_ids(dialogue_data: Dict[str, Any]) -> Dict[str, set]:
    ids = {"social": set(), "dynamic": set()}
    turns = []
    if isinstance(dialogue_data, dict):
        turns = dialogue_data.get("dialogue_turns") or dialogue_data.get("turns") or []
    for turn in turns:
        for ref in turn.get("fact_refs") or []:
            kind = str(ref.get("kind") or "").strip()
            if kind == "social":
                ref_id = ref.get("id")
                if ref_id:
                    ids["social"].add(str(ref_id))
            elif kind == "dynamic":
                ref_id = ref.get("id")
                if ref_id:
                    ids["dynamic"].add(str(ref_id))
                payload = ref.get("payload") or {}
                event_id = payload.get("event_id")
                if event_id:
                    ids["dynamic"].add(str(event_id))
    return ids


def _representative_frame(
    raw_frames: List[Dict[str, Any]],
    semantic_id: Optional[int],
    episodic: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not raw_frames:
        return None

    observed_indices = set()
    for idx in episodic.get("observed_path_pose_indices") or []:
        try:
            observed_indices.add(int(idx))
        except Exception:
            continue

    candidates = []
    for frame in raw_frames:
        frame_pose_idx = frame.get("source_path_pose_index", frame.get("path_pose_index"))
        try:
            frame_pose_idx = int(frame_pose_idx)
        except Exception:
            frame_pose_idx = None
        if observed_indices and frame_pose_idx not in observed_indices:
            continue
        counts = frame.get("semantic_counts") or {}
        pixel_count = 0
        if semantic_id is not None:
            try:
                pixel_count = int(counts.get(int(semantic_id), 0))
            except Exception:
                pixel_count = 0
        candidates.append((pixel_count, frame))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        if candidates[0][0] > 0:
            return candidates[0][1]
        return candidates[0][1]

    if semantic_id is not None:
        fallback = []
        for frame in raw_frames:
            counts = frame.get("semantic_counts") or {}
            try:
                pixel_count = int(counts.get(int(semantic_id), 0))
            except Exception:
                pixel_count = 0
            fallback.append((pixel_count, frame))
        if fallback:
            fallback.sort(key=lambda x: x[0], reverse=True)
            return fallback[0][1]
    return raw_frames[0]


def _representative_frames(
    raw_frames: List[Dict[str, Any]],
    semantic_id: Optional[int],
    episodic: Dict[str, Any],
    max_views: int,
) -> List[Dict[str, Any]]:
    if not raw_frames or max_views <= 0:
        return []

    observed_indices = set()
    for idx in episodic.get("observed_path_pose_indices") or []:
        try:
            observed_indices.add(int(idx))
        except Exception:
            continue

    scored = []
    for frame in raw_frames:
        frame_pose_idx = frame.get("source_path_pose_index", frame.get("path_pose_index"))
        try:
            frame_pose_idx = int(frame_pose_idx)
        except Exception:
            frame_pose_idx = None
        if observed_indices and frame_pose_idx not in observed_indices:
            continue
        counts = frame.get("semantic_counts") or {}
        pixel_count = 0
        if semantic_id is not None:
            try:
                pixel_count = int(counts.get(int(semantic_id), 0))
            except Exception:
                pixel_count = 0
        scored.append((pixel_count, frame))

    if not scored:
        return raw_frames[:max_views]

    scored.sort(key=lambda x: x[0], reverse=True)
    positive = [(count, frame) for count, frame in scored if count > 0]
    source = positive if positive else scored[:1]
    out: List[Dict[str, Any]] = []
    seen = set()
    for _, frame in source:
        key = frame.get("frame_idx", frame.get("image_id"))
        if key in seen:
            continue
        seen.add(key)
        out.append(frame)
        if len(out) >= max_views:
            break
    return out


def build_object_memory_oracle(
    bundle: Dict[str, Any],
    raw_frames: List[Dict[str, Any]],
    cfg,
) -> List[Dict[str, Any]]:
    ep_dir = Path(str(bundle.get("episode_dir") or ""))
    meta_path = ep_dir / "episode_object_social_metadata_with_perceptual.json"
    if not meta_path.is_file():
        return []

    data = _load_json(meta_path)
    object_desc_map = {
        str(row.get("object_id") or "").strip(): str(row.get("desc") or "").strip()
        for row in (data.get("objects") or [])
    }
    grounded_ids = _dialogue_grounded_fact_ids(bundle.get("dialogue_data") or {})
    include_speaker = bool(_cfg_value(cfg, "oracle_include_speaker_attribution", False))
    person_id_map = _build_person_id_map(bundle.get("dialogue_data") or {}) if include_speaker else None
    entries: List[Dict[str, Any]] = []
    max_events = int(_cfg_value(cfg, "object_memory_max_events_per_object", 12) or 12)
    max_views = int(_cfg_value(cfg, "oracle_navigation_num_views", 4) or 4)
    prompt_h = int(_cfg_value(cfg, "prompt_h", 360))
    prompt_w = int(_cfg_value(cfg, "prompt_w", 360))

    # Keep local import to avoid widening dependencies for non-oracle backends.
    from src.utils import resize_image

    for obj in data.get("objects") or []:
        object_id = str(obj.get("object_id") or "").strip()
        semantic_id = _parse_semantic_id(object_id)
        episodic = obj.get("episodic") or {}
        representative = _representative_frame(raw_frames, semantic_id, episodic)
        image = None
        image_id = None
        frame_idx = None
        representative_position = None
        if representative is not None:
            image = representative.get("image")
            if image is not None:
                image = resize_image(np.asarray(image, dtype=np.uint8), prompt_h, prompt_w)
            image_id = representative.get("image_id")
            frame_idx = representative.get("frame_idx")
            if representative.get("position") is not None:
                representative_position = np.asarray(representative.get("position"), dtype=float).tolist()
        representative_views = []
        for frame in _representative_frames(raw_frames, semantic_id, episodic, max_views=max_views):
            view_image = frame.get("image")
            if view_image is None:
                continue
            representative_views.append(
                {
                    "image": resize_image(np.asarray(view_image, dtype=np.uint8), prompt_h, prompt_w),
                    "image_id": frame.get("image_id"),
                    "frame_idx": frame.get("frame_idx"),
                    "position": None
                    if frame.get("position") is None
                    else np.asarray(frame.get("position"), dtype=float).tolist(),
                }
            )

        class_name = str(episodic.get("category") or object_id.split("_")[0] or "object")
        desc = str(obj.get("desc") or "").strip()
        filtered_social_facts = [
            row
            for row in (obj.get("social_facts") or [])
            if str(row.get("fact_id") or "") in grounded_ids["social"]
        ]
        filtered_dynamic_facts = [
            row
            for row in (obj.get("dynamic_candidates") or [])
            if str(row.get("event_id") or "") in grounded_ids["dynamic"]
        ]
        social_texts = [text for text in (_fact_text(row, object_desc_map, person_id_map) for row in filtered_social_facts) if text]
        dynamic_texts = [text for text in (_fact_text(row, object_desc_map, person_id_map) for row in filtered_dynamic_facts) if text]
        episodic_texts = [
            text for text in (_fact_text(row, object_desc_map, person_id_map) for row in (obj.get("episodic_facts") or [])) if text
        ]
        event_texts = (social_texts + dynamic_texts + episodic_texts)[:max_events]

        episodic_summary_bits = []
        first_seen_rank = episodic.get("first_seen_rank")
        if first_seen_rank is not None:
            episodic_summary_bits.append(f"first seen rank {first_seen_rank}")
        room_id = episodic.get("room_id")
        if room_id:
            episodic_summary_bits.append(f"room {room_id}")
        max_cov = episodic.get("coverage_max")
        if max_cov is not None:
            try:
                episodic_summary_bits.append(f"max coverage {float(max_cov):.3f}")
            except Exception:
                pass
        episodic_summary = ", ".join(episodic_summary_bits) if episodic_summary_bits else "oracle object memory entry"

        memory_text = " ".join(
            [class_name, desc, episodic_summary, *event_texts]
        ).strip()
        entries.append(
            {
                "obj_id": int(semantic_id) if semantic_id is not None else -1,
                "object_id": object_id,
                "class_name": class_name,
                "snapshot_id": image_id,
                "representative_frame_idx": frame_idx,
                "representative_position": representative_position,
                "image": image,
                "representative_views": representative_views,
                "events": [],
                "event_texts": event_texts,
                "dialogue_summary": "",
                "linked_dialogue_turns": [],
                "episodic_summary": episodic_summary,
                "memory_text": memory_text,
                "oracle_desc": desc,
                "oracle_social_facts": social_texts,
                "oracle_dynamic_facts": dynamic_texts,
                "oracle_episodic_facts": episodic_texts,
                "observation_count": len(episodic.get("observed_path_pose_indices") or []),
                "num_detections": len(episodic.get("observed_path_pose_indices") or []),
            }
        )
    return entries
