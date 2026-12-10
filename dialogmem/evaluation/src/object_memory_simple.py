import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set

import numpy as np


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    return getattr(cfg, name, default) if cfg is not None else default


def _normalize_text(text: Any) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: Any) -> List[str]:
    return [tok for tok in _normalize_text(text).split() if tok]


def _frame_index_from_name(image_id: Any) -> Optional[int]:
    match = re.search(r"phase1_(\d+)\.png$", str(image_id or ""))
    return int(match.group(1)) if match else None


def _object_image(scene, obj: Dict[str, Any], cfg) -> Optional[np.ndarray]:
    image_id = obj.get("image")
    if not image_id:
        return None
    obs = scene.all_observations.get(image_id)
    if obs is None:
        return None
    from src.utils import resize_image

    h = int(_cfg_value(cfg, "prompt_h", 360))
    w = int(_cfg_value(cfg, "prompt_w", 360))
    return resize_image(obs[..., :3], h, w)


def _dialogue_rows(dialogue_data: Dict[str, Any], dialogue_turns: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    turns = []
    if isinstance(dialogue_data, dict):
        turns = dialogue_data.get("dialogue_turns") or dialogue_data.get("turns") or []
    if turns:
        for turn_id, turn in enumerate(turns):
            speaker = str(turn.get("speaker") or "").strip()
            text = str(turn.get("text") or "").strip()
            if not text:
                continue
            rows.append(
                {
                    "turn_id": turn_id,
                    "speaker": speaker,
                    "text": text,
                    "row_text": f"{speaker}: {text}" if speaker else text,
                }
            )
        return rows
    for turn_id, row in enumerate(dialogue_turns or []):
        row = str(row or "").strip()
        if not row:
            continue
        speaker = ""
        text = row
        if ":" in row:
            speaker, text = row.split(":", 1)
            speaker = speaker.strip()
            text = text.strip()
        rows.append(
            {
                "turn_id": turn_id,
                "speaker": speaker,
                "text": text,
                "row_text": row,
            }
        )
    return rows


def _sorted_frame_snapshots(scene, raw_frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    frames = []
    for image_id, frame in getattr(scene, "frames", {}).items():
        frame_idx = _frame_index_from_name(image_id)
        frames.append(
            {
                "image_id": image_id,
                "frame_idx": frame_idx if frame_idx is not None else 10**9,
                "visible_object_ids": [int(obj_id) for obj_id in (getattr(frame, "full_obj_list", {}) or {}).keys()],
            }
        )
    frames.sort(key=lambda row: row["frame_idx"])
    if frames:
        return frames

    snapshot_visible = {
        str(image_id): [int(obj_id) for obj_id in (getattr(snapshot, "cluster", []) or [])]
        for image_id, snapshot in getattr(scene, "snapshots", {}).items()
    }
    for frame in raw_frames or []:
        image_id = str(frame.get("image_id") or "")
        frame_idx = frame.get("frame_idx")
        try:
            frame_idx = int(frame_idx)
        except Exception:
            frame_idx = _frame_index_from_name(image_id)
        frames.append(
            {
                "image_id": image_id,
                "frame_idx": frame_idx if frame_idx is not None else 10**9,
                "visible_object_ids": list(snapshot_visible.get(image_id, [])),
            }
        )
    frames.sort(key=lambda row: row["frame_idx"])
    return frames


def _proportional_turn_anchor(turn_idx: int, n_turns: int, n_frames: int) -> int:
    if n_frames <= 0:
        return 0
    if n_turns <= 0:
        return 0
    return min(
        n_frames - 1,
        max(0, int(round(((turn_idx + 1) / float(n_turns + 1)) * max(0, n_frames - 1)))),
    )


def _recent_candidate_objects(frame_events: List[Dict[str, Any]], frame_idx: int, window: int) -> Set[int]:
    out: Set[int] = set()
    lo = max(0, frame_idx - max(0, window))
    hi = min(len(frame_events), frame_idx + max(0, window) + 1)
    for row in frame_events[lo:hi]:
        out.update(int(obj_id) for obj_id in row.get("visible_object_ids") or [])
    return out


def _turn_object_score(
    turn: Dict[str, Any],
    entry: Dict[str, Any],
    *,
    in_anchor_frame: bool,
    in_recent_context: bool,
) -> float:
    q_tokens = set(_tokenize(turn.get("text")))
    class_tokens = set(_tokenize(entry.get("class_name")))
    score = 0.0
    lexical_overlap = len(q_tokens & class_tokens)
    if lexical_overlap > 0:
        score += 2.0 + lexical_overlap
    if in_anchor_frame:
        score += 1.5
    elif in_recent_context:
        score += 0.75
    return score


def _build_object_entry(obj_id: int, obj: Dict[str, Any], scene, cfg) -> Dict[str, Any]:
    image_id = obj.get("image")
    bbox = obj.get("bbox")
    center = getattr(bbox, "center", None)
    return {
        "obj_id": int(obj_id),
        "class_name": str(obj.get("class_name") or "object"),
        "num_detections": int(obj.get("num_detections") or 0),
        "snapshot_id": image_id,
        "representative_frame_idx": _frame_index_from_name(image_id),
        "representative_position": None if center is None else np.asarray(center, dtype=float).tolist(),
        "image": _object_image(scene, obj, cfg),
        "event_ids": [],
        "events": [],
        "linked_dialogue_turns": [],
        "memory_text": "",
    }


def _observation_event_text(entry: Dict[str, Any], event: Dict[str, Any], obj_names: Dict[int, str]) -> str:
    co_names = [obj_names.get(int(obj_id), "object") for obj_id in event.get("co_observed_object_ids") or []]
    co_names = [name for name in co_names if name and name != entry.get("class_name")]
    if co_names:
        return (
            f"Observed during phase 1 in frame {event.get('frame_idx')}, together with "
            f"{', '.join(sorted(set(co_names))[:6])}."
        )
    return f"Observed during phase 1 in frame {event.get('frame_idx')}."


def _dialogue_event_text(event: Dict[str, Any]) -> str:
    speaker = str(event.get("speaker") or "").strip()
    text = str(event.get("text") or "").strip()
    if speaker:
        return f"Related dialogue turn: {speaker}: {text}"
    return f"Related dialogue turn: {text}"


def build_object_memory_simple(
    scene,
    raw_frames: List[Dict[str, Any]],
    dialogue_data: Dict[str, Any],
    dialogue_turns: List[str],
    cfg,
) -> List[Dict[str, Any]]:
    entries_by_id = {
        int(obj_id): _build_object_entry(int(obj_id), obj, scene, cfg)
        for obj_id, obj in scene.objects.items()
    }
    if not entries_by_id:
        return []

    object_names = {obj_id: entry["class_name"] for obj_id, entry in entries_by_id.items()}
    frame_rows = _sorted_frame_snapshots(scene, raw_frames)
    n_frames = len(frame_rows)
    turn_rows = _dialogue_rows(dialogue_data, dialogue_turns)
    turn_window = int(_cfg_value(cfg, "object_memory_turn_context_window", 2) or 0)
    max_turn_links_per_turn = int(_cfg_value(cfg, "object_memory_max_links_per_turn", 2) or 0)

    dialogue_at_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, turn in enumerate(turn_rows):
        anchor_frame = _proportional_turn_anchor(idx, len(turn_rows), n_frames)
        row = dict(turn)
        row["anchor_frame_idx"] = anchor_frame
        dialogue_at_frame[anchor_frame].append(row)

    event_index = 0
    for frame_pos, frame_row in enumerate(frame_rows):
        visible_object_ids = [int(obj_id) for obj_id in frame_row.get("visible_object_ids") or [] if int(obj_id) in entries_by_id]
        if visible_object_ids:
            obs_event = {
                "event_index": event_index,
                "event_type": "observation",
                "frame_idx": frame_row.get("frame_idx"),
                "image_id": frame_row.get("image_id"),
                "visible_object_ids": list(visible_object_ids),
            }
            for obj_id in visible_object_ids:
                entry = entries_by_id[obj_id]
                event = dict(obs_event)
                event["co_observed_object_ids"] = [other for other in visible_object_ids if other != obj_id]
                entry["event_ids"].append(event_index)
                entry["events"].append(event)
            event_index += 1

        for turn in dialogue_at_frame.get(frame_pos, []):
            candidate_ids = _recent_candidate_objects(frame_rows, frame_pos, turn_window)
            if not candidate_ids:
                candidate_ids = set(entries_by_id.keys())
            scored = []
            visible_set = set(visible_object_ids)
            for obj_id in candidate_ids:
                entry = entries_by_id.get(int(obj_id))
                if entry is None:
                    continue
                score = _turn_object_score(
                    turn,
                    entry,
                    in_anchor_frame=int(obj_id) in visible_set,
                    in_recent_context=True,
                )
                if score > 0:
                    scored.append((score, int(obj_id)))
            if not scored:
                continue
            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[: max(1, max_turn_links_per_turn)]
            linked_object_ids = [obj_id for _, obj_id in top]
            for score, obj_id in top:
                entry = entries_by_id[obj_id]
                event = {
                    "event_index": event_index,
                    "event_type": "dialogue",
                    "turn_id": turn.get("turn_id"),
                    "speaker": turn.get("speaker"),
                    "text": turn.get("text"),
                    "row_text": turn.get("row_text"),
                    "linked_object_ids": linked_object_ids,
                    "link_score": float(score),
                }
                entry["event_ids"].append(event_index)
                entry["events"].append(event)
                entry["linked_dialogue_turns"].append(
                    {
                        "turn_id": turn.get("turn_id"),
                        "speaker": turn.get("speaker"),
                        "text": turn.get("text"),
                        "row_text": turn.get("row_text"),
                        "score": float(score),
                    }
                )
            event_index += 1

    for entry in entries_by_id.values():
        entry["events"].sort(key=lambda row: row.get("event_index", 10**9))
        obs_events = [row for row in entry["events"] if row.get("event_type") == "observation"]
        dlg_events = [row for row in entry["events"] if row.get("event_type") == "dialogue"]
        entry["observation_count"] = len(obs_events)
        entry["first_event_index"] = entry["events"][0]["event_index"] if entry["events"] else None
        entry["last_event_index"] = entry["events"][-1]["event_index"] if entry["events"] else None

        event_texts: List[str] = []
        for row in entry["events"]:
            if row.get("event_type") == "observation":
                event_texts.append(_observation_event_text(entry, row, object_names))
            else:
                event_texts.append(_dialogue_event_text(row))
        entry["event_texts"] = event_texts
        entry["dialogue_summary"] = "\n".join(
            row.get("row_text") for row in entry["linked_dialogue_turns"] if row.get("row_text")
        )
        entry["episodic_summary"] = (
            f"Associated with {len(entry['events'])} temporally ordered events in phase 1, "
            f"including {len(obs_events)} observation events and {len(dlg_events)} dialogue events."
        )
        entry["memory_text"] = " ".join(
            [entry["class_name"], entry["episodic_summary"], *entry["event_texts"]]
        ).strip()

    entries = sorted(
        entries_by_id.values(),
        key=lambda row: (
            -(row.get("observation_count") or 0),
            math.inf if row.get("representative_frame_idx") is None else row.get("representative_frame_idx"),
            row.get("obj_id") or 0,
        ),
    )
    return entries


def object_memory_cache_payload(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for entry in entries:
        row = dict(entry)
        image = row.get("image")
        if image is not None:
            row["image"] = np.asarray(image, dtype=np.uint8)
        payload.append(row)
    return payload
