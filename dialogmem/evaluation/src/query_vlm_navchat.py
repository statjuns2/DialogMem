import logging
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.eval_utils_gpt_aeqa import call_openai_api, encode_tensor2base64
from src.eval_utils_gpt_goatbench import explore_step, get_prefiltering_classes
from src.query_vlm_goatbench import (
    query_vlm_for_response as query_goatbench_nav,
    query_vlm_for_response_snapshot_only as query_goatbench_nav_snapshot_only,
)
from src.tsdf_planner import SnapShot
from src.utils import resize_image


@dataclass
class RawFrameChoice:
    frame_idx: int
    position: np.ndarray
    image_id: str


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    return getattr(cfg, name, default) if cfg is not None else default


def format_dialogue_memory(dialogue_text: str, dialogue_turns: list, cfg) -> str:
    if not dialogue_text:
        return ""
    mode = str(_cfg_value(cfg, "dialogue_memory_mode", "full")).strip().lower()
    if mode in {"none", "off", "false"}:
        return ""
    if mode in {"recent", "recent_turns", "last_turns"} and dialogue_turns:
        n_turns = int(_cfg_value(cfg, "dialogue_memory_recent_turns", 20) or 0)
        if n_turns > 0:
            dialogue_text = "\n".join(dialogue_turns[-n_turns:])
    max_chars = int(_cfg_value(cfg, "dialogue_memory_max_chars", 12000) or 0)
    if max_chars > 0:
        dialogue_text = dialogue_text[-max_chars:]
    return dialogue_text


def _instruction_with_dialogue(instruction: str, dialogue_text: str, cfg) -> str:
    if not dialogue_text or not bool(_cfg_value(cfg, "use_dialogue_memory", False)):
        return instruction
    max_chars = int(_cfg_value(cfg, "dialogue_memory_max_chars", 12000))
    return (
        f"{instruction}\n\n"
        "Dialogue memory from phase 1:\n"
        f"{dialogue_text[:max_chars]}"
    )


def _sample_raw_frames(raw_frames: List[Dict[str, Any]], cfg) -> List[Dict[str, Any]]:
    max_frames_value = _cfg_value(cfg, "raw_frame_memory_num_frames", 16)
    if isinstance(max_frames_value, str) and max_frames_value.strip().lower() in {
        "all",
        "full",
        "full_frame",
        "full_frames",
    }:
        return raw_frames
    max_frames = int(max_frames_value or 0)
    if max_frames <= 0 or len(raw_frames) <= max_frames:
        return raw_frames
    sampling = str(_cfg_value(cfg, "raw_frame_memory_sampling", "uniform")).strip().lower()
    if sampling == "recent":
        return raw_frames[-max_frames:]
    indices = np.linspace(0, len(raw_frames) - 1, max_frames).round().astype(int)
    seen = set()
    sampled = []
    for idx in indices:
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        sampled.append(raw_frames[idx])
    return sampled


def _normalize_raw_backend(memory_backend: str) -> str:
    backend = str(memory_backend or "").strip().lower()
    if backend in {"frames_dialogue", "frames+dialogue", "rawframes_dialogue"}:
        return "frames"
    if backend in {"rawframes", "raw_frames"}:
        return "frames"
    if backend in {"dialogue_only"}:
        return "dialogue"
    return backend


def _backend_uses_frames(memory_backend: str) -> bool:
    return _normalize_raw_backend(memory_backend) == "frames"


def _backend_uses_dialogue(memory_backend: str, cfg=None) -> bool:
    backend = _normalize_raw_backend(memory_backend)
    if backend == "dialogue":
        return True
    if backend == "blind":
        return False
    return bool(_cfg_value(cfg, "use_dialogue_memory", False))


def _object_memory_candidates(query: str, object_memory: List[Dict[str, Any]], cfg) -> List[Dict[str, Any]]:
    max_items_value = _cfg_value(cfg, "object_memory_num_objects", 12)
    max_items = int(max_items_value or 0)
    if max_items <= 0:
        max_items = len(object_memory)
    q_tokens = set(re.findall(r"[a-z0-9]+", str(query or "").lower()))
    scored = []
    for entry in object_memory:
        text = str(entry.get("memory_text") or "").lower()
        score = 0
        if q_tokens:
            for tok in q_tokens:
                if tok in text:
                    score += 1
        score += min(3, len(entry.get("linked_dialogue_turns") or []))
        score += min(3, int(entry.get("observation_count") or entry.get("num_detections") or 0))
        scored.append((score, entry))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [entry for _, entry in scored[:max_items]]


def _log_prompt_preview(sys_prompt: str, content: list, max_text_chars: int = 2000):
    message = "SYSTEM:\n" + sys_prompt + "\nUSER:\n"
    for item in content:
        message += item[0]
        if len(item) == 2:
            message += " [IMAGE]"
        message += "\n"
    logging.info("Prompt preview:\n%s", message[:max_text_chars])


def _safe_prompt_bbox(bbox: np.ndarray, prompt_w: int, prompt_h: int) -> tuple[int, int, int, int]:
    x1 = int(np.floor(float(bbox[0])))
    y1 = int(np.floor(float(bbox[1])))
    x2 = int(np.ceil(float(bbox[2])))
    y2 = int(np.ceil(float(bbox[3])))

    x1 = int(np.clip(x1, 0, max(prompt_w - 1, 0)))
    y1 = int(np.clip(y1, 0, max(prompt_h - 1, 0)))
    x2 = int(np.clip(x2, 0, prompt_w))
    y2 = int(np.clip(y2, 0, prompt_h))
    return x1, y1, x2, y2


def query_navchat_qa(
    question: str,
    scene,
    rgb_egocentric_views: list,
    dialogue_text: str,
    cfg,
    verbose: bool = False,
    target_metadata_text: Optional[str] = None,
    target_frame=None,
    snapshot_links=None,
) -> Tuple[Optional[str], int]:
    """Answer a NavChat memory QA item from built 3D-Mem snapshots."""
    content = []
    # "linked" mode: dialogue is attached per snapshot at formation time instead
    # of appended as one global transcript.
    linked_mode = str(_cfg_value(cfg, "three_d_mem_dialogue_mode", "append")).strip().lower() == "linked"
    sys_prompt = (
        "You are an embodied memory agent. You already explored an indoor scene and "
        "built a 3D scene memory from RGB-D observations. Answer the user's question "
        "using only the provided memory snapshots, object labels, egocentric views, "
        "and dialogue memory. If the evidence is insufficient, answer 'unknown'."
    )

    text = f"Question: {question}\n"
    if dialogue_text and bool(_cfg_value(cfg, "use_dialogue_memory", False)) and not linked_mode:
        max_chars = int(_cfg_value(cfg, "dialogue_memory_max_chars", 12000))
        text += "\nDialogue memory from phase 1:\n"
        text += dialogue_text[:max_chars]
        text += "\n"
    content.append((text,))

    if target_metadata_text:
        content.append((f"Target-object metadata:\n{target_metadata_text}\n",))
    if target_frame is not None:
        content.append(
            (
                "Phase-1 frame in which the target object is visible:",
                encode_tensor2base64(target_frame),
            )
        )

    if _cfg_value(cfg, "egocentric_views", True) and rgb_egocentric_views:
        content.append(("Most recent egocentric view:", encode_tensor2base64(rgb_egocentric_views[-1])))

    content.append(
        (
            "Memory snapshots. Each snapshot is followed by the detected object classes. "
            "Detector labels may be noisy, so use the images as well.\n",
        )
    )
    n_snapshots = 0
    obj_map = {obj_id: obj["class_name"] for obj_id, obj in scene.objects.items()}
    snapshot_entries: List[Dict[str, Any]] = []
    for idx, (rgb_id, snapshot) in enumerate(scene.snapshots.items()):
        img = scene.all_observations.get(rgb_id)
        if img is None:
            continue
        img = resize_image(img, cfg.prompt_h, cfg.prompt_w)
        classes = sorted({obj_map.get(int(obj_id), "object") for obj_id in snapshot.cluster})
        snapshot_entries.append({"rgb_id": rgb_id, "image": img, "classes": classes})

    if bool(_cfg_value(cfg, "three_d_mem_qa_prefiltering", False)) and snapshot_entries:
        seen_classes = {
            cls for entry in snapshot_entries for cls in entry.get("classes", [])
        }
        if seen_classes:
            selected_classes = get_prefiltering_classes(
                question,
                seen_classes,
                top_k=int(_cfg_value(cfg, "top_k_categories", 10)),
                image_goal=None,
                cfg=cfg,
            )
            if verbose:
                logging.info("3D-Mem QA prefiltering selected classes: %s", selected_classes)
            if selected_classes:
                selected_class_set = set(selected_classes)
                filtered_entries = []
                for entry in snapshot_entries:
                    filtered_classes = [
                        cls for cls in entry["classes"] if cls in selected_class_set
                    ]
                    if not filtered_classes:
                        continue
                    filtered_entry = dict(entry)
                    filtered_entry["classes"] = filtered_classes
                    filtered_entries.append(filtered_entry)
                snapshot_entries = filtered_entries or snapshot_entries

    for idx, entry in enumerate(snapshot_entries):
        content.append((f"Snapshot {idx}", encode_tensor2base64(entry["image"])))
        content.append((f"Objects: {', '.join(entry['classes'])}\n",))
        if linked_mode:
            from src.snapshot_dialogue_link import render_snapshot_dialogue
            linked_text = render_snapshot_dialogue(entry.get("rgb_id"), snapshot_links, cfg)
            if linked_text:
                content.append((linked_text,))
        n_snapshots += 1

    content.append(
        (
            "Return only the final short answer. Do not mention snapshot numbers, object ids, "
            "or internal metadata.",
        )
    )

    if verbose:
        logging.info("NavChat QA prompt has %d snapshots", n_snapshots)

    prediction = call_openai_api(sys_prompt, content, cfg=cfg)
    if prediction is None:
        return None, n_snapshots
    return prediction.strip(), n_snapshots


def _build_conceptgraph_object_crops(scene, cfg) -> List[Dict[str, Any]]:
    """Flatten ConceptGraph objects into object-crop memory items."""
    object_crops: List[Dict[str, Any]] = []
    seen_obj_ids = set()
    for obj_id, obj in scene.objects.items():
        source_image = obj.get("image")
        if source_image is None or source_image not in scene.snapshots:
            continue
        if source_image not in scene.all_observations:
            continue

        snapshot = scene.snapshots[source_image]
        if not hasattr(snapshot, "visual_prompt") or snapshot.visual_prompt is None:
            continue

        bbox = None
        for idx in range(len(snapshot.visual_prompt)):
            prompt_obj_id = int(snapshot.visual_prompt[idx].data["obj_id"][0])
            if prompt_obj_id == int(obj_id):
                bbox = snapshot.visual_prompt[idx].xyxy[0].copy()
                break
        if bbox is None:
            continue

        image = scene.all_observations[source_image]
        resized = resize_image(image, cfg.prompt_h, cfg.prompt_w)
        h, w = image.shape[:2]
        scale_h, scale_w = cfg.prompt_h / h, cfg.prompt_w / w
        bbox[0] *= scale_w
        bbox[2] *= scale_w
        bbox[1] *= scale_h
        bbox[3] *= scale_h
        x1, y1, x2, y2 = _safe_prompt_bbox(bbox, cfg.prompt_w, cfg.prompt_h)
        if x2 <= x1 or y2 <= y1:
            continue
        if obj_id in seen_obj_ids:
            continue
        seen_obj_ids.add(obj_id)
        object_crops.append(
            {
                "obj_id": int(obj_id),
                "obj_class": obj.get("class_name", "object"),
                "crop": resized[y1:y2, x1:x2],
                "source_image": source_image,
                "confidence": float(obj.get("conf", 0.0)),
            }
        )

    object_crops.sort(
        key=lambda item: (
            -float(scene.objects[item["obj_id"]].get("num_detections", 0)),
            -item["confidence"],
            item["obj_id"],
        )
    )
    max_objects = int(_cfg_value(cfg, "conceptgraph_max_objects", 0) or 0)
    if max_objects > 0:
        object_crops = object_crops[:max_objects]
    return object_crops


def _prefilter_conceptgraph_objects(
    question: str,
    object_crops: List[Dict[str, Any]],
    cfg,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    if not bool(_cfg_value(cfg, "prefiltering", False)) or not object_crops:
        return object_crops
    seen_classes = {item["obj_class"] for item in object_crops}
    selected_classes = get_prefiltering_classes(
        question,
        seen_classes,
        top_k=int(_cfg_value(cfg, "top_k_categories", 10)),
        image_goal=None,
        cfg=cfg,
    )
    if verbose:
        logging.info("ConceptGraph prefiltering selected classes: %s", selected_classes)
    if not selected_classes:
        return object_crops
    filtered = [item for item in object_crops if item["obj_class"] in selected_classes]
    return filtered or object_crops


def _conceptgraph_nav_prompt_mode(cfg) -> str:
    mode = str(_cfg_value(cfg, "conceptgraph_navigation_prompt_mode", "object_only"))
    mode = mode.strip().lower()
    if mode in {"snapshot_frontier", "frontier", "goatbench_style"}:
        return "snapshot_frontier"
    return "object_only"


def _query_navchat_navigation_conceptgraph_frontier(
    instruction: str,
    scene,
    tsdf_planner,
    rgb_egocentric_views: list,
    dialogue_text: str,
    cfg,
    verbose: bool = False,
):
    # Keep ConceptGraph memory units as object crops, but wrap each crop as a
    # one-object pseudo snapshot so we can reuse the exact 3D-Mem/goatbench
    # snapshot-vs-frontier prompt and parser.
    object_crops = _build_conceptgraph_object_crops(scene, cfg)
    object_crops = _prefilter_conceptgraph_objects(
        instruction, object_crops, cfg, verbose=verbose
    )

    step_dict: Dict[str, Any] = {
        "obj_map": {obj_id: obj["class_name"] for obj_id, obj in scene.objects.items()},
        "snapshot_objects": {},
        "snapshot_imgs": {},
        "use_full_obj_list": False,
        "frontier_imgs": [frontier.feature for frontier in tsdf_planner.frontiers],
        "question": _instruction_with_dialogue(instruction, dialogue_text, cfg),
        "task_type": "object",
        "class": "",
        "image": "",
    }
    if _cfg_value(cfg, "egocentric_views", True):
        step_dict["egocentric_views"] = rgb_egocentric_views
        step_dict["use_egocentric_views"] = True

    for idx, item in enumerate(object_crops):
        snapshot_id = f"conceptgraph_obj_{idx}"
        obj_id = int(item["obj_id"])
        crop = item["crop"]
        step_dict["snapshot_objects"][snapshot_id] = [obj_id]
        step_dict["snapshot_imgs"][snapshot_id] = {
            "full_img": crop,
            "object_crop": [
                {
                    "obj_class": item["obj_class"],
                    "obj_id": obj_id,
                    "crop": crop,
                }
            ],
        }

    outputs, snapshot_id_mapping, snapshot_crop_mapping, reason, n_filtered_snapshots = (
        explore_step(step_dict, cfg, verbose=verbose)
    )
    if outputs is None:
        logging.error("ConceptGraph frontier-mode explore_step failed")
        return None
    logging.info("ConceptGraph frontier-mode response: [%s]\nReason: [%s]", outputs, reason)

    try:
        target_type, target_index = outputs.split(",")[0].strip().split(" ")
    except Exception:
        logging.info("Wrong ConceptGraph frontier-mode output format: %s", outputs)
        return None
    target_type = target_type.lower()
    if target_type not in {"snapshot", "frontier"}:
        logging.info("Wrong ConceptGraph frontier-mode target type: %s", target_type)
        return None

    if target_type == "frontier":
        frontier_index = int(target_index)
        if frontier_index < 0 or frontier_index >= len(tsdf_planner.frontiers):
            logging.info("ConceptGraph frontier choice out of range: %s", frontier_index)
            return None
        return tsdf_planner.frontiers[frontier_index], n_filtered_snapshots

    # `explore_step` returns indices in the filtered pseudo-snapshot space.
    # Map them back to the original filtered object-crop list, then instantiate
    # the same single-object SnapShot proxy used by the original object-only path.
    snapshot_index = int(target_index)
    if snapshot_index < 0 or snapshot_index >= len(snapshot_id_mapping):
        logging.info("ConceptGraph snapshot choice out of range: %s", snapshot_index)
        return None
    object_crop_index = snapshot_id_mapping[snapshot_index]
    if object_crop_index < 0 or object_crop_index >= len(object_crops):
        logging.info("ConceptGraph mapped crop index out of range: %s", object_crop_index)
        return None

    pseudo_snapshot_id = list(step_dict["snapshot_imgs"].keys())[object_crop_index]
    try:
        object_choice, object_choice_id = outputs.split(",")[1].strip().split(" ")
    except Exception:
        logging.info("Missing ConceptGraph object choice in frontier-mode response: %s", outputs)
        return None
    if object_choice.lower() != "object":
        logging.info("Invalid ConceptGraph object choice token: %s", object_choice)
        return None
    object_choice_id = int(object_choice_id)
    mapped_choices = snapshot_crop_mapping.get(pseudo_snapshot_id, [])
    if object_choice_id < 0 or object_choice_id >= len(mapped_choices):
        logging.info("ConceptGraph object choice id out of range: %s", object_choice_id)
        return None

    pred_obj_id = int(object_crops[object_crop_index]["obj_id"])
    logging.info(
        "ConceptGraph frontier-mode choice Object: %s, %s",
        pred_obj_id,
        scene.objects[pred_obj_id]["class_name"],
    )
    choice = SnapShot(
        image=scene.objects[pred_obj_id].get("image"),
        color=(random.random(), random.random(), random.random()),
        obs_point=np.empty(3),
        full_obj_list={pred_obj_id: scene.objects[pred_obj_id]["conf"]},
        cluster=[pred_obj_id],
    )
    return choice, n_filtered_snapshots


def query_navchat_qa_conceptgraph(
    question: str,
    scene,
    rgb_egocentric_views: list,
    dialogue_text: str,
    cfg,
    verbose: bool = False,
) -> Tuple[Optional[str], int]:
    """Answer a NavChat memory QA item from ConceptGraph object-crop memory."""
    object_crops = _build_conceptgraph_object_crops(scene, cfg)
    object_crops = _prefilter_conceptgraph_objects(
        question, object_crops, cfg, verbose=verbose
    )

    sys_prompt = (
        "You are an embodied memory agent. You already explored an indoor scene and "
        "built an object-level ConceptGraph memory from RGB-D observations. Answer "
        "the user's question using only the provided object image crops, object "
        "labels, egocentric views, and dialogue memory. If the evidence is "
        "insufficient, answer 'unknown'."
    )
    content = []
    text = f"Question: {question}\n"
    if dialogue_text and bool(_cfg_value(cfg, "use_dialogue_memory", False)):
        max_chars = int(_cfg_value(cfg, "dialogue_memory_max_chars", 12000))
        text += "\nDialogue memory from phase 1:\n"
        text += dialogue_text[:max_chars]
        text += "\n"
    content.append((text,))

    if _cfg_value(cfg, "egocentric_views", True) and rgb_egocentric_views:
        content.append(("Most recent egocentric view:", encode_tensor2base64(rgb_egocentric_views[-1])))

    content.append(
        (
            "ConceptGraph object-crop memory. Each item is one detected object crop. "
            "Detector labels may be noisy, so use the images as well.\n",
        )
    )
    for idx, item in enumerate(object_crops):
        content.append(
            (
                f"Object {idx}: {item['obj_class']}",
                encode_tensor2base64(item["crop"]),
            )
        )

    content.append(
        (
            "Return only the final short answer. Do not mention object ids or internal metadata.",
        )
    )
    if verbose:
        logging.info("NavChat ConceptGraph QA prompt has %d object crops", len(object_crops))

    prediction = call_openai_api(sys_prompt, content, cfg=cfg)
    if prediction is None:
        return None, len(object_crops)
    return prediction.strip(), len(object_crops)


def query_navchat_qa_raw(
    question: str,
    raw_frames: List[Dict[str, Any]],
    dialogue_text: str,
    dialogue_turns: list,
    cfg,
    memory_backend: str,
    verbose: bool = False,
) -> Tuple[Optional[str], int, Optional[str]]:
    """Answer QA from raw phase-1 frames and/or dialogue, without structured memory."""
    memory_backend = memory_backend.strip().lower()
    use_frames = _backend_uses_frames(memory_backend)
    use_dialogue = _backend_uses_dialogue(memory_backend, cfg=cfg)
    use_oracle_full_frames = bool(_cfg_value(cfg, "oracle_retrieval_only", False))
    frames = raw_frames if (use_frames and use_oracle_full_frames) else (_sample_raw_frames(raw_frames, cfg) if use_frames else [])
    dialogue = format_dialogue_memory(dialogue_text, dialogue_turns, cfg) if use_dialogue else ""

    sys_prompt = (
        "You are an embodied memory agent. You observed an indoor scene during phase 1. "
        "Answer the user's question using only the provided raw egocentric frames and "
        "dialogue memory. If the evidence is insufficient, answer 'unknown'."
    )
    content = []
    text = f"Question: {question}\n"
    if dialogue:
        text += "\nDialogue memory from phase 1:\n"
        text += dialogue
        text += "\n"
    content.append((text,))

    if frames:
        content.append(("Raw phase-1 egocentric frames sampled from the trajectory:\n",))
        for idx, frame in enumerate(frames):
            content.append((f"Frame {idx}", encode_tensor2base64(frame["image"])))
    else:
        content.append(("No visual memory is provided.\n",))

    content.append(("Return only the final short answer.",))
    if verbose:
        logging.info(
            "NavChat raw QA prompt backend=%s frames=%d dialogue=%s oracle_full_frames=%s",
            memory_backend,
            len(frames),
            bool(dialogue),
            use_oracle_full_frames,
        )
        _log_prompt_preview(sys_prompt, content)

    prediction = call_openai_api(sys_prompt, content, cfg=cfg)
    if verbose:
        logging.info("NavChat raw QA model response: %s", prediction)
    if prediction is None:
        return None, len(frames), None
    return prediction.strip(), len(frames), prediction


def query_navchat_navigation(
    instruction: str,
    scene,
    tsdf_planner,
    rgb_egocentric_views: list,
    dialogue_text: str,
    cfg,
    verbose: bool = False,
    target_metadata_text: Optional[str] = None,
    target_frame=None,
):
    """Select a target snapshot/object for a NavChat navigation instruction."""
    linked_mode = str(_cfg_value(cfg, "three_d_mem_dialogue_mode", "append")).strip().lower() == "linked"
    # In linked mode dialogue is attached per snapshot, not appended to the query.
    question = instruction if linked_mode else _instruction_with_dialogue(instruction, dialogue_text, cfg)
    if target_metadata_text:
        question += f"\n\nTarget-object metadata:\n{target_metadata_text}"
    subtask_metadata = {
        "question": question,
        "task_type": "object",
        "class": "",
        "image": "",
    }
    if target_frame is not None:
        subtask_metadata["image_goal_b64"] = encode_tensor2base64(target_frame)
    mode = str(_cfg_value(cfg, "three_d_mem_navigation_prompt_mode", "snapshot_frontier")).strip().lower()
    if mode in {"snapshot_only", "no_frontier"}:
        return query_goatbench_nav_snapshot_only(
            subtask_metadata=subtask_metadata,
            scene=scene,
            tsdf_planner=tsdf_planner,
            rgb_egocentric_views=rgb_egocentric_views,
            cfg=cfg,
            verbose=verbose,
        )
    return query_goatbench_nav(
        subtask_metadata=subtask_metadata,
        scene=scene,
        tsdf_planner=tsdf_planner,
        rgb_egocentric_views=rgb_egocentric_views,
        cfg=cfg,
        verbose=verbose,
    )


def query_navchat_navigation_conceptgraph(
    instruction: str,
    scene,
    tsdf_planner,
    rgb_egocentric_views: list,
    dialogue_text: str,
    cfg,
    verbose: bool = False,
):
    """Select a target object from ConceptGraph object-crop memory."""
    if _conceptgraph_nav_prompt_mode(cfg) == "snapshot_frontier":
        return _query_navchat_navigation_conceptgraph_frontier(
            instruction=instruction,
            scene=scene,
            tsdf_planner=tsdf_planner,
            rgb_egocentric_views=rgb_egocentric_views,
            dialogue_text=dialogue_text,
            cfg=cfg,
            verbose=verbose,
        )

    object_crops = _build_conceptgraph_object_crops(scene, cfg)
    object_crops = _prefilter_conceptgraph_objects(
        instruction, object_crops, cfg, verbose=verbose
    )
    sys_prompt = (
        "Task: You are an embodied memory agent in an indoor scene. You must choose "
        "the object crop that best matches the navigation instruction. The memory "
        "comes from ConceptGraph object detections. Return the selected object in "
        "the required format."
    )
    content = []
    text = "Instruction: " + instruction + "\n"
    if dialogue_text and bool(_cfg_value(cfg, "use_dialogue_memory", False)):
        max_chars = int(_cfg_value(cfg, "dialogue_memory_max_chars", 12000))
        text += "\nDialogue memory from phase 1:\n"
        text += dialogue_text[:max_chars]
        text += "\n"
    text += (
        "Choose the target object from the object-crop memory. Detector labels may "
        "be noisy, so use the images as well.\n"
    )
    content.append((text,))
    if _cfg_value(cfg, "egocentric_views", True) and rgb_egocentric_views:
        content.append(("Most recent egocentric view:", encode_tensor2base64(rgb_egocentric_views[-1])))
    if not object_crops:
        content.append(("No object crop is available.\n",))
    else:
        for idx, item in enumerate(object_crops):
            content.append(
                (
                    f"Object {idx}: {item['obj_class']}",
                    encode_tensor2base64(item["crop"]),
                )
            )
    content.append(
        (
            "Please provide your answer in the format 'Object i', where i is the "
            "index of the object you choose. You may explain the reason after a new line.",
        )
    )
    if verbose:
        logging.info("NavChat ConceptGraph NAV prompt has %d object crops", len(object_crops))

    response = call_openai_api(sys_prompt, content, cfg=cfg)
    if response is None:
        return None
    first_line = response.strip().splitlines()[0].lower()
    match = re.search(r"object\s+(\d+)", first_line)
    if not match:
        logging.info("Wrong ConceptGraph object output format: %s", response)
        return None
    obj_index = int(match.group(1))
    if obj_index < 0 or obj_index >= len(object_crops):
        logging.info("ConceptGraph object choice out of range: %s", obj_index)
        return None
    pred_obj_id = object_crops[obj_index]["obj_id"]
    logging.info(
        "ConceptGraph choice Object: %s, %s",
        pred_obj_id,
        scene.objects[pred_obj_id]["class_name"],
    )
    choice = SnapShot(
        image=scene.objects[pred_obj_id].get("image"),
        color=(random.random(), random.random(), random.random()),
        obs_point=np.empty(3),
        full_obj_list={pred_obj_id: scene.objects[pred_obj_id]["conf"]},
        cluster=[pred_obj_id],
    )
    return choice, len(object_crops)


def query_navchat_navigation_raw(
    instruction: str,
    raw_frames: List[Dict[str, Any]],
    dialogue_text: str,
    dialogue_turns: list,
    cfg,
    memory_backend: str,
    verbose: bool = False,
):
    """Select a raw phase-1 frame as the navigation target proxy."""
    memory_backend = memory_backend.strip().lower()
    use_frames = _backend_uses_frames(memory_backend)
    use_dialogue = _backend_uses_dialogue(memory_backend, cfg=cfg)
    use_oracle_full_frames = bool(_cfg_value(cfg, "oracle_retrieval_only", False))
    frames = raw_frames if (use_frames and use_oracle_full_frames) else (_sample_raw_frames(raw_frames, cfg) if use_frames else [])
    dialogue = format_dialogue_memory(dialogue_text, dialogue_turns, cfg) if use_dialogue else ""

    sys_prompt = (
        "Task: You are an embodied memory agent in an indoor scene. You must choose "
        "the stored egocentric frame whose camera pose is the best navigation target "
        "proxy for the instruction. Return the selected frame in the required format."
    )
    content = []
    text = f"Instruction: {instruction}\n"
    if dialogue:
        text += "\nDialogue memory from phase 1:\n"
        text += dialogue
        text += "\n"
    if frames:
        text += (
            "Choose the frame that best shows or localizes the target in the instruction. "
            "The selected frame pose will be used as the navigation target proxy.\n"
        )
    else:
        text += "No visual frame memory is provided. If you cannot choose a frame, answer 'unknown'.\n"
    content.append((text,))

    for idx, frame in enumerate(frames):
        content.append((f"Frame {idx}", encode_tensor2base64(frame["image"])))

    content.append(
        (
            "Please provide your answer in the format 'Frame i', where i is the index "
            "of the frame you choose. You may explain the reason after a new line.",
        )
    )
    if verbose:
        logging.info(
            "NavChat raw NAV prompt backend=%s frames=%d dialogue=%s oracle_full_frames=%s",
            memory_backend,
            len(frames),
            bool(dialogue),
            use_oracle_full_frames,
        )
        _log_prompt_preview(sys_prompt, content)

    response = call_openai_api(sys_prompt, content, cfg=cfg)
    if verbose:
        logging.info("NavChat raw NAV model response: %s", response)
    if response is None:
        return None
    first_line = response.strip().splitlines()[0].lower()
    match = re.search(r"frame\s+(\d+)", first_line)
    if not match:
        logging.info("Wrong raw-frame output format: %s", response)
        return None, len(frames), response
    frame_idx = int(match.group(1))
    if frame_idx < 0 or frame_idx >= len(frames):
        logging.info("Raw-frame choice out of range: %s", frame_idx)
        return None, len(frames), response
    frame = frames[frame_idx]
    choice = RawFrameChoice(
        frame_idx=frame_idx,
        position=np.asarray(frame["position"], dtype=float),
        image_id=str(frame.get("image_id") or frame_idx),
    )
    return choice, len(frames), response


def query_navchat_qa_object_memory(
    question: str,
    object_memory: List[Dict[str, Any]],
    cfg,
    verbose: bool = False,
) -> Tuple[Optional[str], int, Optional[str]]:
    candidates = _object_memory_candidates(question, object_memory, cfg)
    sys_prompt = (
        "You are an embodied memory agent. Answer the user's question using only the "
        "provided object-centered memory entries built from phase-1 observations and linked dialogue turns. "
        "If the evidence is insufficient, answer 'unknown'."
    )
    content = [(f"Question: {question}\n",)]
    if not candidates:
        content.append(("No object-centered memory is available.\n",))
    else:
        content.append(("Object-centered memory entries:\n",))
        for idx, entry in enumerate(candidates):
            text = (
                f"Object {idx}: {entry.get('class_name')}\n"
                f"Episodic memory: {entry.get('episodic_summary')}\n"
            )
            event_texts = entry.get("event_texts") or []
            if event_texts:
                text += "Temporally ordered object events:\n"
                for event_text in event_texts[: int(_cfg_value(cfg, "object_memory_max_events_per_object", 6))]:
                    text += f"- {event_text}\n"
            dialogue_summary = str(entry.get("dialogue_summary") or "").strip()
            if dialogue_summary:
                text += f"Linked dialogue turns:\n{dialogue_summary}\n"
            image = entry.get("image")
            if image is None:
                content.append((text,))
            else:
                content.append((text, encode_tensor2base64(image)))
    content.append(("Return only the final short answer.",))
    if verbose:
        logging.info("NavChat object-memory QA prompt objects=%d", len(candidates))
        _log_prompt_preview(sys_prompt, content)
    prediction = call_openai_api(sys_prompt, content, cfg=cfg)
    if verbose:
        logging.info("NavChat object-memory QA model response: %s", prediction)
    if prediction is None:
        return None, len(candidates), None
    return prediction.strip(), len(candidates), prediction


def query_navchat_navigation_object_memory(
    instruction: str,
    object_memory: List[Dict[str, Any]],
    scene,
    cfg,
    verbose: bool = False,
):
    candidates = _object_memory_candidates(instruction, object_memory, cfg)
    sys_prompt = (
        "Task: You are an embodied memory agent in an indoor scene. Choose the object-centered "
        "memory entry that best matches the navigation instruction. Return the selected object in the required format."
    )
    content = [(f"Instruction: {instruction}\n",)]
    if not candidates:
        content.append(("No object-centered memory is available.\n",))
    else:
        content.append(("Choose the target object from the object-centered memory entries below.\n",))
        for idx, entry in enumerate(candidates):
            text = (
                f"Object {idx}: {entry.get('class_name')}\n"
                f"Episodic memory: {entry.get('episodic_summary')}\n"
            )
            event_texts = entry.get("event_texts") or []
            if event_texts:
                text += "Temporally ordered object events:\n"
                for event_text in event_texts[: int(_cfg_value(cfg, "object_memory_max_events_per_object", 6))]:
                    text += f"- {event_text}\n"
            dialogue_summary = str(entry.get("dialogue_summary") or "").strip()
            if dialogue_summary:
                text += f"Linked dialogue turns:\n{dialogue_summary}\n"
            image = entry.get("image")
            if image is None:
                content.append((text,))
            else:
                content.append((text, encode_tensor2base64(image)))
    content.append(
        (
            "Please provide your answer in the format 'Object i', where i is the index of the object you choose. "
            "You may explain the reason after a new line.",
        )
    )
    if verbose:
        logging.info("NavChat object-memory NAV prompt objects=%d", len(candidates))
        _log_prompt_preview(sys_prompt, content)
    response = call_openai_api(sys_prompt, content, cfg=cfg)
    if verbose:
        logging.info("NavChat object-memory NAV model response: %s", response)
    if response is None:
        return None
    first_line = response.strip().splitlines()[0].lower()
    match = re.search(r"object\s+(\d+)", first_line)
    if not match:
        logging.info("Wrong object-memory output format: %s", response)
        return None, len(candidates), response
    obj_index = int(match.group(1))
    if obj_index < 0 or obj_index >= len(candidates):
        logging.info("Object-memory choice out of range: %s", obj_index)
        return None, len(candidates), response
    entry = candidates[obj_index]
    obj_id = int(entry["obj_id"])
    image_id = entry.get("snapshot_id")
    choice = scene.snapshots.get(image_id)
    if choice is None:
        choice = SnapShot(
            image=image_id,
            color=(random.random(), random.random(), random.random()),
            obs_point=np.empty(3),
            full_obj_list={obj_id: scene.objects[obj_id]["conf"]},
            cluster=[obj_id],
        )
    elif obj_id not in choice.cluster:
        choice = SnapShot(
            image=getattr(choice, "image", image_id),
            color=(random.random(), random.random(), random.random()),
            obs_point=getattr(choice, "obs_point", np.empty(3)),
            full_obj_list={obj_id: scene.objects[obj_id]["conf"]},
            cluster=[obj_id],
        )
    return choice, len(candidates), response


def oracle_entry_metadata_text(entry: Dict[str, Any], cfg) -> str:
    text = (
        f"Target object: {entry.get('class_name')}\n"
        f"Description: {entry.get('oracle_desc') or entry.get('class_name')}\n"
        f"Episodic summary: {entry.get('episodic_summary')}\n"
    )
    max_rows = int(_cfg_value(cfg, "object_memory_max_events_per_object", 12))
    for title, key in (
        ("Social facts", "oracle_social_facts"),
        ("Dynamic facts", "oracle_dynamic_facts"),
        ("Episodic facts", "oracle_episodic_facts"),
    ):
        rows = entry.get(key) or []
        if rows:
            text += f"{title}:\n"
            for row in rows[:max_rows]:
                text += f"- {row}\n"
    return text


def _oracle_object_entry_content(entry: Dict[str, Any], cfg) -> List[Tuple[str, ...]]:
    content: List[Tuple[str, ...]] = []
    text = oracle_entry_metadata_text(entry, cfg)
    image = entry.get("image")
    if image is None:
        content.append((text,))
    else:
        content.append((text, encode_tensor2base64(image)))
    return content


def _evidence_texts(item: Optional[Dict[str, Any]], task: str) -> List[str]:
    if not isinstance(item, dict):
        return []
    fields = []
    if task == "qa":
        fields = ["answer_evidence", "retrieval_evidence", "evidence"]
    else:
        fields = ["retrieval_evidence", "evidence"]
    texts: List[str] = []
    seen = set()
    for field in fields:
        for row in item.get(field) or []:
            parts = []
            for key in [
                "evidence_text",
                "value",
                "summary",
                "correct_summary",
                "expected_answer",
                "cue_summary",
            ]:
                val = str(row.get(key) or "").strip()
                if val:
                    parts.append(val)
            old = str(row.get("old") or "").strip()
            new = str(row.get("new") or "").strip()
            if old or new:
                parts.append(" -> ".join([x for x in [old, new] if x]))
            for part in parts:
                if part not in seen:
                    seen.add(part)
                    texts.append(part)
    cue_summary = str(item.get("cue_summary") or "").strip()
    if cue_summary and cue_summary not in seen:
        texts.append(cue_summary)
    return texts


def _direct_evidence_block(item: Optional[Dict[str, Any]], task: str, max_items: int = 6) -> str:
    texts = _evidence_texts(item, task)[:max_items]
    if not texts:
        return ""
    out = "Relevant evidence:\n"
    for text in texts:
        out += f"- {text}\n"
    return out


def _oracle_multiview_content(entry: Dict[str, Any], cfg) -> List[Tuple[str, ...]]:
    views = entry.get("representative_views") or []
    if not views:
        return _oracle_object_entry_content(entry, cfg)

    content: List[Tuple[str, ...]] = []
    text = (
        "Oracle target-object memory:\n"
        "You are given multiple phase-1 observations of the same target object.\n"
    )
    content.append((text,))
    base_text = (
        f"Target object: {entry.get('class_name')}\n"
        f"Description: {entry.get('oracle_desc') or entry.get('class_name')}\n"
        f"Episodic summary: {entry.get('episodic_summary')}\n"
    )
    social_facts = entry.get("oracle_social_facts") or []
    if social_facts:
        base_text += "Social facts:\n"
        for row in social_facts[: int(_cfg_value(cfg, "object_memory_max_events_per_object", 12))]:
            base_text += f"- {row}\n"
    dynamic_facts = entry.get("oracle_dynamic_facts") or []
    if dynamic_facts:
        base_text += "Dynamic facts:\n"
        for row in dynamic_facts[: int(_cfg_value(cfg, "object_memory_max_events_per_object", 12))]:
            base_text += f"- {row}\n"
    episodic_facts = entry.get("oracle_episodic_facts") or []
    if episodic_facts:
        base_text += "Episodic facts:\n"
        for row in episodic_facts[: int(_cfg_value(cfg, "object_memory_max_events_per_object", 12))]:
            base_text += f"- {row}\n"
    content.append((base_text,))
    max_views = int(_cfg_value(cfg, "oracle_navigation_num_views", 4) or 4)
    for idx, view in enumerate(views[:max_views], 1):
        label = f"Observation {idx} of the same object."
        content.append((label, encode_tensor2base64(view["image"])))
    return content


def query_navchat_qa_object_memory_oracle(
    question: str,
    target_entry: Optional[Dict[str, Any]],
    item: Optional[Dict[str, Any]],
    cfg,
    verbose: bool = False,
) -> Tuple[Optional[str], int, Optional[str]]:
    prompt_mode = str(_cfg_value(cfg, "oracle_prompt_mode", "default")).strip().lower()
    sys_prompt = (
        "You are an embodied memory agent. Answer the user's question using only the provided "
        "oracle structured memory entry and its representative phase-1 frame. If the evidence "
        "is insufficient, answer 'unknown'."
    )
    content: List[Tuple[str, ...]] = [(f"Question: {question}\n",)]
    if prompt_mode == "direct":
        evidence_block = _direct_evidence_block(item, task="qa")
        if evidence_block:
            content.append((evidence_block,))
    if target_entry is None:
        content.append(("No oracle object memory is available.\n",))
    else:
        content.append(("Oracle target-object memory:\n",))
        content.extend(_oracle_object_entry_content(target_entry, cfg))
    content.append(("Return only the final short answer.",))
    if verbose:
        logging.info("NavChat oracle-object-memory QA prompt target=%s", None if target_entry is None else target_entry.get("object_id"))
        _log_prompt_preview(sys_prompt, content)
    prediction = call_openai_api(sys_prompt, content, cfg=cfg)
    if verbose:
        logging.info("NavChat oracle-object-memory QA model response: %s", prediction)
    if prediction is None:
        return None, 0 if target_entry is None else 1, None
    return prediction.strip(), 0 if target_entry is None else 1, prediction


def query_navchat_navigation_object_memory_oracle(
    instruction: str,
    target_entry: Optional[Dict[str, Any]],
    target_position,
    item: Optional[Dict[str, Any]],
    cfg,
    verbose: bool = False,
):
    prompt_mode = str(_cfg_value(cfg, "oracle_prompt_mode", "default")).strip().lower()
    use_multiview = bool(_cfg_value(cfg, "oracle_navigation_multiview", False))
    sys_prompt = (
        "Task: You are an embodied memory agent in an indoor scene. You are given the oracle "
        "structured memory entry for the target object and its representative phase-1 frame. "
        "Decide whether this object matches the navigation instruction. Answer 'yes' if it does, "
        "otherwise answer 'unknown'."
    )
    content: List[Tuple[str, ...]] = [(f"Instruction: {instruction}\n",)]
    if prompt_mode == "direct":
        evidence_block = _direct_evidence_block(item, task="nav")
        if evidence_block:
            content.append((evidence_block,))
    if target_entry is None:
        content.append(("No oracle object memory is available.\n",))
    else:
        if use_multiview:
            content.extend(_oracle_multiview_content(target_entry, cfg))
        else:
            content.append(("Oracle target-object memory:\n",))
            content.extend(_oracle_object_entry_content(target_entry, cfg))
    content.append(("Answer with 'yes' or 'unknown'. You may explain the reason after a new line.",))
    if verbose:
        logging.info("NavChat oracle-object-memory NAV prompt target=%s", None if target_entry is None else target_entry.get("object_id"))
        _log_prompt_preview(sys_prompt, content)
    response = call_openai_api(sys_prompt, content, cfg=cfg)
    if verbose:
        logging.info("NavChat oracle-object-memory NAV model response: %s", response)
    if response is None:
        return None, 0 if target_entry is None else 1, None
    first_line = response.strip().splitlines()[0].lower()
    pose_mode = str(_cfg_value(cfg, "oracle_navigation_pose_mode", "frame")).strip().lower()
    representative_position = None if target_entry is None else target_entry.get("representative_position")
    if target_entry is None:
        return None, 0 if target_entry is None else 1, response
    if not first_line.startswith("yes"):
        return None, 1, response
    selected_position = None
    if pose_mode == "gt":
        selected_position = target_position
    else:
        selected_position = representative_position
    if selected_position is None:
        return None, 1, response
    choice = RawFrameChoice(
        frame_idx=int(target_entry.get("representative_frame_idx") or 0),
        position=np.asarray(selected_position, dtype=float),
        image_id=str(target_entry.get("snapshot_id") or target_entry.get("object_id") or "oracle_target"),
    )
    return choice, 1, response
