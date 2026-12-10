import logging
from typing import Tuple, Optional, Union, Dict, Any
import random
import numpy as np

from src.eval_utils_gpt_goatbench import explore_step
from src.utils import resize_image
from src.tsdf_planner import TSDFPlanner, SnapShot, Frontier
from src.scene_goatbench import Scene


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


def _build_navigation_step_dict(
    subtask_metadata: dict,
    scene: Scene,
    tsdf_planner: TSDFPlanner,
    rgb_egocentric_views: list,
    cfg,
    *,
    include_frontiers: bool,
) -> Dict[str, Any]:
    step_dict: Dict[str, Any] = {}

    object_id_to_name = {
        obj_id: obj["class_name"] for obj_id, obj in scene.objects.items()
    }
    step_dict["obj_map"] = object_id_to_name

    step_dict["snapshot_objects"] = {}
    step_dict["snapshot_imgs"] = {}
    step_dict["use_full_obj_list"] = cfg.use_full_obj_list
    for rgb_id, snapshot in scene.snapshots.items():
        resized_rgb = resize_image(
            scene.all_observations[rgb_id], cfg.prompt_h, cfg.prompt_w
        )

        step_dict["snapshot_objects"][rgb_id] = snapshot.cluster
        step_dict["snapshot_imgs"][rgb_id] = {
            "full_img": resized_rgb,
            "object_crop": [],
        }

        # crop the snapshot to contain only the objects in the snapshot
        if cfg.use_full_obj_list:
            selected_bbox_idx = [
                idx
                for idx in range(len(snapshot.visual_prompt))
                if snapshot.visual_prompt[idx].data["obj_id"][0]
                in snapshot.full_obj_list.keys()
            ]
        else:
            selected_bbox_idx = [
                idx
                for idx in range(len(snapshot.visual_prompt))
                if snapshot.visual_prompt[idx].data["obj_id"][0] in snapshot.cluster
            ]
        if not selected_bbox_idx:
            continue

        selected_bbox = snapshot.visual_prompt[selected_bbox_idx].xyxy.copy()
        selected_obj_ids = [
            snapshot.visual_prompt[idx].data["obj_id"][0] for idx in selected_bbox_idx
        ]

        # scale the bbox
        H, W = scene.all_observations[rgb_id].shape[:2]
        scale_h, scale_w = cfg.prompt_h / H, cfg.prompt_w / W
        selected_bbox[:, 0] *= scale_w
        selected_bbox[:, 2] *= scale_w
        selected_bbox[:, 1] *= scale_h
        selected_bbox[:, 3] *= scale_h
        # get the image crop for each object
        for obj_id, bbox in zip(selected_obj_ids, selected_bbox):
            x1, y1, x2, y2 = _safe_prompt_bbox(bbox, cfg.prompt_w, cfg.prompt_h)
            if x2 <= x1 or y2 <= y1:
                logging.warning(
                    "Skipping empty object crop for obj_id=%s in snapshot=%s bbox=%s",
                    obj_id,
                    rgb_id,
                    [x1, y1, x2, y2],
                )
                continue
            step_dict["snapshot_imgs"][rgb_id]["object_crop"].append(
                {
                    "obj_class": object_id_to_name[obj_id],
                    "obj_id": obj_id,
                    "crop": resized_rgb[y1:y2, x1:x2],
                }
            )

    step_dict["frontier_imgs"] = (
        [frontier.feature for frontier in tsdf_planner.frontiers]
        if include_frontiers
        else []
    )

    if cfg.egocentric_views:
        step_dict["egocentric_views"] = rgb_egocentric_views
        step_dict["use_egocentric_views"] = True

    step_dict["question"] = subtask_metadata["question"]
    step_dict["task_type"] = subtask_metadata["task_type"]
    step_dict["class"] = subtask_metadata["class"]
    step_dict["image"] = subtask_metadata["image"]
    if subtask_metadata.get("image_goal_b64"):
        step_dict["image_goal_b64"] = subtask_metadata["image_goal_b64"]
    step_dict["snapshot_dialogue_links"] = getattr(scene, "_snapshot_dialogue_links", None)
    return step_dict


def _parse_snapshot_choice(
    outputs: str,
    scene: Scene,
    step_dict: Dict[str, Any],
    snapshot_id_mapping,
    snapshot_crop_mapping,
):
    try:
        target_type, target_index = outputs.split(",")[0].strip().split(" ")
        logging.info(f"Prediction: {target_type}, {target_index}")
    except Exception:
        logging.info("Wrong output format, failed!")
        return None

    if target_type != "snapshot":
        logging.info(f"Wrong target type for snapshot-only path: {target_type}, failed!")
        return None

    if int(target_index) < 0 or int(target_index) >= len(snapshot_id_mapping):
        logging.info(
            f"Target index can not match real objects: {target_index}, failed!"
        )
        return None
    target_index = snapshot_id_mapping[int(target_index)]
    logging.info(f"The index of target snapshot {target_index}")

    if target_index < 0 or target_index >= len(scene.snapshots):
        logging.info(
            f"Predicted snapshot target index out of range: {target_index}, failed!"
        )
        return None

    pred_target_snapshot = list(scene.snapshots.values())[target_index]
    pred_target_snapshot_id = list(scene.snapshots.keys())[target_index]
    logging.info(f"Next choice: Snapshot of {pred_target_snapshot.image}")

    try:
        object_choice, object_choice_id = outputs.split(",")[1].strip().split(" ")
    except Exception:
        logging.info("Missing object choice, failed!")
        return None
    if object_choice != "object":
        logging.info(f"Invalid object choice: {object_choice}, failed!")
        return None
    object_choice_id = int(object_choice_id)
    if object_choice_id < 0 or object_choice_id >= len(
        snapshot_crop_mapping[pred_target_snapshot_id]
    ):
        logging.info(f"Object choice out of range: {object_choice_id}, failed!")
        return None
    object_choice_id = snapshot_crop_mapping[pred_target_snapshot_id][object_choice_id]
    pred_target_obj_id = step_dict["snapshot_imgs"][pred_target_snapshot_id]["object_crop"][
        object_choice_id
    ]["obj_id"]
    logging.info(
        f"Next choice Object: {pred_target_obj_id}, {scene.objects[pred_target_obj_id]['class_name']}"
    )

    return SnapShot(
        image=pred_target_snapshot.image,
        color=(random.random(), random.random(), random.random()),
        obs_point=np.empty(3),
        full_obj_list={pred_target_obj_id: scene.objects[pred_target_obj_id]["conf"]},
        cluster=[pred_target_obj_id],
    )


def query_vlm_for_response(
    subtask_metadata: dict,
    scene: Scene,
    tsdf_planner: TSDFPlanner,
    rgb_egocentric_views: list,
    cfg,
    verbose: bool = False,
) -> Optional[Tuple[Union[SnapShot, Frontier], int]]:
    step_dict = _build_navigation_step_dict(
        subtask_metadata,
        scene,
        tsdf_planner,
        rgb_egocentric_views,
        cfg,
        include_frontiers=True,
    )

    (
        outputs,
        snapshot_id_mapping,
        snapshot_crop_mapping,
        reason,
        n_filtered_snapshots,
    ) = explore_step(step_dict, cfg, verbose=verbose)
    if outputs is None:
        logging.error(f"explore_step failed and returned None")
        return None
    logging.info(f"Response: [{outputs}]\nReason: [{reason}]")

    try:
        target_type, target_index = outputs.split(",")[0].strip().split(" ")
        logging.info(f"Prediction: {target_type}, {target_index}")
    except Exception:
        logging.info(f"Wrong output format, failed!")
        return None

    if target_type not in ["snapshot", "frontier"]:
        logging.info(f"Wrong target type: {target_type}, failed!")
        return None

    if target_type == "snapshot":
        max_point_choice = _parse_snapshot_choice(
            outputs,
            scene,
            step_dict,
            snapshot_id_mapping,
            snapshot_crop_mapping,
        )
        if max_point_choice is None:
            return None
        return max_point_choice, n_filtered_snapshots
    else:  # target_type == "frontier"
        target_index = int(target_index)
        if target_index < 0 or target_index >= len(tsdf_planner.frontiers):
            logging.info(
                f"Predicted frontier target index out of range: {target_index}, failed!"
            )
            return None
        target_point = tsdf_planner.frontiers[target_index].position
        logging.info(f"Next choice: Frontier at {target_point}")
        pred_target_frontier = tsdf_planner.frontiers[target_index]

        return pred_target_frontier, n_filtered_snapshots


def query_vlm_for_response_snapshot_only(
    subtask_metadata: dict,
    scene: Scene,
    tsdf_planner: TSDFPlanner,
    rgb_egocentric_views: list,
    cfg,
    verbose: bool = False,
) -> Optional[Tuple[SnapShot, int]]:
    step_dict = _build_navigation_step_dict(
        subtask_metadata,
        scene,
        tsdf_planner,
        rgb_egocentric_views,
        cfg,
        include_frontiers=False,
    )
    if not step_dict["snapshot_imgs"]:
        logging.info("Snapshot-only path: no snapshot candidates before VLM call")
        return None

    (
        outputs,
        snapshot_id_mapping,
        snapshot_crop_mapping,
        reason,
        n_filtered_snapshots,
    ) = explore_step(step_dict, cfg, verbose=verbose, frontier_enabled=False)
    if outputs is None:
        logging.error("explore_step snapshot-only failed and returned None")
        return None
    logging.info(f"Snapshot-only response: [{outputs}]\nReason: [{reason}]")

    max_point_choice = _parse_snapshot_choice(
        outputs,
        scene,
        step_dict,
        snapshot_id_mapping,
        snapshot_crop_mapping,
    )
    if max_point_choice is None:
        return None
    return max_point_choice, n_filtered_snapshots
