"""
Convert GOAT val_seen / val_unseen episodes to navchat goals format.
- One directory per episode: {scene_id}_{episode_id}/
- Each dir contains: final.json, objects.json, episode_info.json
- Navchat can load goals from these dirs (scene_id for map = from episode_info.json).
- Only goals with lang_desc are used; explain field is set from lang_desc.
"""

import gzip
import json
from pathlib import Path
from collections import defaultdict

# Paths
GOAT_V1 = Path("/path/to/workspace/goat-bench/data/datasets/goat_bench/v1")
OUT_GOALS = Path("/path/to/benchmark_construction/goat_episodes")

# Navchat map: 600 grid, cell_size 0.05m. Origin at center.
# Same as map/occupancy.py, map/voxel.py: grd_z = 300 - world_z/cell_size (z flipped).
CELL_SIZE = 0.05
GRID_ORIGIN = 300


def load_goat_content(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def position_3d_to_2d_grid(position_3d):
    """Habitat 3D (x, y, z) [m] -> Navchat 2D top-down grid (grd_x, grd_z).
    Matches navchat map build: grd_x = x/cell_size+300, grd_z = 300 - z/cell_size."""
    x, y, z = position_3d[0], position_3d[1], position_3d[2]
    gx = int(round(x / CELL_SIZE + GRID_ORIGIN))
    gz = int(round(GRID_ORIGIN - z / CELL_SIZE))  # z flipped to match navchat map
    return [gx, gz]


def build_object_id_maps(goals_dict, only_with_lang_desc=True):
    """From GOAT goals dict build: object_id -> position, object_id -> lang_desc, category_key -> list of object_ids.
    If only_with_lang_desc=True, only include instances that have lang_desc."""
    obj_to_pos = {}
    obj_to_lang_desc = {}
    category_to_object_ids = {}
    for key, instances in goals_dict.items():
        if not isinstance(instances, list):
            continue
        for inst in instances:
            oid = inst.get("object_id")
            if not oid:
                continue
            if only_with_lang_desc and not inst.get("lang_desc"):
                continue
            pos = inst.get("position", [0, 0, 0])
            obj_to_pos[oid] = pos
            obj_to_lang_desc[oid] = inst.get("lang_desc", "")
            category_to_object_ids.setdefault(key, []).append(oid)
    return obj_to_pos, obj_to_lang_desc, category_to_object_ids


def task_to_object_ids(task, category_key_to_object_ids, scene_id):
    """
    Resolve one GOAT task to a set of object_ids (same_goal set).
    task: [category, task_type, goal_id_or_none] or [cat, type, goal_id, image_index]
    """
    category = task[0]
    task_type = task[1]
    goal_id = task[2] if len(task) > 2 else None
    # GOAT keys are e.g. "TEEsavR23oF.basis.glb_wardrobe" or "TEEsavR23oF.basis.glb_plush toy"
    category_key = f"{scene_id}.basis.glb_{category}"

    if task_type == "object":
        oids = category_key_to_object_ids.get(category_key, [])
        return set(oids) if oids else set()
    if task_type in ("image", "description"):
        if goal_id and isinstance(goal_id, str):
            return {goal_id}
    return set()


def episode_goals(episode, category_key_to_object_ids, scene_id):
    """
    For one episode return: (list of (object_id, same_goal_tuple)), and set of all object_ids.

    In navchat, different position = different object: each object_id is its own goal.
    same_goal is always (object_id,) only — we do not group by category (no chair_0|chair_1).
    """
    task_to_oids = []
    for task in episode.get("tasks", []):
        oids = task_to_object_ids(task, category_key_to_object_ids, scene_id)
        if oids:
            task_to_oids.append(oids)
    all_oids = set()
    for oid_set in task_to_oids:
        all_oids.update(oid_set)
    # Each object_id is its own goal: same_goal = (object_id,) only
    return [(oid, (oid,)) for oid in all_oids], all_oids


def make_final_entry(center_2d, mass=100.0, same_goal_tuple=None, category_name="object", lang_desc=None):
    same_goal_str = "|".join(same_goal_tuple) if same_goal_tuple else (category_name + "_0")
    base = json.dumps({"center": center_2d, "mass": mass})
    explain = (lang_desc or "").strip() or f"GOAT goal: {category_name}"
    return {
        "base": base,
        "nearby_obj": "",
        "object_desc": lang_desc or "",
        "attr": None,
        "room_id": "unknown_1",
        "explain": explain,
        "type": "ambiguous",
        "same_goal": same_goal_str,
    }


def make_objects_entry(object_id, center_2d, mass=100.0):
    name = object_id.rsplit("_", 1)[0] if "_" in object_id else object_id
    # Minimal contour: single point (navchart accepts this)
    contour = [[center_2d]]
    return {
        "name": name,
        "center": center_2d,
        "mass": mass,
        "contour": contour,
    }


def convert_split(split: str):
    content_dir = GOAT_V1 / split / "content"
    if not content_dir.exists():
        print(f"[{split}] content dir not found: {content_dir}")
        return
    out_split = OUT_GOALS / split
    out_split.mkdir(parents=True, exist_ok=True)
    index = []
    for path in sorted(content_dir.glob("*.json.gz")):
        # e.g. TEEsavR23oF.json.gz -> scene_id = TEEsavR23oF
        scene_id_from_path = path.stem.replace(".json", "") if path.stem.endswith(".json") else path.stem
        data = load_goat_content(path)
        goals_dict = data.get("goals", {})
        episodes = data.get("episodes", [])
        if not episodes:
            continue
        # e.g. TEEsavR23oF.json.gz -> TEEsavR23oF (path.stem is "TEEsavR23oF.json" for .json.gz)
        scene_id_from_path = path.stem.replace(".json", "") if path.stem.endswith(".json") else path.stem
        obj_to_pos, obj_to_lang_desc, category_key_to_object_ids = build_object_id_maps(goals_dict)
        for ep in episodes:
            ep_id = ep.get("episode_id", 0)
            goal_list, all_oids = episode_goals(
                ep, category_key_to_object_ids, scene_id_from_path
            )
            if not all_oids:
                continue
            dir_name = f"{scene_id_from_path}_{ep_id}"
            ep_dir = out_split / dir_name
            ep_dir.mkdir(parents=True, exist_ok=True)
            room_info = {}
            final_entries = {"room_info": room_info}
            objects_entries = {}
            for object_id, same_goal_tuple in goal_list:
                pos_3d = obj_to_pos.get(object_id)
                if pos_3d is None:
                    continue
                center_2d = position_3d_to_2d_grid(pos_3d)
                name = object_id.rsplit("_", 1)[0] if "_" in object_id else "object"
                lang_desc = obj_to_lang_desc.get(object_id, "")
                final_entries[object_id] = make_final_entry(
                    center_2d,
                    same_goal_tuple=same_goal_tuple,
                    category_name=name,
                    lang_desc=lang_desc,
                )
                objects_entries[object_id] = make_objects_entry(object_id, center_2d)
            (ep_dir / "final.json").write_text(json.dumps(final_entries, indent=2), encoding="utf-8")
            (ep_dir / "objects.json").write_text(json.dumps(objects_entries, indent=2), encoding="utf-8")
            episode_info = {
                "scene_id": scene_id_from_path,
                "episode_id": ep_id,
                "goat_episode_id": ep.get("episode_id"),
                "start_position": ep.get("start_position"),
                "start_rotation": ep.get("start_rotation"),
                "scene_dataset_config": ep.get("scene_dataset_config"),
            }
            (ep_dir / "episode_info.json").write_text(
                json.dumps(episode_info, indent=2), encoding="utf-8"
            )
            index.append({"dir": dir_name, "scene_id": scene_id_from_path, "episode_id": ep_id})
    index_path = out_split / "index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[{split}] wrote {len(index)} episode dirs under {out_split}")


def main():
    OUT_GOALS.mkdir(parents=True, exist_ok=True)
    for split in ("val_seen", "val_unseen"):
        convert_split(split)
    print("Done. Goals under:", OUT_GOALS)


if __name__ == "__main__":
    main()
