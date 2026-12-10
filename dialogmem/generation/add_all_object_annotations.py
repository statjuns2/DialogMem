"""
Add final.json annotations for all objects in each scene.

For each scene dir under goals/, objects in objects.json that are not yet
in final.json get a new annotation entry (base, same_goal, explain, type, etc.).
Existing final.json entries are left unchanged. Same-category objects are
linked via same_goal (e.g. chair_0|chair_1|chair_2).
"""

import json
from pathlib import Path
from collections import defaultdict

GOALS_ROOT = Path(__file__).resolve().parent
SKIP_NAMES = {"goat_to_navchat_goals.py", "add_all_object_annotations.py", "inspect_goals.ipynb", "objects_by_scene.pkl"}


def _object_type_from_mass(mass: float) -> str:
    if mass < 80:
        return "small"
    if mass >= 200:
        return "big"
    return "ambiguous"


def _category_from_object_id(object_id: str) -> str:
    """e.g. 'chair_3' -> 'chair', 'kitchen shelf_0' -> 'kitchen shelf'."""
    if "_" in object_id:
        return object_id.rsplit("_", 1)[0]
    return object_id


def _explain_from_name(category: str) -> str:
    """Short generic description for explain field."""
    return f"a {category.replace('_', ' ')}"


def build_same_goal_by_object(objects: dict) -> dict:
    """For each object_id, get pipe-separated same_goal string (all same category)."""
    category_to_ids = defaultdict(list)
    for oid in objects.keys():
        cat = _category_from_object_id(oid)
        category_to_ids[cat].append(oid)
    # sort for deterministic output
    for cat in category_to_ids:
        category_to_ids[cat].sort(key=lambda x: (x.split("_")[-1], x))
    return {oid: "|".join(category_to_ids[_category_from_object_id(oid)]) for oid in objects}


def make_final_entry(obj: dict, same_goal_str: str) -> dict:
    center = obj["center"]
    mass = float(obj.get("mass", 100))
    base = json.dumps({"center": center, "mass": mass})
    category = _category_from_object_id(obj.get("name", "object") + "_0")
    if "name" in obj:
        category = _category_from_object_id(
            next(k for k in [f"{obj['name']}_0", obj.get("name", "object")] if k)
        )
    # We don't have object_id here when building from objects.json; category from name
    return {
        "base": base,
        "nearby_obj": "",
        "object_desc": "",
        "attr": None,
        "room_id": "unknown_1",
        "explain": _explain_from_name(obj.get("name", "object")),
        "type": _object_type_from_mass(mass),
        "same_goal": same_goal_str,
    }


def extend_final_for_scene(scene_dir: Path, dry_run: bool = False) -> int:
    """
    Add final.json entries for every object in objects.json that is missing.
    Returns number of new entries added.
    """
    final_path = scene_dir / "final.json"
    objects_path = scene_dir / "objects.json"
    if not objects_path.exists():
        return 0
    if not final_path.exists():
        return 0

    final_data = json.loads(final_path.read_text(encoding="utf-8"))
    objects_data = json.loads(objects_path.read_text(encoding="utf-8"))

    existing = {k for k in final_data if k != "room_info"}
    same_goal_map = build_same_goal_by_object(objects_data)
    added = 0

    for object_id, obj in objects_data.items():
        if object_id in existing:
            continue
        same_goal_str = same_goal_map.get(object_id, object_id)
        entry = make_final_entry(obj, same_goal_str)
        final_data[object_id] = entry
        added += 1

    if added and not dry_run:
        # Keep room_info first, then sort rest by key
        out = {"room_info": final_data.get("room_info", {})}
        for k in sorted(final_data.keys()):
            if k != "room_info":
                out[k] = final_data[k]
        final_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return added


def main():
    import argparse
    p = argparse.ArgumentParser(description="Add final.json annotations for all objects in objects.json")
    p.add_argument("--dry-run", action="store_true", help="Only print what would be added")
    p.add_argument("--scene", type=str, default=None, help="Only process this scene dir (e.g. cvZr5TUy5C5)")
    args = p.parse_args()

    if args.scene:
        scene_dirs = [GOALS_ROOT / args.scene]
        if not scene_dirs[0].is_dir():
            print(f"Not a directory: {scene_dirs[0]}")
            return
    else:
        scene_dirs = [d for d in GOALS_ROOT.iterdir() if d.is_dir() and d.name not in SKIP_NAMES]

    total = 0
    for scene_dir in sorted(scene_dirs):
        n = extend_final_for_scene(scene_dir, dry_run=args.dry_run)
        if n:
            print(f"{scene_dir.name}: +{n} object annotations")
            total += n
    if total:
        print(f"Total: {total} new entries" + (" (dry-run, no files written)" if args.dry_run else ""))
    else:
        print("No new entries (all objects already in final.json or no scene dirs).")


if __name__ == "__main__":
    main()
