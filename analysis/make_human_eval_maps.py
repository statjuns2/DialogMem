"""Render clean top-down maps (navmesh + Phase-1 path trace, NO goal markers)
for the human-eval plan episodes. Also writes map_meta.json with the pixel
transform so the server can draw a live agent dot during navigation.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOALS = ROOT / "dialogmem" / "generation"
sys.path.insert(0, str(GOALS))

import visualize_memory_episode as vme  # noqa: E402

MPP = 0.05  # meters per pixel


def main():
    import cv2
    import importlib.util
    spec = importlib.util.spec_from_file_location("oop", GOALS / "observable_objects_along_path.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    plan = json.loads((ROOT / "human_eval/task_study/plan.json").read_text())
    bench = Path(plan["benchmark_dir"])
    out_dir = ROOT / "human_eval/task_study/maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    hm3d = Path("/path/to/scene_datasets/hm3d_v0.2/val")
    meta = {}
    for ep in list(plan.get("episode_tasks") or {e["episode"]: None for e in plan.get("episodes", [])}):
        info = json.loads((bench / ep / "episode_info.json").read_text())
        sf = vme.find_scene_files(info["scene_id"], hm3d)
        sim = mod.create_sim_with_semantic(
            str(sf[0]),
            scene_dataset_config_file=str(hm3d / "hm3d_annotated_val_basis.scene_dataset_config.json"),
            scene_id_in_dataset=sf[2])
        pf = sim.pathfinder
        poses = info["path_poses"]
        height = float(np.mean([p["position"][1] for p in poses]))
        td = pf.get_topdown_view(MPP, height)  # [z_rows, x_cols] bool
        lower, _upper = pf.get_bounds()
        img = np.full((*td.shape, 3), 40, dtype=np.uint8)
        img[td] = (235, 235, 235)

        def to_px(x, z):
            return int((x - lower[0]) / MPP), int((z - lower[2]) / MPP)

        pts = [to_px(p["position"][0], p["position"][2]) for p in poses]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (200, 120, 30), 2)
        cv2.circle(img, pts[0], 5, (60, 180, 60), -1)   # start
        cv2.circle(img, pts[-1], 5, (50, 50, 220), -1)  # phase-1 end (nav start)
        cv2.imwrite(str(out_dir / f"{ep}.png"), img)
        meta[ep] = {"lower_x": float(lower[0]), "lower_z": float(lower[2]),
                    "mpp": MPP, "w": int(td.shape[1]), "h": int(td.shape[0])}
        sim.close()
        print(f"{ep}: {td.shape[1]}x{td.shape[0]}")
    (out_dir / "map_meta.json").write_text(json.dumps(meta, indent=1))
    print("done ->", out_dir)


if __name__ == "__main__":
    main()
