"""Paper-demo video: Phase-1 traversal with time-aligned dialogue.

Improvements over the plain path_video.mp4:
- The camera HOLDS at each dialogue turn's anchor pose and shows the turns one at a
  time as bottom subtitles, so the viewer can see that utterances are time-aligned.
- At arrival-related turns (nav goal reached = last-sighting anchor by design), the
  commanded goal object is outlined from the semantic sensor and labeled, making it
  obvious WHAT the dialogue refers to even when the object is a few meters away.
- Right-side panel shows the accumulated transcript (speaker-colored).

Usage:
  python make_dialogue_demo_video.py \
    --episode_dir /path/to/benchmark/4ok3usBNeis_0_5g \
    --out demo_videos/4ok3usBNeis_0_5g_dialogue_demo.mp4
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import visualize_memory_episode as vme  # noqa: E402

DEFAULT_HM3D_VAL = "/path/to/navchat_data/data/scene_datasets/hm3d_v0.2/val"
DEFAULT_SCENE_CFG = (
    "/path/to/navchat_data/data/scene_datasets/hm3d_v0.2/val/"
    "hm3d_annotated_val_basis.scene_dataset_config.json"
)

ARRIVAL_TURN_TYPES = {"robot_arrival", "user_robot_arrival_reply", "post_arrival_comment"}


def _quat_from_xyzw(rot):
    import quaternion  # numpy-quaternion, habitat dependency

    x, y, z, w = [float(v) for v in rot]
    return quaternion.quaternion(w, x, y, z)


def _put_text_pil(img_bgr, lines, org_xy, font_size, colors, bold=False):
    """Draw text lines with PIL (better fonts); returns BGR image."""
    from PIL import Image, ImageDraw, ImageFont

    font_path = vme._find_dialogue_font_path(bold=bold)
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    x, y = org_xy
    for line, color in zip(lines, colors):
        draw.text((x, y), line, fill=tuple(int(c) for c in color), font=font,
                  stroke_width=2, stroke_fill=(0, 0, 0))
        y += int(font_size * 1.35)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _wrap(text, max_chars):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > max_chars and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def _draw_subtitle(frame, turn, goal_label=None):
    """Bottom subtitle strip with speaker-colored current utterance."""
    h, w = frame.shape[:2]
    strip_h = 96
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - strip_h), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)
    speaker = str(turn.get("speaker") or "?")
    rgb = vme._speaker_to_color(speaker)  # returns BGR or RGB tuple; used consistently below
    text_lines = _wrap(str(turn.get("text") or ""), max_chars=int(w / 13))[:2]
    lines = [f"{speaker}:"] + text_lines
    colors = [rgb] + [(255, 255, 255)] * len(text_lines)
    frame = _put_text_pil(frame, lines, (16, h - strip_h + 8), 24, colors, bold=True)
    if goal_label:
        frame = _put_text_pil(frame, [goal_label], (16, 12), 22, [(80, 220, 255)], bold=True)
    return frame


def _outline_goal(frame_bgr, semantic_obs, semantic_id, label):
    """Outline the goal object using the semantic sensor mask; returns (frame, visible)."""
    mask = (np.asarray(semantic_obs) == int(semantic_id)).astype(np.uint8)
    if mask.sum() < 30:
        return frame_bgr, False
    mask = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tint = frame_bgr.copy()
    tint[mask > 0] = (0.45 * np.array([60, 220, 255]) + 0.55 * tint[mask > 0]).astype(np.uint8)
    cv2.drawContours(tint, contours, -1, (60, 220, 255), 3)
    ys, xs = np.nonzero(mask)
    cx, cy = int(xs.mean()), max(24, int(ys.min()) - 10)
    tint = _put_text_pil(tint, [label], (max(4, cx - 60), cy - 20), 22, [(60, 220, 255)], bold=True)
    return tint, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hm3d_root", default=DEFAULT_HM3D_VAL)
    ap.add_argument("--scene_dataset_config", default=DEFAULT_SCENE_CFG)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--panel_width", type=int, default=560)
    ap.add_argument("--upscale", type=float, default=1.5, help="RGB view upscale factor")
    ap.add_argument("--min_hold_s", type=float, default=1.1)
    ap.add_argument("--max_hold_s", type=float, default=2.6)
    ap.add_argument("--per_char_s", type=float, default=0.022)
    ap.add_argument("--walk_stride", type=int, default=2,
                    help="emit every Nth walking frame (larger = faster traversal)")
    ap.add_argument("--skip_turn_types", default="",
                    help="comma-separated turn_types to omit from holds/subtitles "
                         "(e.g. robot_ack,user_robot_ack_reply); they still appear in the panel")
    ap.add_argument("--phase2_spec_id", default="",
                    help="navigation_instructions spec_id to append as a Phase-2 "
                         "instruction-following segment after the Phase-1 traversal")
    ap.add_argument("--phase2_title_s", type=float, default=3.0)
    ap.add_argument("--phase2_arrive_s", type=float, default=3.0)
    args = ap.parse_args()
    skip_types = {s.strip() for s in args.skip_turn_types.split(",") if s.strip()}

    ep_dir = Path(args.episode_dir)
    ep_info = json.loads((ep_dir / "episode_info.json").read_text())
    dialogue = vme.load_dialogue_data(ep_dir)
    if not dialogue or not dialogue.get("turns"):
        raise SystemExit("no dialogue_metadata.json turns found")
    turns = [t for t in dialogue["turns"] if isinstance(t, dict) and (t.get("text") or "").strip()]

    goals = {f"phase1_{i}": g for i, g in enumerate(ep_info.get("phase1_goals") or [])}
    n_goals = len(goals)

    # Group turns by anchor pose (keyframe index space).
    turns_by_pose = defaultdict(list)
    for t in turns:
        idx = vme._dialogue_turn_frame_idx(t)
        if idx is not None:
            turns_by_pose[int(idx)].append(t)

    scene_files = vme.find_scene_files(ep_info["scene_id"], Path(args.hm3d_root))
    if not scene_files:
        raise SystemExit(f"scene files not found for {ep_info['scene_id']}")
    scene_glb, semantic_txt, scene_id_in_dataset = scene_files

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "observable_objects_along_path", SCRIPT_DIR / "observable_objects_along_path.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sim = mod.create_sim_with_semantic(
        str(scene_glb),
        scene_dataset_config_file=str(args.scene_dataset_config),
        scene_id_in_dataset=scene_id_in_dataset,
    )
    agent = sim.get_agent(0)

    keyframes = ep_info.get("path_poses") or []
    smooth = vme.expand_keyframe_poses_low_level(keyframes, sim.pathfinder)
    print(f"{len(keyframes)} keyframes -> {len(smooth)} smooth poses; "
          f"{sum(len(v) for v in turns_by_pose.values())} anchored turns")

    def _edge_black(rgb_arr, edge_ratio=0.5, thresh=15.0):
        h = rgb_arr.shape[0]
        eh = max(1, int(h * edge_ratio))
        return (float(rgb_arr[:eh].mean()) < thresh
                or float(rgb_arr[-eh:].mean()) < thresh)

    def render(pose):
        pos = np.asarray(pose["position"], dtype=np.float32)
        try:
            pos = np.asarray(sim.pathfinder.snap_point(pos), dtype=np.float32)
        except Exception:
            pass
        rot = list(pose["rotation"])
        if len(rot) != 4:
            rot = [0.0, 0.0, 0.0, 1.0]

        def _obs_at(p):
            import habitat_sim

            agent.set_state(habitat_sim.AgentState(position=p, rotation=rot))
            return sim.get_sensor_observations()

        obs = _obs_at(pos)
        raw = np.asarray(obs["rgb"])[..., :3]
        if _edge_black(raw):
            # camera clipped into geometry — nudge sideways, then pull back along heading
            x, y, z, w = [float(v) for v in rot]
            fwd = np.asarray([2 * (x * z + w * y), 0.0, 1 - 2 * (x * x + y * y)],
                             dtype=np.float32)  # local -Z in world, projected to XZ
            candidates = [[0.03, 0, 0], [-0.03, 0, 0], [0, 0, 0.03], [0, 0, -0.03]]
            candidates += [list(fwd * d) for d in (0.3, 0.6, 1.0)]  # step back from wall
            for nudge in candidates:
                try:
                    p2 = np.asarray(sim.pathfinder.snap_point(pos + np.asarray(nudge, dtype=np.float32)),
                                    dtype=np.float32)
                except Exception:
                    continue
                obs2 = _obs_at(p2)
                raw2 = np.asarray(obs2["rgb"])[..., :3]
                if not _edge_black(raw2):
                    obs, raw = obs2, raw2
                    break
        ok = not _edge_black(raw)
        rgb = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
        if args.upscale != 1.0:
            rgb = cv2.resize(rgb, None, fx=args.upscale, fy=args.upscale,
                             interpolation=cv2.INTER_LINEAR)
        return rgb, obs.get("semantic"), ok

    def compose(rgb, accumulated):
        h = rgb.shape[0]
        panel = vme._make_dialogue_panel_image(
            h, rgb.shape[1], accumulated, scale=0.55, dy=20, panel_width=args.panel_width)
        panel = np.asarray(panel)[:h, :, :3].astype(np.uint8)
        if panel.shape[0] < h:
            panel = np.pad(panel, ((0, h - panel.shape[0]), (0, 0), (0, 0)))
        return np.concatenate([rgb, panel], axis=1)

    frames_out = []
    track = []  # per-frame agent (x, z) for live map sync; None = hide dot
    accumulated = []
    goal_seen_count = 0
    cur_goal_label = None
    last_good = None
    for pose_i, pose in enumerate(smooth):
        kf_idx = int(pose.get("_path_pose_idx", pose_i))
        rgb, sem, ok = render(pose)
        if ok:
            last_good = (rgb, sem)
        elif last_good is not None:
            rgb, sem = last_good  # broken viewpoint — hold the previous clean frame

        new_turns = []
        if pose_i == 0 or kf_idx != int(smooth[pose_i - 1].get("_path_pose_idx", pose_i - 1)):
            lo = 0 if pose_i == 0 else int(smooth[pose_i - 1].get("_path_pose_idx", 0)) + 1
            for k in range(lo, kf_idx + 1):
                new_turns.extend(turns_by_pose.get(k, []))

        if not new_turns:
            if pose_i % max(1, args.walk_stride) != 0:
                continue
            walk = rgb
            if cur_goal_label:
                walk = _put_text_pil(walk, [cur_goal_label], (16, 12), 22,
                                     [(80, 220, 255)], bold=True)
            frames_out.append(compose(walk, accumulated))
            track.append([float(pose["position"][0]), float(pose["position"][2])])
            continue

        for t in new_turns:
            accumulated.append(t)
            if t.get("turn_type") in skip_types:
                continue
            if t.get("turn_type") == "nav_instruct" and t.get("goal_id") in goals:
                goal_seen_count += 1
                cat = str(goals[t["goal_id"]].get("object_id", "")).rsplit("_", 1)[0]
                cur_goal_label = f"Goal {goal_seen_count}/{n_goals}: {cat}"
            frame_t = rgb
            if t.get("turn_type") in ARRIVAL_TURN_TYPES and t.get("goal_id") in goals:
                g = goals[t["goal_id"]]
                label = str(g.get("object_id", "goal")).rsplit("_", 1)[0] + " (goal)"
                frame_t, _ = _outline_goal(rgb, sem, g.get("semantic_id"), label)
            frame_t = _draw_subtitle(frame_t, t, cur_goal_label)
            hold = np.clip(args.min_hold_s + args.per_char_s * len(str(t.get("text") or "")),
                           args.min_hold_s, args.max_hold_s)
            n_hold = max(1, int(hold * args.fps))
            frames_out.extend([compose(frame_t, accumulated)] * n_hold)
            track.extend([[float(pose["position"][0]), float(pose["position"][2])]] * n_hold)

    if args.phase2_spec_id:
        import habitat_sim

        nav_items = json.loads((ep_dir / "navigation_instructions.json").read_text())
        nav_items = nav_items.get("instructions") or nav_items.get("navigation") or nav_items
        item = next((n for n in nav_items if n.get("spec_id") == args.phase2_spec_id), None)
        if item is None:
            raise SystemExit(f"phase2 spec_id not found: {args.phase2_spec_id}")
        instr = str(item.get("instruction_en") or "")
        target = np.asarray(item["target_metadata"]["position_3d"], dtype=np.float32)
        sem_id = None
        for o in ep_info.get("observed_list") or []:
            if str(o.get("object_id")) == str(item.get("object_id")):
                sem_id = o.get("semantic_id")
                break
        if sem_id is None:
            try:
                sem_id = int(str(item.get("object_id")).rsplit("_", 1)[1])
            except (ValueError, IndexError):
                pass
        target_label = str(item.get("object_id", "target")).rsplit("_", 1)[0] + " (target)"

        # Title card
        card = np.zeros_like(frames_out[-1])
        lines = ["Phase 2 - Navigation", ""] + _wrap(f'"{instr}"', 58)
        colors = [(80, 220, 255), (255, 255, 255)] + [(255, 255, 255)] * (len(lines) - 2)
        card = _put_text_pil(card, lines, (60, card.shape[0] // 3), 30, colors, bold=True)
        n_card = max(1, int(args.phase2_title_s * args.fps))
        frames_out.extend([card] * n_card)
        track.extend([None] * n_card)

        # Shortest path from the Phase-1 endpoint to the target
        start = np.asarray(smooth[-1]["position"], dtype=np.float32)
        sp = habitat_sim.ShortestPath()
        sp.requested_start = sim.pathfinder.snap_point(start)
        sp.requested_end = sim.pathfinder.snap_point(target)
        if not sim.pathfinder.find_path(sp) or not sp.points:
            raise SystemExit("phase2: pathfinder found no path to the target")
        corners = [np.asarray(p, dtype=np.float32) for p in sp.points]

        def _yaw_pose(pos, dvec):
            yaw = math.atan2(-float(dvec[0]), -float(dvec[2]))
            return {"position": [float(v) for v in pos],
                    "rotation": [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]}

        kf2 = []
        for i, c in enumerate(corners):
            nxt = corners[min(i + 1, len(corners) - 1)]
            dvec = nxt - c
            if float(np.linalg.norm(dvec[[0, 2]])) < 1e-6:
                dvec = c - corners[i - 1] if i > 0 else np.asarray([0, 0, -1.0])
            kf2.append(_yaw_pose(c, dvec))
        kf2.append(_yaw_pose(corners[-1], target - corners[-1]))  # face the target on arrival
        smooth2 = vme.expand_keyframe_poses_low_level(kf2, sim.pathfinder)

        instr_turn = {"speaker": "instruction", "text": instr}
        for pose in smooth2:
            rgb, sem, ok = render(pose)
            if ok:
                last_good = (rgb, sem)
            elif last_good is not None:
                rgb, sem = last_good
            f = _draw_subtitle(rgb, instr_turn, "Phase 2: navigating")
            frames_out.append(compose(f, accumulated))
            track.append([float(pose["position"][0]), float(pose["position"][2])])

        # Arrival hold: highlight the target
        rgb, sem, ok = render(smooth2[-1])
        if not ok and last_good is not None:
            rgb, sem = last_good
        if sem_id is not None and sem is not None:
            rgb, _ = _outline_goal(rgb, sem, sem_id, target_label)
        f = _draw_subtitle(rgb, {"speaker": "agent", "text": "Target reached."},
                           "Phase 2: navigating")
        n_arr = max(1, int(args.phase2_arrive_s * args.fps))
        frames_out.extend([compose(f, accumulated)] * n_arr)
        track.extend([[float(smooth2[-1]["position"][0]), float(smooth2[-1]["position"][2])]] * n_arr)

    sim.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_out[0].shape[:2]
    w -= w % 2
    h -= h % 2
    tmp = Path(tempfile.mkstemp(suffix=".mp4")[1])
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames_out:
        vw.write(np.ascontiguousarray(f[:h, :w]))
    vw.release()

    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out_path)],
                       check=True)
        tmp.unlink()
    else:
        shutil.move(str(tmp), str(out_path))
    track_path = out_path.with_suffix(".track.json")
    track_path.write_text(json.dumps({"fps": args.fps, "positions": track[:len(frames_out)]}))
    dur = len(frames_out) / args.fps
    print(f"saved {out_path} ({len(frames_out)} frames, {dur:.1f}s @ {args.fps}fps) + {track_path.name}")


if __name__ == "__main__":
    main()
