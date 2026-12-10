"""Generates the Phase-1 time-aligned stream example figures (multiple versions).

Each version: frames (top) + dialogue bubbles (bottom), 4 panels. Text is verbatim from the benchmark.
Frames are re-rendered with Habitat at the waypoint poses (build settings: 480x640, hfov90, h=0.88).
Run: python tools/make_phase1_stream_figures.py in an environment with EGL rendering.
"""
import json
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

BENCH = "/path/to/benchmark"
OUT = "/path/to/project/results_analysis/phase1_stream_example"
FRAME_DIR = os.path.join(OUT, "frames")
os.makedirs(FRAME_DIR, exist_ok=True)

# speaker colors (colorblind-safe; reused across episodes)
C = {
    "Daniel": "#0072B2", "Evelyn": "#009E73", "Charlotte": "#D55E00",
    "Ava": "#CC79A7", "Robot": "#707070",
    "Harper": "#0072B2", "Amelia": "#009E73", "Samuel": "#D55E00", "Sora": "#CC79A7",
    "Liam": "#0072B2", "Yuna": "#D55E00",
    "James": "#D55E00", "Sophia": "#0072B2", "Ella": "#D55E00",
}

# each version: (episode, [(t, [(speaker, text), ...]), ...])  -- text is verbatim
FIGURES = {
    "v1": ("5cdEh9F2hJL_0_7g", [
        (0, [("Daniel", "Go to the towel."),
             ("Evelyn", "People in the house usually call the cabinet the owl cabinet.")]),
        (2, [("Charlotte", "That bed is my study nap spot, even if we're not near it right now.")]),
        (19, [("Evelyn", "I write letters every Saturday morning at the table.")]),
        (29, [("Robot", "Are we at the right place now?"),
              ("Daniel", "Yes, this is right.")]),
    ]),
    "v2": ("zt1RVoi7PcG_0_8g", [
        (0, [("Amelia", "Go to the tv near the speaker.")]),
        (25, [("Harper", "We call that Mom's photo stand, even though you can't see it from here.")]),
        (62, [("Harper", "Samuel owns the fridge."),
              ("Harper", "Actually, that's not right—I own the refrigerator.")]),
        (77, [("Robot", "Have I arrived at the right place?"),
              ("Amelia", "Yes, this is right.")]),
    ]),
    "v3": ("LT9Jq6dN3Ea_0_6g", [
        (0, [("Amelia", "Head to the drawer.")]),
        (14, [("Liam", "We usually call that my sports drawer.")]),
        (48, [("Amelia", "It used to be where Liam kept his sports gear, but now I use it for guest towels.")]),
        (90, [("Robot", "Have I reached the correct location?"),
              ("Amelia", "You're in the right place.")]),
    ]),
    "v4": ("4ok3usBNeis_0_6g", [
        (0, [("Evelyn", "Head to the plaid couch."),
             ("Robot", "Would you like me to look for a particular spot or side of the couch?"),
             ("Evelyn", "It's the plaid couch near the cabinet.")]),
        (7, [("Harper", "I call that the fluffy corner.")]),
        (18, [("James", "That freezer is what we call my big freezer.")]),
        (46, [("Evelyn", "This is my cozy spot for sharing family stories."),
              ("Evelyn", "The couch is mostly Harper's hangout these days, not mine anymore.")]),
    ]),
    "v5": ("h1zeeAwLh9Z_0_7g", [
        (0, [("Sophia", "Head to the countertop located on the cabinet."),
             ("Robot", "Which countertop do you mean?"),
             ("Sophia", "It's the white one.")]),
        (9, [("Ava", "That cabinet over there is known as Mom's mirror cabinet.")]),
        (19, [("Amelia", "Mason usually does laundry on Saturday mornings.")]),
        (20, [("Robot", "Have I arrived at the right location?"),
              ("Sophia", "This is where the family gathers in the morning.")]),
    ]),
    "v6": ("7MXmsvcQjpJ_0_6g", [
        (0, [("Amelia", "Head to the rack that's near the picture.")]),
        (14, [("Amelia", "Oh, that's the mirror Sebastian usually uses when he's working from home.")]),
        (21, [("Ella", "Lucas likes to call that rack the wooden rack, even though you can't see it from here.")]),
        (81, [("Robot", "Have we arrived at the right place?"),
              ("Amelia", "We only really use this rack when visitors come over.")]),
    ]),
}

WRAP = 30
FS_TXT = 8.0
FS_SPK = 8.0
FS_T = 9.0


def render_frames():
    """Render the required (episode, pose) frames with Habitat (only missing ones)."""
    need = {}
    for _, (ep, panels) in FIGURES.items():
        for t, _ in panels:
            path = os.path.join(FRAME_DIR, f"{ep}_wp{t:03d}.png")
            if not os.path.exists(path):
                need.setdefault(ep, []).append(t)
    if not need:
        print("frames all cached")
        return
    import habitat_sim
    from habitat_sim.utils.common import quat_from_coeffs
    from PIL import Image

    for ep, poses in need.items():
        ei = json.load(open(os.path.join(BENCH, ep, "episode_info.json")))
        dataset_cfg = ei["scene_dataset_config"]  # adjust if your dataset root differs from the stored path
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.enable_physics = False
        sim_cfg.scene_dataset_config_file = dataset_cfg
        sim_cfg.scene_id = ei["scene_id"]
        sim_cfg.gpu_device_id = 0
        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "rgb"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.resolution = [480, 640]
        rgb_spec.hfov = 90
        rgb_spec.position = [0.0, 0.88, 0.0]
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = [rgb_spec]
        sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
        agent = sim.initialize_agent(0)
        for t in poses:
            p = ei["path_poses"][t]
            st = habitat_sim.AgentState()
            st.position = np.array(p["position"], dtype=np.float32)
            st.rotation = quat_from_coeffs(np.array(p["rotation"], dtype=np.float32))
            agent.set_state(st)
            rgb = sim.get_sensor_observations()["rgb"][..., :3]
            Image.fromarray(rgb).save(os.path.join(FRAME_DIR, f"{ep}_wp{t:03d}.png"))
            print("rendered", ep, t)
        sim.close()


def draw_bubble(ax, y_top, speaker, text):
    col = C[speaker]
    lines = textwrap.wrap(text, WRAP)
    n = len(lines)
    line_h, pad, head_h = 0.070, 0.032, 0.074
    box_h = head_h + n * line_h + 2 * pad
    y0 = y_top - box_h
    r, g, b = matplotlib.colors.to_rgb(col)
    tint = (1 - 0.10 * (1 - r), 1 - 0.10 * (1 - g), 1 - 0.10 * (1 - b))
    box = FancyBboxPatch(
        (0.03, y0), 0.94, box_h,
        boxstyle="round,pad=0.012,rounding_size=0.035",
        linewidth=1.1, edgecolor=col, facecolor=tint,
        transform=ax.transAxes, zorder=2, mutation_aspect=0.5,
    )
    ax.add_patch(box)
    ax.text(0.075, y_top - pad - 0.012, speaker, transform=ax.transAxes,
            fontsize=FS_SPK, fontweight="bold", color=col, va="top", ha="left")
    for i, ln in enumerate(lines):
        ax.text(0.075, y_top - pad - head_h - i * line_h - 0.008, ln,
                transform=ax.transAxes, fontsize=FS_TXT, color="#222222",
                va="top", ha="left")
    return box_h + 0.045


def compose(name, ep, panels):
    fig = plt.figure(figsize=(10.2, 4.55), dpi=200)
    gs = fig.add_gridspec(2, 4, height_ratios=[3.0, 2.8], hspace=0.04, wspace=0.06,
                          left=0.01, right=0.99, top=0.90, bottom=0.01)
    for j, (t, turns) in enumerate(panels):
        axf = fig.add_subplot(gs[0, j])
        img = mpimg.imread(os.path.join(FRAME_DIR, f"{ep}_wp{t:03d}.png"))
        axf.imshow(img)
        axf.set_xticks([]); axf.set_yticks([])
        for s in axf.spines.values():
            s.set_color("#999999"); s.set_linewidth(0.8)
        axf.set_title(f"$t = {t}$", fontsize=FS_T, pad=4)
        axt = fig.add_subplot(gs[1, j])
        axt.set_axis_off()
        y = 0.98
        for spk, txt in turns:
            y -= draw_bubble(axt, y, spk, txt)
    # timeline: scene id (bold) + arrow
    axl = fig.add_axes([0.03, 0.945, 0.94, 0.035]); axl.set_axis_off()
    scene = ep.split("_")[0]
    axl.text(0.0, 0.5, f"Scene {scene}", fontsize=8.6, color="#222222",
             fontweight="bold", va="center", ha="left")
    axl.annotate("", xy=(1.0, 0.5), xytext=(0.16, 0.5),
                 arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"phase1_stream_example_{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


if __name__ == "__main__":
    render_frames()
    for name, (ep, panels) in FIGURES.items():
        compose(name, ep, panels)
    print("done ->", OUT)
