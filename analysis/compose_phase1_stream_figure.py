"""Phase-1 time-aligned stream example figure: frames (top) + dialogue bubbles (bottom).

Episode 5cdEh9F2hJL_0_7g, waypoints 0/2/19/29. Text is verbatim from the benchmark.
"""
import os
import textwrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch

SP = os.path.dirname(os.path.abspath(__file__))
FRAMES = os.path.join(SP, "phase1_frames")
OUT = "/path/to/project/results_analysis/phase1_stream_example"
os.makedirs(OUT, exist_ok=True)

# speaker colors (colorblind-safe)
C = {
    "Daniel": "#0072B2",
    "Evelyn": "#009E73",
    "Charlotte": "#D55E00",
    "Robot": "#707070",
}

PANELS = [
    {
        "t": 0,
        "turns": [
            ("Daniel", "Go to the towel."),
            ("Evelyn", "People in the house usually call the cabinet the owl cabinet."),
        ],
        "tags": ["navigation instruction", "social alias"],
    },
    {
        "t": 2,
        "turns": [
            ("Charlotte", "That bed is my study nap spot, even if we're not near it right now."),
        ],
        "tags": ["delayed recall — referent not in view"],
    },
    {
        "t": 19,
        "turns": [
            ("Evelyn", "I write letters every Saturday morning at the table."),
        ],
        "tags": ["commentary on a visible object"],
    },
    {
        "t": 29,
        "turns": [
            ("Robot", "Are we at the right place now?"),
            ("Daniel", "Yes, this is right."),
        ],
        "tags": ["arrival confirmation", None],
    },
]

WRAP = 30
FS_TXT = 8.0
FS_SPK = 8.0
FS_TAG = 7.2
FS_T = 9.0


def draw_bubble(ax, y_top, speaker, text, tag=None):
    """One speech bubble on ax (0..1 coordinates). Returns the height used."""
    col = C[speaker]
    lines = textwrap.wrap(text, WRAP)
    n = len(lines)
    line_h = 0.076
    pad = 0.036
    head_h = 0.080
    box_h = head_h + n * line_h + 2 * pad
    y0 = y_top - box_h
    r, g, b = matplotlib.colors.to_rgb(col)
    tint = (1 - 0.10 * (1 - r), 1 - 0.10 * (1 - g), 1 - 0.10 * (1 - b))  # 10% tint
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
    used = box_h + 0.055
    if tag:
        ax.text(0.075, y_top - box_h - 0.068, tag, transform=ax.transAxes,
                fontsize=FS_TAG, color="#888888", style="italic", va="top", ha="left")
        used += 0.092
    return used


fig = plt.figure(figsize=(10.2, 3.95), dpi=200)
gs = fig.add_gridspec(2, 4, height_ratios=[3.0, 2.15], hspace=0.04, wspace=0.06,
                      left=0.01, right=0.99, top=0.90, bottom=0.01)

for j, p in enumerate(PANELS):
    axf = fig.add_subplot(gs[0, j])
    img = mpimg.imread(os.path.join(FRAMES, f"wp{p['t']:03d}.png"))
    axf.imshow(img)
    axf.set_xticks([]); axf.set_yticks([])
    for s in axf.spines.values():
        s.set_color("#999999"); s.set_linewidth(0.8)
    axf.set_title(f"$t = {p['t']}$", fontsize=FS_T, pad=4)

    axt = fig.add_subplot(gs[1, j])
    axt.set_axis_off()
    y = 0.98
    for (spk, txt), tag in zip(p["turns"], p["tags"]):
        y -= draw_bubble(axt, y, spk, txt, tag)

# timeline arrow (above the frames)
axl = fig.add_axes([0.03, 0.935, 0.94, 0.05]); axl.set_axis_off()
axl.annotate("", xy=(1.0, 0.35), xytext=(0.0, 0.35),
             arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1))
axl.text(0.0, 0.95, "Phase-1 stream (posed RGB-D + dialogue), 132 poses",
         fontsize=8.2, color="#555555", va="top", ha="left")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"phase1_stream_example.{ext}"), bbox_inches="tight")
print("saved ->", OUT)
