#!/usr/bin/env python
"""Link-precision sweep curve figure (Nav | QA panels) -- generates 4 variants.

The Nav panel uses a 3-band broken y-axis:
  [30-50 curve detail] // [57-64 oracle selection] // [93-99 oracle position]
- link_precision_curves{,_complete}.{png,pdf} : x=link precision
- link_f1_curves{,_complete}.{png,pdf}        : x=link F1
_complete = completed points only. Re-running re-reads result files and refreshes automatically.
"""
import json, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RS = ROOT / "results_smoke"
OUT = ROOT / "results_analysis/synlink_sweep"

GRID = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
GRID20 = [0, 20, 40, 60, 80, 100]

# count geodesic None (unmeasurable) as failure (the paper metric); False excludes None items.
NONE_AS_FAILURE = True

CLIP_F1 = 2 * 17.7 * 29.1 / (17.7 + 29.1)   # 22.0
VLM_F1 = 2 * 22.0 * 9.5 / (22.0 + 9.5)      # 13.3
CLIP_RECALL = 29.1   # fraction of correctly linked turns (for the p axis)
VLM_RECALL = 9.5
# fixed reference values (diag500 subset, 4B). Nav has two values depending on None handling.
if NONE_AS_FAILURE:
    CLIP = {"x": 17.7, "qa": 67.8, "nav": 33.2}
    VLM = {"x": 22.0, "qa": 55.8, "nav": 33.4}
    NOLINK = {"qa": 74.2, "nav": 33.6, "qa_std": 0.44, "nav_std": 0.69}
    SNAPMETA = {"qa": 77.2, "nav": 44.1, "qa_std": 0.49, "nav_std": 0.12}
    ORACLE_SEL = {"qa": 80.9, "nav": 56.6, "qa_std": 0.31, "nav_std": 0.0}
    ORACLE_POS = {"qa": 81.0, "nav": 96.2, "qa_std": 0.23, "nav_std": 0.0}
else:  # exclude None items
    CLIP = {"x": 17.7, "qa": 67.8, "nav": 35.4}
    VLM = {"x": 22.0, "qa": 55.8, "nav": 35.8}
    NOLINK = {"qa": 74.2, "nav": 36.0}
    SNAPMETA = {"qa": 77.2, "nav": 46.7}
    ORACLE_SEL = {"qa": 80.9, "nav": 60.9}
    ORACLE_POS = {"qa": 81.0, "nav": 96.3}

# broken-axis bands (ylim_lo, ylim_hi, ytick) + main-band upper limit, matched to reference-line heights.
if NONE_AS_FAILURE:
    BAND_TOP = (94.8, 97.8, 95)   # oracle_pos 96.2
    BAND_MID = (54.6, 57.6, 55)   # oracle_sel 56.6
    BAND_MET = (42.8, 45.8, 45)   # snapshot metadata 44.1
    NAV_TOP = 42.5
else:
    BAND_TOP = (94.8, 97.8, 95)   # oracle_pos 96.3
    BAND_MID = (59.4, 62.4, 60)   # oracle_sel 60.9
    BAND_MET = (44.8, 47.8, 45)   # snapshot metadata 46.7
    NAV_TOP = 43.5

C_WRONG = "#D55E00"
C_DROP = "#0072B2"
C_REF = "#666666"
INK = "#222222"


def _load_run(tag):
    d = RS / f"diag500_3dmem_synlink_{tag}"
    try:
        q = json.load(open(d / "navchat_qa_results.json"))
        n = json.load(open(d / "navchat_nav_results.json"))
    except FileNotFoundError:
        return None
    sc = [x["llm_match"]["score_0_100"] for x in q
          if x.get("llm_match") and x["llm_match"].get("score_0_100") is not None]
    if NONE_AS_FAILURE:  # None (unmeasurable) counts as failure (0) and stays in the denominator
        ns = [float(bool(x.get("geodesic_success"))) for x in n]
    else:
        ns = [float(bool(x.get("geodesic_success"))) for x in n if x.get("geodesic_success") is not None]
    if not sc or not ns:
        return None
    return {"qa": st.mean(sc), "nav": 100 * st.mean(ns),
            "complete": len(sc) >= 500 and len(ns) >= 455}


def load_point(tag):
    """Mean + std over available seeds (77/7/123); std=0 for a single seed."""
    runs = [r for sfx in ("", "_seed7", "_seed123")
            if (r := _load_run(tag + sfx)) and r["complete"]]
    if not runs:
        r = _load_run(tag)
        return r
    qa = [r["qa"] for r in runs]
    nav = [r["nav"] for r in runs]
    return {"qa": st.mean(qa), "nav": st.mean(nav),
            "qa_std": st.stdev(qa) if len(qa) > 1 else 0.0,
            "nav_std": st.stdev(nav) if len(nav) > 1 else 0.0,
            "n_seeds": len(runs), "complete": True}


def link_f1(cond, p):
    """wrong: P≈R≈p → F1=p. drop: P=100,R=p → F1=200p/(100+p)."""
    if cond == "w":
        return float(p)
    return 200.0 * p / (100.0 + p) if p > 0 else 0.0


def curve(cond, complete_only, f1_axis, grid=GRID):
    xs, qa, nav, full, qs, nss = [], [], [], [], [], []
    for p in grid:
        tag = "p100" if p == 100 else f"{cond}{p:03d}"
        r = load_point(tag)
        if r is None or (complete_only and not r["complete"]):
            continue
        xs.append(link_f1(cond, p) if f1_axis else p)
        qa.append(r["qa"]); nav.append(r["nav"]); full.append(r["complete"])
        qs.append(r.get("qa_std", 0.0)); nss.append(r.get("nav_std", 0.0))
    return xs, qa, nav, full, qs, nss


def ref_line(ax, y, label, ls, show_label=True, fs=7.5, std=0.0):
    import os as _os
    if _os.environ.get("SHOW_SEED_ERR", "1") == "0":
        std = 0.0
    if std > 0:
        ax.axhspan(y - std, y + std, color=C_REF, alpha=0.10, lw=0, zorder=0.5)
    ax.axhline(y, color=C_REF, lw=1.0, ls=ls, zorder=1)
    if show_label:
        # white background box inside the right of the panel (avoids spilling into the next panel)
        ax.annotate(label, xy=(99, y), xycoords=("data", "data"),
                    fontsize=fs, color=C_REF, va="center", ha="right", zorder=2,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))


def style_axis(ax, xlabel=True):
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", color="#dddddd", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    if not xlabel:
        ax.tick_params(labelbottom=False)


def draw_series(ax, key, complete_only, f1_axis, grid=GRID):
    for cond, color, name in [("d", C_DROP, "Controlled linker (missing links)"),
                              ("w", C_WRONG, "Controlled linker (wrong links)")]:
        xs, qa, nav, full, qs, nss = curve(cond, complete_only, f1_axis, grid)
        ys = nav if key == "nav" else qa
        es = nss if key == "nav" else qs
        ax.plot(xs, ys, color=color, lw=1.4, zorder=3, label=name)
        import os as _os
        _show = _os.environ.get("SHOW_SEED_ERR", "1") != "0"
        _m = _os.environ.get("ERRBAR_COLOR_MODE", "dark")
        _r, _g, _b = matplotlib.colors.to_rgb(color)
        if _m == "light":
            _ec = (_r + 0.55 * (1 - _r), _g + 0.55 * (1 - _g), _b + 0.55 * (1 - _b))
        elif _m == "dark":
            _ec = (_r * 0.55, _g * 0.55, _b * 0.55)
        elif _m == "black":
            _ec = "#222222"
        else:  # same
            _ec = color
        if _show:
            ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=_ec, elinewidth=1.3,
                        capsize=3.5, capthick=1.3, zorder=5)
        for x, y, f in zip(xs, ys, full):
            ax.plot(x, y, marker="o", ms=2.8, mfc=(color if f else "white"),
                    mec=color, mew=0.9, zorder=4)
    cx = CLIP_F1 if f1_axis else CLIP_RECALL
    vx = VLM_F1 if f1_axis else VLM_RECALL
    ax.plot(cx, CLIP[key], marker="s", ms=6, color=INK, zorder=5, ls="none", label="CLIP linker")
    ax.plot(vx, VLM[key], marker="^", ms=6.5, color=INK, zorder=5, ls="none",
            mfc="white", mew=1.3, label="VLM linker")


BREAK_KW = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=6, linestyle="none",
                color="k", mec="k", mew=1, clip_on=False)


def connect_yaxis_gaps(fig, axes_top_to_bottom, slash_gaps=None, white=0.010, lw=0.8):
    """Connect the gaps in the broken-axis left spine.
    If slash_gaps[i]=True, leave a small white gap at that boundary (where the slash marks are)."""
    from matplotlib.lines import Line2D
    x = axes_top_to_bottom[-1].get_position().x0
    pairs = list(zip(axes_top_to_bottom[:-1], axes_top_to_bottom[1:]))
    if slash_gaps is None:
        slash_gaps = [False] * len(pairs)
    for (up, lo), has_slash in zip(pairs, slash_gaps):
        y_hi = up.get_position().y0          # bottom of the upper band
        y_lo = lo.get_position().y1          # top of the lower band (slash-mark position)
        y_start = y_lo + white if has_slash else y_lo
        if y_start < y_hi:
            fig.add_artist(Line2D([x, x], [y_start, y_hi], transform=fig.transFigure,
                                  color="black", lw=lw, zorder=1, clip_on=False))


def make_figure(complete_only, stem, f1_axis=False, grid=GRID, title_fs=10,
                legend_below=False, figsize=(9.0, 3.6), nav_ymin=30):
    fig = plt.figure(figsize=figsize, dpi=200)
    gs = fig.add_gridspec(1, 2, wspace=0.28)

    # ---- Nav: 3-band broken axis (widest at the bottom; heights proportional to unit scale) ----
    gsl = gs[0].subgridspec(4, 1, height_ratios=[2.2, 2.2, 2.2, 26], hspace=0.08)
    ax_top = fig.add_subplot(gsl[0])
    ax_mid = fig.add_subplot(gsl[1], sharex=ax_top)
    ax_met = fig.add_subplot(gsl[2], sharex=ax_top)
    ax_nav = fig.add_subplot(gsl[3], sharex=ax_top)
    ax_top.set_ylim(BAND_TOP[0], BAND_TOP[1]); ax_top.set_yticks([BAND_TOP[2]])
    ax_mid.set_ylim(BAND_MID[0], BAND_MID[1]); ax_mid.set_yticks([BAND_MID[2]])
    ax_met.set_ylim(BAND_MET[0], BAND_MET[1]); ax_met.set_yticks([BAND_MET[2]])
    ax_nav.set_ylim(nav_ymin, NAV_TOP)
    ax_nav.set_yticks([t for t in [30, 35, 40] if t >= nav_ymin])
    bt, bb = ax_top.get_position(), ax_nav.get_position()
    for a, xl in [(ax_top, False), (ax_mid, False), (ax_met, False), (ax_nav, True)]:
        style_axis(a, xlabel=xl)
    # broken-boundary spine handling + slashes. The ax_nav (main curve)-ax_met boundary gap is small, so slashes are omitted.
    for a, bot, slash in [(ax_top, False, False), (ax_mid, False, True),
                          (ax_met, False, True), (ax_nav, True, False)]:
        if a is not ax_top:
            a.spines["top"].set_visible(False)
        if slash:
            a.plot([0], [1], transform=a.transAxes, **BREAK_KW)
        if not bot:
            a.spines["bottom"].set_visible(False)
            a.tick_params(axis="x", length=0)
    ax_top.spines["top"].set_visible(False)  # remove the top spine, same as style_axis

    ref_line(ax_top, ORACLE_POS["nav"], "Oracle position", (0, (6, 2, 1, 2)), std=ORACLE_POS["nav_std"])
    ref_line(ax_mid, ORACLE_SEL["nav"], "Oracle selection", (0, (1, 2)), std=ORACLE_SEL["nav_std"])
    ref_line(ax_met, SNAPMETA["nav"], "Snapshot metadata", (0, (2, 2)), std=SNAPMETA["nav_std"])
    ref_line(ax_nav, NOLINK["nav"], "3D-Mem+Dialogue", (0, (4, 3)), std=NOLINK["nav_std"])
    draw_series(ax_nav, "nav", complete_only, f1_axis, grid)
    ax_top.set_title("Navigation", fontsize=title_fs)
    ax_nav.set_xlabel("Link F1 (%)" if f1_axis else "Correctly linked turns (%)", fontsize=9)
    # center the y-axis label over the full 3-band column (same height as the QA panel label)
    ylab_y = ((bb.y0 + bt.y1) / 2 - bb.y0) / bb.height
    ax_nav.set_ylabel("Geodesic success (%)", fontsize=9, y=ylab_y)

    # ---- QA: regular axis (forced to the same width/height as the Nav column) ----
    ax_qa = fig.add_subplot(gs[1])
    qp = ax_qa.get_position()
    ax_qa.set_position([qp.x0, bb.y0, bb.width, bt.y1 - bb.y0])
    ax_qa.set_ylim(30, 86)
    ax_qa.set_yticks([30, 40, 50, 60, 70, 80])
    style_axis(ax_qa)
    ref_line(ax_qa, NOLINK["qa"], "3D-Mem+Dialogue", (0, (4, 3)), std=NOLINK["qa_std"])
    ref_line(ax_qa, SNAPMETA["qa"], "Snapshot metadata", (0, (2, 2)), std=SNAPMETA["qa_std"])
    ref_line(ax_qa, ORACLE_SEL["qa"], "Oracle selection/position", (0, (1, 2)), std=ORACLE_SEL["qa_std"])
    draw_series(ax_qa, "qa", complete_only, f1_axis, grid)
    ax_qa.set_title("QA", fontsize=title_fs)
    ax_qa.set_xlabel("Link F1 (%)" if f1_axis else "Correctly linked turns (%)", fontsize=9)
    ax_qa.set_ylabel("LLM-match score", fontsize=9)

    handles, labels = ax_nav.get_legend_handles_labels()
    if legend_below:
        fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.04), ncol=4, columnspacing=1.3, handlelength=1.5)
    else:
        ax_qa.legend(handles, labels, fontsize=6.8, frameon=False, loc="lower right")

    connect_yaxis_gaps(fig, [ax_top, ax_mid, ax_met, ax_nav], slash_gaps=[True, True, False])
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {OUT}/{stem}.png .pdf")


def make_figure_1col(complete_only, stem, f1_axis=True, grid=GRID, nav_ymin=30):
    """Single-column (~3.3in) variant: Nav (top, broken axis) / QA (bottom) stacked vertically, fonts re-tuned."""
    FS_T, FS_L, FS_TK, FS_LG, FS_R = 9, 8, 7, 8.0, 7.5
    fig = plt.figure(figsize=(3.35, 5.2), dpi=200)
    outer = fig.add_gridspec(2, 1, height_ratios=[26.6, 32], hspace=0.30)
    navgs = outer[0].subgridspec(4, 1, height_ratios=[2.2, 2.2, 2.2, 20], hspace=0.12)
    ax_top = fig.add_subplot(navgs[0])
    ax_mid = fig.add_subplot(navgs[1], sharex=ax_top)
    ax_met = fig.add_subplot(navgs[2], sharex=ax_top)
    ax_nav = fig.add_subplot(navgs[3], sharex=ax_top)
    ax_qa = fig.add_subplot(outer[1], sharex=ax_top)

    def sa(ax, showx):
        ax.set_xlim(-3, 103); ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", color="#dddddd", lw=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=FS_TK)
        if not showx:
            ax.tick_params(labelbottom=False)

    ax_top.set_ylim(BAND_TOP[0], BAND_TOP[1]); ax_top.set_yticks([BAND_TOP[2]])
    ax_mid.set_ylim(BAND_MID[0], BAND_MID[1]); ax_mid.set_yticks([BAND_MID[2]])
    ax_met.set_ylim(BAND_MET[0], BAND_MET[1]); ax_met.set_yticks([BAND_MET[2]])
    ax_nav.set_ylim(nav_ymin, NAV_TOP)
    ax_nav.set_yticks([t for t in [30, 35, 40] if t >= nav_ymin])
    for a in (ax_top, ax_mid, ax_met, ax_nav):
        sa(a, False)
    sa(ax_qa, True)
    for a, slash in [(ax_mid, True), (ax_met, True), (ax_nav, False)]:
        a.spines["top"].set_visible(False)
        if slash:
            a.plot([0], [1], transform=a.transAxes, **BREAK_KW)
    for a in (ax_top, ax_mid, ax_met):
        a.spines["bottom"].set_visible(False); a.tick_params(axis="x", length=0)
    ax_top.spines["top"].set_visible(False)

    def rl(ax, y, label, ls, std=0.0):
        import os as _os
        if _os.environ.get("SHOW_SEED_ERR", "1") == "0":
            std = 0.0
        if std > 0:
            ax.axhspan(y - std, y + std, color=C_REF, alpha=0.10, lw=0, zorder=0.5)
        ax.axhline(y, color=C_REF, lw=1.0, ls=ls, zorder=1)
        ax.annotate(label, xy=(99, y), xycoords=("data", "data"), fontsize=FS_R,
                    color=C_REF, va="center", ha="right", zorder=2,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))
    rl(ax_top, ORACLE_POS["nav"], "Oracle position", (0, (6, 2, 1, 2)), std=ORACLE_POS["nav_std"])
    rl(ax_mid, ORACLE_SEL["nav"], "Oracle selection", (0, (1, 2)), std=ORACLE_SEL["nav_std"])
    rl(ax_met, SNAPMETA["nav"], "Snapshot metadata", (0, (2, 2)), std=SNAPMETA["nav_std"])
    rl(ax_nav, NOLINK["nav"], "3D-Mem+Dialogue", (0, (4, 3)), std=NOLINK["nav_std"])
    draw_series(ax_nav, "nav", complete_only, f1_axis, grid)
    ax_top.set_title("Navigation", fontsize=FS_T)
    ax_nav.set_ylabel("Geodesic success (%)", fontsize=FS_L)
    ax_nav.yaxis.set_label_coords(-0.14, 0.72)

    ax_qa.set_ylim(30, 86); ax_qa.set_yticks([30, 40, 50, 60, 70, 80])
    rl(ax_qa, NOLINK["qa"], "3D-Mem+Dialogue", (0, (4, 3)), std=NOLINK["qa_std"])
    rl(ax_qa, SNAPMETA["qa"], "Snapshot metadata", (0, (2, 2)), std=SNAPMETA["qa_std"])
    rl(ax_qa, ORACLE_SEL["qa"], "Oracle selection/position", (0, (1, 2)), std=ORACLE_SEL["qa_std"])
    draw_series(ax_qa, "qa", complete_only, f1_axis, grid)
    ax_qa.set_title("QA", fontsize=FS_T)
    ax_qa.set_xlabel("Link F1 (%)" if f1_axis else "Correctly linked turns (%)", fontsize=FS_L)
    ax_qa.set_ylabel("LLM-match score", fontsize=FS_L)

    handles, labels = ax_nav.get_legend_handles_labels()
    ax_qa.legend(handles, labels, fontsize=FS_LG, frameon=False, loc="upper center",
                 bbox_to_anchor=(0.5, -0.30), ncol=2, columnspacing=1.0,
                 handlelength=1.4, labelspacing=0.3)
    connect_yaxis_gaps(fig, [ax_top, ax_mid, ax_met, ax_nav], slash_gaps=[True, True, False])
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {OUT}/{stem}.png .pdf")


if __name__ == "__main__":
    make_figure(complete_only=False, stem="link_precision_curves")
    make_figure(complete_only=True, stem="link_precision_curves_complete")
    make_figure(complete_only=False, stem="link_f1_curves", f1_axis=True)
    make_figure(complete_only=True, stem="link_f1_curves_complete", f1_axis=True)
    # 20-step variant (0/20/40/60/80/100)
    make_figure(complete_only=True, stem="link_precision_curves_step20", grid=GRID20, title_fs=14)
    make_figure(complete_only=True, stem="link_f1_curves_step20", f1_axis=True, grid=GRID20, title_fs=14)
    # single-column (stacked) variant
    make_figure_1col(complete_only=True, stem="link_f1_curves_1col", grid=GRID)
    make_figure_1col(complete_only=True, stem="link_f1_curves_1col_step20", grid=GRID20)
    make_figure_1col(complete_only=True, stem="link_f1_curves_1col_step20_navy35",
                     grid=GRID20, nav_ymin=35)
    # with None=failure the curves sit at 33-40, so the lower limit is 32 (navy35 clips at the bottom)
    make_figure_1col(complete_only=True, stem="link_f1_curves_1col_step20_navy32",
                     grid=GRID20, nav_ymin=32)
    # x=p (fraction of correctly linked turns) variant -- the two curves pair at the same x
    make_figure_1col(complete_only=True, stem="link_correct_1col_step20_navy32",
                     f1_axis=False, grid=GRID20, nav_ymin=32)
    # horizontal (side-by-side) + bottom-legend variant
    make_figure(complete_only=True, stem="link_f1_curves_2col", f1_axis=True,
                legend_below=True, figsize=(7.0, 3.2))
    make_figure(complete_only=True, stem="link_f1_curves_2col_step20", f1_axis=True,
                grid=GRID20, legend_below=True, figsize=(7.0, 3.2))
    # variant with the Nav y-axis starting at 35 (tight to the curve bottom)
    make_figure(complete_only=True, stem="link_f1_curves_2col_navy35", f1_axis=True,
                legend_below=True, figsize=(7.0, 3.2), nav_ymin=35)
    make_figure(complete_only=True, stem="link_f1_curves_2col_step20_navy35", f1_axis=True,
                grid=GRID20, legend_below=True, figsize=(7.0, 3.2), nav_ymin=35)
    incomplete = [f"{c}{p:03d}" for c in "wd" for p in GRID[:-1]
                  if (r := load_point(f"{c}{p:03d}")) and not r["complete"]]
    print("Incomplete points (hollow markers in the full version, excluded from _complete):", incomplete or "none")
