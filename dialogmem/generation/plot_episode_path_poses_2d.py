#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_xz(path_poses: List[Dict[str, Any]]) -> Tuple[List[float], List[float]]:
    xs: List[float] = []
    zs: List[float] = []
    for p in path_poses:
        pos = p.get("position") or []
        if not isinstance(pos, list) or len(pos) < 3:
            continue
        xs.append(float(pos[0]))
        zs.append(float(pos[2]))
    return xs, zs


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot episode_info.path_poses as 2D top-down (x vs z)")
    ap.add_argument("--episode_info", type=str, required=True, help="Path to episode_info.json")
    ap.add_argument("--out", type=str, default=None, help="Output PNG path (default: alongside episode_info)")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    ep_path = Path(args.episode_info)
    ep = _read_json(ep_path)
    poses = ep.get("path_poses") or []
    if not isinstance(poses, list) or not poses:
        raise SystemExit("episode_info.json missing non-empty 'path_poses'")

    xs, zs = _extract_xz(poses)
    if len(xs) < 2:
        raise SystemExit("not enough valid poses to plot")

    out = Path(args.out) if args.out else ep_path.parent / "path_poses_2d_xz.png"

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(xs, zs, "-", linewidth=2.0, alpha=0.85)
    ax.scatter([xs[0]], [zs[0]], s=55, c="#2ca02c", label="start", zorder=3)
    ax.scatter([xs[-1]], [zs[-1]], s=55, c="#d62728", label="end", zorder=3)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(f"path_poses x–z (n={len(xs)})")
    ax.grid(True, linewidth=0.6, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=int(args.dpi))
    plt.close(fig)
    print(str(out))


if __name__ == "__main__":
    main()

