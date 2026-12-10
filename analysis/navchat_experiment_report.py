#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


EPISODE_RE = re.compile(r"(?P<ts>\d+:\d+:\d+)\s*-\s*Episode\s+(?P<idx>\d+)/(?P<total>\d+):\s+(?P<episode>[^\n]+)")


@dataclass
class EpisodeMarker:
    seconds: int
    idx: int
    total: int
    episode: str


def _parse_hms_to_seconds(value: str) -> int:
    h, m, s = value.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _format_hours(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "--"
    hours = seconds / 3600.0
    if hours >= 48:
        return f"{hours/24.0:.1f}d"
    return f"{hours:.1f}h"


def _collect_results(paths: Iterable[Path]) -> List[dict]:
    rows: List[dict] = []
    for path in sorted(paths):
        rows.extend(_load_json(path))
    return rows


def _partial_metrics(rows: List[dict], task: str) -> dict:
    out = {"num_items": len(rows)}
    if not rows:
        return out
    if task == "qa":
        tok = []
        llm = []
        for row in rows:
            match = row.get("match") or {}
            llm_match = row.get("llm_match") or {}
            if "token_f1" in match:
                tok.append(float(match["token_f1"]) * 100.0)
            if "score_0_100" in llm_match:
                llm.append(float(llm_match["score_0_100"]))
        out["token_f1"] = _mean(tok)
        out["llm_match"] = _mean(llm)
    else:
        sel = []
        geo = []
        nav = []
        for row in rows:
            sel.append(100.0 if row.get("selection_success") else 0.0)
            geo.append(100.0 if row.get("geodesic_success") else 0.0)
            nav.append(100.0 if row.get("navigation_success") else 0.0)
        out["selection_success"] = _mean(sel)
        out["geodesic_success"] = _mean(geo)
        out["navigation_success"] = _mean(nav)
    return out


def _parse_episode_markers(log_path: Path) -> List[EpisodeMarker]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    markers: List[EpisodeMarker] = []
    for m in EPISODE_RE.finditer(text):
        markers.append(
            EpisodeMarker(
                seconds=_parse_hms_to_seconds(m.group("ts")),
                idx=int(m.group("idx")),
                total=int(m.group("total")),
                episode=m.group("episode").strip(),
            )
        )
    return markers


def _episode_eta(markers: Sequence[EpisodeMarker], window: int = 5) -> Tuple[Optional[float], Optional[int], Optional[int]]:
    if not markers:
        return None, None, None
    last = markers[-1]
    remaining = max(last.total - last.idx, 0)
    if len(markers) < 2:
        return None, last.idx, remaining
    recent = markers[-(window + 1) :]
    deltas = []
    for prev, cur in zip(recent, recent[1:]):
        ep_delta = cur.idx - prev.idx
        sec_delta = cur.seconds - prev.seconds
        if ep_delta > 0 and sec_delta > 0:
            deltas.append(sec_delta / ep_delta)
    if not deltas:
        return None, last.idx, remaining
    sec_per_episode = sum(deltas) / len(deltas)
    return sec_per_episode * remaining, last.idx, remaining


def _canonical_or_sharded(exp_dir: Path, stem: str) -> List[Path]:
    canonical = exp_dir / f"{stem}.json"
    if canonical.exists():
        return [canonical]
    return sorted(exp_dir.glob(f"{stem}_shard_*.json"))


def _report_experiment(exp_dir: Path, qa_total: int, nav_total: int, window: int) -> None:
    print(f"==== {exp_dir.name}")
    qa_paths = _canonical_or_sharded(exp_dir, "navchat_qa_results")
    nav_paths = _canonical_or_sharded(exp_dir, "navchat_nav_results")
    log_paths = sorted(exp_dir.glob("log_navchat_memory*.log"))

    qa_rows = _collect_results(qa_paths) if qa_paths else []
    nav_rows = _collect_results(nav_paths) if nav_paths else []

    qa_metrics = _partial_metrics(qa_rows, "qa")
    nav_metrics = _partial_metrics(nav_rows, "nav")

    print(f"qa_coverage: {len(qa_rows)}/{qa_total}")
    print(f"nav_coverage: {len(nav_rows)}/{nav_total}")
    if qa_metrics.get("token_f1") is not None:
        print(f"qa_token_f1: {qa_metrics['token_f1']:.1f}")
    if qa_metrics.get("llm_match") is not None:
        print(f"qa_llm_match: {qa_metrics['llm_match']:.1f}")
    if nav_metrics.get("selection_success") is not None:
        print(f"nav_selection: {nav_metrics['selection_success']:.1f}")
    if nav_metrics.get("geodesic_success") is not None:
        print(f"nav_geodesic: {nav_metrics['geodesic_success']:.1f}")

    if not log_paths:
        print("logs: none")
        return

    if qa_paths and any("_shard_" in p.name for p in qa_paths):
        for log_path in log_paths:
            markers = _parse_episode_markers(log_path)
            eta_sec, idx, remaining = _episode_eta(markers, window=window)
            label = log_path.stem
            if markers:
                total = markers[-1].total
                print(f"{label}: episode {idx}/{total}, remaining {remaining}, eta { _format_hours(eta_sec) }")
            else:
                print(f"{label}: no episode markers")
    else:
        markers = _parse_episode_markers(log_paths[-1])
        eta_sec, idx, remaining = _episode_eta(markers, window=window)
        if markers:
            total = markers[-1].total
            print(f"episode_progress: {idx}/{total}")
            print(f"episode_eta: {_format_hours(eta_sec)}")
        else:
            print("episode_progress: unknown")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report NavChat experiment progress, partial metrics, and episode ETA.",
        epilog=(
            "Example:\n"
            "  python tools/navchat_experiment_report.py \\\n"
            "    --exp_dirs results_smoke/exp_eval_navchat_memory_suite_3dmem_no_dialogue \\\n"
            "               results_smoke/exp_eval_navchat_memory_suite_object_memory_simple\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--exp_dirs", nargs="+", required=True, help="Experiment result directories")
    parser.add_argument("--qa_total", type=int, default=16455)
    parser.add_argument("--nav_total", type=int, default=12719)
    parser.add_argument("--eta_window", type=int, default=5, help="How many recent episode intervals to average")
    args = parser.parse_args()

    for exp in args.exp_dirs:
        _report_experiment(Path(exp), qa_total=args.qa_total, nav_total=args.nav_total, window=args.eta_window)


if __name__ == "__main__":
    main()
