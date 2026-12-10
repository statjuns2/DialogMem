#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
    if seconds is None:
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
        for row in rows:
            sel.append(100.0 if row.get("selection_success") else 0.0)
            geo.append(100.0 if row.get("geodesic_success") else 0.0)
        out["selection_success"] = _mean(sel)
        out["geodesic_success"] = _mean(geo)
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


def _episode_eta(markers: Sequence[EpisodeMarker], window: int = 5) -> Tuple[Optional[float], Optional[int], Optional[int], Optional[int]]:
    if not markers:
        return None, None, None, None
    last = markers[-1]
    remaining = max(last.total - last.idx, 0)
    if len(markers) < 2:
        return None, last.idx, last.total, remaining
    recent = markers[-(window + 1) :]
    deltas = []
    for prev, cur in zip(recent, recent[1:]):
        ep_delta = cur.idx - prev.idx
        sec_delta = cur.seconds - prev.seconds
        if ep_delta > 0 and sec_delta > 0:
            deltas.append(sec_delta / ep_delta)
    if not deltas:
        return None, last.idx, last.total, remaining
    sec_per_episode = sum(deltas) / len(deltas)
    return sec_per_episode * remaining, last.idx, last.total, remaining


def _canonical_or_sharded(exp_dir: Path, stem: str) -> List[Path]:
    canonical = exp_dir / f"{stem}.json"
    if canonical.exists():
        return [canonical]
    return sorted(exp_dir.glob(f"{stem}_shard_*.json"))


def _load_experiment(exp_dir: Path, qa_total: int, nav_total: int, eta_window: int) -> dict:
    qa_paths = _canonical_or_sharded(exp_dir, "navchat_qa_results")
    nav_paths = _canonical_or_sharded(exp_dir, "navchat_nav_results")
    log_paths = sorted(exp_dir.glob("log_navchat_memory*.log"))
    qa_rows = _collect_results(qa_paths) if qa_paths else []
    nav_rows = _collect_results(nav_paths) if nav_paths else []
    qa_metrics = _partial_metrics(qa_rows, "qa")
    nav_metrics = _partial_metrics(nav_rows, "nav")

    out = {
        "name": exp_dir.name,
        "qa_covered": len(qa_rows),
        "nav_covered": len(nav_rows),
        "qa_total": qa_total,
        "nav_total": nav_total,
        "qa_token_f1": qa_metrics.get("token_f1"),
        "qa_llm_match": qa_metrics.get("llm_match"),
        "nav_selection": nav_metrics.get("selection_success"),
        "nav_geodesic": nav_metrics.get("geodesic_success"),
        "shards": [],
        "episode_progress": None,
        "episode_total": None,
        "episode_eta": None,
    }

    if not log_paths:
        return out

    if qa_paths and any("_shard_" in p.name for p in qa_paths):
        for log_path in log_paths:
            eta_sec, idx, total, _ = _episode_eta(_parse_episode_markers(log_path), window=eta_window)
            out["shards"].append(
                {
                    "label": log_path.stem,
                    "idx": idx,
                    "total": total,
                    "eta": _format_hours(eta_sec),
                }
            )
    else:
        eta_sec, idx, total, _ = _episode_eta(_parse_episode_markers(log_paths[-1]), window=eta_window)
        out["episode_progress"] = idx
        out["episode_total"] = total
        out["episode_eta"] = _format_hours(eta_sec)

    return out


def _load_filtered_totals(report_path: Path, qa_total: int, nav_total: int) -> Tuple[int, int]:
    report = _load_json(report_path)
    nav_drop = sum(len(group["items"]) for group in report["nav_ambiguous_groups"])
    qa_drop = sum(len(group["items"]) for group in report["qa_ambiguous_groups"])
    return qa_total - qa_drop, nav_total - nav_drop


def _fmt1(value: Optional[float]) -> str:
    return "--" if value is None else f"{value:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the current NavChat progress/ambiguity summary in markdown form."
    )
    parser.add_argument(
        "--exp_dirs",
        nargs="+",
        required=True,
        help="Experiment result directories to summarize",
    )
    parser.add_argument(
        "--collision_report",
        default="/path/to/full_evidence_set_collision_report.json",
        help="Full evidence-set collision report JSON",
    )
    parser.add_argument("--qa_total", type=int, default=16455)
    parser.add_argument("--nav_total", type=int, default=12719)
    parser.add_argument("--eta_window", type=int, default=5)
    args = parser.parse_args()

    filtered_qa_total, filtered_nav_total = _load_filtered_totals(
        Path(args.collision_report), args.qa_total, args.nav_total
    )
    exps = [_load_experiment(Path(exp), args.qa_total, args.nav_total, args.eta_window) for exp in args.exp_dirs]

    print("## Current Partial Scores")
    print()
    print("| Memory | Status | QA Covered | Nav Covered | QA Tok-F1 | QA LLM-match | Nav Sel. | Nav Geo. |")
    print("| ------ | ------ | ---------- | ----------- | --------- | ------------ | -------- | -------- |")
    for exp in exps:
        label = exp["name"]
        if label == "exp_eval_navchat_memory_suite_3dmem_no_dialogue":
            memory = "3D-Mem"
        elif label == "exp_eval_navchat_memory_suite_object_memory_simple":
            memory = "Object-Centric Memory"
        else:
            memory = label
        print(
            f"| {memory} | Ongoing | {exp['qa_covered']} | {exp['nav_covered']} | "
            f"{_fmt1(exp['qa_token_f1'])} | {_fmt1(exp['qa_llm_match'])} | "
            f"{_fmt1(exp['nav_selection'])} | {_fmt1(exp['nav_geodesic'])} |"
        )

    print()
    print("## Current Coverage and Shard Progress")
    print()
    for exp in exps:
        label = exp["name"]
        if label == "exp_eval_navchat_memory_suite_3dmem_no_dialogue":
            print("- `3D-Mem`")
            if exp["episode_progress"] is not None:
                print(f"  - episode progress: `{exp['episode_progress']} / {exp['episode_total']}`")
            print(f"  - QA coverage: `{exp['qa_covered']} / {args.qa_total}`")
            print(f"  - Nav coverage: `{exp['nav_covered']} / {args.nav_total}`")
            print("  - filtered-benchmark coverage:")
            print(f"    - QA `{exp['qa_covered']} / {filtered_qa_total}`")
            print(f"    - Nav `{exp['nav_covered']} / {filtered_nav_total}`")
            if exp["episode_eta"] is not None:
                print(f"  - ETA: `{exp['episode_eta']}`")
        elif label == "exp_eval_navchat_memory_suite_object_memory_simple":
            print("- `Object-Centric Memory`")
            print(f"  - aggregate QA coverage: `{exp['qa_covered']} / {args.qa_total}`")
            print(f"  - aggregate Nav coverage: `{exp['nav_covered']} / {args.nav_total}`")
            print("  - filtered-benchmark coverage:")
            print(f"    - QA `{exp['qa_covered']} / {filtered_qa_total}`")
            print(f"    - Nav `{exp['nav_covered']} / {filtered_nav_total}`")
            for shard in exp["shards"]:
                if shard["idx"] is not None:
                    print(
                        f"  - shard `{shard['label'].replace('log_navchat_memory_', '')}`: "
                        f"last logged episode `{shard['idx']} / {shard['total']}`, ETA `{shard['eta']}`"
                    )


if __name__ == "__main__":
    main()
