#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


EPISODE_RE = re.compile(
    r"(?P<ts>\d+:\d+:\d+)\s*-\s*Episode\s+(?P<idx>\d+)/(?P<total>\d+):\s+(?P<episode>[^\n]+)"
)


@dataclass
class EpisodeMarker:
    seconds: int
    idx: int
    total: int
    episode: str


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_hms_to_seconds(value: str) -> int:
    h, m, s = value.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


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


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _fmt_float(value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    return f"{value:.1f}"


def _fmt_eta(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "--"
    hours = seconds / 3600.0
    if hours >= 48:
        return f"{hours / 24.0:.1f}d"
    return f"{hours:.1f}h"


def _canonical_or_sharded(exp_dir: Path, stem: str) -> List[Path]:
    canonical = exp_dir / f"{stem}.json"
    if canonical.exists():
        return [canonical]
    return sorted(exp_dir.glob(f"{stem}_shard_*.json"))


def _collect_rows(paths: Iterable[Path]) -> List[dict]:
    rows: List[dict] = []
    for path in sorted(paths):
        rows.extend(_load_json(path))
    return rows


def _dedupe_rows(rows: List[dict]) -> List[dict]:
    deduped = {}
    for row in rows:
        key = (str(row.get("episode")), str(row.get("spec_id")))
        if not key[0] or not key[1]:
            continue
        deduped[key] = row
    return list(deduped.values())


def _load_manifest(path: Optional[str]) -> dict:
    if not path:
        return {"qa": set(), "nav": set()}
    data = _load_json(Path(path))
    out = {"qa": set(), "nav": set()}
    for task in ("qa", "nav"):
        for row in data.get(task) or []:
            episode = row.get("episode")
            spec_id = row.get("spec_id")
            if episode and spec_id:
                out[task].add((str(episode), str(spec_id)))
    return out


def _filter_rows_by_manifest(rows: List[dict], allowed: set[tuple[str, str]]) -> List[dict]:
    if not allowed:
        return rows
    filtered = []
    for row in rows:
        key = (str(row.get("episode")), str(row.get("spec_id")))
        if key in allowed:
            filtered.append(row)
    return filtered


def _covered_count(rows: List[dict]) -> int:
    covered = set()
    for row in rows:
        covered.add((str(row.get("episode")), str(row.get("spec_id"))))
    return len(covered)


def _partial_qa_metrics(rows: List[dict]) -> tuple[Optional[float], Optional[float]]:
    tok = []
    llm = []
    for row in rows:
        match = row.get("match") or {}
        llm_match = row.get("llm_match") or {}
        if "token_f1" in match:
            tok.append(float(match["token_f1"]) * 100.0)
        if "score_0_100" in llm_match:
            llm.append(float(llm_match["score_0_100"]))
    return _mean(tok), _mean(llm)


def _partial_nav_metrics(rows: List[dict]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    sel = []
    geo = []
    nav = []
    for row in rows:
        sel.append(100.0 if row.get("selection_success") else 0.0)
        geo.append(100.0 if row.get("geodesic_success") else 0.0)
        nav.append(100.0 if row.get("navigation_success") else 0.0)
    return _mean(sel), _mean(geo), _mean(nav)


def _episode_eta(markers: Sequence[EpisodeMarker], window: int = 5) -> tuple[Optional[float], Optional[int], Optional[int]]:
    if not markers:
        return None, None, None
    last = markers[-1]
    remaining = max(last.total - last.idx, 0)
    if len(markers) < 2:
        return None, last.idx, last.total
    recent = markers[-(window + 1) :]
    deltas = []
    for prev, cur in zip(recent, recent[1:]):
        ep_delta = cur.idx - prev.idx
        sec_delta = cur.seconds - prev.seconds
        if ep_delta > 0 and sec_delta > 0:
            deltas.append(sec_delta / ep_delta)
    if not deltas:
        return None, last.idx, last.total
    sec_per_episode = sum(deltas) / len(deltas)
    return sec_per_episode * remaining, last.idx, last.total


def _display_name(exp_name: str) -> str:
    mapping = {
        "exp_eval_navchat_memory_suite_3dmem": "3D-Mem+Dial",
        "exp_eval_navchat_memory_suite_3dmem_prefilter": "3D-Mem+Dial+QAPrefilter",
        "exp_eval_navchat_memory_suite_3dmem_no_dialogue": "3D-Mem",
        "exp_eval_navchat_memory_suite_3dmem_no_dialogue_prefilter": "3D-Mem+QAPrefilter",
        "exp_eval_navchat_memory_suite_conceptgraph": "ConceptGraph+Dial",
        "exp_eval_navchat_memory_suite_conceptgraph_frontier": "ConceptGraph+Dial+Frontier",
        "exp_eval_navchat_memory_suite_conceptgraph_no_dialogue": "ConceptGraph",
        "exp_eval_navchat_memory_suite_conceptgraph_no_dialogue_frontier": "ConceptGraph+Frontier",
        "exp_eval_navchat_memory_suite_frames_dialogue_oracle_retrieval": "Oracle Retrieval-Only",
        "exp_eval_navchat_memory_suite_object_memory_simple": "Object-Centric Memory",
    }
    return mapping.get(exp_name, exp_name)


def _report_one(
    exp_dir: Path,
    qa_total: int,
    nav_total: int,
    eta_window: int,
    *,
    manifest: Optional[dict] = None,
) -> dict:
    qa_paths = _canonical_or_sharded(exp_dir, "navchat_qa_results")
    nav_paths = _canonical_or_sharded(exp_dir, "navchat_nav_results")
    qa_rows = _dedupe_rows(_collect_rows(qa_paths)) if qa_paths else []
    nav_rows = _dedupe_rows(_collect_rows(nav_paths)) if nav_paths else []
    if manifest is not None:
        qa_rows = _filter_rows_by_manifest(qa_rows, manifest["qa"])
        nav_rows = _filter_rows_by_manifest(nav_rows, manifest["nav"])
    qa_tok_f1, qa_llm = _partial_qa_metrics(qa_rows)
    nav_sel, nav_geo, nav_success = _partial_nav_metrics(nav_rows)
    log_paths = sorted(exp_dir.glob("log_navchat_memory*.log"))
    shard_logs = []
    overall_progress = None
    overall_total = None
    overall_eta = None

    if log_paths:
        if qa_paths and any("_shard_" in p.name for p in qa_paths):
            for log_path in log_paths:
                eta_sec, idx, total = _episode_eta(_parse_episode_markers(log_path), window=eta_window)
                shard_logs.append(
                    {
                        "label": log_path.stem,
                        "idx": idx,
                        "total": total,
                        "eta": _fmt_eta(eta_sec),
                    }
                )
        else:
            eta_sec, idx, total = _episode_eta(_parse_episode_markers(log_paths[-1]), window=eta_window)
            overall_progress = idx
            overall_total = total
            overall_eta = _fmt_eta(eta_sec)

    return {
        "exp_dir": exp_dir,
        "name": _display_name(exp_dir.name),
        "qa_covered": _covered_count(qa_rows),
        "nav_covered": _covered_count(nav_rows),
        "qa_total": qa_total,
        "nav_total": nav_total,
        "qa_token_f1": qa_tok_f1,
        "qa_llm": qa_llm,
        "nav_sel": nav_sel,
        "nav_geo": nav_geo,
        "nav_success": nav_success,
        "episode_progress": overall_progress,
        "episode_total": overall_total,
        "episode_eta": overall_eta,
        "shards": shard_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report DialogMem experiment progress, coverage, shard status, and partial metrics."
    )
    parser.add_argument(
        "--results_root",
        default="/path/to/project/results_smoke",
        help="Root directory containing experiment outputs",
    )
    parser.add_argument(
        "--exp_dirs",
        nargs="*",
        help="Specific experiment directories. If omitted, scan results_root for exp_eval_navchat_memory_suite*",
    )
    parser.add_argument("--qa_total", type=int, default=16455)
    parser.add_argument("--nav_total", type=int, default=12719)
    parser.add_argument(
        "--item_manifest",
        default="",
        help="Optional fixed manifest. If provided, coverage and metrics are computed only on manifest items.",
    )
    parser.add_argument("--eta_window", type=int, default=5)
    parser.add_argument(
        "--only_active",
        action="store_true",
        help="Hide experiments with no logs and no result files",
    )
    args = parser.parse_args()

    if args.exp_dirs:
        exp_dirs = [Path(p) for p in args.exp_dirs]
    else:
        root = Path(args.results_root)
        exp_dirs = sorted(root.glob("exp_eval_navchat_memory_suite*"))

    manifest = _load_manifest(args.item_manifest)
    qa_total = len(manifest["qa"]) if args.item_manifest else args.qa_total
    nav_total = len(manifest["nav"]) if args.item_manifest else args.nav_total

    reports = []
    for exp_dir in exp_dirs:
        if not exp_dir.is_dir():
            continue
        report = _report_one(
            exp_dir,
            qa_total,
            nav_total,
            args.eta_window,
            manifest=manifest if args.item_manifest else None,
        )
        if args.only_active:
            has_progress = (
                report["qa_covered"] > 0
                or report["nav_covered"] > 0
                or report["episode_progress"] is not None
                or bool(report["shards"])
            )
            if not has_progress:
                continue
        reports.append(report)

    print("| Experiment | QA | Nav | QA F1 | QA LLM | Nav Sel | Nav Geo | Episode | ETA |")
    print("| ---------- | --:| ---:| -----:| ------:| -------:| -------:| ------- | --- |")
    for r in reports:
        episode = "--"
        if r["episode_progress"] is not None and r["episode_total"] is not None:
            episode = f"{r['episode_progress']}/{r['episode_total']}"
        elif r["shards"]:
            parts = []
            for shard in r["shards"]:
                if shard["idx"] is not None and shard["total"] is not None:
                    parts.append(
                        f"{shard['label'].replace('log_navchat_memory_', '')}:{shard['idx']}/{shard['total']}"
                    )
            episode = "; ".join(parts) if parts else "--"
        eta = r["episode_eta"] if r["episode_eta"] is not None else (
            "; ".join(
                f"{shard['label'].replace('log_navchat_memory_', '')}:{shard['eta']}"
                for shard in r["shards"]
            ) if r["shards"] else "--"
        )
        print(
            f"| {r['name']} | {r['qa_covered']}/{r['qa_total']} | {r['nav_covered']}/{r['nav_total']} | "
            f"{_fmt_float(r['qa_token_f1'])} | {_fmt_float(r['qa_llm'])} | "
            f"{_fmt_float(r['nav_sel'])} | {_fmt_float(r['nav_geo'])} | {episode} | {eta} |"
        )


if __name__ == "__main__":
    main()
