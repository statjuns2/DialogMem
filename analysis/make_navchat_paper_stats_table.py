#!/usr/bin/env python3
"""Generate paper-facing dataset statistics tables for NavChat memory benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def _markdown_table(rows: List[Dict[str, Any]], cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", default="/path/to/benchmark")
    parser.add_argument("--analysis_dir", default="3D-Mem/results_analysis/navchat_memory_suite_keyframe_delayed_dynamic")
    parser.add_argument("--output_dir", default="3D-Mem/results_analysis/navchat_memory_suite_keyframe_delayed_dynamic/paper_stats")
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    analysis_dir = Path(args.analysis_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_stats = _load_json(analysis_dir / "dataset_stats.json")
    episode_rows = list(csv.DictReader((analysis_dir / "episode_ambiguity_metadata.csv").open(encoding="utf-8")))

    episode_dirs = sorted(p for p in benchmark_dir.iterdir() if p.is_dir() and not p.name.startswith("_"))
    num_episodes = len(episode_dirs)
    scene_ids = {p.name.rsplit("_", 2)[0] for p in episode_dirs}

    dialogue_turn_counts: List[int] = []
    speaker_counts: List[int] = []
    qa_per_episode: List[int] = []
    nav_per_episode: List[int] = []
    phase1_goal_counts: List[int] = []

    for ep_dir in episode_dirs:
        dialogue = _load_json(ep_dir / "dialogue_metadata.json")
        turns = dialogue.get("turns", []) if isinstance(dialogue, dict) else []
        dialogue_turn_counts.append(len(turns))
        speaker_counts.append(
            len({(t.get("speaker_person_id") or t.get("speaker")) for t in turns if isinstance(t, dict)})
        )

        qa_data = _load_json(ep_dir / "qa.json")
        qa_items = qa_data.get("qa", []) if isinstance(qa_data, dict) else qa_data
        qa_per_episode.append(len(qa_items))

        nav_data = _load_json(ep_dir / "navigation_instructions.json")
        nav_items = nav_data.get("instructions") or nav_data.get("navigation_instructions") or nav_data.get("navigation") or []
        nav_per_episode.append(len(nav_items))

        info = _load_json(ep_dir / "episode_info.json")
        phase1_goal_counts.append(len(info.get("phase1_goals", [])))

    valid_episode_rows = [
        r for r in episode_rows
        if r.get("episode") and not str(r.get("episode")).startswith("_")
    ]
    duplicate_eps = sum(str(r.get("has_duplicate_category")).lower() == "true" for r in valid_episode_rows)
    strong_dup_eps = sum(str(r.get("has_3plus_same_category")).lower() == "true" for r in valid_episode_rows)

    main_rows = [
        {"statistic": "Scenes", "value": len(scene_ids)},
        {"statistic": "Episodes", "value": num_episodes},
        {"statistic": "QA items", "value": dataset_stats["num_qa_items"]},
        {"statistic": "Navigation items", "value": dataset_stats["num_navigation_items"]},
        {"statistic": "Avg. QA per episode", "value": round(mean(qa_per_episode), 1)},
        {"statistic": "Avg. navigation items per episode", "value": round(mean(nav_per_episode), 1)},
        {"statistic": "Avg. dialogue turns per episode", "value": round(mean(dialogue_turn_counts), 1)},
        {"statistic": "Avg. unique speakers per episode", "value": round(mean(speaker_counts), 1)},
        {"statistic": "Avg. phase1 goals per episode", "value": round(mean(phase1_goal_counts), 1)},
        {"statistic": "Phase1 goals range", "value": f"{min(phase1_goal_counts)}-{max(phase1_goal_counts)}"},
        {"statistic": "Episodes with same-category distractors", "value": f"{duplicate_eps} ({_pct(duplicate_eps, num_episodes)}%)"},
        {"statistic": "Episodes with 3+ same-category targets", "value": f"{strong_dup_eps} ({_pct(strong_dup_eps, num_episodes)}%)"},
    ]

    dist_rows: List[Dict[str, Any]] = []
    for split, total, values in [
        ("QA cue domains", dataset_stats["num_qa_items"], dataset_stats["qa_cue_domains"]),
        ("Navigation cue domains", dataset_stats["num_navigation_items"], dataset_stats["nav_cue_domains"]),
        ("QA difficulty", dataset_stats["num_qa_items"], dataset_stats["qa_reasoning_difficulty"]),
        ("Navigation difficulty", dataset_stats["num_navigation_items"], dataset_stats["nav_reasoning_difficulty"]),
        ("QA compositionality", dataset_stats["num_qa_items"], dataset_stats["qa_compositionality"]),
        ("Navigation compositionality", dataset_stats["num_navigation_items"], dataset_stats["nav_compositionality"]),
        ("QA answer domains", dataset_stats["num_qa_items"], dataset_stats["qa_answer_domains"]),
        ("Episode phase1 goal buckets", num_episodes, dataset_stats["episode_phase1_goal_buckets"]),
    ]:
        for key, count in values.items():
            dist_rows.append(
                {
                    "group": split,
                    "label": key,
                    "count": count,
                    "percent": _pct(int(count), int(total)),
                }
            )

    summary = {
        "scenes": len(scene_ids),
        "episodes": num_episodes,
        "qa_items": dataset_stats["num_qa_items"],
        "navigation_items": dataset_stats["num_navigation_items"],
        "avg_dialogue_turns_per_episode": round(mean(dialogue_turn_counts), 3),
        "avg_unique_speakers_per_episode": round(mean(speaker_counts), 3),
        "avg_phase1_goals_per_episode": round(mean(phase1_goal_counts), 3),
    }

    (output_dir / "paper_dataset_stats_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_csv(output_dir / "paper_dataset_stats_main.csv", main_rows)
    _write_csv(output_dir / "paper_dataset_stats_distributions.csv", dist_rows)

    md = f"""# NavChat Dataset Statistics

## Main Table

{_markdown_table(main_rows, ["statistic", "value"])}

## Distribution Summary

{_markdown_table(dist_rows, ["group", "label", "count", "percent"])}
"""
    (output_dir / "paper_dataset_stats_table.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
