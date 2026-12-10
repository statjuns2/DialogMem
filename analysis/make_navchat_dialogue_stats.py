#!/usr/bin/env python3
"""Generate paper-facing dialogue composition statistics for NavChat benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List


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


def _timing_case(turn: Dict[str, Any]) -> str:
    content_ids = [str(x) for x in (turn.get("content_object_ids") or []) if x]
    visible_ids = {str(x) for x in (turn.get("visible_object_ids") or []) if x}
    temporal_note = str(turn.get("temporal_note") or "").lower()
    if not content_ids:
        return "no_object_reference"
    if "desync" in temporal_note or "not_yet_visible" in temporal_note:
        return "mismatched"
    if all(obj_id in visible_ids for obj_id in content_ids):
        return "aligned"
    return "mismatched"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", default="/path/to/benchmark")
    parser.add_argument("--output_dir", default="3D-Mem/results_analysis/navchat_memory_suite_keyframe_delayed_dynamic/dialogue_stats")
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    episode_dirs = sorted(p for p in benchmark_dir.iterdir() if p.is_dir() and not p.name.startswith("_"))

    num_episodes = len(episode_dirs)
    turn_counts: List[int] = []
    speaker_counts: List[int] = []
    turn_type_counter: Counter[str] = Counter()
    temporal_note_counter: Counter[str] = Counter()
    fact_kind_counter: Counter[str] = Counter()
    fact_type_counter: Counter[str] = Counter()
    timing_counter: Counter[str] = Counter()
    turns_with_fact_refs = 0
    turns_with_object_refs = 0
    nav_turns = 0
    question_answer_turns = 0
    total_turns = 0

    for ep_dir in episode_dirs:
        data = _load_json(ep_dir / "dialogue_metadata.json")
        turns = data.get("turns", []) if isinstance(data, dict) else []
        total_turns += len(turns)
        turn_counts.append(len(turns))
        speaker_counts.append(
            len({(t.get("speaker_person_id") or t.get("speaker")) for t in turns if isinstance(t, dict)})
        )

        for turn in turns:
            if not isinstance(turn, dict):
                continue
            turn_type = str(turn.get("turn_type") or "unknown")
            turn_type_counter[turn_type] += 1
            temporal_note_counter[str(turn.get("temporal_note") or "unknown")] += 1
            if turn_type == "nav_instruct":
                nav_turns += 1
            if turn_type in {"robot_question", "robot_ack", "nav_check", "qa_followup"}:
                question_answer_turns += 1
            if turn.get("fact_refs"):
                turns_with_fact_refs += 1
            if turn.get("content_object_ids"):
                turns_with_object_refs += 1
            timing_counter[_timing_case(turn)] += 1
            for fact_ref in turn.get("fact_refs") or []:
                if not isinstance(fact_ref, dict):
                    continue
                kind = str(fact_ref.get("kind") or "unknown")
                fact_kind_counter[kind] += 1
                fact_type = fact_ref.get("type") or (fact_ref.get("payload") or {}).get("target_fact_type") or "unknown"
                fact_type_counter[str(fact_type)] += 1

    main_rows = [
        {"statistic": "Episodes", "value": num_episodes},
        {"statistic": "Total dialogue turns", "value": total_turns},
        {"statistic": "Avg. turns per episode", "value": round(mean(turn_counts), 1)},
        {"statistic": "Turns range", "value": f"{min(turn_counts)}-{max(turn_counts)}"},
        {"statistic": "Avg. unique speakers per episode", "value": round(mean(speaker_counts), 1)},
        {"statistic": "Speaker range", "value": f"{min(speaker_counts)}-{max(speaker_counts)}"},
        {"statistic": "Turns with fact grounding", "value": f"{turns_with_fact_refs} ({_pct(turns_with_fact_refs, total_turns)}%)"},
        {"statistic": "Turns with object references", "value": f"{turns_with_object_refs} ({_pct(turns_with_object_refs, total_turns)}%)"},
        {"statistic": "Navigation instruction turns", "value": f"{nav_turns} ({_pct(nav_turns, total_turns)}%)"},
        {"statistic": "Robot/interaction turns", "value": f"{question_answer_turns} ({_pct(question_answer_turns, total_turns)}%)"},
    ]

    dist_rows: List[Dict[str, Any]] = []
    for group, counter in [
        ("Turn type", turn_type_counter),
        ("Timing alignment", timing_counter),
        ("Fact kind", fact_kind_counter),
        ("Fact type", fact_type_counter),
    ]:
        for label, count in counter.most_common():
            dist_rows.append(
                {
                    "group": group,
                    "label": label,
                    "count": count,
                    "percent": _pct(count, total_turns if group in {"Turn type", "Timing alignment"} else sum(counter.values())),
                }
            )

    summary = {
        "episodes": num_episodes,
        "total_turns": total_turns,
        "avg_turns_per_episode": round(mean(turn_counts), 3),
        "avg_unique_speakers_per_episode": round(mean(speaker_counts), 3),
        "turns_with_fact_grounding": turns_with_fact_refs,
        "turns_with_object_references": turns_with_object_refs,
    }

    (output_dir / "dialogue_stats_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_csv(output_dir / "dialogue_stats_main.csv", main_rows)
    _write_csv(output_dir / "dialogue_stats_distributions.csv", dist_rows)

    md = f"""# NavChat Dialogue Composition Statistics

## Term Definitions

- `turn`: one utterance in `dialogue_metadata.json`, including both human and robot speech.
- `unique speakers per episode`: the number of distinct `speaker_person_id` values appearing in an episode dialogue.
- `fact grounding`: a turn has at least one entry in `fact_refs`, meaning the utterance is linked to structured source facts.
- `object reference`: a turn has non-empty `content_object_ids`, meaning it refers to one or more concrete object instances.
- `navigation instruction turn`: a turn whose `turn_type` is `nav_instruct`.
- `robot/interaction turn`: robot-side interaction turns such as acknowledgements, arrival checks, and clarification exchanges.
- `turn type`: the surface-role label stored in `turn_type`, e.g. `user_recall_info`, `nav_instruct`, `observed_along_path`, `dynamic_update`.
- `fact kind`: the source memory family attached in `fact_refs.kind`, e.g. `perceptual`, `social`, or `dynamic`.
- `fact type`: the fine-grained fact category attached in `fact_refs.type` or dynamic payload target type, e.g. `attribute`, `relation`, `alias`, `routine_use`, `dynamics`.
- `timing alignment`: whether the object mentioned in a turn is visible at the turn's observation time.
- `aligned`: all referenced content objects are visible in the current turn observation.
- `mismatched`: the turn refers to an object that is not visible at that moment, or the metadata explicitly marks temporal desynchronization such as `recall_may_desync_from_visible` or `not_yet_visible`.
- `no_object_reference`: the turn does not contain a concrete object reference.

## Main Table

{_markdown_table(main_rows, ["statistic", "value"])}

## Distribution Summary

{_markdown_table(dist_rows, ["group", "label", "count", "percent"])}
"""
    (output_dir / "dialogue_stats_table.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
