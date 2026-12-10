#!/usr/bin/env python3
"""Create a fixed diagnostic subset for NavChat memory experiments.

The subset is intended for expensive model comparisons (for example OpenAI/Gemini
probes) where we want coverage of the main analysis axes without evaluating every
QA/navigation item.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _object_category(object_id: str | None) -> str:
    if not object_id:
        return "unknown"
    return str(object_id).rsplit("_", 1)[0] or "unknown"


def _phase1_goal_count(episode: str | None) -> int:
    if not episode:
        return 0
    suffix = str(episode).rsplit("_", 1)[-1]
    if suffix.endswith("g") and suffix[:-1].isdigit():
        return int(suffix[:-1])
    return 0


def _phase1_goal_bucket(num_goals: int) -> str:
    if num_goals <= 0:
        return "unknown"
    if num_goals <= 6:
        return "short_5_6g"
    if num_goals <= 9:
        return "medium_7_9g"
    return "long_10g_plus"


def _cue_domains(item: Dict[str, Any]) -> Tuple[str, ...]:
    cue = item.get("retrieval_cue") or {}
    return tuple(sorted(str(v) for v in _as_list(cue.get("domains")) if v))


def _cue_types(item: Dict[str, Any]) -> Tuple[str, ...]:
    cue = item.get("retrieval_cue") or {}
    return tuple(sorted(str(v) for v in _as_list(cue.get("types")) if v))


def _is_compositional(item: Dict[str, Any]) -> bool:
    cue = item.get("retrieval_cue") or {}
    return bool(cue.get("compositional")) or len(_cue_domains(item)) > 1 or len(_cue_types(item)) > 1


def _evidence_has_dialogue_source(evidence: Sequence[Dict[str, Any]]) -> bool:
    for ev in evidence or []:
        source_file = str(ev.get("source_file") or "").lower()
        source_section = str(ev.get("source_section") or "").lower()
        if "dialogue" in source_file or "dialogue" in source_section:
            return True
    return False


def _evidence_text_blob(evidence: Sequence[Dict[str, Any]]) -> str:
    return " ".join(str(ev.get("evidence_text") or "") for ev in evidence or [])


def _item_has_dynamic(item: Dict[str, Any]) -> bool:
    fields = list(_cue_types(item))
    fields.append(str(item.get("answer_cue_type") or ""))
    for section in ("retrieval_evidence", "answer_evidence", "evidence"):
        for ev in item.get(section) or []:
            fields.append(str(ev.get("fact_type") or ""))
            fields.append(str(ev.get("evidence_text") or ""))
    return any("dynamic" in value.lower() or "correction" in value.lower() or "previously" in value.lower() for value in fields)


def _load_category_counts(episode_dir: Path) -> Counter:
    metadata_path = episode_dir / "episode_object_social_metadata_with_perceptual.json"
    counts: Counter = Counter()
    if metadata_path.exists():
        metadata = _read_json(metadata_path)
        for obj in metadata.get("objects") or []:
            counts[_object_category(obj.get("object_id"))] += 1
    return counts


def _load_visible_but_not_actionable(
    result_paths: Sequence[Path],
) -> Set[Tuple[str, str]]:
    selected: Set[Tuple[str, str]] = set()
    for path in result_paths:
        if not path.exists():
            continue
        try:
            rows = _read_json(path)
        except Exception:
            continue
        for row in rows:
            if (
                row.get("target_visible_from_selected_frame_semantic") is True
                and row.get("navigation_success") is False
            ):
                episode = row.get("episode")
                spec_id = row.get("spec_id")
                if episode and spec_id:
                    selected.add((str(episode), str(spec_id)))
    return selected


def _load_benchmark_items(benchmark_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    qa_items: List[Dict[str, Any]] = []
    nav_items: List[Dict[str, Any]] = []
    for episode_dir in sorted(p for p in benchmark_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        category_counts = _load_category_counts(episode_dir)
        episode = episode_dir.name

        qa_path = episode_dir / "qa.json"
        if qa_path.exists():
            qa_data = _read_json(qa_path)
            for index, item in enumerate(qa_data.get("qa") or []):
                object_id = item.get("object_id_ref") or (item.get("target_metadata") or {}).get("object_id")
                category = _object_category(object_id)
                item_copy = dict(item)
                item_copy["_task"] = "qa"
                item_copy["_episode"] = episode
                item_copy["_item_index"] = index
                item_copy["_target_object_id"] = object_id
                item_copy["_target_category"] = category
                item_copy["_same_category_count"] = int(category_counts.get(category, 0))
                item_copy["_phase1_goal_count"] = _phase1_goal_count(episode)
                item_copy["_phase1_goal_bucket"] = _phase1_goal_bucket(item_copy["_phase1_goal_count"])
                qa_items.append(item_copy)

        nav_path = episode_dir / "navigation_instructions.json"
        if nav_path.exists():
            nav_data = _read_json(nav_path)
            for index, item in enumerate(nav_data.get("instructions") or []):
                object_id = item.get("object_id") or (item.get("target_metadata") or {}).get("object_id")
                category = _object_category(object_id)
                item_copy = dict(item)
                item_copy["_task"] = "nav"
                item_copy["_episode"] = episode
                item_copy["_item_index"] = index
                item_copy["_target_object_id"] = object_id
                item_copy["_target_category"] = category
                item_copy["_same_category_count"] = int(category_counts.get(category, 0))
                item_copy["_phase1_goal_count"] = _phase1_goal_count(episode)
                item_copy["_phase1_goal_bucket"] = _phase1_goal_bucket(item_copy["_phase1_goal_count"])
                nav_items.append(item_copy)

    return qa_items, nav_items


def _qa_labels(item: Dict[str, Any]) -> Set[str]:
    domains = set(_cue_domains(item))
    types = set(_cue_types(item))
    answer_domain = str(item.get("answer_domain") or "unknown")
    labels: Set[str] = set()
    labels.update(f"retrieval_domain:{domain}" for domain in domains)
    labels.update(f"retrieval_type:{cue_type}" for cue_type in types)
    labels.add(f"answer_domain:{answer_domain}")
    if _is_compositional(item):
        labels.add("compositional")
    else:
        labels.add("single_cue")
    if _item_has_dynamic(item):
        labels.add("dynamic")
    if answer_domain and answer_domain != "unknown" and answer_domain not in domains:
        labels.add("retrieval_answer_mismatch")
    if _evidence_has_dialogue_source(item.get("answer_evidence") or []):
        labels.add("answer_verbalized")
    else:
        labels.add("answer_not_verbalized")
    if _evidence_has_dialogue_source(item.get("retrieval_evidence") or []):
        labels.add("retrieval_verbalized")
    else:
        labels.add("retrieval_not_verbalized")
    if int(item.get("_same_category_count") or 0) > 1:
        labels.add("same_category_distractor")
    else:
        labels.add("no_same_category_distractor")
    labels.add(f"phase1_goal_bucket:{item.get('_phase1_goal_bucket') or 'unknown'}")
    return labels


def _nav_labels(item: Dict[str, Any], visible_but_not_actionable: Set[Tuple[str, str]]) -> Set[str]:
    domains = set(_cue_domains(item))
    types = set(_cue_types(item))
    labels: Set[str] = set()
    labels.update(f"retrieval_domain:{domain}" for domain in domains)
    labels.update(f"retrieval_type:{cue_type}" for cue_type in types)
    if _is_compositional(item):
        labels.add("compositional")
    else:
        labels.add("single_cue")
    if _item_has_dynamic(item):
        labels.add("dynamic")
    if int(item.get("_same_category_count") or 0) > 1:
        labels.add("same_category_distractor")
    else:
        labels.add("no_same_category_distractor")
    if (str(item.get("_episode")), str(item.get("spec_id"))) in visible_but_not_actionable:
        labels.add("visible_but_not_actionable")
    labels.add(f"phase1_goal_bucket:{item.get('_phase1_goal_bucket') or 'unknown'}")
    return labels


def _select_diagnostic_subset(
    items: List[Dict[str, Any]],
    *,
    labels_by_key: Dict[Tuple[str, str], Set[str]],
    quotas: Dict[str, int],
    total: int,
    seed: int,
    scene_cap: int = 0,
    episode_cap: int = 0,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    remaining = list(items)
    rng.shuffle(remaining)
    selected: List[Dict[str, Any]] = []
    selected_keys: Set[Tuple[str, str]] = set()
    counts: Counter = Counter()
    scene_counts: Counter = Counter()
    episode_counts: Counter = Counter()

    def scene_id(item: Dict[str, Any]) -> str:
        episode = str(item.get("_episode") or "")
        return episode.rsplit("_", 2)[0] if "_" in episode else episode

    def can_add(item: Dict[str, Any], *, enforce_caps: bool = True) -> bool:
        if not enforce_caps:
            return True
        episode = str(item.get("_episode") or "")
        if scene_cap and scene_counts[scene_id(item)] >= scene_cap:
            return False
        if episode_cap and episode_counts[episode] >= episode_cap:
            return False
        return True

    def add_item(item: Dict[str, Any]) -> None:
        key = (str(item.get("_episode")), str(item.get("spec_id")))
        selected.append(item)
        selected_keys.add(key)
        counts.update(labels_by_key.get(key, set()))
        scene_counts[scene_id(item)] += 1
        episode_counts[str(item.get("_episode") or "")] += 1

    # First pass: satisfy each quota by scanning shuffled candidates once per
    # diagnostic label. This is much faster than repeatedly re-scoring all items
    # and still gives balanced coverage because labels intentionally overlap.
    quota_order = sorted(
        quotas,
        key=lambda label: (
            0 if label.startswith("phase1_goal_bucket:") else 1,
            {"phase1_goal_bucket:long_10g_plus": 0, "phase1_goal_bucket:medium_7_9g": 1, "phase1_goal_bucket:short_5_6g": 2}.get(label, 99),
            -quotas[label],
            label,
        ),
    )
    for label in quota_order:
        if len(selected) >= total:
            break
        if counts[label] >= quotas[label]:
            continue
        for item in remaining:
            if len(selected) >= total or counts[label] >= quotas[label]:
                break
            key = (str(item.get("_episode")), str(item.get("spec_id")))
            if key in selected_keys:
                continue
            if label not in labels_by_key.get(key, set()):
                continue
            if not can_add(item):
                continue
            add_item(item)

    if len(selected) < total:
        for item in remaining:
            key = (str(item.get("_episode")), str(item.get("spec_id")))
            if key in selected_keys:
                continue
            if not can_add(item):
                continue
            add_item(item)
            if len(selected) >= total:
                break

    # If strict caps make the requested size impossible, fill the tail while keeping
    # the manifest size stable. This should be rare with moderate caps.
    if len(selected) < total:
        for item in remaining:
            key = (str(item.get("_episode")), str(item.get("spec_id")))
            if key in selected_keys:
                continue
            add_item(item)
            if len(selected) >= total:
                break

    return sorted(selected, key=lambda item: (str(item.get("_episode")), int(item.get("_item_index") or 0)))


def _manifest_entry(item: Dict[str, Any]) -> Dict[str, Any]:
    entry = {
        "episode": item.get("_episode"),
        "spec_id": item.get("spec_id"),
        "item_index": item.get("_item_index"),
        "target_object_id": item.get("_target_object_id"),
        "target_category": item.get("_target_category"),
        "same_category_count": item.get("_same_category_count"),
        "phase1_goal_count": item.get("_phase1_goal_count"),
        "phase1_goal_bucket": item.get("_phase1_goal_bucket"),
        "retrieval_domains": list(_cue_domains(item)),
        "retrieval_types": list(_cue_types(item)),
        "compositional": _is_compositional(item),
        "reasoning_difficulty": item.get("reasoning_difficulty"),
    }
    if item.get("_task") == "qa":
        entry.update(
            {
                "question": item.get("question"),
                "expected_answer": item.get("expected_answer"),
                "answer_domain": item.get("answer_domain"),
                "answer_cue_type": item.get("answer_cue_type"),
            }
        )
    else:
        entry.update({"instruction": item.get("instruction_en")})
    return entry


def _csv_row(item: Dict[str, Any], labels: Set[str]) -> Dict[str, Any]:
    row = _manifest_entry(item)
    row.update(
        {
            "task": item.get("_task"),
            "labels": ";".join(sorted(labels)),
            "dynamic": "dynamic" in labels,
            "same_category_distractor": "same_category_distractor" in labels,
            "answer_verbalized": "answer_verbalized" in labels,
            "retrieval_answer_mismatch": "retrieval_answer_mismatch" in labels,
            "visible_but_not_actionable": "visible_but_not_actionable" in labels,
        }
    )
    return row


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    priority = [
        "task",
        "episode",
        "spec_id",
        "item_index",
        "question",
        "instruction",
        "expected_answer",
        "target_object_id",
        "target_category",
        "same_category_count",
        "phase1_goal_count",
        "phase1_goal_bucket",
        "retrieval_domains",
        "retrieval_types",
        "answer_domain",
        "answer_cue_type",
        "compositional",
        "reasoning_difficulty",
        "dynamic",
        "same_category_distractor",
        "answer_verbalized",
        "retrieval_answer_mismatch",
        "visible_but_not_actionable",
        "labels",
    ]
    ordered = [f for f in priority if f in fieldnames] + [f for f in fieldnames if f not in priority]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ordered)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _label_table(rows: Sequence[Tuple[Dict[str, Any], Set[str]]], labels: Sequence[str]) -> str:
    lines = ["| label | count |", "|---|---:|"]
    for label in labels:
        count = sum(1 for _, item_labels in rows if label in item_labels)
        lines.append(f"| `{label}` | {count} |")
    return "\n".join(lines)


def _domain_table(rows: Sequence[Dict[str, Any]]) -> str:
    counter: Counter = Counter()
    for item in rows:
        domains = "+".join(_cue_domains(item)) or "unknown"
        counter[domains] += 1
    lines = ["| retrieval_domains | count |", "|---|---:|"]
    for key, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{key}` | {count} |")
    return "\n".join(lines)


def _scene_table(rows: Sequence[Dict[str, Any]], limit: int = 40) -> str:
    counter: Counter = Counter()
    for item in rows:
        episode = str(item.get("_episode") or "")
        scene = episode.rsplit("_", 2)[0] if "_" in episode else episode
        counter[scene] += 1
    lines = ["| scene | count |", "|---|---:|"]
    for scene, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]:
        lines.append(f"| `{scene}` | {count} |")
    return "\n".join(lines)


def _phase1_goal_table(rows: Sequence[Dict[str, Any]]) -> str:
    exact: Counter = Counter()
    buckets: Counter = Counter()
    for item in rows:
        exact[str(item.get("_phase1_goal_count") or 0)] += 1
        buckets[str(item.get("_phase1_goal_bucket") or "unknown")] += 1
    lines = ["| bucket | count |", "|---|---:|"]
    for bucket in ["short_5_6g", "medium_7_9g", "long_10g_plus", "unknown"]:
        if buckets.get(bucket):
            lines.append(f"| `{bucket}` | {buckets[bucket]} |")
    lines.append("")
    lines.extend(["| phase1_goals | count |", "|---|---:|"])
    for key, count in sorted(exact.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999):
        lines.append(f"| `{key}g` | {count} |")
    return "\n".join(lines)


def _parse_quota_string(text: str, total: int, default: Dict[str, int]) -> Dict[str, int]:
    if not text:
        return dict(default)
    quotas: Dict[str, int] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        key, value = part.split(":", 1)
        quotas[key.strip()] = int(value)
    if sum(quotas.values()) > total:
        raise ValueError(f"Goal bucket quotas exceed total={total}: {quotas}")
    return quotas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_qa", type=int, default=400)
    parser.add_argument("--num_nav", type=int, default=200)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--qa_scene_cap", type=int, default=18)
    parser.add_argument("--nav_scene_cap", type=int, default=9)
    parser.add_argument("--qa_episode_cap", type=int, default=5)
    parser.add_argument("--nav_episode_cap", type=int, default=3)
    parser.add_argument(
        "--qa_goal_bucket_quotas",
        default="",
        help="Comma-separated QA phase1 goal bucket quotas, e.g. short_5_6g:140,medium_7_9g:140,long_10g_plus:120.",
    )
    parser.add_argument(
        "--nav_goal_bucket_quotas",
        default="",
        help="Comma-separated nav phase1 goal bucket quotas, e.g. short_5_6g:70,medium_7_9g:70,long_10g_plus:60.",
    )
    parser.add_argument(
        "--visible_nav_results",
        nargs="*",
        default=[
            "3D-Mem/results_smoke/exp_eval_navchat_memory_suite_frames/navchat_nav_results.json",
            "3D-Mem/results_smoke/exp_eval_navchat_memory_suite_frames_dialogue/navchat_nav_results.json",
        ],
        help="Existing nav result files used only to tag visible-but-not-actionable candidates.",
    )
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    qa_items, nav_items = _load_benchmark_items(benchmark_dir)
    visible_not_actionable = _load_visible_but_not_actionable([Path(p) for p in args.visible_nav_results])

    qa_labels = {
        (str(item.get("_episode")), str(item.get("spec_id"))): _qa_labels(item)
        for item in qa_items
    }
    nav_labels = {
        (str(item.get("_episode")), str(item.get("spec_id"))): _nav_labels(item, visible_not_actionable)
        for item in nav_items
    }

    qa_quotas = {
        "dynamic": max(40, args.num_qa // 6),
        "compositional": max(80, args.num_qa // 4),
        "retrieval_answer_mismatch": max(80, args.num_qa // 4),
        "answer_domain:social": max(80, args.num_qa // 4),
        "retrieval_domain:episodic": max(60, args.num_qa // 6),
        "answer_not_verbalized": max(80, args.num_qa // 4),
        "same_category_distractor": max(80, args.num_qa // 4),
    }
    qa_goal_quotas = _parse_quota_string(
        args.qa_goal_bucket_quotas,
        args.num_qa,
        {
            "short_5_6g": args.num_qa // 3,
            "medium_7_9g": args.num_qa // 3,
            "long_10g_plus": args.num_qa - 2 * (args.num_qa // 3),
        },
    )
    qa_quotas.update({f"phase1_goal_bucket:{k}": v for k, v in qa_goal_quotas.items()})
    nav_quotas = {
        "dynamic": max(25, args.num_nav // 7),
        "compositional": max(40, args.num_nav // 4),
        "retrieval_domain:social": max(40, args.num_nav // 4),
        "retrieval_domain:episodic": max(35, args.num_nav // 5),
        "same_category_distractor": max(50, args.num_nav // 3),
        "visible_but_not_actionable": max(50, args.num_nav // 3),
    }
    nav_goal_quotas = _parse_quota_string(
        args.nav_goal_bucket_quotas,
        args.num_nav,
        {
            "short_5_6g": args.num_nav // 3,
            "medium_7_9g": args.num_nav // 3,
            "long_10g_plus": args.num_nav - 2 * (args.num_nav // 3),
        },
    )
    nav_quotas.update({f"phase1_goal_bucket:{k}": v for k, v in nav_goal_quotas.items()})

    selected_qa = _select_diagnostic_subset(
        qa_items,
        labels_by_key=qa_labels,
        quotas=qa_quotas,
        total=args.num_qa,
        seed=args.seed,
        scene_cap=args.qa_scene_cap,
        episode_cap=args.qa_episode_cap,
    )
    selected_nav = _select_diagnostic_subset(
        nav_items,
        labels_by_key=nav_labels,
        quotas=nav_quotas,
        total=args.num_nav,
        seed=args.seed + 1009,
        scene_cap=args.nav_scene_cap,
        episode_cap=args.nav_episode_cap,
    )

    manifest = {
        "schema_version": 1,
        "benchmark_dir": str(benchmark_dir),
        "seed": args.seed,
        "qa_scene_cap": args.qa_scene_cap,
        "nav_scene_cap": args.nav_scene_cap,
        "qa_episode_cap": args.qa_episode_cap,
        "nav_episode_cap": args.nav_episode_cap,
        "qa_goal_bucket_quotas": qa_goal_quotas,
        "nav_goal_bucket_quotas": nav_goal_quotas,
        "description": (
            "Fixed diagnostic subset for expensive VLM probes. Selected to cover "
            "social/dynamic/compositional cues, retrieval-answer mismatch, verbalized "
            "vs non-verbalized evidence, same-category distractors, and visible-but-not-actionable navigation cases."
        ),
        "qa": [_manifest_entry(item) for item in selected_qa],
        "nav": [_manifest_entry(item) for item in selected_nav],
    }
    _write_json(output_dir / "subset_items.json", manifest)

    qa_rows = [
        _csv_row(item, qa_labels[(str(item.get("_episode")), str(item.get("spec_id")))])
        for item in selected_qa
    ]
    nav_rows = [
        _csv_row(item, nav_labels[(str(item.get("_episode")), str(item.get("spec_id")))])
        for item in selected_nav
    ]
    _write_csv(output_dir / "subset_qa.csv", qa_rows)
    _write_csv(output_dir / "subset_nav.csv", nav_rows)

    qa_pairs = [
        (item, qa_labels[(str(item.get("_episode")), str(item.get("spec_id")))])
        for item in selected_qa
    ]
    nav_pairs = [
        (item, nav_labels[(str(item.get("_episode")), str(item.get("spec_id")))])
        for item in selected_nav
    ]
    summary = f"""# NavChat Diagnostic Experiment Subset

Benchmark: `{benchmark_dir}`

Seed: `{args.seed}`

Scene caps: QA `{args.qa_scene_cap}`, Nav `{args.nav_scene_cap}`.
Episode caps: QA `{args.qa_episode_cap}`, Nav `{args.nav_episode_cap}`.
Goal bucket quotas: QA `{qa_goal_quotas}`, Nav `{nav_goal_quotas}`.

This subset is intended for expensive model comparisons such as OpenAI GPT probes.
It keeps the item set fixed across memory backends and model backends.

## Size

| task | selected | available |
|---|---:|---:|
| QA | {len(selected_qa)} | {len(qa_items)} |
| Navigation | {len(selected_nav)} | {len(nav_items)} |

## QA Coverage

{_label_table(qa_pairs, list(qa_quotas))}

### QA Retrieval Domain Mix

{_domain_table(selected_qa)}

### QA Scene Distribution

{_scene_table(selected_qa)}

### QA Phase1 Goal Count Distribution

{_phase1_goal_table(selected_qa)}

## Navigation Coverage

{_label_table(nav_pairs, list(nav_quotas))}

### Navigation Retrieval Domain Mix

{_domain_table(selected_nav)}

### Navigation Scene Distribution

{_scene_table(selected_nav)}

### Navigation Phase1 Goal Count Distribution

{_phase1_goal_table(selected_nav)}

## Files

- `subset_items.json`: manifest for exact replay by `(episode, spec_id)`.
- `subset_qa.csv`: human-readable QA subset with diagnostic labels.
- `subset_nav.csv`: human-readable navigation subset with diagnostic labels.

## Notes

- `answer_verbalized` is a source-based proxy: answer evidence is marked verbalized when its evidence source is dialogue metadata/dialogue turns.
- `visible_but_not_actionable` is tagged from existing raw-frame navigation results when a target was visible from the selected frame but final navigation failed.
- Some labels overlap by design; the subset prioritizes diagnostic coverage over mutually exclusive buckets.
"""
    (output_dir / "subset_summary.md").write_text(summary, encoding="utf-8")

    print(f"Wrote subset: QA={len(selected_qa)} Nav={len(selected_nav)} -> {output_dir}")


if __name__ == "__main__":
    main()
