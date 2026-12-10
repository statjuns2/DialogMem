#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Set, Tuple


DEFAULT_SOURCE = "episode_object_social_metadata_with_perceptual.json"


def normalize_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def iter_episode_dirs(root: Path) -> Iterable[Path]:
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "qa.json").exists() and (path / "navigation_instructions.json").exists():
            yield path


def evidence_signatures(
    evidence: Iterable[Dict[str, Any]],
    *,
    source_filter: str | None,
    text_only: bool,
) -> List[Tuple[str, ...]]:
    signatures = []
    for ev in evidence or []:
        if source_filter is not None and str(ev.get("source_file") or "") != source_filter:
            continue
        normalized_text = normalize_text(ev.get("evidence_text") or "")
        if text_only:
            signatures.append((normalized_text,))
        else:
            signatures.append((str(ev.get("fact_type") or ""), normalized_text))
    return signatures


def collision_signatures_from_nav_items(
    items: List[Dict[str, Any]],
    *,
    source_filter: str | None,
    text_only: bool,
) -> Dict[Tuple[str, ...], Set[str]]:
    signature_to_objects: DefaultDict[Tuple[str, ...], Set[str]] = defaultdict(set)
    for item in items:
        object_id = str(item.get("object_id") or "")
        for signature in evidence_signatures(item.get("evidence") or [], source_filter=source_filter, text_only=text_only):
            signature_to_objects[signature].add(object_id)
    return {sig: obj_ids for sig, obj_ids in signature_to_objects.items() if len(obj_ids) > 1}


def collision_signatures_from_qa_items(
    items: List[Dict[str, Any]],
    *,
    source_filter: str | None,
    text_only: bool,
) -> Dict[Tuple[str, ...], Set[str]]:
    signature_to_objects: DefaultDict[Tuple[str, ...], Set[str]] = defaultdict(set)
    for item in items:
        object_id = str(item.get("object_id_ref") or "")
        for signature in evidence_signatures(
            item.get("retrieval_evidence") or [],
            source_filter=source_filter,
            text_only=text_only,
        ):
            signature_to_objects[signature].add(object_id)
    return {sig: obj_ids for sig, obj_ids in signature_to_objects.items() if len(obj_ids) > 1}


def signature_payload(signature: Tuple[str, ...], text_only: bool) -> Dict[str, str]:
    if text_only:
        return {"evidence_text": signature[0]}
    return {"fact_type": signature[0], "evidence_text": signature[1]}


def detect_nav_ambiguous_items(
    items: List[Dict[str, Any]],
    *,
    source_filter: str | None,
    text_only: bool,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, ...], Set[str]]]:
    collisions = collision_signatures_from_nav_items(items, source_filter=source_filter, text_only=text_only)
    ambiguous = []
    for item in items:
        matched = []
        for signature in evidence_signatures(item.get("evidence") or [], source_filter=source_filter, text_only=text_only):
            if signature in collisions:
                row = signature_payload(signature, text_only)
                row["colliding_object_ids"] = sorted(collisions[signature])
                matched.append(row)
        if matched:
            ambiguous.append(
                {
                    "spec_id": item.get("spec_id"),
                    "instruction_en": item.get("instruction_en"),
                    "object_id": item.get("object_id"),
                    "goal_id": item.get("goal_id"),
                    "matched_collision_facts": matched,
                }
            )
    return ambiguous, collisions


def detect_qa_ambiguous_items(
    items: List[Dict[str, Any]],
    *,
    source_filter: str | None,
    text_only: bool,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, ...], Set[str]]]:
    collisions = collision_signatures_from_qa_items(items, source_filter=source_filter, text_only=text_only)
    ambiguous = []
    for item in items:
        matched = []
        for signature in evidence_signatures(
            item.get("retrieval_evidence") or [],
            source_filter=source_filter,
            text_only=text_only,
        ):
            if signature in collisions:
                row = signature_payload(signature, text_only)
                row["colliding_object_ids"] = sorted(collisions[signature])
                matched.append(row)
        if matched:
            ambiguous.append(
                {
                    "spec_id": item.get("spec_id"),
                    "question": item.get("question"),
                    "object_id_ref": item.get("object_id_ref"),
                    "goal_id_ref": item.get("goal_id_ref"),
                    "matched_collision_facts": matched,
                }
            )
    return ambiguous, collisions


def build_episode_report(ep_dir: Path, *, source_filter: str | None, text_only: bool) -> Dict[str, Any]:
    nav_items = json.loads((ep_dir / "navigation_instructions.json").read_text(encoding="utf-8"))["instructions"]
    qa_items = json.loads((ep_dir / "qa.json").read_text(encoding="utf-8"))["qa"]

    nav_ambiguous, nav_collisions = detect_nav_ambiguous_items(
        nav_items,
        source_filter=source_filter,
        text_only=text_only,
    )
    qa_ambiguous, qa_collisions = detect_qa_ambiguous_items(
        qa_items,
        source_filter=source_filter,
        text_only=text_only,
    )

    return {
        "episode": ep_dir.name,
        "nav_collision_signatures": [
            {**signature_payload(signature, text_only), "object_ids": sorted(object_ids)}
            for signature, object_ids in sorted(nav_collisions.items())
        ],
        "qa_collision_signatures": [
            {**signature_payload(signature, text_only), "object_ids": sorted(object_ids)}
            for signature, object_ids in sorted(qa_collisions.items())
        ],
        "ambiguous_nav_items": nav_ambiguous,
        "ambiguous_qa_items": qa_ambiguous,
    }


def summarize(reports: List[Dict[str, Any]], sample_limit: int) -> None:
    nav_groups = sum(1 for r in reports if r["ambiguous_nav_items"])
    qa_groups = sum(1 for r in reports if r["ambiguous_qa_items"])
    total_nav_items = sum(len(r["ambiguous_nav_items"]) for r in reports)
    total_qa_items = sum(len(r["ambiguous_qa_items"]) for r in reports)
    print("== Metadata-collision ambiguity report")
    print(f"episodes_with_ambiguous_nav: {nav_groups}")
    print(f"episodes_with_ambiguous_qa: {qa_groups}")
    print(f"ambiguous_nav_items: {total_nav_items}")
    print(f"ambiguous_qa_items: {total_qa_items}")
    ranked = sorted(
        reports,
        key=lambda r: (
            -(len(r["ambiguous_nav_items"]) + len(r["ambiguous_qa_items"])),
            r["episode"],
        ),
    )
    shown = 0
    for report in ranked:
        nav_n = len(report["ambiguous_nav_items"])
        qa_n = len(report["ambiguous_qa_items"])
        if nav_n == 0 and qa_n == 0:
            continue
        shown += 1
        print(f"-- episode {report['episode']}: nav={nav_n}, qa={qa_n}")
        if report["nav_collision_signatures"]:
            print("  nav collision facts:")
            for row in report["nav_collision_signatures"][:3]:
                if "fact_type" in row:
                    print(f"    - {row['fact_type']}: {row['evidence_text']} -> {row['object_ids']}")
                else:
                    print(f"    - {row['evidence_text']} -> {row['object_ids']}")
        if report["qa_collision_signatures"]:
            print("  qa retrieval collision facts:")
            for row in report["qa_collision_signatures"][:3]:
                if "fact_type" in row:
                    print(f"    - {row['fact_type']}: {row['evidence_text']} -> {row['object_ids']}")
                else:
                    print(f"    - {row['evidence_text']} -> {row['object_ids']}")
        if shown >= sample_limit:
            break


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Detect within-episode ambiguous Nav/QA items caused by shared metadata content from "
            "episode_object_social_metadata_with_perceptual.json."
        ),
        epilog=(
            "Example:\n"
            "  python tools/detect_metadata_collision_items.py \\\n"
            "    --benchmark_dir data/navchat_/path/to/benchmark \\\n"
            "    --write_json\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--benchmark_dir",
        default="data/navchat_/path/to/benchmark",
        help="Path to benchmark root with episode QA/Nav JSON files",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=15,
        help="How many episodes with ambiguity to print",
    )
    parser.add_argument(
        "--all_sources",
        action="store_true",
        help="Do not restrict evidence to a specific source_file",
    )
    parser.add_argument(
        "--text_only",
        action="store_true",
        help="Use only normalized evidence_text as the collision signature",
    )
    parser.add_argument(
        "--write_json",
        action="store_true",
        help="Write full per-episode report JSON next to the benchmark root",
    )
    args = parser.parse_args()

    root = Path(args.benchmark_dir)
    source_filter = None if args.all_sources else DEFAULT_SOURCE
    reports = [
        build_episode_report(ep_dir, source_filter=source_filter, text_only=args.text_only)
        for ep_dir in iter_episode_dirs(root)
    ]
    summarize(reports, args.sample_limit)

    if args.write_json:
        suffix = "all_sources" if args.all_sources else "default_source"
        key_mode = "text_only" if args.text_only else "fact_and_text"
        out_path = root / f"_metadata_collision_ambiguity_report_{suffix}_{key_mode}.json"
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"wrote: {out_path}")


if __name__ == "__main__":
    main()
