#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Set, Tuple


ROOT = Path("/path/to/workspace")
DEFAULT_BENCHMARK_DIR = ROOT / "/path/to/benchmark"
DEFAULT_QA_VERB_CSV = (
    ROOT
    / "3D-Mem/results_analysis/navchat_memory_suite_keyframe_delayed_dynamic/qa_verbalization_full/qa_full_verbalization_features.csv"
)
DEFAULT_OUT_DIR = ROOT / "3D-Mem/results_analysis/social_fact_dialogue_audit"


NON_SOCIAL_FACT_TYPES = {"attribute", "relation", "episodic-anchor", "order", "frequency", "relative-order"}
SOCIAL_FACT_TYPE_MAP = {
    "shared-reference": {"social:alias"},
    "alias": {"social:alias"},
    "significance": {"social:significance"},
    "routine_use": {"social:routine_use", "dynamic:routine_use"},
    "routine-use": {"social:routine_use", "dynamic:routine_use"},
    "personal_association": {"social:personal_association"},
    "owner": {"dynamic:owner"},
    "ownership": {"dynamic:owner"},
    "dynamics": {"dynamic:*"},
    "relative-order": {"dynamic:correction_candidate"},
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dialogue_social_refs(ep_dir: Path) -> DefaultDict[str, List[Dict[str, Any]]]:
    path = ep_dir / "dialogue_metadata.json"
    out: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not path.exists():
        return out
    data = _load_json(path)
    turns = data.get("turns") or data.get("dialogue_turns") or []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        fact_refs = turn.get("fact_refs") or []
        if not fact_refs:
            continue
        object_ids: Set[str] = set()
        for key in ("content_object_ids", "commanded_object_ids", "visible_object_ids"):
            for obj_id in turn.get(key) or []:
                object_ids.add(str(obj_id))
        speaker = str(turn.get("speaker") or "").strip()
        text = str(turn.get("text") or "").strip()
        row_text = f"{speaker}: {text}" if speaker else text
        for fact_ref in fact_refs:
            if not isinstance(fact_ref, dict):
                continue
            kind = str(fact_ref.get("kind") or "").strip().lower()
            if kind not in {"social", "dynamic"}:
                continue
            fact_type = str(fact_ref.get("type") or "").strip()
            payload = fact_ref.get("payload") if isinstance(fact_ref.get("payload"), dict) else {}
            if kind == "social":
                if not fact_type:
                    continue
                key = f"social:{fact_type}"
            else:
                target_fact_type = str(payload.get("target_fact_type") or "").strip()
                if fact_type == "correction_candidate":
                    key = "dynamic:correction_candidate"
                elif target_fact_type:
                    key = f"dynamic:{target_fact_type}"
                else:
                    key = "dynamic:*"
            out[key].append(
                {
                    "fact_type": fact_type,
                    "kind": kind,
                    "key": key,
                    "value": fact_ref.get("value"),
                    "payload": payload,
                    "row_text": row_text,
                    "object_ids": sorted(object_ids),
                }
            )
    return out


def _read_qa_verbalization_index(path: Path) -> Dict[Tuple[str, str], Dict[str, str]]:
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["episode"], row["spec_id"])] = row
    return out


def _is_social_fact_row(row: Dict[str, Any]) -> bool:
    fact_type = str(row.get("fact_type") or "").strip().lower()
    return bool(fact_type) and fact_type not in NON_SOCIAL_FACT_TYPES


def _social_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [row for row in rows if isinstance(row, dict) and _is_social_fact_row(row)]


def _structured_dialogue_matches(
    fact_row: Dict[str, Any],
    dialogue_social_refs: DefaultDict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    fact_type = str(fact_row.get("fact_type") or "").strip().lower()
    candidate_types = SOCIAL_FACT_TYPE_MAP.get(fact_type, {fact_type} if fact_type else set())
    if not candidate_types:
        return []
    object_id = str(fact_row.get("object_id") or "").strip()
    matches: List[Dict[str, Any]] = []
    for candidate_type in candidate_types:
        if candidate_type == "dynamic:*":
            refs = [
                ref
                for refs in dialogue_social_refs.values()
                for ref in refs
                if str(ref.get("kind")) == "dynamic"
            ]
        else:
            refs = dialogue_social_refs.get(candidate_type, [])
        for ref in refs:
            if object_id and object_id not in ref.get("object_ids", []):
                continue
            matches.append(ref)
    return matches


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = sorted({k for row in rows for k in row.keys()}) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit social facts used by QA/navigation that are not structurally grounded in dialogue evidence.")
    parser.add_argument("--benchmark_dir", default=str(DEFAULT_BENCHMARK_DIR))
    parser.add_argument("--qa_verbalization_csv", default=str(DEFAULT_QA_VERB_CSV))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qa_question_rows: List[Dict[str, Any]] = []
    qa_answer_rows: List[Dict[str, Any]] = []
    nav_rows: List[Dict[str, Any]] = []

    for ep_dir in sorted(p for p in benchmark_dir.iterdir() if p.is_dir()):
        episode = ep_dir.name
        dialogue_social_refs = _dialogue_social_refs(ep_dir)

        qa_path = ep_dir / "qa.json"
        if qa_path.exists():
            qa_items = _load_json(qa_path).get("qa") or []
            for item in qa_items:
                spec_id = str(item.get("spec_id"))
                cue = item.get("retrieval_cue") or {}
                retrieval_domains = [str(x) for x in (cue.get("domains") or [])]
                retrieval_social_rows = _social_rows(item.get("retrieval_evidence") or [])
                answer_social_rows = _social_rows(item.get("answer_evidence") or [])

                if "social" in retrieval_domains and retrieval_social_rows:
                    for ev in retrieval_social_rows:
                        matches = _structured_dialogue_matches(ev, dialogue_social_refs)
                        if matches:
                            continue
                        qa_question_rows.append(
                            {
                                "episode": episode,
                                "spec_id": spec_id,
                                "question": item.get("question"),
                                "retrieval_domains": "|".join(retrieval_domains),
                                "retrieval_types": "|".join(str(x) for x in (cue.get("types") or [])),
                                "fact_type": ev.get("fact_type"),
                                "source_file": ev.get("source_file"),
                                "source_section": ev.get("source_section"),
                                "object_id": ev.get("object_id"),
                                "evidence_text": ev.get("evidence_text"),
                                "dialogue_fact_types_present": "|".join(sorted(dialogue_social_refs.keys())),
                                "matched_dialogue_count": 0,
                                "matched_dialogue_examples": "",
                            }
                        )

                if str(item.get("answer_domain")) == "social" and answer_social_rows:
                    for ev in answer_social_rows:
                        matches = _structured_dialogue_matches(ev, dialogue_social_refs)
                        if matches:
                            continue
                        qa_answer_rows.append(
                            {
                                "episode": episode,
                                "spec_id": spec_id,
                                "question": item.get("question"),
                                "answer_domain": item.get("answer_domain"),
                                "fact_type": ev.get("fact_type"),
                                "source_file": ev.get("source_file"),
                                "source_section": ev.get("source_section"),
                                "object_id": ev.get("object_id"),
                                "evidence_text": ev.get("evidence_text"),
                                "dialogue_fact_types_present": "|".join(sorted(dialogue_social_refs.keys())),
                                "matched_dialogue_count": 0,
                                "matched_dialogue_examples": "",
                            }
                        )

        nav_path = ep_dir / "navigation_instructions.json"
        if nav_path.exists():
            nav_items = _load_json(nav_path).get("instructions") or []
            for item in nav_items:
                cue = item.get("retrieval_cue") or {}
                retrieval_domains = [str(x) for x in (cue.get("domains") or [])]
                if "social" not in retrieval_domains:
                    continue
                social_evidence_rows = _social_rows(item.get("evidence") or [])
                if not social_evidence_rows:
                    continue
                for ev in social_evidence_rows:
                    matches = _structured_dialogue_matches(ev, dialogue_social_refs)
                    if matches:
                        continue
                    nav_rows.append(
                        {
                            "episode": episode,
                            "spec_id": str(item.get("spec_id")),
                            "instruction_en": item.get("instruction_en"),
                            "retrieval_domains": "|".join(retrieval_domains),
                            "retrieval_types": "|".join(str(x) for x in (cue.get("types") or [])),
                            "fact_type": ev.get("fact_type"),
                            "source_file": ev.get("source_file"),
                            "source_section": ev.get("source_section"),
                            "object_id": ev.get("object_id"),
                            "evidence_text": ev.get("evidence_text"),
                            "dialogue_fact_types_present": "|".join(sorted(dialogue_social_refs.keys())),
                            "matched_dialogue_count": 0,
                            "matched_dialogue_examples": "",
                        }
                    )

    _write_csv(out_dir / "qa_social_in_question_not_in_dialogue.csv", qa_question_rows)
    _write_csv(out_dir / "qa_social_in_answer_not_in_dialogue.csv", qa_answer_rows)
    _write_csv(out_dir / "nav_social_in_instruction_not_in_dialogue.csv", nav_rows)

    def _top_counts(rows: List[Dict[str, Any]], key: str) -> List[Tuple[str, int]]:
        ctr = Counter(str(row.get(key) or "") for row in rows)
        return ctr.most_common(10)

    summary_lines = [
        "# Social Fact Dialogue Audit",
        "",
        f"- Benchmark dir: `{benchmark_dir}`",
        "- Matching policy: structured provenance only (`dialogue_metadata.turns[].fact_refs` vs QA/Nav evidence rows).",
        f"- QA question-side social facts not grounded in dialogue evidence: `{len(qa_question_rows)}`",
        f"- QA answer-side social facts not grounded in dialogue evidence: `{len(qa_answer_rows)}`",
        f"- Navigation social facts not grounded in dialogue evidence: `{len(nav_rows)}`",
        "",
        "## Top Fact Types",
        "",
        "### QA Question-side",
    ]
    for fact_type, count in _top_counts(qa_question_rows, "fact_type"):
        summary_lines.append(f"- `{fact_type}`: `{count}`")
    summary_lines.extend(["", "### QA Answer-side"])
    for fact_type, count in _top_counts(qa_answer_rows, "fact_type"):
        summary_lines.append(f"- `{fact_type}`: `{count}`")
    summary_lines.extend(["", "### Navigation"])
    for fact_type, count in _top_counts(nav_rows, "fact_type"):
        summary_lines.append(f"- `{fact_type}`: `{count}`")
    summary_lines.extend(["", "## Sample QA Answer Cases"])
    for row in qa_answer_rows[:5]:
        summary_lines.append(
            f"- `{row['episode']}/{row['spec_id']}` `{row['fact_type']}` `{row['source_file']}`: {row['evidence_text']}"
        )

    (out_dir / "social_fact_dialogue_audit_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print(json.dumps({
        "qa_question_not_in_dialogue": len(qa_question_rows),
        "qa_answer_not_in_dialogue": len(qa_answer_rows),
        "nav_not_in_dialogue": len(nav_rows),
        "output_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
