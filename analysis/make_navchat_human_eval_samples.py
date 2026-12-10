#!/usr/bin/env python3
"""Build human-annotation packets for NavChat memory benchmark validation.

The generated JSONL files keep LLM validation metadata for analysis, while the
CSV/Markdown files hide those labels to avoid biasing human annotators.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _stable_seed(*parts: Any) -> int:
    text = "::".join(str(part) for part in parts)
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def _cue_tuple(item: Dict[str, Any], field: str) -> Tuple[str, ...]:
    values = (item.get("retrieval_cue") or {}).get(field) or []
    if isinstance(values, str):
        values = [values]
    return tuple(sorted(str(v) for v in values if v))


def _sample_key(item: Dict[str, Any], task: str) -> Tuple[Any, ...]:
    cue = item.get("retrieval_cue") or {}
    domains = _cue_tuple(item, "domains")
    types = _cue_tuple(item, "types")
    compositional = bool(cue.get("compositional", False))
    difficulty = item.get("reasoning_difficulty") or "unknown"
    if task == "qa":
        answer_kind = item.get("answer_domain") or item.get("answer_type") or "unknown"
    elif task == "nav":
        label = (item.get("target_metadata") or {}).get("label") or ""
        answer_kind = (item.get("object_id") or "").split("_")[0] or label.split(" ")[0] or "unknown"
    else:
        refs = item.get("extracted_facts") or []
        answer_kind = ",".join(sorted({str(r.get("type") or r.get("kind") or "") for r in refs})) or "unknown"
    return domains, types, compositional, difficulty, answer_kind


def _stratified_sample(
    rows: List[Dict[str, Any]],
    n: int,
    *,
    task: str,
    seed: int,
    mode: str,
) -> List[Dict[str, Any]]:
    if n <= 0 or len(rows) <= n:
        return list(rows)
    rng = random.Random(_stable_seed(seed, task, mode))
    mode = mode.lower()
    if mode == "random":
        copied = list(rows)
        rng.shuffle(copied)
        return copied[:n]
    if mode != "stratified":
        return rows[:n]

    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_sample_key(row["item"], task)].append(row)
    for group_rows in groups.values():
        rng.shuffle(group_rows)

    keys = sorted(groups, key=lambda k: (-len(groups[k]), repr(k)))
    selected: List[Dict[str, Any]] = []
    while keys and len(selected) < n:
        next_keys = []
        for key in keys:
            if len(selected) >= n:
                break
            if groups[key]:
                selected.append(groups[key].pop())
            if groups[key]:
                next_keys.append(key)
        keys = next_keys
    return selected


def _packet_has_major_issue(packet: Dict[str, Any]) -> bool:
    features = ((packet.get("llm_validation") or {}).get("features") or {})
    try:
        return int(features.get("num_major") or 0) > 0
    except (TypeError, ValueError):
        return False


def _sample_with_major_items(
    rows: List[Dict[str, Any]],
    n: int,
    *,
    task: str,
    seed: int,
    mode: str,
    include_major: bool,
    max_major: int,
) -> List[Dict[str, Any]]:
    if not include_major or task not in {"qa", "nav"}:
        return _stratified_sample(rows, n, task=task, seed=seed, mode=mode)
    if n <= 0:
        return list(rows)

    major_rows = [row for row in rows if _packet_has_major_issue(row["packet"])]
    if max_major > 0:
        major_rows = _stratified_sample(
            major_rows,
            min(max_major, len(major_rows)),
            task=f"{task}_major",
            seed=seed,
            mode=mode,
        )
    elif len(major_rows) > n:
        major_rows = _stratified_sample(major_rows, n, task=f"{task}_major", seed=seed, mode=mode)

    major_ids = {row["packet"].get("annotation_id") for row in major_rows}
    remaining_rows = [row for row in rows if row["packet"].get("annotation_id") not in major_ids]
    fill = _stratified_sample(
        remaining_rows,
        max(0, n - len(major_rows)),
        task=task,
        seed=seed,
        mode=mode,
    )
    return major_rows + fill


def _validation_for_item(validation: Dict[str, Any], idx: int) -> Dict[str, Any]:
    if not validation:
        return {
            "issues": [],
            "summary": {"critical": 0, "major": 0, "warning": 0, "info": 0},
            "rules_result": None,
            "features": {
                "llm_valid_binary": True,
                "num_critical": 0,
                "num_major": 0,
                "num_warning": 0,
                "num_total_issues": 0,
                "quality_score_1_5": 5,
                "issue_codes": [],
            },
        }

    combined_issues = [
        issue for issue in validation.get("combined_issues", []) if issue.get("item_idx") == idx
    ]
    counts = {"critical": 0, "major": 0, "warning": 0, "info": 0}
    for issue in combined_issues:
        severity = str(issue.get("severity") or "info").lower()
        counts[severity] = counts.get(severity, 0) + 1

    rules_result = None
    for row in ((validation.get("rules") or {}).get("rows") or []):
        if row.get("index") == idx:
            rules_result = row.get("result")
            break

    quality = 5
    if counts.get("critical", 0) > 0:
        quality = 1
    elif counts.get("major", 0) > 0:
        quality = 2
    elif counts.get("warning", 0) >= 3:
        quality = 3
    elif counts.get("warning", 0) > 0:
        quality = 4

    return {
        "issues": combined_issues,
        "summary": counts,
        "rules_result": rules_result,
        "features": {
            "llm_valid_binary": counts.get("critical", 0) == 0 and counts.get("major", 0) == 0,
            "num_critical": counts.get("critical", 0),
            "num_major": counts.get("major", 0),
            "num_warning": counts.get("warning", 0),
            "num_total_issues": len(combined_issues),
            "quality_score_1_5": quality,
            "issue_codes": sorted({str(issue.get("code") or issue.get("type") or "") for issue in combined_issues}),
        },
    }


def _format_turn(turn: Dict[str, Any]) -> str:
    speaker = turn.get("speaker") or turn.get("role") or "unknown"
    text = turn.get("text") or turn.get("utterance") or turn.get("content") or ""
    return f"{speaker}: {text}"


def _turn_mentions_object(turn: Dict[str, Any], object_id: str) -> bool:
    if not object_id:
        return False
    object_lists = [
        turn.get("mentioned_object_ids"),
        turn.get("content_object_ids"),
        turn.get("commanded_object_ids"),
        turn.get("visible_object_ids"),
    ]
    for values in object_lists:
        if isinstance(values, list) and object_id in values:
            return True
    for ref in turn.get("fact_refs") or []:
        if object_id in {
            ref.get("subject_object_id"),
            ref.get("object_id"),
            ref.get("target_object_id"),
        }:
            return True
    return False


def _dialogue_context(
    turns: List[Dict[str, Any]],
    item: Dict[str, Any],
    *,
    window: int,
    max_turns: int,
) -> List[str]:
    object_id = item.get("object_id_ref") or item.get("object_id") or ""
    evidence_texts = []
    for evidence in item.get("evidence") or []:
        text = evidence.get("evidence_text")
        if text:
            evidence_texts.append(str(text).lower())
    for evidence in item.get("answer_evidence") or []:
        text = evidence.get("evidence_text")
        if text:
            evidence_texts.append(str(text).lower())

    matched = set()
    for idx, turn in enumerate(turns):
        turn_text = _format_turn(turn).lower()
        if _turn_mentions_object(turn, object_id) or any(text and text in turn_text for text in evidence_texts):
            for j in range(max(0, idx - window), min(len(turns), idx + window + 1)):
                matched.add(j)
    if not matched and turns:
        matched = set(range(min(len(turns), max_turns)))
    ordered = sorted(matched)[:max_turns]
    return [_format_turn(turns[idx]) for idx in ordered]


def _objects_by_id(objects_meta: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    objects = objects_meta.get("objects") or objects_meta.get("memory_objects") or []
    if isinstance(objects, dict):
        return {str(k): v for k, v in objects.items()}
    return {str(obj.get("object_id")): obj for obj in objects if obj.get("object_id")}


def _object_category(object_id: str, obj: Optional[Dict[str, Any]] = None) -> str:
    if obj:
        for key in ("category", "class", "class_name", "semantic_class"):
            if obj.get(key):
                return str(obj[key])
    return str(object_id).rsplit("_", 1)[0] if object_id else ""


def _same_category_distractors(
    objects_by_id: Dict[str, Dict[str, Any]],
    target_object_id: str,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    target_category = _object_category(target_object_id, objects_by_id.get(target_object_id))
    rows = []
    for object_id, obj in objects_by_id.items():
        if object_id == target_object_id:
            continue
        if _object_category(object_id, obj) != target_category:
            continue
        rows.append(
            {
                "object_id": object_id,
                "category": _object_category(object_id, obj),
                "description": obj.get("desc") or obj.get("label") or obj.get("description") or "",
            }
        )
    return rows[:limit]


def _compact_evidence(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "retrieval_evidence": item.get("retrieval_evidence") or [],
        "answer_evidence": item.get("answer_evidence") or [],
        "evidence": item.get("evidence") or [],
    }


def _qa_packet(
    ep_dir: Path,
    idx: int,
    item: Dict[str, Any],
    validation: Dict[str, Any],
    turns: List[Dict[str, Any]],
    objects_by_id: Dict[str, Dict[str, Any]],
    dialogue_window: int,
) -> Dict[str, Any]:
    target_object_id = item.get("object_id_ref") or (item.get("target_metadata") or {}).get("object_id") or ""
    packet = {
        "annotation_id": f"qa__{ep_dir.name}__{item.get('spec_id', idx)}",
        "task": "qa",
        "episode": ep_dir.name,
        "scene_id": item.get("target_metadata", {}).get("scene_id") or item.get("scene_id"),
        "item_index": idx,
        "spec_id": item.get("spec_id"),
        "question": item.get("question"),
        "expected_answer": item.get("expected_answer"),
        "answer_type": item.get("answer_type"),
        "answer_domain": item.get("answer_domain"),
        "answer_cue_type": item.get("answer_cue_type"),
        "reasoning_difficulty": item.get("reasoning_difficulty"),
        "retrieval_cue": item.get("retrieval_cue"),
        "target_object": {
            "object_id": target_object_id,
            "metadata_label": (item.get("target_metadata") or {}).get("label"),
            "metadata": item.get("target_metadata"),
            "object_metadata": objects_by_id.get(target_object_id),
        },
        "evidence_bundle": _compact_evidence(item),
        "dialogue_context": _dialogue_context(
            turns, item, window=dialogue_window, max_turns=max(12, dialogue_window * 4)
        ),
        "llm_validation": _validation_for_item(validation, idx),
        "human_questions": {
            "retrieval_cue_grounded": "",
            "answer_evidence_grounded": "",
            "hallucination": "",
            "overall_quality_1_5": "",
            "notes": "",
        },
    }
    return packet


def _nav_packet(
    ep_dir: Path,
    idx: int,
    item: Dict[str, Any],
    validation: Dict[str, Any],
    turns: List[Dict[str, Any]],
    objects_by_id: Dict[str, Dict[str, Any]],
    dialogue_window: int,
) -> Dict[str, Any]:
    target_object_id = item.get("object_id") or (item.get("target_metadata") or {}).get("object_id") or ""
    packet = {
        "annotation_id": f"nav__{ep_dir.name}__{item.get('spec_id', idx)}",
        "task": "navigation",
        "episode": ep_dir.name,
        "scene_id": item.get("scene_id"),
        "item_index": idx,
        "spec_id": item.get("spec_id"),
        "instruction": item.get("instruction_en"),
        "reasoning_difficulty": item.get("reasoning_difficulty"),
        "retrieval_cue": item.get("retrieval_cue"),
        "target_object": {
            "object_id": target_object_id,
            "metadata_label": (item.get("target_metadata") or {}).get("label"),
            "metadata": item.get("target_metadata"),
            "object_metadata": objects_by_id.get(target_object_id),
        },
        "same_category_distractors": _same_category_distractors(objects_by_id, target_object_id),
        "evidence_bundle": _compact_evidence(item),
        "dialogue_context": _dialogue_context(
            turns, item, window=dialogue_window, max_turns=max(12, dialogue_window * 4)
        ),
        "llm_validation": _validation_for_item(validation, idx),
        "human_questions": {
            "target_grounded": "",
            "hallucination": "",
            "instruction_quality_1_5": "",
            "notes": "",
        },
    }
    return packet


def _dialogue_packet(
    ep_dir: Path,
    idx: int,
    turn: Dict[str, Any],
    turns: List[Dict[str, Any]],
    dialogue_window: int,
) -> Dict[str, Any]:
    refs = turn.get("fact_refs") or []
    start = max(0, idx - dialogue_window)
    end = min(len(turns), idx + dialogue_window + 1)
    return {
        "annotation_id": f"dialogue__{ep_dir.name}__turn_{idx:04d}",
        "task": "dialogue",
        "episode": ep_dir.name,
        "turn_index": idx,
        "turn": _format_turn(turn),
        "turn_kind": turn.get("turn_kind") or turn.get("turn_type"),
        "dialogue_snippet": [_format_turn(t) for t in turns[start:end]],
        "extracted_facts": refs,
        "llm_validation": None,
        "human_questions": {
            "fact_grounded": "",
            "dialogue_quality_1_5": "",
            "notes": "",
        },
        "item": {
            "turn_kind": turn.get("turn_kind") or turn.get("turn_type"),
            "retrieval_cue": {"domains": [], "types": [r.get("type") for r in refs if r.get("type")]},
        },
    }


CSV_BASE_FIELDS = [
    "annotation_id",
    "task",
    "prompt",
    "expected_or_target",
    "cue_summary",
    "target_summary",
    "evidence_summary",
    "dialogue_context",
    "distractor_summary",
]


GUIDELINES = """# Human Annotation Manual

## Goal

This annotation checks whether LLM-generated benchmark items correctly reflect the structured evidence used to create them.

The items include:

- QA pairs
- Navigation instructions
- Dialogue snippets with extracted facts

Annotators should judge whether the generated text is grounded in the provided evidence and whether it adds unsupported content.

Use only the provided fields:

- Prompt
- Expected / Target
- Retrieval cue
- Evidence
- Dialogue context
- Same-category distractors, if shown

Do not use outside knowledge or guess missing facts.

## Core Principles

- Mark content as grounded only if it is supported by the provided evidence or dialogue.
- Mark hallucination as `yes` when the generated text adds unsupported facts, attributes, relations, people, aliases, or uses.
- Minor wording differences are acceptable if the meaning is the same.
- If something is invalid or unclear, briefly explain why in `notes`.

## Answer Format

- Use `yes` or `no` for binary fields.
- Use integers from `1` to `5` for quality fields.
- Leave `notes` empty if there is no issue.

## Quality Scale

- `5`: clearly valid, grounded, natural, and usable.
- `4`: valid with a minor wording or formatting issue.
- `3`: borderline; mostly supported but awkward or weakly grounded.
- `2`: likely invalid or poorly supported.
- `1`: invalid, unsupported, or unusable.

---

# QA Annotation

QA annotation checks whether the question and expected answer are supported by the evidence.

## `retrieval_cue_grounded`

Judge whether the cue used in the question is supported by the retrieval evidence.

Examples of retrieval cues include:

- visual attribute, such as "white towel"
- spatial relation, such as "below the heater"
- social reference, such as "Lucas calls it ..."
- episodic cue, such as "seen on the way to the refrigerator"

Use:

- `yes`: the question cue is supported by retrieval evidence.
- `no`: the cue is missing, contradicted, or unsupported.

## `answer_evidence_grounded`

Judge whether the expected answer is supported by the answer evidence.

Use:

- `yes`: the expected answer matches the answer evidence.
- `no`: the expected answer is unsupported or contradicts the answer evidence.

## `hallucination`

Judge whether the question or expected answer adds unsupported content.

Use:

- `yes`: unsupported information is added.
- `no`: all generated content stays within the evidence.

Common hallucinations:

- wrong speaker or person
- unsupported object attribute
- unsupported spatial relation
- unsupported use or significance
- unsupported episodic detail

## `overall_quality_1_5`

Rate the overall QA item quality.

Use a high score only when:

- the retrieval cue is grounded
- the expected answer is grounded
- there is no hallucination
- the item is clear and usable

## `notes`

Write a short reason if the item is invalid or unclear.

---

# Navigation Annotation

Navigation annotation checks whether the generated instruction correctly points to the listed target object using the evidence.

## `target_grounded`

Judge whether the instruction and evidence support the listed target object.

Use:

- `yes`: the instruction is grounded in evidence for the listed target.
- `no`: the instruction points to the wrong object, or the target is not supported by evidence.

Do not judge whether a robot planner can physically reach the object. Judge only the instruction-to-target grounding.

## `hallucination`

Judge whether the instruction adds unsupported content.

Use:

- `yes`: the instruction includes unsupported attributes, relations, names, aliases, or uses.
- `no`: the instruction only uses supported evidence.

## `instruction_quality_1_5`

Rate whether the navigation instruction is natural, clear, and usable.

## `notes`

Write a short reason if the item is invalid or unclear.

---

# Dialogue Annotation

Dialogue annotation checks whether extracted facts are supported by the dialogue snippet and whether the dialogue is natural and clear.

## `fact_grounded`

Judge whether the extracted fact is supported by the dialogue snippet.

Use:

- `yes`: the fact is stated or clearly supported by the dialogue.
- `no`: the fact is missing, contradicted, or assigned to the wrong speaker/object.

## `dialogue_quality_1_5`

Rate the dialogue snippet quality.

Consider:

- naturalness
- speaker consistency
- object/reference clarity
- whether the fact is easy to identify

## `notes`

Write a short reason if the dialogue or fact is invalid or unclear.

---

# Quick Checklist

For QA:

- Is the question cue grounded?
- Is the expected answer grounded?
- Did the generated text add unsupported content?

For Navigation:

- Does the instruction point to the listed target?
- Did the instruction add unsupported content?
- Is the instruction clear and natural?

For Dialogue:

- Is the extracted fact supported by the dialogue?
- Is the dialogue clear and natural?

Final rule:

> Grounded content is supported by evidence. Hallucinated content is not.
"""




CSV_FIELD_HELP = {
    "qa": {
        "retrieval_cue_grounded": "yes/no: is the question's cue supported by retrieval evidence?",
        "answer_evidence_grounded": "yes/no: is the expected answer supported by answer evidence?",
        "hallucination": "yes/no: does question or answer add unsupported content?",
        "overall_quality_1_5": "1 invalid, 3 borderline, 5 clearly valid",
        "notes": "optional; explain invalid or unclear cases",
    },
    "nav": {
        "target_grounded": "yes/no: does instruction+evidence point to the listed target?",
        "hallucination": "yes/no: does instruction add unsupported content?",
        "instruction_quality_1_5": "1 unnatural/confusing, 5 natural/clear",
        "notes": "optional; explain invalid or unclear cases",
    },
    "dialogue": {
        "fact_grounded": "yes/no: is the extracted fact supported by the dialogue?",
        "dialogue_quality_1_5": "1 invalid/unnatural, 3 borderline, 5 clear/natural",
        "notes": "optional; explain invalid or unclear cases",
    },
}


def _packet_prompt(packet: Dict[str, Any]) -> str:
    if packet["task"] == "qa":
        return packet.get("question") or ""
    if packet["task"] == "navigation":
        return packet.get("instruction") or ""
    return packet.get("turn") or ""


def _packet_expected(packet: Dict[str, Any]) -> str:
    if packet["task"] == "qa":
        return str(packet.get("expected_answer") or "")
    if packet["task"] == "navigation":
        target = packet.get("target_object") or {}
        object_id = target.get("object_id") or "-"
        label = target.get("metadata_label") or ""
        return _short_text(f"{object_id}: {label}", 800)
    facts = []
    for fact in packet.get("extracted_facts") or []:
        fact_type = fact.get("type") or fact.get("kind") or "fact"
        value = fact.get("value") or fact.get("evidence_quote") or fact.get("relation") or fact.get("object") or ""
        facts.append(f"{fact_type}: {value}")
    return _short_text("\n".join(f"- {fact}" for fact in facts), 1000)


def _short_text(text: Any, limit: int = 600) -> str:
    text = "" if text is None else str(text)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _cue_summary(packet: Dict[str, Any]) -> str:
    cue = packet.get("retrieval_cue") or {}
    domains = ", ".join(cue.get("domains") or []) or "-"
    types = ", ".join(cue.get("types") or []) or "-"
    compositional = "compositional" if cue.get("compositional") else "single-cue"
    return f"domains: {domains}; types: {types}; {compositional}"


def _target_summary(packet: Dict[str, Any]) -> str:
    target = packet.get("target_object") or {}
    object_id = target.get("object_id") or "-"
    if object_id == "-" and not target:
        return ""
    label = target.get("metadata_label") or ""
    obj_meta = target.get("object_metadata") or {}
    desc = obj_meta.get("desc") or obj_meta.get("label") or obj_meta.get("description") or label
    return _short_text(f"{object_id}: {desc}", 800)


def _evidence_lines(evidence: Any) -> List[str]:
    lines = []
    if isinstance(evidence, dict):
        for section in ("retrieval_evidence", "answer_evidence", "evidence"):
            rows = evidence.get(section) or []
            for row in rows:
                fact_type = row.get("fact_type") or row.get("type") or "evidence"
                text = row.get("evidence_text") or row.get("text") or row.get("value") or ""
                object_id = row.get("object_id")
                prefix = f"{section}/{fact_type}"
                if object_id:
                    prefix += f"/{object_id}"
                lines.append(f"- {prefix}: {text}")
    elif isinstance(evidence, list):
        for row in evidence:
            if isinstance(row, dict):
                fact_type = row.get("type") or row.get("kind") or "fact"
                text = row.get("evidence_quote") or row.get("value") or row.get("relation") or row.get("text") or row
                lines.append(f"- {fact_type}: {text}")
            else:
                lines.append(f"- {row}")
    return lines


def _evidence_summary(packet: Dict[str, Any]) -> str:
    evidence = packet.get("evidence_bundle") or packet.get("extracted_facts") or []
    lines = _evidence_lines(evidence)
    if not lines:
        return ""
    deduped = []
    seen = set()
    for line in lines:
        if line in seen:
            continue
        seen.add(line)
        deduped.append(line)
    return _short_text("\n".join(deduped), 1600)


def _dialogue_summary(packet: Dict[str, Any]) -> str:
    turns = packet.get("dialogue_context") or packet.get("dialogue_snippet") or []
    return _short_text("\n".join(f"- {turn}" for turn in turns), 1600)


def _distractor_summary(packet: Dict[str, Any]) -> str:
    distractors = packet.get("same_category_distractors") or []
    lines = []
    for item in distractors[:8]:
        object_id = item.get("object_id") or "-"
        desc = item.get("description") or ""
        lines.append(f"- {object_id}: {desc}")
    return _short_text("\n".join(lines), 1000)


def _write_csv(path: Path, packets: List[Dict[str, Any]], task: str) -> None:
    if task == "qa":
        human_fields = [
            "retrieval_cue_grounded",
            "answer_evidence_grounded",
            "hallucination",
            "overall_quality_1_5",
            "notes",
        ]
    elif task == "nav":
        human_fields = [
            "target_grounded",
            "hallucination",
            "instruction_quality_1_5",
            "notes",
        ]
    else:
        human_fields = [
            "fact_grounded",
            "dialogue_quality_1_5",
            "notes",
        ]
    rows = []
    for packet in packets:
        row = {
            "annotation_id": packet["annotation_id"],
            "task": packet["task"],
            "prompt": _packet_prompt(packet),
            "expected_or_target": _packet_expected(packet),
            "cue_summary": _cue_summary(packet),
            "target_summary": _target_summary(packet),
            "evidence_summary": _evidence_summary(packet),
            "dialogue_context": _dialogue_summary(packet),
            "distractor_summary": _distractor_summary(packet),
            "annotation_instructions": " | ".join(
                f"{field}: {CSV_FIELD_HELP[task][field]}" for field in human_fields
            ),
        }
        row.update(packet.get("human_questions") or {})
        rows.append(row)

    visible_base_fields = [
        field
        for field in CSV_BASE_FIELDS + ["annotation_instructions"]
        if any(str(row.get(field, "")).strip() for row in rows)
    ]

    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = visible_base_fields + human_fields
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _task_guideline_section(task: str) -> str:
    if task == "qa":
        return """## QA Rubric
- `retrieval_cue_grounded`: yes if the question cue is explicitly supported.
- `answer_evidence_grounded`: yes if the expected answer is supported by answer evidence.
- `hallucination`: yes if the generated question or answer adds unsupported content.
- `overall_quality_1_5`: 1 invalid, 3 borderline, 5 clearly valid.
"""
    if task == "nav":
        return """## Navigation Rubric
- `target_grounded`: yes if instruction plus evidence points to the listed target.
- `hallucination`: yes if the instruction adds unsupported content.
- `instruction_quality_1_5`: 1 unnatural/confusing, 5 natural/clear.
"""
    return """## Dialogue Rubric
- `fact_grounded`: yes if extracted facts are supported by the snippet.
- `dialogue_quality_1_5`: 1 invalid/unnatural, 3 borderline, 5 clear/natural.
"""


def _write_markdown(path: Path, packets: List[Dict[str, Any]], title: str) -> None:
    task = "qa" if "QA" in title else "nav" if "NAV" in title else "dialogue"
    lines = [f"# {title}", "", _task_guideline_section(task), ""]
    for idx, packet in enumerate(packets, 1):
        lines.append(f"## {idx}. {packet['annotation_id']}")
        lines.append("")
        lines.append(f"- Task: `{packet['task']}`")
        lines.append(f"- Episode: `{packet.get('episode')}`")
        lines.append(f"- Spec: `{packet.get('spec_id')}`")
        lines.append("")
        lines.append("### Prompt")
        lines.append(_packet_prompt(packet))
        lines.append("")
        lines.append("### Expected / Target")
        lines.append(_packet_expected(packet))
        lines.append("")
        lines.append("### Retrieval Cue")
        lines.append("```json")
        lines.append(json.dumps(packet.get("retrieval_cue"), indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")
        lines.append("### Evidence")
        lines.append("```json")
        lines.append(json.dumps(packet.get("evidence_bundle") or packet.get("extracted_facts") or [], indent=2, ensure_ascii=False))
        lines.append("```")
        if packet.get("dialogue_context") or packet.get("dialogue_snippet"):
            lines.append("")
            lines.append("### Dialogue Context")
            for turn in packet.get("dialogue_context") or packet.get("dialogue_snippet") or []:
                lines.append(f"- {turn}")
        if packet.get("same_category_distractors"):
            lines.append("")
            lines.append("### Same-Category Distractors")
            lines.append("```json")
            lines.append(json.dumps(packet["same_category_distractors"], indent=2, ensure_ascii=False))
            lines.append("```")
        lines.append("")
        lines.append("### Human Annotation")
        for field in (packet.get("human_questions") or {}):
            help_text = CSV_FIELD_HELP.get(task, {}).get(field, "")
            suffix = f" ({help_text})" if help_text else ""
            lines.append(f"- {field}{suffix}: ")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_samples(args: argparse.Namespace) -> Dict[str, List[Dict[str, Any]]]:
    benchmark_dir = Path(args.benchmark_dir)
    qa_rows: List[Dict[str, Any]] = []
    nav_rows: List[Dict[str, Any]] = []
    dialogue_rows: List[Dict[str, Any]] = []

    for ep_dir in sorted(p for p in benchmark_dir.iterdir() if p.is_dir()):
        qa_data = _load_json(ep_dir / "qa.json", {})
        nav_data = _load_json(ep_dir / "navigation_instructions.json", {})
        dialogue_data = _load_json(ep_dir / "dialogue_metadata.json", {})
        objects_meta = _load_json(ep_dir / "episode_object_social_metadata_with_perceptual.json", {})
        turns = dialogue_data.get("turns") or dialogue_data.get("structured_turns") or []
        objects_by_id = _objects_by_id(objects_meta)

        for idx, item in enumerate(qa_data.get("qa") or []):
            packet = _qa_packet(
                ep_dir,
                idx,
                item,
                qa_data.get("validation") or {},
                turns,
                objects_by_id,
                args.dialogue_window,
            )
            qa_rows.append({"item": item, "packet": packet})

        nav_items = nav_data.get("instructions") or nav_data.get("navigation_instructions") or []
        for idx, item in enumerate(nav_items):
            packet = _nav_packet(
                ep_dir,
                idx,
                item,
                nav_data.get("validation") or {},
                turns,
                objects_by_id,
                args.dialogue_window,
            )
            nav_rows.append({"item": item, "packet": packet})

        for idx, turn in enumerate(turns):
            if not (turn.get("fact_refs") or []):
                continue
            packet = _dialogue_packet(ep_dir, idx, turn, turns, args.dialogue_window)
            dialogue_rows.append({"item": packet.get("item", {}), "packet": packet})

    samples = {
        "qa": [
            row["packet"]
            for row in _sample_with_major_items(
                qa_rows,
                args.num_qa,
                task="qa",
                seed=args.seed,
                mode=args.sampling,
                include_major=args.include_major_items,
                max_major=args.max_major_qa,
            )
        ],
        "nav": [
            row["packet"]
            for row in _sample_with_major_items(
                nav_rows,
                args.num_nav,
                task="nav",
                seed=args.seed,
                mode=args.sampling,
                include_major=args.include_major_items,
                max_major=args.max_major_nav,
            )
        ],
        "dialogue": [
            row["packet"]
            for row in _stratified_sample(
                dialogue_rows, args.num_dialogue, task="dialogue", seed=args.seed, mode=args.sampling
            )
        ],
    }
    return samples


def _load_existing_samples(output_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    return {
        task: _read_jsonl(output_dir / f"{task}_samples.jsonl")
        for task in ("qa", "nav", "dialogue")
    }


def _append_existing_samples(
    samples: Dict[str, List[Dict[str, Any]]],
    output_dir: Path,
    requested_counts: Dict[str, int],
) -> Dict[str, List[Dict[str, Any]]]:
    existing = _load_existing_samples(output_dir)
    merged: Dict[str, List[Dict[str, Any]]] = {}
    for task, new_packets in samples.items():
        old_packets = existing.get(task) or []
        target_count = requested_counts.get(task, 0)
        old_ids = {packet.get("annotation_id") for packet in old_packets}
        additions = [
            packet
            for packet in new_packets
            if packet.get("annotation_id") not in old_ids
        ]
        if target_count <= 0:
            merged[task] = old_packets + additions
        elif len(old_packets) >= target_count:
            merged[task] = old_packets[:target_count]
        else:
            merged[task] = old_packets + additions[: max(0, target_count - len(old_packets))]
        if target_count > 0 and len(merged[task]) < target_count:
            print(
                f"Warning: requested {target_count} {task} samples, "
                f"but only {len(merged[task])} are available after append.",
            )
    return merged


def write_outputs(samples: Dict[str, List[Dict[str, Any]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "annotation_guidelines.md").write_text(GUIDELINES, encoding="utf-8")
    manifest = {}
    for task, packets in samples.items():
        _dump_jsonl(output_dir / f"{task}_samples.jsonl", packets)
        _write_csv(output_dir / f"{task}_annotation.csv", packets, task)
        _write_markdown(output_dir / f"{task}_annotation.md", packets, f"NavChat {task.upper()} Human Annotation")
        manifest[task] = len(packets)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_qa", type=int, default=200)
    parser.add_argument("--num_nav", type=int, default=200)
    parser.add_argument("--num_dialogue", type=int, default=50)
    parser.add_argument("--sampling", choices=("head", "random", "stratified"), default="stratified")
    parser.add_argument("--dialogue_window", type=int, default=3)
    parser.add_argument("--seed", type=int, default=77)
    major_group = parser.add_mutually_exclusive_group()
    major_group.add_argument(
        "--include_major_items",
        dest="include_major_items",
        action="store_true",
        help="Force LLM-major QA/Nav items into the human-eval sample before filling remaining slots.",
    )
    major_group.add_argument(
        "--no_include_major_items",
        dest="include_major_items",
        action="store_false",
        help="Disable forced inclusion of LLM-major QA/Nav items.",
    )
    parser.set_defaults(include_major_items=True)
    parser.add_argument(
        "--max_major_qa",
        type=int,
        default=0,
        help="Maximum QA major items to force include. 0 means include all available up to --num_qa.",
    )
    parser.add_argument(
        "--max_major_nav",
        type=int,
        default=0,
        help="Maximum navigation major items to force include. 0 means include all available up to --num_nav.",
    )
    parser.add_argument(
        "--append_existing",
        action="store_true",
        help=(
            "Keep existing *_samples.jsonl items in output_dir and add new "
            "non-duplicate samples until the requested counts are reached. "
            "Annotation CSV/Markdown files are regenerated from the merged samples."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = build_samples(args)
    output_dir = Path(args.output_dir)
    if args.append_existing:
        samples = _append_existing_samples(
            samples,
            output_dir,
            {
                "qa": args.num_qa,
                "nav": args.num_nav,
                "dialogue": args.num_dialogue,
            },
        )
    write_outputs(samples, output_dir)
    print(
        "Wrote human-eval annotation packets:",
        ", ".join(f"{task}={len(rows)}" for task, rows in samples.items()),
    )


if __name__ == "__main__":
    main()
