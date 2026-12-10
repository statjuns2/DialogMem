#!/usr/bin/env python3
"""
Generate downstream QA tasks for phase-2 memory evaluation.

Uses the same enriched context as generate_navigation_instructions.py:
- dialogue metadata when available
- perceptual / episodic / social object memory metadata
- retrieval cue taxonomy + reasoning difficulty output

Usage:
  python generate_memory_qa.py --episode_dir memory_benchmark/CrMo8WxCyVb_0_3g
  python generate_memory_qa.py --episode_dir ... --profiles_dir scene_memory_profiles --out qa.json
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from memory_task_validation import build_validation_context, run_task_surface_validation
from generate_navigation_instructions import (
    DEFAULT_MAX_ITEMS,
    LLM_BATCH_SIZE,
    SCRIPT_DIR,
    TASK_SCHEMA_VERSION,
    _call_openai_json_array,
    _dedupe_evidence_rows,
    _merge_usage,
    _shorten,
    _deictic_to_third_person,
    _fact_type_to_retrieval,
    _format_dynamic_fact_text,
    _format_social_fact_text,
    _detemplate_fact_text,
    _evidence_rows_for_surface,
    _humanize_object_ref,
    _cue_summary_for_surface,
    _is_meaningful_dynamic_fact,
    _is_self_episodic_anchor,
    _naturalize_episodic_fact,
    _spec_for_surface_realization,
    build_generation_stats,
    build_object_target_index,
    build_target_metadata,
    build_task_generation_specs,
    sample_generation_specs,
    build_context,
    estimate_openai_cost,
    load_dialogue_data,
    load_episode_object_memory_metadata,
    load_facts_table,
    load_household_persona,
    load_json,
    load_openai_api_key,
    print_generation_stats,
    iter_episode_dirs,
    issue_indices_from_validation,
    blocking_indices_from_validation,
    validation_has_blocking_issues,
    _sort_items_by_spec_id,
)

QA_REALIZE_SYSTEM = """You are given precomputed QA task specs for a robot memory benchmark.
Each spec already fixes:
- target object_id and goal_id
- retrieval_cue domains/types
- reasoning difficulty
- retrieval_cue_facts: short, detemplated memory facts that identify the target object
- answer_fact: a short, detemplated fact from a different cue type than retrieval_cue

Your job is only to surface-realize each spec into one grounded QA pair.

Output ONLY a JSON array. Each item:
{
  "spec_id": "input spec_id",
  "question": "one question sentence",
  "expected_answer": "short natural-language answer",
  "reason": "one sentence explaining why this QA uses the specified cues"
}

Rules:
- Preserve the same target object and cue bundle from the input spec.
- The question must first identify the target using retrieval_cue_facts, then ask about answer_fact.
- Use only retrieval_cue_facts and answer_fact. Do not invent facts.
- Keep retrieval_cue_facts and answer_fact distinct. Do not turn the answer fact into another retrieval cue.
- Do not copy generator scaffolding or provenance wording. Avoid phrases like "Use this retrieval cue", "answer fact", "answer_type", "evidence", "significance for", or "changed from".
- Paraphrase the facts into natural household language while keeping the same meaning.
- Preserve numeric counts as digits when they appear in retrieval_cue_facts or answer_fact, such as "5 times"; do not spell them out as "five times".
- For dynamic facts written as "previously X; now Y", keep both states compactly and do not add unsupported transition words or extra actions.
- Episodic anchor cue facts may be short fragments such as "seen on the way to the refrigerator"; turn them into brief natural wording.
- Avoid stock phrases such as "while dealing with" or long phrasing such as "during the part of the episode involving".
- The expected_answer must answer from answer_fact only. It should not be the target object name unless the input explicitly asks for target identity.
- Do not use first person in answers. If answer_fact names a person, use that name.
- The answer must be natural language only, never an object_id token.
- Do not expose internal metadata words such as "rank", "goal segment", "pose index", "object_id", or raw JSON field names. Convert them into natural language.
- Do not output instance-id-like phrases such as "refrigerator 4", "cabinet_83", or any label with a trailing database number. Refer to objects naturally, such as "the refrigerator" or "the cabinet".
- English only."""


def _answer_candidate_text(value: Any) -> str:
    return str(value or "").strip()


QA_BLOCKED_ANSWER_TYPES = {
    "phase1_goal_anchor",
    "goal_anchor",
    "role",
}


QA_LOW_INFORMATION_ANSWERS = {
    "above",
    "below",
    "left_of",
    "right_of",
    "near",
    "next_to",
    "on",
    "under",
}


def _qa_clean_answer_text(answer_text: Any, answer_type: str = "") -> str:
    text = _detemplate_fact_text(answer_text, answer_type)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_usable_answer_fact(answer_type: str, answer_text: str) -> bool:
    typ = str(answer_type or "").strip().lower()
    text = str(answer_text or "").strip()
    text_l = text.lower()
    if not text:
        return False
    if typ in QA_BLOCKED_ANSWER_TYPES:
        return False
    if text_l in QA_LOW_INFORMATION_ANSWERS:
        return False
    if re.search(r"\b[a-z]+_[a-z0-9_]+\b", text_l):
        return False
    if re.search(r"\bclarify which .+ you mean\b", text_l):
        return False
    return True


def _normalize_cue_type(cue_type: Any) -> str:
    return str(cue_type or "").strip().lower().replace("_", "-")


def _answer_cue_signature(answer_type: str) -> Tuple[str, str]:
    typ = _normalize_cue_type(answer_type)
    if typ.startswith("perceptual-"):
        return "perceptual", typ[len("perceptual-") :]
    if typ in {"attribute", "relation"}:
        return "perceptual", typ
    social_mapping = {
        "alias": "shared-reference",
        "shared-alias": "shared-reference",
        "shared-reference": "shared-reference",
        "owner": "ownership",
        "ownership": "ownership",
        "primary-user": "primary-user",
        "primary-user": "primary-user",
        "shared-user": "shared-users",
        "shared-users": "shared-users",
        "significance": "significance",
        "personal-association": "personal-association",
        "routine-use": "routine-use",
        "dynamics": "dynamics",
        "dynamic": "dynamics",
    }
    if typ in social_mapping:
        return "social", social_mapping[typ]
    if typ in {"episodic-anchor", "frequency", "order", "relative-order"}:
        return "episodic", typ
    return "", typ


def _answer_crosses_retrieval_type(retrieval_cue: Dict[str, Any], answer_type: str) -> bool:
    answer_domain, answer_cue_type = _answer_cue_signature(answer_type)
    if not answer_cue_type:
        return False
    retrieval_domains = {
        str(x or "").strip().lower()
        for x in (retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else [])
        if str(x or "").strip()
    }
    retrieval_types = {
        _normalize_cue_type(x)
        for x in (retrieval_cue.get("types") if isinstance(retrieval_cue.get("types"), list) else [])
        if str(x or "").strip()
    }
    if answer_cue_type in retrieval_types:
        return False
    # For single-domain retrieval cues, require cross-domain QA so the pair cannot
    # be solved from dialogue-only social evidence or video-only perceptual evidence.
    if len(retrieval_domains) == 1 and answer_domain in retrieval_domains:
        return False
    return True


def _qa_cue_summary_for_surface(spec: Dict[str, Any]) -> str:
    retrieval_only = {
        "object_id": spec.get("object_id"),
        "retrieval_cue": spec.get("retrieval_cue") or {},
        "evidence": spec.get("retrieval_evidence") or [],
    }
    return _cue_summary_for_surface(retrieval_only)


def _format_cue_name(domain: str, cue_type: str) -> str:
    domain = str(domain or "").strip()
    cue_type = str(cue_type or "").strip().replace("-", " ")
    if domain and cue_type.startswith(f"{domain} "):
        return cue_type
    return f"{domain} {cue_type}".strip()


def _qa_reason_for_surface(spec: Dict[str, Any]) -> str:
    retrieval_cue = spec.get("retrieval_cue") if isinstance(spec.get("retrieval_cue"), dict) else {}
    domains = retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else []
    types = retrieval_cue.get("types") if isinstance(retrieval_cue.get("types"), list) else []
    cue_names = [
        _format_cue_name(domains[idx] if idx < len(domains) else "", typ)
        for idx, typ in enumerate(types)
    ]
    cue_names = [x for x in cue_names if x]
    if not cue_names:
        return "The question is grounded in the attached memory cue."
    if len(cue_names) == 1:
        return f"The question is grounded in the {cue_names[0]} cue."
    if len(cue_names) == 2:
        return f"The question combines {cue_names[0]} and {cue_names[1]} cues."
    return "The question combines " + ", ".join(cue_names[:-1]) + f", and {cue_names[-1]} cues."


def _qa_signature(item: Dict[str, Any]) -> Tuple[str, str, Tuple[str, ...], str, str]:
    retrieval_cue = item.get("retrieval_cue") if isinstance(item.get("retrieval_cue"), dict) else {}
    return (
        str(item.get("object_id") or item.get("object_id_ref") or "").strip(),
        str(item.get("goal_id") or item.get("goal_id_ref") or "").strip(),
        tuple(sorted(str(x or "").strip() for x in (retrieval_cue.get("types") or []))),
        str(item.get("answer_type") or "").strip(),
        str(item.get("answer_summary") or "").strip(),
    )


def _max_qa_spec_index(items: List[Dict[str, Any]]) -> int:
    max_idx = -1
    for item in items:
        spec_id = str(item.get("spec_id") or "")
        if not spec_id.startswith("qa_"):
            continue
        try:
            max_idx = max(max_idx, int(spec_id.split("_", 1)[1]))
        except Exception:
            continue
    return max_idx


def _qa_spec_for_surface_realization(spec: Dict[str, Any], spec_id: str) -> Dict[str, Any]:
    retrieval_spec = {
        "object_id": spec.get("object_id"),
        "retrieval_cue": spec.get("retrieval_cue") or {},
        "reasoning_difficulty": spec.get("reasoning_difficulty"),
        "evidence": spec.get("retrieval_evidence") or spec.get("evidence") or [],
    }
    payload = _spec_for_surface_realization(retrieval_spec, spec_id)
    payload["target"] = _humanize_object_ref(spec.get("object_id"))
    payload["retrieval_cue_facts"] = payload.pop("cue_facts", [])
    answer_rows = [r for r in (spec.get("answer_evidence") or []) if isinstance(r, dict)]
    answer_type = str(spec.get("answer_type") or "").strip()
    answer_text = str(spec.get("answer_summary") or "").strip()
    if answer_rows:
        row = answer_rows[0]
        answer_type = answer_type or str(row.get("fact_type") or "").strip()
        answer_text = str(row.get("evidence_text") or answer_text).strip()
    payload["answer_fact"] = {
        "type": answer_type,
        "text": _qa_clean_answer_text(answer_text, answer_type),
    }
    return payload


def _qa_answer_candidates_by_object(context: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Collect grounded answer facts per object, separate from retrieval cue specs."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    source_dialogue = context.get("source_files", {}).get("dialogue_turns", "dialogue_metadata.json")
    source_memory = context.get("source_files", {}).get("memory_objects", "episode_object_social_metadata.json")

    def add(oid: str, answer_type: str, answer_text: str, evidence: Dict[str, Any]) -> None:
        oid = str(oid or "").strip()
        answer_type = str(answer_type or "").strip()
        answer_text = _qa_clean_answer_text(_answer_candidate_text(answer_text), answer_type)
        if not oid or not _is_usable_answer_fact(answer_type, answer_text):
            return
        row = {
            "answer_type": answer_type,
            "answer_domain": _answer_cue_signature(answer_type)[0],
            "answer_cue_type": _answer_cue_signature(answer_type)[1],
            "answer_summary": _shorten(answer_text, 180),
            "answer_evidence": [evidence],
        }
        key = (row["answer_type"], row["answer_summary"])
        cur_keys = {
            (x.get("answer_type"), x.get("answer_summary"))
            for x in out.get(oid, [])
        }
        if key not in cur_keys:
            out.setdefault(oid, []).append(row)

    for turn in context.get("dialogue_fact_turns") or context.get("dialogue_turns") or []:
        grounded = [str(x) for x in (turn.get("grounded_object_ids") or []) if x]
        if not grounded:
            continue
        turn_text = _shorten(turn.get("text"), 180)
        for ref in turn.get("fact_refs") or []:
            if not isinstance(ref, dict):
                continue
            kind = str(ref.get("kind") or "").strip()
            typ = str(ref.get("type") or kind or "dialogue_fact").strip()
            mapped = _fact_type_to_retrieval(kind, typ, ref)
            cue_type = mapped[1] if mapped else typ
            if kind == "social":
                answer_text = _format_social_fact_text(
                    {
                        "type": typ,
                        "person": ref.get("person"),
                        "speaker": ref.get("speaker") or turn.get("speaker_person"),
                        "value": ref.get("value"),
                        "people": ref.get("people"),
                    },
                    cue_type,
                    turn.get("text"),
                )
            elif kind == "dynamic":
                payload = ref.get("payload") if isinstance(ref.get("payload"), dict) else ref
                if not _is_meaningful_dynamic_fact(payload):
                    continue
                answer_text = _format_dynamic_fact_text(payload, turn.get("text"))
                typ = "dynamics"
            elif kind == "perceptual" and typ == "relation":
                quote = ref.get("evidence_quote")
                relation = str(ref.get("relation") or "").replace("_", " ").strip()
                landmark = str(ref.get("object") or "").strip()
                answer_text = quote or (f"{relation} the {landmark}" if relation and landmark else "")
            else:
                answer_text = _deictic_to_third_person(
                    ref.get("value")
                    or ref.get("relation")
                    or ref.get("key")
                    or turn.get("text")
                )
            for oid in grounded:
                add(
                    oid,
                    typ,
                    answer_text,
                    {
                        "source_file": source_dialogue,
                        "source_section": "dialogue_turns",
                        "object_id": oid,
                        "fact_type": typ,
                        "evidence_text": _shorten(answer_text, 180),
                    },
                )

    for row in context.get("memory_objects") or []:
        oid = str(row.get("object_id") or "").strip()
        if not oid:
            continue
        for fact in row.get("episodic_facts") or []:
            if _is_self_episodic_anchor(oid, fact):
                continue
            mapped = _fact_type_to_retrieval("episodic", fact.get("type"), fact)
            if not mapped:
                continue
            _, cue_type = mapped
            answer_text = _naturalize_episodic_fact(fact)
            add(
                oid,
                cue_type,
                answer_text,
                {
                    "source_file": source_memory,
                    "source_section": "memory_objects",
                    "object_id": oid,
                    "fact_type": cue_type,
                    "evidence_text": _shorten(answer_text, 180),
                },
            )
        for fact in row.get("social_facts") or []:
            typ = str(fact.get("type") or "social").strip()
            mapped = _fact_type_to_retrieval("social", typ, fact)
            cue_type = mapped[1] if mapped else typ
            answer_text = _format_social_fact_text(fact, cue_type, row.get("desc") or "")
            add(
                oid,
                typ,
                answer_text,
                {
                    "source_file": source_memory,
                    "source_section": "memory_objects",
                    "object_id": oid,
                    "fact_type": typ,
                    "evidence_text": _shorten(answer_text, 180),
                },
            )
        for fact in row.get("dynamic_candidates") or []:
            answer_text = _format_dynamic_fact_text(fact, row.get("desc") or "")
            add(
                oid,
                "dynamics",
                answer_text,
                {
                    "source_file": source_memory,
                    "source_section": "memory_objects",
                    "object_id": oid,
                    "fact_type": "dynamics",
                    "evidence_text": _shorten(answer_text, 180),
                },
            )
        for fact in row.get("perceptual_facts") or []:
            typ = str(fact.get("type") or "perceptual").strip()
            if typ == "relation":
                answer_text = fact.get("evidence_quote") or (
                    f"{str(fact.get('relation') or '').replace('_', ' ')} the {fact.get('object')}"
                    if fact.get("relation") and fact.get("object")
                    else ""
                )
            else:
                answer_text = fact.get("value") or fact.get("object") or fact.get("evidence_quote")
            add(
                oid,
                f"perceptual-{typ}",
                answer_text,
                {
                    "source_file": source_memory,
                    "source_section": "memory_objects",
                    "object_id": oid,
                    "fact_type": f"perceptual-{typ}",
                    "evidence_text": _shorten(answer_text, 180),
                },
            )
    return out


def build_qa_generation_specs(
    context: Dict[str, Any],
    *,
    answer_domain_filter: Optional[Set[str]] = None,
    existing_signatures: Optional[Set[Tuple[str, str, Tuple[str, ...], str, str]]] = None,
) -> List[Dict[str, Any]]:
    """Navigation-style retrieval specs plus a separate grounded answer fact."""
    base_specs = build_task_generation_specs(context)
    answers_by_oid = _qa_answer_candidates_by_object(context)
    qa_specs: List[Dict[str, Any]] = []
    answer_domain_filter = {str(x).strip().lower() for x in (answer_domain_filter or set()) if str(x).strip()}
    existing_signatures = existing_signatures or set()
    for spec in base_specs:
        oid = str(spec.get("object_id") or "")
        candidates = answers_by_oid.get(oid) or []
        if not candidates:
            continue
        retrieval_types: Set[str] = set((spec.get("retrieval_cue") or {}).get("types") or [])
        retrieval_cue = spec.get("retrieval_cue") if isinstance(spec.get("retrieval_cue"), dict) else {}
        retrieval_evidence_text = {
            str(ev.get("evidence_text") or "")
            for ev in spec.get("evidence") or []
        }
        retrieval_summary_l = str(spec.get("cue_summary") or "").lower()
        chosen = None
        for cand in candidates:
            ans_type = str(cand.get("answer_type") or "")
            ans_summary = str(cand.get("answer_summary") or "")
            ans_domain = str(cand.get("answer_domain") or "").strip().lower()
            if answer_domain_filter and ans_domain not in answer_domain_filter:
                continue
            if not _is_usable_answer_fact(ans_type, ans_summary):
                continue
            if not _answer_crosses_retrieval_type(retrieval_cue, ans_type):
                continue
            ans_evidence = cand.get("answer_evidence") or []
            ans_texts = {str(ev.get("evidence_text") or "") for ev in ans_evidence}
            overlaps_summary = bool(ans_summary and ans_summary.lower() in retrieval_summary_l)
            if (
                ans_type not in retrieval_types
                and not (ans_texts & retrieval_evidence_text)
                and not overlaps_summary
            ):
                chosen = cand
                break
        if chosen is None:
            for cand in candidates:
                ans_summary = str(cand.get("answer_summary") or "")
                ans_type = str(cand.get("answer_type") or "")
                ans_domain = str(cand.get("answer_domain") or "").strip().lower()
                if (
                    (not answer_domain_filter or ans_domain in answer_domain_filter)
                    and
                    _is_usable_answer_fact(ans_type, ans_summary)
                    and _answer_crosses_retrieval_type(retrieval_cue, ans_type)
                    and ans_summary.lower() not in retrieval_summary_l
                ):
                    chosen = cand
                    break
        if chosen is None:
            continue
        answer_evidence = _dedupe_evidence_rows(chosen.get("answer_evidence") or [])
        retrieval_evidence = _dedupe_evidence_rows(spec.get("evidence") or [])
        qspec = dict(spec)
        qspec["qa_mode"] = "retrieve_target_then_answer_fact"
        qspec["answer_type"] = chosen.get("answer_type")
        qspec["answer_domain"] = chosen.get("answer_domain")
        qspec["answer_cue_type"] = chosen.get("answer_cue_type")
        qspec["answer_summary"] = chosen.get("answer_summary")
        qspec["answer_evidence"] = answer_evidence
        qspec["retrieval_evidence"] = retrieval_evidence
        qspec["evidence"] = _dedupe_evidence_rows(retrieval_evidence + answer_evidence)
        qspec["cue_summary"] = (
            f"Use this retrieval cue to identify the target: {spec.get('cue_summary')}. "
            f"Then ask about the target's {chosen.get('answer_type')}: {chosen.get('answer_summary')}"
        )
        if _qa_signature(qspec) in existing_signatures:
            continue
        qa_specs.append(qspec)
    return qa_specs


def generate_qa_llm(
    context: Dict[str, Any],
    episode_info: Dict[str, Any],
    max_items: Optional[int] = None,
    model: str = "gpt-4o",
    temperature: float = 0.2,
    api_key: Optional[str] = None,
    skip_spec_ids: Optional[Set[str]] = None,
    limit_items: Optional[int] = None,
    answer_domain_filter: Optional[Set[str]] = None,
    existing_signatures: Optional[Set[Tuple[str, str, Tuple[str, ...], str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict]]:
    api_key = api_key or load_openai_api_key()
    if not api_key:
        print("[generate_memory_qa] No OPENAI_API_KEY or .openai_key", file=sys.stderr)
        return [], None
    specs = sample_generation_specs(
        build_qa_generation_specs(
            context,
            answer_domain_filter=answer_domain_filter,
            existing_signatures=existing_signatures,
        ),
        max_items,
    )
    skip_spec_ids = set(skip_spec_ids or set())
    indexed_specs = [
        (idx, spec)
        for idx, spec in enumerate(specs)
        if f"qa_{idx}" not in skip_spec_ids
    ]
    if limit_items is not None:
        indexed_specs = indexed_specs[:max(0, int(limit_items))]
    if not indexed_specs:
        return [], None
    usage_info = None
    realized_by_id: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(indexed_specs), LLM_BATCH_SIZE):
        batch = []
        for j, spec in indexed_specs[i:i + LLM_BATCH_SIZE]:
            batch.append(_qa_spec_for_surface_realization(spec, f"qa_{j}"))
        arr, usage = _call_openai_json_array(
            system_prompt=QA_REALIZE_SYSTEM,
            user_payload={"scene_id": context.get("scene_id"), "task": "qa", "specs": batch},
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_tokens=2600,
        )
        usage_info = _merge_usage(usage_info, usage)
        for item in arr:
            if isinstance(item, dict) and item.get("spec_id"):
                realized_by_id[str(item["spec_id"])] = item
    qa_list = []
    for i, spec in indexed_specs:
        item = realized_by_id.get(f"qa_{i}", {})
        q = (item.get("question") or "").strip() or (item.get("expected_answer") or "").strip()
        if not q:
            continue
        retrieval_cue = spec.get("retrieval_cue") if isinstance(spec.get("retrieval_cue"), dict) else {}
        domains = retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else []
        cue_types = retrieval_cue.get("types") if isinstance(retrieval_cue.get("types"), list) else []
        compositional = bool(retrieval_cue.get("compositional")) if retrieval_cue else len(domains) > 1
        evidence_rows = _evidence_rows_for_surface(spec.get("evidence") or [])
        difficulty = str(spec.get("reasoning_difficulty") or "").strip().lower()
        if difficulty not in {"easy", "medium", "hard"}:
            difficulty = "easy" if not compositional and len(cue_types) <= 1 else "hard" if compositional else "medium"
        qa_list.append({
            "task": "qa",
            "spec_id": f"qa_{i}",
            "question": str(item.get("question", "")).strip(),
            "expected_answer": str(item.get("expected_answer", "")).strip(),
            "reason": _qa_reason_for_surface(spec),
            "cue_summary": _qa_cue_summary_for_surface(spec),
            "reasoning_difficulty": difficulty,
            "retrieval_cue": {
                "domains": domains,
                "types": cue_types,
                "compositional": compositional,
            },
            "object_id_ref": spec.get("object_id"),
            "goal_id_ref": spec.get("goal_id"),
            "target_metadata": build_target_metadata(episode_info, spec.get("object_id"), spec.get("goal_id")),
            "answer_type": spec.get("answer_type"),
            "answer_domain": spec.get("answer_domain"),
            "answer_cue_type": spec.get("answer_cue_type"),
            "answer_summary": spec.get("answer_summary"),
            "answer_evidence": _evidence_rows_for_surface(spec.get("answer_evidence") or []),
            "retrieval_evidence": _evidence_rows_for_surface(spec.get("retrieval_evidence") or []),
            "evidence": evidence_rows,
        })
    return qa_list, usage_info


def repair_qa_items(
    items: List[Dict[str, Any]],
    indices: List[int],
    *,
    model: str,
    temperature: float,
    api_key: Optional[str],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Regenerate only QA surfaces for items with blocking validation issues."""
    if not indices:
        return {"attempted": 0, "repaired": 0, "indices": []}, None
    api_key = api_key or load_openai_api_key()
    if not api_key:
        return {"attempted": len(indices), "repaired": 0, "indices": indices, "skipped": "no API key"}, None

    batch: List[Dict[str, Any]] = []
    for idx in indices:
        if idx < 0 or idx >= len(items):
            continue
        item = items[idx]
        repair_spec = {
            "object_id": item.get("object_id_ref"),
            "retrieval_cue": item.get("retrieval_cue") or {},
            "reasoning_difficulty": item.get("reasoning_difficulty"),
            "answer_type": item.get("answer_type"),
            "answer_summary": item.get("answer_summary"),
            "answer_evidence": item.get("answer_evidence") or [],
            "retrieval_evidence": item.get("retrieval_evidence") or [],
            "evidence": item.get("evidence") or [],
        }
        payload = _qa_spec_for_surface_realization(repair_spec, f"repair_{idx}")
        payload["previous_question"] = item.get("question")
        payload["previous_expected_answer"] = item.get("expected_answer")
        payload["repair_instruction"] = (
            "Regenerate the QA pair only. The question must identify the same target using "
            "retrieval_cue_facts, then ask about answer_fact. The expected answer must be "
            "supported only by answer_fact. Avoid unsupported facts, internal metadata, and template wording."
        )
        batch.append(payload)
    if not batch:
        return {"attempted": len(indices), "repaired": 0, "indices": indices}, None

    arr, usage = _call_openai_json_array(
        system_prompt=QA_REALIZE_SYSTEM,
        user_payload={"task": "qa_repair", "specs": batch},
        model=model,
        temperature=temperature,
        api_key=api_key,
        max_tokens=min(4096, 540 * len(batch) + 700),
    )
    repaired = 0
    realized_by_id = {
        str(item.get("spec_id")): item
        for item in arr
        if isinstance(item, dict) and item.get("spec_id")
    }
    for idx in indices:
        realized = realized_by_id.get(f"repair_{idx}") or {}
        question = str(realized.get("question") or "").strip()
        answer = str(realized.get("expected_answer") or "").strip()
        if idx < 0 or idx >= len(items) or not question or not answer:
            continue
        items[idx]["question"] = question
        items[idx]["expected_answer"] = answer
        if str(realized.get("reason") or "").strip():
            items[idx]["reason"] = str(realized.get("reason") or "").strip()
        repaired += 1
    return {"attempted": len(indices), "repaired": repaired, "indices": indices}, usage


def generate_for_episode(ep_dir: Path, args: Any, *, out_path: Optional[Path] = None) -> bool:
    """Generate QA for one episode. Returns False on a recoverable skip."""
    if not ep_dir.is_dir():
        print(f"Not a directory: {ep_dir}", file=sys.stderr)
        return False
    out_path = out_path or ep_dir / "qa.json"
    existing_qa: List[Dict[str, Any]] = []
    existing_spec_ids: Set[str] = set()
    existing_signatures: Set[Tuple[str, str, Tuple[str, ...], str, str]] = set()
    fill_limit: Optional[int] = None
    if getattr(args, "skip_existing", False) or getattr(args, "append_existing", False):
        existing = load_json(out_path)
        existing_qa = (
            existing.get("qa") or []
            if isinstance(existing, dict) and isinstance(existing.get("qa"), list)
            else []
        )
        existing_signatures = {
            _qa_signature(item)
            for item in existing_qa
            if isinstance(item, dict)
        }
    if getattr(args, "skip_existing", False):
        existing_count = (
            len(existing_qa)
        )
        min_items = max(1, int(getattr(args, "skip_existing_min_items", 71) or 1))
        if existing_count >= min_items:
            print(
                f"Skip {ep_dir.name}: existing qa.json with "
                f"{existing_count} QA items.",
                file=sys.stderr,
            )
            return True
        if existing_count:
            target_count = max(min_items, int(args.max_items or min_items))
            fill_limit = max(0, target_count - existing_count)
            existing_spec_ids = {
                str(item.get("spec_id"))
                for item in existing_qa
                if isinstance(item, dict) and item.get("spec_id")
            }
            print(
                f"Fill {ep_dir.name}: existing qa.json has "
                f"{existing_count} QA items; generating up to {fill_limit} more.",
                file=sys.stderr,
            )

    dialogue = load_dialogue_data(ep_dir)
    episode_info = load_json(ep_dir / "episode_info.json")
    if not dialogue or not episode_info:
        print(f"Skip {ep_dir.name}: missing dialogue.json/dialogue_metadata.json or episode_info.json", file=sys.stderr)
        return False

    facts = load_facts_table(ep_dir)
    scene_id = episode_info.get("scene_id", "")
    profiles_dir = Path(args.profiles_dir or (SCRIPT_DIR / "scene_memory_profiles")).resolve()
    persona = load_household_persona(profiles_dir, scene_id)
    memory_metadata = load_episode_object_memory_metadata(ep_dir)

    context = build_context(dialogue, episode_info, facts, persona, memory_metadata)
    specs = sample_generation_specs(build_qa_generation_specs(context), args.max_items)
    qa_list, usage = generate_qa_llm(
        context,
        episode_info,
        max_items=args.max_items,
        model=args.model,
        temperature=args.temperature,
        skip_spec_ids=existing_spec_ids,
        limit_items=fill_limit,
        answer_domain_filter={
            x.strip().lower()
            for x in str(getattr(args, "answer_domain_filter", "") or "").split(",")
            if x.strip()
        } or None,
        existing_signatures=existing_signatures,
    )
    generation_stats = build_generation_stats(
        usage=usage,
        model=args.model,
        temperature=args.temperature,
        num_specs=len(specs),
        batch_size=LLM_BATCH_SIZE,
        num_generated=len(qa_list),
    )
    print_generation_stats("qa", generation_stats)

    if not qa_list:
        if existing_qa:
            print(
                f"Skip {ep_dir.name}: no new QA generated; existing file left unchanged.",
                file=sys.stderr,
            )
            return False
        print(f"Skip {ep_dir.name}: no QA generated.", file=sys.stderr)
        return False

    validation_context = build_validation_context(
        dialogue,
        episode_info,
        facts,
        persona,
        memory_metadata,
    )
    validation, validation_usage = run_task_surface_validation(
        qa_list,
        task="qa",
        context=validation_context,
        mode=args.validate_surface,
        api_key=load_openai_api_key() if args.validate_surface in ("llm", "all") else None,
        model=args.model,
    )
    if validation_usage:
        generation_stats["validation_usage"] = validation_usage
    if validation:
        cs = validation.get("combined_summary") or {}
        print(
            f"[qa validation] {ep_dir.name}: critical={cs.get('critical', 0)} "
            f"major={cs.get('major', 0)} warning={cs.get('warning', 0)} mode={validation.get('mode')}",
            file=sys.stderr,
        )
    repair_log: List[Dict[str, Any]] = []
    if (
        validation
        and args.validate_repair
        and args.validate_surface not in ("off", "none", "false")
        and validation_has_blocking_issues(validation)
    ):
        repair_api_key = load_openai_api_key()
        max_attempts = max(0, int(args.validate_repair_max))
        for attempt in range(1, max_attempts + 1):
            indices = blocking_indices_from_validation(validation)
            if not indices:
                break
            repair_report, repair_usage = repair_qa_items(
                qa_list,
                indices,
                model=args.model,
                temperature=args.temperature,
                api_key=repair_api_key,
            )
            repair_report["attempt"] = attempt
            if repair_usage:
                generation_stats["repair_usage"] = _merge_usage(
                    generation_stats.get("repair_usage"), repair_usage
                )
            validation, validation_usage = run_task_surface_validation(
                qa_list,
                task="qa",
                context=validation_context,
                mode=args.validate_surface,
                api_key=repair_api_key if args.validate_surface in ("llm", "all") else None,
                model=args.model,
            )
            if validation_usage:
                generation_stats["validation_usage"] = _merge_usage(
                    generation_stats.get("validation_usage"), validation_usage
                )
            repair_report["remaining_blocking_indices"] = blocking_indices_from_validation(validation)
            repair_log.append(repair_report)
            cs = (validation or {}).get("combined_summary") or {}
            print(
                f"[qa repair] {ep_dir.name} attempt={attempt}: "
                f"repaired={repair_report.get('repaired', 0)}/{repair_report.get('attempted', 0)} "
                f"critical={cs.get('critical', 0)} major={cs.get('major', 0)} "
                f"warning={cs.get('warning', 0)}",
                file=sys.stderr,
            )
            if not validation_has_blocking_issues(validation):
                break
    if repair_log:
        generation_stats["validation_repair"] = repair_log

    if validation and args.validate_drop_issues and args.validate_surface not in ("off", "none", "false"):
        drop_severities = {
            sev.strip().lower()
            for sev in str(args.validate_drop_severities or "critical,major").split(",")
            if sev.strip()
        }
        drop_indices = issue_indices_from_validation(validation, drop_severities)
        if drop_indices:
            drop_set = set(drop_indices)
            before_drop = len(qa_list)
            qa_list = [item for idx, item in enumerate(qa_list) if idx not in drop_set]
            generation_stats["validation_drop"] = {
                "enabled": True,
                "severities": sorted(drop_severities),
                "dropped_indices": drop_indices,
                "num_before_drop": before_drop,
                "num_after_drop": len(qa_list),
            }
            generation_stats["num_generated_before_drop"] = before_drop
            generation_stats["num_generated"] = len(qa_list)
            print(
                f"[qa drop] {ep_dir.name}: dropped={len(drop_indices)} "
                f"remaining={len(qa_list)} severities={','.join(sorted(drop_severities))}",
                file=sys.stderr,
            )
            validation, validation_usage = run_task_surface_validation(
                qa_list,
                task="qa",
                context=validation_context,
                mode=args.validate_surface,
                api_key=load_openai_api_key() if args.validate_surface in ("llm", "all") else None,
                model=args.model,
            )
            if validation_usage:
                generation_stats["validation_usage"] = _merge_usage(
                    generation_stats.get("validation_usage"), validation_usage
                )

    if not getattr(args, "no_print", False):
        for i, qa in enumerate(qa_list, 1):
            print(f"--- [qa] #{i} ---")
            print(f"Q: {qa['question']}")
            print(f"A: {qa['expected_answer']}")
            print()

    output_qa = qa_list
    if existing_qa:
        if getattr(args, "append_existing", False):
            next_idx = _max_qa_spec_index(existing_qa) + 1
            for item in qa_list:
                item["spec_id"] = f"qa_{next_idx}"
                next_idx += 1
        output_qa = _sort_items_by_spec_id(existing_qa + qa_list, "qa")
        generation_stats["existing_items_preserved"] = len(existing_qa)
        generation_stats["num_generated_new"] = len(qa_list)
        generation_stats["num_generated"] = len(output_qa)
        generation_stats["validation_scope"] = "new_items_only"

    payload = {
        "schema_version": TASK_SCHEMA_VERSION,
        "episode": ep_dir.name,
        "scene_id": scene_id,
        "qa": output_qa,
        "generation_stats": generation_stats,
        "validation": validation,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(output_qa)} QA to {out_path}", file=sys.stderr)
    if validation and args.validate_fail_on_issue:
        cs = validation.get("combined_summary") or {}
        if cs.get("critical", 0) or cs.get("major", 0):
            return False
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate memory QA via LLM (same pipeline as generate_navigation_instructions, QA prompt only)")
    parser.add_argument("--episode_dir", type=str, default=None, help="Episode directory (dialogue.json, episode_info.json, facts_table.json)")
    parser.add_argument("--benchmark_dir", type=str, default=None, help="Benchmark directory containing episode subdirectories")
    parser.add_argument("--profiles_dir", type=str, default=None, help="Scene memory profiles root (default: SCRIPT_DIR/scene_memory_profiles)")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path (default: episode_dir/qa.json)")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_items", type=int, default=DEFAULT_MAX_ITEMS, help="Maximum number of tasks to surface-generate after balanced sampling")
    parser.add_argument(
        "--validate_surface",
        type=str,
        default="rules",
        choices=("off", "rules", "llm", "all"),
        help="Validate generated QA for hallucination and metadata leakage after surface realization",
    )
    parser.add_argument(
        "--validate_fail_on_issue",
        action="store_true",
        help="Exit with code 1 if validation reports any critical or major issue",
    )
    parser.add_argument(
        "--validate_repair",
        action="store_true",
        help="Regenerate items with critical or major validation issues, then re-run validation",
    )
    parser.add_argument(
        "--validate_repair_max",
        type=int,
        default=2,
        help="Maximum repair/regeneration attempts for critical or major validation issues",
    )
    parser.add_argument(
        "--validate_drop_issues",
        action="store_true",
        help="Drop generated items whose final validation has selected severities",
    )
    parser.add_argument(
        "--validate_drop_severities",
        type=str,
        default="critical,major",
        help="Comma-separated severities to drop when --validate_drop_issues is set",
    )
    parser.add_argument("--no_print", action="store_true", help="Do not print QA to stdout")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip episodes whose output qa.json already exists and contains QA items",
    )
    parser.add_argument(
        "--skip_existing_min_items",
        type=int,
        default=71,
        help="With --skip_existing, skip only when an existing output has at least this many QA items",
    )
    parser.add_argument(
        "--append_existing",
        action="store_true",
        help="Preserve existing qa.json items and append newly generated items instead of overwriting",
    )
    parser.add_argument(
        "--answer_domain_filter",
        type=str,
        default="",
        help="Optional comma-separated answer domains to generate (e.g. episodic)",
    )
    args = parser.parse_args()

    if bool(args.episode_dir) == bool(args.benchmark_dir):
        print("Provide exactly one of --episode_dir or --benchmark_dir", file=sys.stderr)
        sys.exit(1)

    if args.benchmark_dir:
        benchmark_dir = Path(args.benchmark_dir).resolve()
        episode_dirs = iter_episode_dirs(benchmark_dir)
        if not episode_dirs:
            print(f"No valid episode directories found in {benchmark_dir}", file=sys.stderr)
            sys.exit(1)
        out_root = Path(args.out).resolve() if args.out else None
        ok = 0
        failed = 0
        for i, ep_dir in enumerate(episode_dirs, 1):
            print(f"[qa] {i}/{len(episode_dirs)} {ep_dir.name}", file=sys.stderr)
            ep_out = (out_root / ep_dir.name / "qa.json") if out_root else None
            if generate_for_episode(ep_dir, args, out_path=ep_out):
                ok += 1
            else:
                failed += 1
        print(f"[qa] completed: ok={ok} failed={failed}", file=sys.stderr)
        if failed and args.validate_fail_on_issue:
            sys.exit(1)
        return

    ep_dir = Path(args.episode_dir).resolve()
    out_path = Path(args.out) if args.out else None
    if not generate_for_episode(ep_dir, args, out_path=out_path):
        sys.exit(1)


if __name__ == "__main__":
    main()
