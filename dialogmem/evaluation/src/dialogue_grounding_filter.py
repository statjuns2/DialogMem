from __future__ import annotations

from collections import defaultdict
from typing import Any, DefaultDict, Dict, Iterable, List, Set


NON_SOCIAL_FACT_TYPES = {
    "attribute",
    "relation",
    "episodic-anchor",
    "order",
    "frequency",
    "relative-order",
}

ANSWER_SOCIAL_FACT_KEY_MAP = {
    "alias": {"social:alias"},
    "shared-alias": {"social:alias"},
    "shared-reference": {"social:alias"},
    "significance": {"social:significance"},
    "personal-association": {"social:personal_association"},
    "personal_association": {"social:personal_association"},
    "routine-use": {"social:routine_use", "dynamic:routine_use"},
    "routine_use": {"social:routine_use", "dynamic:routine_use"},
    "owner": {"dynamic:owner"},
    "ownership": {"dynamic:owner"},
    "primary-user": {"dynamic:primary_user"},
    "primary_user": {"dynamic:primary_user"},
    "shared-user": {"dynamic:shared_user"},
    "shared_user": {"dynamic:shared_user"},
    "shared-users": {"dynamic:shared_user"},
    "shared_users": {"dynamic:shared_user"},
    "dynamics": {"dynamic:*"},
    "dynamic": {"dynamic:*"},
}


def _is_social_fact_row(row: Dict[str, Any]) -> bool:
    fact_type = str(row.get("fact_type") or "").strip().lower()
    return bool(fact_type) and fact_type not in NON_SOCIAL_FACT_TYPES


def _object_label_from_id(object_id: str) -> str:
    base = str(object_id or "").strip()
    if not base:
        return ""
    if "_" in base:
        base = base.rsplit("_", 1)[0]
    return base.replace("_", " ").strip().lower()


def _target_object_ids_for_ref(turn: Dict[str, Any], ref: Dict[str, Any]) -> Set[str]:
    content_ids = [str(x) for x in (turn.get("content_object_ids") or []) if x]
    commanded_ids = [str(x) for x in (turn.get("commanded_object_ids") or []) if x]
    visible_ids = [str(x) for x in (turn.get("visible_object_ids") or []) if x]
    grounded_ids = [str(x) for x in (turn.get("grounded_object_ids") or []) if x]
    text = str(turn.get("text") or "").strip().lower()
    subject_object_id = str(ref.get("subject_object_id") or "").strip()
    if subject_object_id:
        return {subject_object_id}

    candidate_ids = content_ids or commanded_ids or grounded_ids or visible_ids
    if not candidate_ids:
        return set()
    if len(candidate_ids) == 1:
        return {candidate_ids[0]}

    matched = {oid for oid in candidate_ids if _object_label_from_id(oid) and _object_label_from_id(oid) in text}
    if matched:
        return matched
    return set(candidate_ids)


def _dialogue_grounding_index(dialogue_data: Dict[str, Any]) -> DefaultDict[str, Set[str]]:
    out: DefaultDict[str, Set[str]] = defaultdict(set)
    turns = dialogue_data.get("turns") or dialogue_data.get("dialogue_turns") or []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        for ref in turn.get("fact_refs") or []:
            if not isinstance(ref, dict):
                continue
            object_ids = _target_object_ids_for_ref(turn, ref)
            if not object_ids:
                continue
            kind = str(ref.get("kind") or "").strip().lower()
            if kind == "social":
                fact_type = str(ref.get("type") or "").strip().lower()
                if not fact_type:
                    continue
                key = f"social:{fact_type}"
            elif kind == "dynamic":
                fact_type = str(ref.get("type") or "").strip().lower()
                payload = ref.get("payload") if isinstance(ref.get("payload"), dict) else {}
                target_fact_type = str(payload.get("target_fact_type") or "").strip().lower()
                if fact_type == "correction_candidate":
                    key = "dynamic:correction_candidate"
                elif target_fact_type:
                    key = f"dynamic:{target_fact_type}"
                else:
                    key = "dynamic:*"
                out["dynamic:*"].update(object_ids)
            else:
                continue
            out[key].update(object_ids)
    return out


def _candidate_keys_for_fact_row(row: Dict[str, Any]) -> Set[str]:
    fact_type = str(row.get("fact_type") or "").strip().lower().replace("_", "-")
    return ANSWER_SOCIAL_FACT_KEY_MAP.get(fact_type, set())


def _match_fact_row_to_ref(row: Dict[str, Any], turn: Dict[str, Any], ref: Dict[str, Any]) -> bool:
    object_ids = _target_object_ids_for_ref(turn, ref)
    if not object_ids:
        return False
    object_id = str(row.get("object_id") or "").strip()
    if object_id and object_id not in object_ids:
        return False
    kind = str(ref.get("kind") or "").strip().lower()
    candidate_keys = _candidate_keys_for_fact_row(row)
    if not candidate_keys:
        return False
    if kind == "social":
        fact_type = str(ref.get("type") or "").strip().lower()
        key = f"social:{fact_type}" if fact_type else ""
        return key in candidate_keys
    if kind == "dynamic":
        fact_type = str(ref.get("type") or "").strip().lower()
        payload = ref.get("payload") if isinstance(ref.get("payload"), dict) else {}
        target_fact_type = str(payload.get("target_fact_type") or "").strip().lower()
        if "dynamic:*" in candidate_keys:
            return True
        if fact_type == "correction_candidate":
            return "dynamic:correction_candidate" in candidate_keys
        if target_fact_type:
            return f"dynamic:{target_fact_type}" in candidate_keys
    return False


def dialogue_turn_rows_for_item_evidence(item: Dict[str, Any], task: str, dialogue_data: Dict[str, Any]) -> List[str]:
    turns = dialogue_data.get("turns") or dialogue_data.get("dialogue_turns") or []
    evidence_rows = list(item.get("retrieval_evidence") or item.get("evidence") or [])
    if task == "qa":
        evidence_rows.extend(item.get("answer_evidence") or [])
    kept: List[str] = []
    seen: Set[str] = set()
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("speaker") or "").strip()
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        row_text = f"{speaker}: {text}" if speaker else text
        for evidence_row in evidence_rows:
            if not isinstance(evidence_row, dict):
                continue
            for ref in turn.get("fact_refs") or []:
                if not isinstance(ref, dict):
                    continue
                if _match_fact_row_to_ref(evidence_row, turn, ref):
                    if row_text not in seen:
                        kept.append(row_text)
                        seen.add(row_text)
                    break
            if row_text in seen:
                break
    return kept


def qa_item_has_only_dialogue_grounded_social_answer(item: Dict[str, Any], dialogue_data: Dict[str, Any]) -> bool:
    if str(item.get("answer_domain") or "").strip().lower() != "social":
        return True
    answer_rows = [row for row in (item.get("answer_evidence") or []) if isinstance(row, dict) and _is_social_fact_row(row)]
    if not answer_rows:
        return True
    grounding = _dialogue_grounding_index(dialogue_data or {})
    for row in answer_rows:
        candidate_keys = _candidate_keys_for_fact_row(row)
        if not candidate_keys:
            return False
        object_id = str(row.get("object_id") or "").strip()
        grounded = False
        for key in candidate_keys:
            if key == "dynamic:*":
                grounded = grounded or (not object_id or object_id in grounding.get("dynamic:*", set()))
            else:
                grounded = grounded or (not object_id or object_id in grounding.get(key, set()))
            if grounded:
                break
        if not grounded:
            return False
    return True


def filter_dialogue_grounded_qa_items(items: Iterable[Dict[str, Any]], dialogue_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [item for item in items if qa_item_has_only_dialogue_grounded_social_answer(item, dialogue_data)]
