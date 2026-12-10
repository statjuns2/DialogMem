#!/usr/bin/env python3
"""
Generate downstream navigation tasks for phase-2 memory evaluation.

The generator now exposes:
- task type: navigation
- retrieval cue taxonomy: perceptual / episodic / social / compositional
- reasoning difficulty: easy / medium / hard

Usage:
  python generate_navigation_instructions.py --episode_dir memory_benchmark/CrMo8WxCyVb_0_3g
  python generate_navigation_instructions.py --episode_dir ... --profiles_dir scene_memory_profiles --out navigation_instructions.json
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from memory_task_validation import build_validation_context, run_task_surface_validation

SCRIPT_DIR = Path(__file__).resolve().parent
OPENAI_KEY_FILE = SCRIPT_DIR / ".openai_key"
TASK_SCHEMA_VERSION = 3

# USD per 1M tokens (input, output). Source: https://openai.com/api/pricing/
OPENAI_PRICE_PER_1M = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4-turbo": (10.00, 30.00),
}

MAX_GENERATION_SPECS = 2000
LLM_BATCH_SIZE = 12
DEFAULT_MAX_ITEMS = 100
DEFAULT_MAX_SPECS_PER_OBJECT = 10


def estimate_openai_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> Optional[float]:
    """Return estimated cost in USD, or None if model pricing unknown."""
    prices = OPENAI_PRICE_PER_1M.get(model)
    if not prices:
        return None
    in_per_1m, out_per_1m = prices
    return (prompt_tokens / 1e6 * in_per_1m) + (completion_tokens / 1e6 * out_per_1m)


def load_openai_api_key() -> Optional[str]:
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    try:
        if OPENAI_KEY_FILE.is_file():
            line = OPENAI_KEY_FILE.read_text(encoding="utf-8").strip().splitlines()
            if line and line[0].strip():
                return line[0].strip()
    except Exception:
        pass
    return None


def load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _spec_index_from_id(spec_id: Any, prefix: str) -> Optional[int]:
    match = re.match(rf"^{re.escape(prefix)}_(\d+)$", str(spec_id or ""))
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _sort_items_by_spec_id(items: List[Dict[str, Any]], prefix: str) -> List[Dict[str, Any]]:
    def key(item: Dict[str, Any]) -> Tuple[bool, int]:
        idx = _spec_index_from_id(item.get("spec_id"), prefix)
        return (idx is None, idx if idx is not None else 10**9)

    return sorted(items, key=key)


def load_facts_table(ep_dir: Path) -> List[Dict]:
    data = load_json(ep_dir / "facts_table.json")
    if not data:
        return []
    return data.get("facts", data) if isinstance(data, dict) else data


def load_household_persona(profiles_dir: Path, scene_id: str) -> Optional[Dict]:
    p = profiles_dir / scene_id / "household_persona.json"
    return load_json(p)


def load_object_lifecycle(profiles_dir: Path, scene_id: str, object_ids: Optional[set] = None) -> List[Dict]:
    path = profiles_dir / scene_id / "object_lifecycle_events.json"
    data = load_json(path)
    if not data:
        return []
    events = data.get("events", data) if isinstance(data, dict) else data
    if not isinstance(events, list):
        return []
    if object_ids is not None:
        events = [e for e in events if e.get("object_id") in object_ids]
    return events


def person_id_to_name(persona: Optional[Dict]) -> Dict[str, str]:
    out = {}
    if not persona or not persona.get("members"):
        return out
    for m in persona["members"]:
        pid = m.get("person_id")
        name = m.get("name")
        if pid and name:
            out[pid] = name
    return out


def load_dialogue_data(ep_dir: Path) -> Optional[Dict]:
    for name in ("dialogue_metadata.json", "dialogue.json"):
        data = load_json(ep_dir / name)
        if data:
            return data
    return None


def load_episode_object_memory_metadata(ep_dir: Path) -> Optional[Dict]:
    for name in (
        "episode_object_social_metadata_with_perceptual.json",
        "episode_object_social_metadata_with_episode.json",
        "episode_object_social_metadata.json",
    ):
        data = load_json(ep_dir / name)
        if data:
            return data
    return None


def _shorten(value: Any, limit: int = 200) -> str:
    text = str(value or "").strip().replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[: limit - 3].rsplit(" ", 1)[0] + "..."


def _object_label_from_id(object_id: str) -> str:
    if not object_id:
        return ""
    return object_id.rsplit("_", 1)[0].replace("_", " ")


def _humanize_object_ref(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if "_" in text:
        base, suffix = text.rsplit("_", 1)
        if suffix.isdigit():
            text = base
    return text.replace("_", " ")


def _possessive_name(name: str) -> str:
    name = str(name or "").strip()
    if not name:
        return "the person's"
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def _deictic_to_third_person(value: Any, owner_name: Optional[str] = None) -> str:
    """Avoid first-person labels like 'my Sunday soak' in phase-2 task surfaces."""
    text = str(value or "").strip()
    if not text:
        return ""
    owner_possessive = _possessive_name(owner_name or "") if owner_name else "the person's"
    replacements = [
        (r"\bmy\b", owner_possessive),
        (r"\bmine\b", owner_possessive),
        (r"\bour\b", "the family's"),
        (r"\bours\b", "the family's"),
    ]
    for pat, repl in replacements:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def _compact_social_fact(fact: Dict[str, Any], pid2name: Dict[str, str]) -> Optional[Dict[str, Any]]:
    fact_type = fact.get("type")
    if not fact_type:
        return None
    out: Dict[str, Any] = {"type": fact_type}
    if fact.get("person_id"):
        out["person"] = pid2name.get(fact["person_id"], fact["person_id"])
    if fact.get("person_ids"):
        out["people"] = [pid2name.get(pid, pid) for pid in fact["person_ids"][:3]]
    if fact.get("speaker_id"):
        out["speaker"] = pid2name.get(fact["speaker_id"], fact["speaker_id"])
    if fact.get("value"):
        out["value"] = _shorten(fact["value"], 120)
    if fact.get("role"):
        out["role"] = fact["role"]
    if fact.get("fact_id"):
        out["fact_id"] = fact["fact_id"]
    return out


def _format_social_fact_text(fact: Dict[str, Any], cue_type: str, desc: str = "") -> str:
    person = str(fact.get("person") or "").strip()
    speaker = str(fact.get("speaker") or "").strip()
    people = [str(x).strip() for x in (fact.get("people") or []) if str(x).strip()]
    value = _deictic_to_third_person(fact.get("value") or "", speaker or person or None)
    role = _deictic_to_third_person(fact.get("role") or "", speaker or person or None)

    if cue_type == "ownership":
        return f"owner: {person or value or desc}"
    if cue_type == "primary-user":
        return f"primary user: {person or value or desc}"
    if cue_type == "shared-reference":
        if speaker and value:
            return f'{speaker} calls it "{value}"'
        if value:
            return f'the family calls it "{value}"'
        return desc
    if cue_type == "significance":
        if person and value:
            return f"significance for {person}: {value}"
        return f"significance: {value or desc}"
    if cue_type == "shared-users":
        if people:
            return f"shared users: {', '.join(people)}"
        return f"shared users: {value or desc}"
    return value or person or ", ".join(people) or role or desc


def _format_dynamic_fact_text(fact: Dict[str, Any], desc: str = "") -> str:
    old = _deictic_to_third_person(fact.get("old") or "")
    new = _deictic_to_third_person(fact.get("new") or fact.get("correct_summary") or "")
    if old and new:
        return f"changed from {old} to {new}"
    return new or old or _deictic_to_third_person(desc)


def _detemplate_fact_text(value: Any, fact_type: str = "") -> str:
    """Remove generator scaffolding before sending a fact to the surface realizer."""
    text = _deictic_to_third_person(value)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^Identify the target (?:using|by) [^:]+:\s*", "", text, flags=re.I)
    text = re.sub(r"^Combine\s+", "", text, flags=re.I)
    text = re.sub(r"\s+AND\s+", "; ", text)
    text = re.sub(r"^attribute:\s*", "", text, flags=re.I)
    text = re.sub(r"^relation:\s*", "", text, flags=re.I)
    text = re.sub(r"^social cue [^:]+:\s*", "", text, flags=re.I)
    text = re.sub(r"^episodic cue [^:]+:\s*", "", text, flags=re.I)
    text = re.sub(r"^dialogue-grounded [^:]+:\s*", "", text, flags=re.I)
    text = re.sub(r"^a changed social fact:\s*", "", text, flags=re.I)
    text = re.sub(r"^significance for ([A-Za-z][A-Za-z'\-]*):\s*", r"important to \1 because ", text, flags=re.I)
    text = re.sub(r"^primary user:\s*", "mostly used by ", text, flags=re.I)
    text = re.sub(r"^owner:\s*", "owned by ", text, flags=re.I)
    text = re.sub(r"^shared users:\s*", "used by ", text, flags=re.I)
    text = re.sub(r"^changed from (.+?) to\s+now\s+(.+)$", r"previously \1; now \2", text, flags=re.I)
    text = re.sub(r"^changed from (.+?) to (.+)$", r"previously \1; now \2", text, flags=re.I)
    text = re.sub(r"; now (.+?)\s+now$", r"; now \1", text, flags=re.I)
    if fact_type in {"attribute", "relation"}:
        text = re.sub(r"^which is\s+", "", text, flags=re.I)
    return _shorten(text, 180)


def _cue_summary_for_surface(spec: Dict[str, Any]) -> str:
    """Human-readable cue summary that avoids generator prompt scaffolding."""
    if not spec.get("evidence") and spec.get("retrieval_evidence"):
        spec = dict(spec)
        spec["evidence"] = spec.get("retrieval_evidence") or []
    retrieval_cue = spec.get("retrieval_cue") if isinstance(spec.get("retrieval_cue"), dict) else {}
    domains = retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else []
    facts = _spec_for_surface_realization(spec, "summary").get("cue_facts") or []
    parts = []
    for idx, fact in enumerate(facts):
        text = str(fact.get("text") or "").strip()
        if not text:
            continue
        domain = str(fact.get("domain") or (domains[idx] if idx < len(domains) else "")).strip()
        parts.append(f"{domain}: {text}" if domain else text)
    return "; ".join(parts)


def _reason_for_surface(spec: Dict[str, Any]) -> str:
    """Deterministic reason, so LLM style does not leak template phrasing."""
    retrieval_cue = spec.get("retrieval_cue") if isinstance(spec.get("retrieval_cue"), dict) else {}
    domains = retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else []
    types = retrieval_cue.get("types") if isinstance(retrieval_cue.get("types"), list) else []
    cue_names = []
    for idx, typ in enumerate(types):
        domain = domains[idx] if idx < len(domains) else ""
        cue_names.append(f"{domain} {typ}".strip())
    if not cue_names:
        return "The instruction is grounded in the attached memory cue."
    if len(cue_names) == 1:
        return f"The instruction is grounded in the {cue_names[0]} cue."
    if len(cue_names) == 2:
        return f"The instruction combines {cue_names[0]} and {cue_names[1]} cues."
    return "The instruction combines " + ", ".join(cue_names[:-1]) + f", and {cue_names[-1]} cues."


def _evidence_rows_for_surface(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copy evidence rows while removing generator scaffolding from evidence_text."""
    out: List[Dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        clean = dict(row)
        clean["evidence_text"] = _detemplate_fact_text(
            clean.get("evidence_text") or "",
            str(clean.get("fact_type") or ""),
        )
        out.append(clean)
    return _dedupe_evidence_rows(out)


def _spec_for_surface_realization(spec: Dict[str, Any], spec_id: str) -> Dict[str, Any]:
    """Compact a spec for the LLM so templates/provenance metadata do not drive wording."""
    retrieval_cue = spec.get("retrieval_cue") if isinstance(spec.get("retrieval_cue"), dict) else {}
    cue_facts = []
    for row in spec.get("evidence") or []:
        if not isinstance(row, dict):
            continue
        fact_type = str(row.get("fact_type") or "").strip()
        text = _detemplate_fact_text(row.get("evidence_text") or "", fact_type)
        if not text:
            continue
        cue_facts.append(
            {
                "domain": None,
                "type": fact_type,
                "text": text,
            }
        )
    domains = retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else []
    types = retrieval_cue.get("types") if isinstance(retrieval_cue.get("types"), list) else []
    for idx, fact in enumerate(cue_facts):
        if idx < len(domains):
            fact["domain"] = domains[idx]
        elif domains:
            fact["domain"] = domains[-1]
        if idx < len(types) and not fact.get("type"):
            fact["type"] = types[idx]
    return {
        "spec_id": spec_id,
        "target": _humanize_object_ref(spec.get("object_id")),
        "retrieval_cue": retrieval_cue,
        "reasoning_difficulty": spec.get("reasoning_difficulty"),
        "cue_facts": cue_facts,
    }


def _compact_episodic_fact(fact: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fact_type = fact.get("type")
    if not fact_type:
        return None
    out: Dict[str, Any] = {"type": fact_type}
    for key in (
        "first_seen_rank",
        "relation",
        "anchor_goal_id",
        "anchor_object_id",
        "n_observation_entries",
        "n_distinct_observation_poses",
        "waypoint_start",
        "waypoint_end",
    ):
        if fact.get(key) is not None:
            out[key] = fact[key]
    if fact.get("reference_object_id"):
        out["reference_object_id"] = fact["reference_object_id"]
    return out


def _compact_perceptual_fact(fact: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fact_type = fact.get("type")
    if not fact_type:
        return None
    out: Dict[str, Any] = {"type": fact_type}
    for key in ("key", "value", "relation", "object"):
        if fact.get(key) is not None:
            out[key] = _shorten(fact[key], 80)
    if fact.get("evidence_quote"):
        out["evidence_quote"] = _shorten(fact["evidence_quote"], 120)
    return out


def _memory_objects_context(
    memory_metadata: Optional[Dict],
    pid2name: Dict[str, str],
) -> List[Dict[str, Any]]:
    objects = (memory_metadata or {}).get("objects") or []
    out: List[Dict[str, Any]] = []
    for row in objects[:40]:
        if not isinstance(row, dict) or not row.get("object_id"):
            continue
        out.append(
            {
                "object_id": row.get("object_id"),
                "label": _object_label_from_id(row.get("object_id", "")),
                "desc": _shorten(row.get("desc"), 180),
                "social_facts": [
                    x for x in (_compact_social_fact(f, pid2name) for f in (row.get("social_facts") or [])[:8]) if x
                ],
                "episodic_facts": [
                    x for x in (_compact_episodic_fact(f) for f in (row.get("episodic_facts") or [])[:8]) if x
                ],
                "perceptual_facts": [
                    x for x in (_compact_perceptual_fact(f) for f in (row.get("perceptual_facts") or [])[:8]) if x
                ],
                "dynamic_candidates": [
                    {
                        "type": f.get("type"),
                        "target_fact_type": f.get("target_fact_type"),
                        "old": _shorten(f.get("old"), 90),
                        "new": _shorten(f.get("new"), 90),
                        "incorrect_summary": _shorten(f.get("incorrect_summary"), 90),
                        "correct_summary": _shorten(f.get("correct_summary"), 90),
                        "event_id": f.get("event_id"),
                    }
                    for f in (row.get("dynamic_candidates") or [])[:4]
                    if isinstance(f, dict)
                ],
            }
        )
    return out


def _fact_type_to_retrieval(kind: str, fact_type: Optional[str], fact: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    ft = str(fact_type or "").strip().lower()
    if kind == "perceptual":
        if ft == "attribute":
            return ("perceptual", "attribute")
        if ft == "relation":
            return ("perceptual", "relation")
    if kind == "episodic":
        mapping = {
            "order": "order",
            "relative_order": "relative-order",
            "relative-order": "relative-order",
            "episodic_anchor": "episodic-anchor",
            "episodic-anchor": "episodic-anchor",
            "frequency": "frequency",
        }
        if ft in mapping:
            return ("episodic", mapping[ft])
    if kind == "social":
        mapping = {
            "owner": "ownership",
            "ownership": "ownership",
            "primary_user": "primary-user",
            "primary-user": "primary-user",
            "alias": "shared-reference",
            "shared_alias": "shared-reference",
            "shared-reference": "shared-reference",
            "significance": "significance",
            "shared_user": "shared-users",
            "shared_users": "shared-users",
            "shared-users": "shared-users",
        }
        if ft in mapping:
            return ("social", mapping[ft])
    if kind == "dynamic":
        return ("social", "dynamics")
    if ft in {"dynamics", "dynamic"}:
        return ("social", "dynamics")
    return None


def _difficulty_for_cues(domains: List[str], cue_types: List[str]) -> str:
    if len(domains) >= 3:
        return "hard"
    if len(domains) == 2:
        return "hard"
    if cue_types and cue_types[0] in {"relative-order", "episodic-anchor", "frequency", "dynamics", "shared-users"}:
        return "medium"
    return "easy"


def _dedupe_evidence_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Set[Tuple[str, str, str, str, str]] = set()
    out: List[Dict[str, Any]] = []
    for row in rows:
        key = (
            str(row.get("source_file") or ""),
            str(row.get("source_section") or ""),
            str(row.get("object_id") or ""),
            str(row.get("fact_type") or ""),
            str(row.get("evidence_text") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out[:3]


def _ordinal(n: int) -> str:
    if 10 <= (n % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _naturalize_episodic_fact(fact: Dict[str, Any]) -> str:
    fact_type = str(fact.get("type") or "").strip().lower()
    if fact_type == "order":
        rank = fact.get("first_seen_rank")
        if rank == 1:
            return "it was the first one we noticed"
        if isinstance(rank, int):
            return f"it was the {_ordinal(rank)} one we noticed"
        return "it was noticed at a specific point in the episode"
    if fact_type in {"relative_order", "relative-order"}:
        ref = fact.get("reference_object_id")
        if ref:
            return f"we noticed it earlier or later than the {_humanize_object_ref(ref)}"
        return "it was noticed earlier or later than another object"
    if fact_type in {"episodic_anchor", "episodic-anchor"}:
        anchor_object_id = fact.get("anchor_object_id")
        anchor_goal_id = fact.get("anchor_goal_id")
        if anchor_object_id:
            return f"seen on the way to the {_humanize_object_ref(anchor_object_id)}"
        if anchor_goal_id:
            return "seen on the way to the goal"
        return "seen during the episode"
    if fact_type == "frequency":
        n = fact.get("n_observation_entries")
        if isinstance(n, int):
            if n <= 1:
                return "we only came across it once"
            if n == 2:
                return "we came across it twice"
            return f"we came across it {n} times"
        return "we saw it repeatedly during the episode"
    return "it is tied to when we encountered it in the episode"


def _is_self_episodic_anchor(object_id: str, fact: Dict[str, Any]) -> bool:
    fact_type = str(fact.get("type") or "").strip().lower().replace("_", "-")
    if fact_type != "episodic-anchor":
        return False
    anchor_object_id = str(fact.get("anchor_object_id") or "").strip()
    if anchor_object_id and anchor_object_id == object_id:
        return True
    if anchor_object_id and _humanize_object_ref(anchor_object_id) == _humanize_object_ref(object_id):
        return True
    anchor_text = " ".join(
        str(fact.get(k) or "")
        for k in ("anchor", "anchor_text", "anchor_label", "value", "evidence_quote")
    ).lower()
    object_label = _humanize_object_ref(object_id).lower()
    return bool(anchor_text and object_label and re.search(rf"\b{re.escape(object_label)}\b", anchor_text))


def _is_meaningful_dynamic_fact(fact: Dict[str, Any]) -> bool:
    """Keep dynamics only when the evidence encodes a real update/correction."""
    fact_type = str(fact.get("type") or "").strip().lower()
    target_fact_type = str(fact.get("target_fact_type") or "").strip().lower()
    if fact_type == "update_candidate":
        return bool(fact.get("old") and fact.get("new"))
    if fact_type == "correction_candidate":
        if not (fact.get("incorrect_summary") and fact.get("correct_summary")):
            return False
        # Significance and personal-association corrections collapse into ordinary
        # social facts when surface-realized, so they do not test dynamics cleanly.
        return target_fact_type in {"alias", "shared_alias", "owner", "primary_user", "shared_user", "routine_use"}
    return bool(fact.get("old") and fact.get("new"))


def _object_counts_within_cap(counts: Dict[str, int], object_id: str, cap: Optional[int]) -> bool:
    return not cap or cap <= 0 or counts.get(object_id, 0) < cap


def build_object_target_index(episode_info: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Collect evaluation-friendly target metadata keyed by object_id."""
    out: Dict[str, Dict[str, Any]] = {}
    for row in episode_info.get("phase1_goals") or []:
        if not isinstance(row, dict) or not row.get("object_id"):
            continue
        oid = row["object_id"]
        out.setdefault(oid, {})
        out[oid].update({
            "object_id": oid,
            "position_3d": row.get("position"),
            "semantic_id": row.get("semantic_id"),
            "first_observed_pose": row.get("first_observed_pose"),
            "last_observed_pose": row.get("last_observed_pose"),
            "max_coverage_pose": row.get("max_coverage_pose"),
            "max_coverage": row.get("max_coverage"),
            "label": row.get("label"),
        })
    for row in episode_info.get("observed_list") or []:
        if not isinstance(row, dict) or not row.get("object_id"):
            continue
        oid = row["object_id"]
        cur = out.setdefault(oid, {"object_id": oid})
        if cur.get("position_3d") is None and row.get("position") is not None:
            cur["position_3d"] = row.get("position")
        if cur.get("semantic_id") is None and row.get("semantic_id") is not None:
            cur["semantic_id"] = row.get("semantic_id")
        if cur.get("label") is None and row.get("label"):
            cur["label"] = row.get("label")
        for key in (
            "first_observed_pose",
            "last_observed_pose",
            "max_coverage_pose",
            "max_coverage",
            "room_id",
            "first_waypoint_idx",
            "last_waypoint_idx",
            "observed_path_pose_indices",
        ):
            if cur.get(key) is None and row.get(key) is not None:
                cur[key] = row.get(key)
    goal_positions = episode_info.get("goal_positions_3d") or {}
    goal_id_to_object_id = episode_info.get("goal_id_to_object_id") or {}
    for goal_id, object_id in goal_id_to_object_id.items():
        if not object_id:
            continue
        cur = out.setdefault(object_id, {"object_id": object_id})
        if cur.get("position_3d") is None and goal_positions.get(goal_id) is not None:
            cur["position_3d"] = goal_positions.get(goal_id)
    return out


def build_target_metadata(episode_info: Dict[str, Any], object_id: Optional[str], goal_id: Optional[str]) -> Dict[str, Any]:
    index = build_object_target_index(episode_info)
    meta = dict(index.get(object_id or "", {}))
    if goal_id is not None:
        meta["goal_id"] = goal_id
    if object_id is not None and "object_id" not in meta:
        meta["object_id"] = object_id
    return meta


def build_task_generation_specs(
    context: Dict[str, Any],
    *,
    max_specs_per_object: Optional[int] = DEFAULT_MAX_SPECS_PER_OBJECT,
) -> List[Dict[str, Any]]:
    """Enumerate grounded cue bundles before surface realization."""
    object_meta: Dict[str, Dict[str, Any]] = {}
    for row in context.get("observed_objects") or []:
        oid = row.get("object_id")
        if not oid:
            continue
        object_meta.setdefault(oid, {}).update(
            {
                "object_id": oid,
                "goal_id": row.get("goal_id"),
                "description": row.get("description"),
                "room_id": row.get("room_id"),
                "first_seen_rank": row.get("first_seen_rank"),
            }
        )
    for row in context.get("phase1_goals") or []:
        oid = row.get("object_id")
        if not oid:
            continue
        object_meta.setdefault(oid, {}).update(
            {
                "object_id": oid,
                "goal_id": row.get("goal_id"),
                "label": row.get("label"),
            }
        )

    atomic_by_object: Dict[str, List[Dict[str, Any]]] = {}
    dialogue_grounded_social_ids: Dict[str, Set[str]] = {}
    dialogue_grounded_dynamic_ids: Dict[str, Set[str]] = {}

    grounding_turns = context.get("dialogue_fact_turns") or context.get("dialogue_turns") or []
    for turn in grounding_turns:
        grounded = turn.get("grounded_object_ids") or []
        for ref in turn.get("fact_refs") or []:
            ref_id = ref.get("id")
            if not ref_id:
                continue
            target_oids = []
            if ref.get("subject_object_id"):
                target_oids.append(ref.get("subject_object_id"))
            target_oids.extend([oid for oid in grounded if oid])
            target_oids = list(dict.fromkeys(target_oids))
            if ref.get("kind") == "social":
                for oid in target_oids:
                    dialogue_grounded_social_ids.setdefault(oid, set()).add(ref_id)
            elif ref.get("kind") == "dynamic":
                for oid in target_oids:
                    dialogue_grounded_dynamic_ids.setdefault(oid, set()).add(ref_id)

    memory_perceptual_oids = {
        row.get("object_id")
        for row in context.get("memory_objects") or []
        if row.get("object_id") and row.get("perceptual_facts")
    }

    for row in context.get("observed_objects") or []:
        oid = row.get("object_id")
        if not oid:
            continue
        # Perceptual cues should primarily come from the episode-level memory metadata
        # because it is the merged source used by the downstream memory tasks. The
        # facts table remains a fallback for episodes/objects without perceptual metadata.
        if oid in memory_perceptual_oids:
            continue
        description = _shorten(row.get("description"), 180)
        for attr in (row.get("salient_attributes") or [])[:4]:
            attr_text = str(attr)
            evidence_text = _shorten(
                f"{description}; attribute: {attr_text}" if description else attr_text,
                180,
            )
            atomic_by_object.setdefault(oid, []).append(
                {
                    "object_id": oid,
                    "goal_id": row.get("goal_id"),
                    "retrieval_cue": {"domains": ["perceptual"], "types": ["attribute"], "compositional": False},
                    "reasoning_difficulty": "easy",
                    "cue_summary": f"Identify the target by its visual attribute: {attr}",
                    "evidence": [{
                        "source_file": "facts_table.json",
                        "source_section": "observed_objects",
                        "object_id": oid,
                        "fact_type": "attribute",
                        "evidence_text": evidence_text,
                    }],
                }
            )
        for rel in (row.get("relations") or [])[:6]:
            if not isinstance(rel, str):
                continue
            if rel.startswith(("same_room_as_", "near_phase1_", "is_goal_", "in_segment_")):
                continue
            evidence_text = _shorten(
                f"{description}; relation: {rel}" if description else rel,
                180,
            )
            atomic_by_object.setdefault(oid, []).append(
                {
                    "object_id": oid,
                    "goal_id": row.get("goal_id"),
                    "retrieval_cue": {"domains": ["perceptual"], "types": ["relation"], "compositional": False},
                    "reasoning_difficulty": "medium",
                    "cue_summary": f"Identify the target by an observed relation: {rel}",
                    "evidence": [{
                        "source_file": "facts_table.json",
                        "source_section": "observed_objects",
                        "object_id": oid,
                        "fact_type": "relation",
                        "evidence_text": evidence_text,
                    }],
                }
            )

    for row in context.get("memory_objects") or []:
        oid = row.get("object_id")
        if not oid:
            continue
        desc = _shorten(row.get("desc"), 180)
        object_meta.setdefault(oid, {}).update({"description": desc})
        for fact in (row.get("perceptual_facts") or [])[:8]:
            mapped = _fact_type_to_retrieval("perceptual", fact.get("type"), fact)
            if not mapped:
                continue
            domain, cue_type = mapped
            cue_text = fact.get("evidence_quote") or fact.get("value") or fact.get("object") or desc
            atomic_by_object.setdefault(oid, []).append(
                {
                    "object_id": oid,
                    "goal_id": object_meta.get(oid, {}).get("goal_id"),
                    "retrieval_cue": {"domains": [domain], "types": [cue_type], "compositional": False},
                    "reasoning_difficulty": _difficulty_for_cues([domain], [cue_type]),
                    "cue_summary": f"Identify the target using {cue_type}: {cue_text}",
                    "evidence": [{
                        "source_file": context["source_files"]["memory_objects"],
                        "source_section": "memory_objects",
                        "object_id": oid,
                        "fact_type": cue_type,
                        "evidence_text": _shorten(cue_text, 180),
                    }],
                }
            )
        for fact in (row.get("episodic_facts") or [])[:8]:
            if _is_self_episodic_anchor(oid, fact):
                continue
            mapped = _fact_type_to_retrieval("episodic", fact.get("type"), fact)
            if not mapped:
                continue
            domain, cue_type = mapped
            cue_text = _naturalize_episodic_fact(fact) or desc
            atomic_by_object.setdefault(oid, []).append(
                {
                    "object_id": oid,
                    "goal_id": object_meta.get(oid, {}).get("goal_id"),
                    "retrieval_cue": {"domains": [domain], "types": [cue_type], "compositional": False},
                    "reasoning_difficulty": _difficulty_for_cues([domain], [cue_type]),
                    "cue_summary": f"Identify the target using episodic cue {cue_type}: {cue_text}",
                    "evidence": [{
                        "source_file": context["source_files"]["memory_objects"],
                        "source_section": "memory_objects",
                        "object_id": oid,
                        "fact_type": cue_type,
                        "evidence_text": _shorten(cue_text, 180),
                    }],
                }
            )
        for fact in (row.get("social_facts") or [])[:8]:
            fact_id = fact.get("fact_id")
            if fact_id and fact_id not in dialogue_grounded_social_ids.get(oid, set()):
                continue
            mapped = _fact_type_to_retrieval("social", fact.get("type"), fact)
            if not mapped:
                continue
            domain, cue_type = mapped
            cue_text = _format_social_fact_text(fact, cue_type, desc)
            atomic_by_object.setdefault(oid, []).append(
                {
                    "object_id": oid,
                    "goal_id": object_meta.get(oid, {}).get("goal_id"),
                    "retrieval_cue": {"domains": [domain], "types": [cue_type], "compositional": False},
                    "reasoning_difficulty": _difficulty_for_cues([domain], [cue_type]),
                    "cue_summary": f"Identify the target using social cue {cue_type}: {cue_text}",
                    "evidence": [{
                        "source_file": context["source_files"]["memory_objects"],
                        "source_section": "memory_objects",
                        "object_id": oid,
                        "fact_type": cue_type,
                        "evidence_text": _shorten(cue_text, 180),
                    }],
                }
            )
        for fact in (row.get("dynamic_candidates") or [])[:4]:
            if not _is_meaningful_dynamic_fact(fact):
                continue
            event_id = fact.get("event_id")
            if event_id and event_id not in dialogue_grounded_dynamic_ids.get(oid, set()):
                continue
            cue_text = _format_dynamic_fact_text(fact, desc)
            atomic_by_object.setdefault(oid, []).append(
                {
                    "object_id": oid,
                    "goal_id": object_meta.get(oid, {}).get("goal_id"),
                    "retrieval_cue": {"domains": ["social"], "types": ["dynamics"], "compositional": False},
                    "reasoning_difficulty": "medium",
                    "cue_summary": f"Identify the target using a changed social fact: {cue_text}",
                    "evidence": [{
                        "source_file": context["source_files"]["memory_objects"],
                        "source_section": "memory_objects",
                        "object_id": oid,
                        "fact_type": "dynamics",
                        "evidence_text": _shorten(cue_text, 180),
                    }],
                }
            )

    for turn in context.get("dialogue_turns") or []:
        for oid in turn.get("grounded_object_ids") or []:
            if not oid:
                continue
            for ref in turn.get("fact_refs") or []:
                mapped = _fact_type_to_retrieval(str(ref.get("kind") or ""), ref.get("type"), ref)
                if not mapped:
                    continue
                domain, cue_type = mapped
                if domain == "social" and cue_type != "dynamics":
                    speaker = str(turn.get("speaker_person") or "").strip()
                    cue_text = _format_social_fact_text(
                        {
                            "type": ref.get("type"),
                            "person": ref.get("person"),
                            "speaker": speaker,
                            "value": ref.get("value"),
                            "people": ref.get("people"),
                        },
                        cue_type,
                        turn.get("text"),
                    )
                elif domain == "social" and cue_type == "dynamics":
                    payload = ref.get("payload") if isinstance(ref.get("payload"), dict) else ref
                    if not _is_meaningful_dynamic_fact(payload):
                        continue
                    cue_text = _format_dynamic_fact_text(payload, turn.get("text"))
                else:
                    cue_text = _deictic_to_third_person(ref.get("value") or ref.get("relation") or turn.get("text"))
                atomic_by_object.setdefault(oid, []).append(
                    {
                        "object_id": oid,
                        "goal_id": object_meta.get(oid, {}).get("goal_id"),
                        "retrieval_cue": {"domains": [domain], "types": [cue_type], "compositional": False},
                        "reasoning_difficulty": _difficulty_for_cues([domain], [cue_type]),
                        "cue_summary": f"Identify the target using dialogue-grounded {cue_type}: {cue_text}",
                        "evidence": [{
                            "source_file": context["source_files"]["dialogue_turns"],
                            "source_section": "dialogue_turns",
                            "object_id": oid,
                            "fact_type": cue_type,
                            "evidence_text": _shorten(turn.get("text"), 180),
                        }],
                    }
                )

    specs: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = set()
    for oid, atoms in atomic_by_object.items():
        filtered = []
        used_single_keys: Set[Tuple[str, str, str]] = set()
        for atom in atoms:
            domain = atom["retrieval_cue"]["domains"][0]
            cue_type = atom["retrieval_cue"]["types"][0]
            cue_summary = atom.get("cue_summary") or ""
            key = (domain, cue_type, cue_summary)
            if key in used_single_keys:
                continue
            used_single_keys.add(key)
            filtered.append(atom)
        by_domain: Dict[str, List[Dict[str, Any]]] = {}
        for atom in filtered:
            by_domain.setdefault(atom["retrieval_cue"]["domains"][0], []).append(atom)
        for atom in filtered:
            key = (
                oid,
                tuple(atom["retrieval_cue"]["domains"]),
                tuple(atom["retrieval_cue"]["types"]),
                tuple(sorted(ev.get("evidence_text", "") for ev in atom.get("evidence", []))),
            )
            if key in seen:
                continue
            seen.add(key)
            specs.append(atom)
        pair_domains = [
            ("perceptual", "social"),
            ("perceptual", "episodic"),
        ]
        for d1, d2 in pair_domains:
            if not by_domain.get(d1) or not by_domain.get(d2):
                continue
            for a1 in by_domain[d1]:
                for a2 in by_domain[d2]:
                    cue_types = [a1["retrieval_cue"]["types"][0], a2["retrieval_cue"]["types"][0]]
                    domains = [d1, d2]
                    evidence = _dedupe_evidence_rows(a1["evidence"] + a2["evidence"])
                    key = (
                        oid,
                        tuple(domains),
                        tuple(cue_types),
                        tuple(sorted(ev.get("evidence_text", "") for ev in evidence)),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    specs.append(
                        {
                            "object_id": oid,
                            "goal_id": object_meta.get(oid, {}).get("goal_id"),
                            "retrieval_cue": {"domains": domains, "types": cue_types, "compositional": True},
                            "reasoning_difficulty": "hard",
                            "cue_summary": f"Combine {a1['cue_summary']} AND {a2['cue_summary']}",
                            "evidence": evidence,
                        }
                    )
        if by_domain.get("perceptual") and by_domain.get("episodic") and by_domain.get("social"):
            for a1 in by_domain["perceptual"]:
                for a2 in by_domain["episodic"]:
                    for a3 in by_domain["social"]:
                        cue_types = [
                            a1["retrieval_cue"]["types"][0],
                            a2["retrieval_cue"]["types"][0],
                            a3["retrieval_cue"]["types"][0],
                        ]
                        domains = ["perceptual", "episodic", "social"]
                        evidence = _dedupe_evidence_rows(a1["evidence"] + a2["evidence"] + a3["evidence"])
                        key = (
                            oid,
                            tuple(domains),
                            tuple(cue_types),
                            tuple(sorted(ev.get("evidence_text", "") for ev in evidence)),
                        )
                        if key in seen:
                            continue
                        seen.add(key)
                        specs.append(
                            {
                                "object_id": oid,
                                "goal_id": object_meta.get(oid, {}).get("goal_id"),
                                "retrieval_cue": {"domains": domains, "types": cue_types, "compositional": True},
                                "reasoning_difficulty": "hard",
                                "cue_summary": f"Combine {a1['cue_summary']} AND {a2['cue_summary']} AND {a3['cue_summary']}",
                                "evidence": evidence,
                            }
                        )
    priority = {
        "perceptual": 0,
        "episodic": 1,
        "social": 2,
        "perceptual+social": 3,
        "perceptual+episodic": 4,
        "perceptual+episodic+social": 5,
    }
    specs.sort(
        key=lambda x: (
            priority.get("+".join(x["retrieval_cue"]["domains"]), 99),
            x["object_id"],
            ",".join(x["retrieval_cue"]["types"]),
        )
    )

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for spec in specs:
        combo = "+".join(spec["retrieval_cue"]["domains"])
        buckets.setdefault(combo, []).append(spec)

    selected: List[Dict[str, Any]] = []
    seen_ids: Set[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = set()
    selected_by_object: Dict[str, int] = {}
    bucket_order = [
        "perceptual",
        "episodic",
        "social",
        "perceptual+social",
        "perceptual+episodic",
        "perceptual+episodic+social",
    ]

    # First pass: guarantee representation from every available combination bucket.
    for combo in bucket_order:
        for spec in buckets.get(combo, []):
            sid = (spec["object_id"], tuple(spec["retrieval_cue"]["domains"]), tuple(spec["retrieval_cue"]["types"]))
            if sid in seen_ids:
                continue
            if not _object_counts_within_cap(selected_by_object, spec["object_id"], max_specs_per_object):
                continue
            selected.append(spec)
            seen_ids.add(sid)
            selected_by_object[spec["object_id"]] = selected_by_object.get(spec["object_id"], 0) + 1
            break

    # Second pass: round-robin across buckets so compositional specs are preserved.
    added = True
    while added and len(selected) < MAX_GENERATION_SPECS:
        added = False
        for combo in bucket_order:
            for spec in buckets.get(combo, []):
                sid = (spec["object_id"], tuple(spec["retrieval_cue"]["domains"]), tuple(spec["retrieval_cue"]["types"]))
                if sid in seen_ids:
                    continue
                if not _object_counts_within_cap(selected_by_object, spec["object_id"], max_specs_per_object):
                    continue
                selected.append(spec)
                seen_ids.add(sid)
                selected_by_object[spec["object_id"]] = selected_by_object.get(spec["object_id"], 0) + 1
                added = True
                break
            if len(selected) >= MAX_GENERATION_SPECS:
                break

    return selected


def sample_generation_specs(specs: List[Dict[str, Any]], max_items: Optional[int]) -> List[Dict[str, Any]]:
    """Balance sampling across retrieval-cue combinations and reasoning difficulty."""
    if not max_items or max_items <= 0 or len(specs) <= max_items:
        return specs

    combo_order = [
        "perceptual",
        "episodic",
        "social",
        "perceptual+social",
        "perceptual+episodic",
        "perceptual+episodic+social",
    ]
    difficulty_order = ["easy", "medium", "hard"]

    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for spec in specs:
        combo = "+".join(spec["retrieval_cue"]["domains"])
        difficulty = str(spec.get("reasoning_difficulty") or "medium")
        buckets.setdefault((combo, difficulty), []).append(spec)

    selected: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = set()

    def spec_key(spec: Dict[str, Any]) -> Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
        return (
            spec["object_id"],
            tuple(spec["retrieval_cue"]["domains"]),
            tuple(spec["retrieval_cue"]["types"]),
            tuple(sorted(ev.get("evidence_text", "") for ev in spec.get("evidence", []))),
        )

    # Guarantee at least one per non-empty combo bucket.
    for combo in combo_order:
        bucket_items = []
        for difficulty in difficulty_order:
            bucket_items.extend(buckets.get((combo, difficulty), []))
        for spec in bucket_items:
            key = spec_key(spec)
            if key in seen:
                continue
            selected.append(spec)
            seen.add(key)
            break
        if len(selected) >= max_items:
            return selected[:max_items]

    # Then round-robin across combo x difficulty buckets.
    added = True
    while added and len(selected) < max_items:
        added = False
        for combo in combo_order:
            for difficulty in difficulty_order:
                for spec in buckets.get((combo, difficulty), []):
                    key = spec_key(spec)
                    if key in seen:
                        continue
                    selected.append(spec)
                    seen.add(key)
                    added = True
                    break
                if len(selected) >= max_items:
                    return selected[:max_items]
        if not added:
            break

    return selected[:max_items]


NAV_REALIZE_SYSTEM = """You are given precomputed phase-2 navigation task specs for a robot memory benchmark.
Phase 1 has already provided posed RGB-D observations and dialogue, from which the robot forms embodied memory.
Phase 2 evaluates whether the robot can retrieve the right memory cues and navigate to the target object.
Each spec already fixes:
- target object_id and goal_id
- retrieval_cue domains/types
- reasoning difficulty
- cue_facts: short, detemplated memory facts that must be expressed

Your job is only to surface-realize each spec into one grounded navigation instruction.

Output ONLY a JSON array. Each item:
{
  "spec_id": "input spec_id",
  "instruction_en": "single imperative sentence",
  "reason": "one sentence explaining why this instruction uses the specified cues"
}

Rules:
- Preserve the same target object and cue bundle from the input spec.
- The instruction must directly express the cue_facts, not a generic visual description.
- Use only the provided cue_facts. Do not invent facts.
- Do not copy generator scaffolding or provenance wording. Avoid phrases like "Identify the target", "using social cue", "significance for", "changed from", "evidence", or "fact".
- Paraphrase cue_facts into natural household language while keeping the same meaning.
- Preserve numeric counts as digits when they appear in cue_facts, such as "5 times"; do not spell them out as "five times".
- For dynamic facts written as "previously X; now Y", keep both states compactly and do not add unsupported transition words or extra actions.
- Keep the instruction concise but specific enough to identify the target from memory.
- Prefer the natural target noun from the cue/evidence, such as "boiler", "freezer", "dresser", or "couch". Use generic "object" only when the evidence does not support a more specific noun.
- Episodic anchor cue_facts may be short fragments such as "seen on the way to the refrigerator"; turn them into a brief natural clause and vary the wording.
- Avoid stock phrases such as "while dealing with" or long phrasing such as "during the part of the episode involving".
- For compositional cues, only realize these supported combinations: perceptual+social, perceptual+episodic, or perceptual+social+episodic.
- Do not use first-person deictic labels such as "my Sunday soak", "my chair", or "our cabinet". Use explicit third-person wording from the evidence, such as "Amelia's Sunday soak" or "the family's cabinet".
- Do not expose internal metadata words such as "rank", "goal segment", "pose index", "object_id", or raw JSON field names. Convert them into natural language.
- Do not output instance-id-like phrases such as "refrigerator 4", "cabinet_83", or any label with a trailing database number. Refer to objects naturally, such as "the refrigerator" or "the cabinet".
- English only."""


def _merge_usage(dst: Optional[Dict[str, Any]], src: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not src:
        return dst
    if not dst:
        return dict(src)
    dst["prompt_tokens"] = (dst.get("prompt_tokens", 0) or 0) + (src.get("prompt_tokens", 0) or 0)
    dst["completion_tokens"] = (dst.get("completion_tokens", 0) or 0) + (src.get("completion_tokens", 0) or 0)
    dst["total_tokens"] = (dst.get("total_tokens", 0) or 0) + (src.get("total_tokens", 0) or 0)
    cost = (dst.get("estimated_cost_usd") or 0.0) + (src.get("estimated_cost_usd") or 0.0)
    dst["estimated_cost_usd"] = round(cost, 6)
    return dst


def build_generation_stats(
    *,
    usage: Optional[Dict[str, Any]],
    model: str,
    temperature: float,
    num_specs: int,
    batch_size: int,
    num_generated: int,
) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "num_specs": num_specs,
        "batch_size": batch_size,
        "num_batches": ((num_specs + batch_size - 1) // batch_size) if batch_size > 0 else 0,
        "num_generated": num_generated,
    }
    if usage:
        stats["usage"] = usage
    return stats


def print_generation_stats(task_name: str, stats: Dict[str, Any]) -> None:
    usage = stats.get("usage") or {}
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    tot = usage.get("total_tokens", 0)
    cost = usage.get("estimated_cost_usd")
    msg = (
        f"[{task_name} generation] model={stats.get('model')}, "
        f"num_specs={stats.get('num_specs')}, "
        f"num_batches={stats.get('num_batches')}, "
        f"num_generated={stats.get('num_generated')}, "
        f"prompt_tokens={pt}, completion_tokens={ct}, total_tokens={tot}"
    )
    if cost is not None:
        msg += f", estimated_cost_usd={cost:.6f}"
    print(msg, file=sys.stderr)


def _call_openai_json_array(
    *,
    system_prompt: str,
    user_payload: Any,
    model: str,
    temperature: float,
    api_key: Optional[str],
    max_tokens: int,
) -> Tuple[List[Any], Optional[Dict[str, Any]]]:
    api_key = api_key or load_openai_api_key()
    if not api_key:
        return [], None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return [], None
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        raw = (resp.choices[0].message.content or "").strip()
        m = re.search(r"\[[\s\S]*\]", raw)
        arr = json.loads(m.group(0) if m else raw)
    except Exception:
        return [], None
    usage_info = None
    if getattr(resp, "usage", None):
        u = resp.usage
        pt = getattr(u, "prompt_tokens", 0) or 0
        ct = getattr(u, "completion_tokens", 0) or 0
        usage_info = {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": getattr(u, "total_tokens", 0) or (pt + ct),
        }
        cost = estimate_openai_cost(model, pt, ct)
        if cost is not None:
            usage_info["estimated_cost_usd"] = round(cost, 6)
    return arr if isinstance(arr, list) else [], usage_info


# --- LLM prompt ---
NAV_INSTR_SYSTEM = """You generate navigation instructions for a robot that has already completed a path and has a dialogue history (and formed memory) from that episode. You are given:
- phase1_goals: objects the robot visited as main goals (goal_id, object_id, label).
- observed_along_path: objects the robot discovered while moving (not phase1 goals). Prefer these as targets for instructions.
- observed_objects: all objects visible along the path (object_id, description, path_pose_index range).
- dialogue_turns: the conversation that happened during the episode (speaker, text, grounded object references, temporal notes, fact refs).
- household_members: residents (name, role, age, personality, speech_style).
- memory_objects: object-centric memory facts merged from perceptual / episodic / social metadata.
- source_files: which source JSON each context block came from.

**Task:** Generate phase2 navigation tasks. Each task must identify one target object from memory, then ask the robot to navigate to that object.

You must cover the retrieval cue taxonomy below. These cues define what information the phase-2 instruction uses to retrieve the target from memory:
- Perceptual cues
  - attribute
  - relation
- Episodic cues
  - order
  - relative-order
  - episodic-anchor
  - frequency
- Social cues
  - ownership
  - primary-user
  - shared-reference
  - significance
  - shared-users
  - dynamics
- Compositional cues
  - perceptual+social
  - perceptual+episodic
  - perceptual+social+episodic

Generate at least 8 items total and satisfy all of these:
- at least 1 perceptual item
- at least 1 episodic item
- at least 1 social item
- at least 1 compositional item
- mix reasoning difficulty across easy / medium / hard
- use a diverse spread of retrieval cue types instead of repeating the same few cues
- avoid using the same target object too many times unless needed for coverage

Output a JSON array. Each item:
{
  "task": "navigation",
  "reason": "Why this task needs the specified memory cues.",
  "instruction_en": "Go to ...",
  "object_id": "cabinet_83",
  "goal_id": "phase1_0" or null,
  "reasoning_difficulty": "easy" | "medium" | "hard",
  "retrieval_cue": {
    "domains": ["perceptual" | "episodic" | "social"],
    "types": ["attribute" | "relation" | "order" | "relative-order" | "episodic-anchor" | "frequency" | "ownership" | "primary-user" | "shared-reference" | "significance" | "shared-users" | "dynamics"],
    "compositional": true | false
  },
  "evidence": [
    {
      "source_file": "episode_info.json" | "facts_table.json" | "dialogue_metadata.json" | "dialogue.json" | "episode_object_social_metadata_with_perceptual.json" | "episode_object_social_metadata_with_episode.json" | "episode_object_social_metadata.json",
      "source_section": "observed_objects" | "dialogue_turns" | "memory_objects" | "phase1_goals",
      "object_id": "optional object id",
      "fact_type": "optional cue or fact type",
      "evidence_text": "short supporting snippet"
    }
  ]
}

Rules:
- Prefer target objects from observed_along_path. Use phase1_goals only when needed for coverage.
- Only use information explicitly grounded in dialogue_turns, observed_objects, or memory_objects.
- If retrieval_cue.compositional is false, domains should contain exactly one domain. If true, domains should contain 2 or 3 domains and types should reflect each part.
- easy = one direct cue, medium = one cue with disambiguation or a comparison, hard = multi-hop or composition across domains.
- The instruction itself should directly express the retrieval cue(s). If the cue is episodic, the instruction should mention order / anchor / frequency explicitly. If the cue is social, it should mention owner / alias / primary user / significance / shared users / dynamics explicitly.
- For compositional cues, the instruction should combine the cue parts in one sentence. Do not create social+episodic-only composition; use perceptual+social, perceptual+episodic, or perceptual+social+episodic.
- Include 1 to 3 evidence rows showing exactly which source snippets support the generated instruction.
- All text must be English only. instruction_en must be a single imperative sentence.
- Output ONLY a valid JSON array."""


def build_context(
    dialogue: Dict,
    episode_info: Dict,
    facts: List[Dict],
    persona: Optional[Dict],
    memory_metadata: Optional[Dict] = None,
) -> Dict[str, Any]:
    scene_id = episode_info.get("scene_id", "")
    goal_id_to_obj = episode_info.get("goal_id_to_object_id") or {}
    phase1_goals = episode_info.get("phase1_goals") or []
    pid2name = person_id_to_name(persona)

    phase1_object_ids = {g.get("object_id") for g in phase1_goals if g.get("object_id")}
    phase1_ctx = []
    for g in phase1_goals:
        oid = g.get("object_id")
        gid = next((k for k, v in goal_id_to_obj.items() if v == oid), None)
        phase1_ctx.append({
            "goal_id": gid,
            "object_id": oid,
            "label": g.get("label", ""),
        })

    observed_list = episode_info.get("observed_list") or []
    observed_along_path = [
        {
            "object_id": o.get("object_id"),
            "label": (o.get("label") or "")[:200],
            "first_waypoint_idx": o.get("first_waypoint_idx"),
            "last_waypoint_idx": o.get("last_waypoint_idx"),
        }
        for o in observed_list
        if o.get("object_id") and o.get("object_id") not in phase1_object_ids
    ]

    observed_ctx = []
    for f in facts[:60]:
        observed_ctx.append({
            "object_id": f.get("object_id"),
            "label": _object_label_from_id(f.get("object_id", "")),
            "description": (f.get("description") or "")[:200],
            "room_id": f.get("room_id"),
            "salient_attributes": (f.get("salient_attributes") or [])[:6],
            "relations": (f.get("relations") or [])[:8],
            "first_seen_rank": f.get("first_seen_rank"),
            "path_pose_index_start": f.get("waypoint_start"),
            "path_pose_index_end": f.get("waypoint_end"),
            "is_phase1_goal": f.get("is_phase1_goal"),
            "goal_id": f.get("goal_id"),
        })

    turns_ctx = []
    dialogue_fact_turns = []
    for t in (dialogue.get("turns") or []):
        if not isinstance(t, dict):
            continue
        grounded_ids = (
            t.get("grounded_object_ids")
            or t.get("content_object_ids")
            or t.get("visible_object_ids")
            or []
        )
        fact_refs = []
        for ref in (t.get("fact_refs") or [])[:4]:
            if not isinstance(ref, dict):
                continue
            person_id = ref.get("person_id")
            speaker_id = ref.get("speaker_id")
            people_ids = ref.get("person_ids") or []
            fact_refs.append({
                "id": ref.get("id"),
                "kind": ref.get("kind"),
                "type": ref.get("type"),
                "relation": ref.get("relation"),
                "key": ref.get("key"),
                "value": _shorten(ref.get("value"), 60),
                "subject_object_id": ref.get("subject_object_id"),
                "object": ref.get("object"),
                "evidence_quote": _shorten(ref.get("evidence_quote"), 120),
                "person": pid2name.get(person_id, person_id),
                "speaker": pid2name.get(speaker_id, speaker_id),
                "people": [pid2name.get(pid, pid) for pid in people_ids[:3]],
                "payload": ref.get("payload") if isinstance(ref.get("payload"), dict) else None,
            })
        turn_ctx = {
            "speaker": t.get("speaker"),
            "speaker_person": pid2name.get(t.get("speaker_person_id"), t.get("speaker_person_id")),
            "text": (t.get("text") or "")[:200],
            "turn_type": t.get("turn_type"),
            "phase": t.get("phase"),
            "grounded_object_ids": grounded_ids,
            "temporal_note": t.get("temporal_note"),
            "fact_refs": fact_refs,
        }
        dialogue_fact_turns.append(turn_ctx)
        if len(turns_ctx) < 80:
            turns_ctx.append(turn_ctx)

    members_ctx = []
    if persona and persona.get("members"):
        for m in persona["members"]:
            members_ctx.append({
                "name": m.get("name"),
                "role": m.get("role"),
                "age": m.get("age"),
                "personality": m.get("personality"),
                "speech_style": m.get("speech_style"),
            })

    return {
        "schema_version": TASK_SCHEMA_VERSION,
        "phase_setup": {
            "phase1": "posed_rgbd_and_dialogue_memory_building",
            "phase2": "memory_retrieval_navigation_or_qa_evaluation",
        },
        "scene_id": scene_id,
        "phase1_goals": phase1_ctx,
        "observed_along_path": observed_along_path,
        "observed_objects": observed_ctx,
        "dialogue_turns": turns_ctx,
        "dialogue_fact_turns": dialogue_fact_turns,
        "household_members": members_ctx,
        "memory_objects": _memory_objects_context(memory_metadata, pid2name),
        "source_files": {
            "phase1_goals": "episode_info.json",
            "observed_along_path": "episode_info.json",
            "observed_objects": "facts_table.json",
            "dialogue_turns": "dialogue_metadata.json" if (dialogue.get("schema_version") or dialogue.get("generator")) else "dialogue.json",
            "memory_objects": (
                "episode_object_social_metadata_with_perceptual.json"
                if memory_metadata and memory_metadata.get("perceptual_schema_version") is not None
                else "episode_object_social_metadata_with_episode.json"
                if memory_metadata and memory_metadata.get("episodic_fact_type_definitions") is not None
                else "episode_object_social_metadata.json"
            ),
        },
        "retrieval_cue_taxonomy": {
            "perceptual": ["attribute", "relation"],
            "episodic": ["order", "relative-order", "episodic-anchor", "frequency"],
            "social": ["ownership", "primary-user", "shared-reference", "significance", "shared-users", "dynamics"],
            "compositional": ["perceptual+social", "perceptual+episodic", "perceptual+social+episodic"],
        },
    }


def generate_instructions_llm(
    context: Dict[str, Any],
    episode_info: Dict[str, Any],
    max_items: Optional[int] = None,
    max_specs_per_object: Optional[int] = DEFAULT_MAX_SPECS_PER_OBJECT,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    temperature: float = 0.35,
    skip_spec_ids: Optional[Set[str]] = None,
    limit_items: Optional[int] = None,
) -> Tuple[List[Dict], Optional[Dict]]:
    api_key = api_key or load_openai_api_key()
    if not api_key:
        print("[generate_navigation_instructions] No OPENAI_API_KEY or .openai_key", file=sys.stderr)
        return [], None
    specs = sample_generation_specs(
        build_task_generation_specs(context, max_specs_per_object=max_specs_per_object),
        max_items,
    )
    skip_spec_ids = set(skip_spec_ids or set())
    indexed_specs = [
        (idx, spec)
        for idx, spec in enumerate(specs)
        if f"nav_{idx}" not in skip_spec_ids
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
            batch.append(_spec_for_surface_realization(spec, f"nav_{j}"))
        arr, usage = _call_openai_json_array(
            system_prompt=NAV_REALIZE_SYSTEM,
            user_payload={"scene_id": context.get("scene_id"), "task": "navigation", "specs": batch},
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_tokens=2500,
        )
        usage_info = _merge_usage(usage_info, usage)
        for item in arr:
            if isinstance(item, dict) and item.get("spec_id"):
                realized_by_id[str(item["spec_id"])] = item
    instructions = []
    for i, spec in indexed_specs:
        realized = realized_by_id.get(f"nav_{i}", {})
        instr = str(realized.get("instruction_en") or "").strip()
        if not instr:
            continue
        reason = _reason_for_surface(spec)
        retrieval_cue = spec.get("retrieval_cue") if isinstance(spec.get("retrieval_cue"), dict) else {}
        domains = retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else []
        cue_types = retrieval_cue.get("types") if isinstance(retrieval_cue.get("types"), list) else []
        compositional = bool(retrieval_cue.get("compositional")) if retrieval_cue else len(domains) > 1
        evidence_rows = _evidence_rows_for_surface(spec.get("evidence") or [])
        difficulty = str(spec.get("reasoning_difficulty") or "").strip().lower()
        if difficulty not in {"easy", "medium", "hard"}:
            difficulty = "easy" if not compositional and len(cue_types) <= 1 else "hard" if compositional else "medium"
        instructions.append({
            "task": "navigation",
            "spec_id": f"nav_{i}",
            "reason": reason,
            "cue_summary": _cue_summary_for_surface(spec),
            "instruction_en": instr,
            "object_id": spec.get("object_id"),
            "goal_id": spec.get("goal_id"),
            "target_metadata": build_target_metadata(episode_info, spec.get("object_id"), spec.get("goal_id")),
            "reasoning_difficulty": difficulty,
            "retrieval_cue": {
                "domains": domains,
                "types": cue_types,
                "compositional": compositional,
            },
            "evidence": evidence_rows,
        })
    return instructions, usage_info


def issue_indices_from_validation(
    validation: Optional[Dict[str, Any]],
    severities: Set[str],
) -> List[int]:
    """Indices with validation issues matching the requested severities."""
    if not validation:
        return []
    severities = {str(x).strip().lower() for x in severities if str(x).strip()}
    out: Set[int] = set()
    for issue in validation.get("combined_issues") or []:
        if str(issue.get("severity") or "").lower() not in severities:
            continue
        try:
            out.add(int(issue.get("item_idx")))
        except (TypeError, ValueError):
            continue
    return sorted(out)


def blocking_indices_from_validation(validation: Optional[Dict[str, Any]]) -> List[int]:
    """Indices with critical/major validation issues that should be regenerated."""
    return issue_indices_from_validation(validation, {"critical", "major"})


def validation_has_blocking_issues(validation: Optional[Dict[str, Any]]) -> bool:
    return bool(blocking_indices_from_validation(validation))


def repair_navigation_items(
    items: List[Dict[str, Any]],
    indices: List[int],
    *,
    model: str,
    temperature: float,
    api_key: Optional[str],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Regenerate only navigation surfaces for items with blocking validation issues."""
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
        repair_spec = _spec_for_surface_realization(item, f"repair_{idx}")
        repair_spec["previous_instruction_en"] = item.get("instruction_en")
        repair_spec["repair_instruction"] = (
            "Regenerate the navigation instruction only. Keep the same target and cue. "
            "Use only cue_facts. Avoid unsupported facts, internal metadata, and template wording."
        )
        batch.append(repair_spec)
    if not batch:
        return {"attempted": len(indices), "repaired": 0, "indices": indices}, None

    arr, usage = _call_openai_json_array(
        system_prompt=NAV_REALIZE_SYSTEM,
        user_payload={"task": "navigation_repair", "specs": batch},
        model=model,
        temperature=temperature,
        api_key=api_key,
        max_tokens=min(4096, 500 * len(batch) + 600),
    )
    repaired = 0
    realized_by_id = {
        str(item.get("spec_id")): item
        for item in arr
        if isinstance(item, dict) and item.get("spec_id")
    }
    for idx in indices:
        realized = realized_by_id.get(f"repair_{idx}") or {}
        instruction = str(realized.get("instruction_en") or "").strip()
        if not instruction or idx < 0 or idx >= len(items):
            continue
        items[idx]["instruction_en"] = instruction
        if str(realized.get("reason") or "").strip():
            items[idx]["reason"] = str(realized.get("reason") or "").strip()
        repaired += 1
    return {"attempted": len(indices), "repaired": repaired, "indices": indices}, usage


def iter_episode_dirs(benchmark_dir: Path) -> List[Path]:
    """Episode subdirectories that have the minimum files needed for generation."""
    if not benchmark_dir.is_dir():
        return []
    out: List[Path] = []
    for d in sorted(p for p in benchmark_dir.iterdir() if p.is_dir()):
        if not (d / "episode_info.json").is_file():
            continue
        if not ((d / "dialogue_metadata.json").is_file() or (d / "dialogue.json").is_file()):
            continue
        out.append(d)
    return out


def generate_for_episode(ep_dir: Path, args: Any, *, out_path: Optional[Path] = None) -> bool:
    """Generate navigation instructions for one episode. Returns False on a recoverable skip."""
    if not ep_dir.is_dir():
        print(f"Not a directory: {ep_dir}", file=sys.stderr)
        return False
    out_path = out_path or ep_dir / "navigation_instructions.json"
    existing_instructions: List[Dict[str, Any]] = []
    existing_spec_ids: Set[str] = set()
    fill_limit: Optional[int] = None
    if getattr(args, "skip_existing", False):
        existing = load_json(out_path)
        existing_instructions = (
            existing.get("instructions") or []
            if isinstance(existing, dict) and isinstance(existing.get("instructions"), list)
            else []
        )
        existing_count = (
            len(existing_instructions)
        )
        min_items = max(1, int(getattr(args, "skip_existing_min_items", 71) or 1))
        if existing_count >= min_items:
            print(
                f"Skip {ep_dir.name}: existing navigation_instructions.json with "
                f"{existing_count} instructions.",
                file=sys.stderr,
            )
            return True
        if existing_count:
            target_count = max(min_items, int(args.max_items or min_items))
            fill_limit = max(0, target_count - existing_count)
            existing_spec_ids = {
                str(item.get("spec_id"))
                for item in existing_instructions
                if isinstance(item, dict) and item.get("spec_id")
            }
            print(
                f"Fill {ep_dir.name}: existing navigation_instructions.json has "
                f"{existing_count} instructions; generating up to {fill_limit} more.",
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
    specs = sample_generation_specs(
        build_task_generation_specs(context, max_specs_per_object=args.max_specs_per_object),
        args.max_items,
    )
    instructions, usage = generate_instructions_llm(
        context,
        episode_info,
        max_items=args.max_items,
        max_specs_per_object=args.max_specs_per_object,
        model=args.model,
        temperature=args.temperature,
        skip_spec_ids=existing_spec_ids,
        limit_items=fill_limit,
    )
    generation_stats = build_generation_stats(
        usage=usage,
        model=args.model,
        temperature=args.temperature,
        num_specs=len(specs),
        batch_size=LLM_BATCH_SIZE,
        num_generated=len(instructions),
    )
    print_generation_stats("navigation", generation_stats)

    if not instructions:
        if existing_instructions:
            print(
                f"Skip {ep_dir.name}: no new instructions generated; existing file left unchanged.",
                file=sys.stderr,
            )
            return False
        print(f"Skip {ep_dir.name}: no instructions generated.", file=sys.stderr)
        return False

    validation_context = build_validation_context(
        dialogue,
        episode_info,
        facts,
        persona,
        memory_metadata,
    )
    validation, validation_usage = run_task_surface_validation(
        instructions,
        task="navigation",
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
            f"[navigation validation] {ep_dir.name}: critical={cs.get('critical', 0)} "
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
            repair_report, repair_usage = repair_navigation_items(
                instructions,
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
                instructions,
                task="navigation",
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
                f"[navigation repair] {ep_dir.name} attempt={attempt}: "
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
            before_drop = len(instructions)
            instructions = [item for idx, item in enumerate(instructions) if idx not in drop_set]
            generation_stats["validation_drop"] = {
                "enabled": True,
                "severities": sorted(drop_severities),
                "dropped_indices": drop_indices,
                "num_before_drop": before_drop,
                "num_after_drop": len(instructions),
            }
            generation_stats["num_generated_before_drop"] = before_drop
            generation_stats["num_generated"] = len(instructions)
            print(
                f"[navigation drop] {ep_dir.name}: dropped={len(drop_indices)} "
                f"remaining={len(instructions)} severities={','.join(sorted(drop_severities))}",
                file=sys.stderr,
            )
            validation, validation_usage = run_task_surface_validation(
                instructions,
                task="navigation",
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
        for i, inst in enumerate(instructions, 1):
            print(f"--- [navigation] #{i} ---")
            print(f"Reason (why this type): {inst.get('reason') or '(none)'}")
            print(f"Instruction: {inst['instruction_en']}")
            print()

    output_instructions = instructions
    if existing_instructions:
        output_instructions = _sort_items_by_spec_id(existing_instructions + instructions, "nav")
        generation_stats["existing_items_preserved"] = len(existing_instructions)
        generation_stats["num_generated_new"] = len(instructions)
        generation_stats["num_generated"] = len(output_instructions)
        generation_stats["validation_scope"] = "new_items_only"

    payload = {
        "schema_version": TASK_SCHEMA_VERSION,
        "task_definition": {
            "phase1": "posed RGB-D observations plus dialogue stream are used to form embodied memory",
            "phase2_task": "navigation",
            "evaluation_target": "identify the target from retrieval cues and navigate to its stored location",
            "retrieval_cue_taxonomy": context.get("retrieval_cue_taxonomy"),
        },
        "episode": ep_dir.name,
        "scene_id": scene_id,
        "instructions": output_instructions,
        "generation_stats": generation_stats,
        "validation": validation,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(output_instructions)} instructions to {out_path}", file=sys.stderr)
    if validation and args.validate_fail_on_issue:
        cs = validation.get("combined_summary") or {}
        if cs.get("critical", 0) or cs.get("major", 0):
            return False
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate navigation instructions (4 types, M-Dep/M-Indep) via LLM from dialogue + persona")
    parser.add_argument("--episode_dir", type=str, default=None, help="Episode directory (contains dialogue.json, episode_info.json, facts_table.json)")
    parser.add_argument("--benchmark_dir", type=str, default=None, help="Benchmark directory containing episode subdirectories")
    parser.add_argument("--profiles_dir", type=str, default=None, help="Scene memory profiles root (default: SCRIPT_DIR/scene_memory_profiles)")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path (default: episode_dir/navigation_instructions.json)")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model")
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--max_items", type=int, default=DEFAULT_MAX_ITEMS, help="Maximum number of tasks to surface-generate after balanced sampling")
    parser.add_argument(
        "--max_specs_per_object",
        type=int,
        default=DEFAULT_MAX_SPECS_PER_OBJECT,
        help="Maximum pre-realization specs selected per target object; set <=0 to disable",
    )
    parser.add_argument(
        "--validate_surface",
        type=str,
        default="rules",
        choices=("off", "rules", "llm", "all"),
        help="Validate generated instructions for hallucination and metadata leakage after surface realization",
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
    parser.add_argument("--no_print", action="store_true", help="Do not print reason and instructions to stdout")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip episodes whose output navigation_instructions.json already exists and contains instructions",
    )
    parser.add_argument(
        "--skip_existing_min_items",
        type=int,
        default=71,
        help="With --skip_existing, skip only when an existing output has at least this many instructions",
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
            print(f"[navigation] {i}/{len(episode_dirs)} {ep_dir.name}", file=sys.stderr)
            ep_out = (out_root / ep_dir.name / "navigation_instructions.json") if out_root else None
            if generate_for_episode(ep_dir, args, out_path=ep_out):
                ok += 1
            else:
                failed += 1
        print(f"[navigation] completed: ok={ok} failed={failed}", file=sys.stderr)
        if failed and args.validate_fail_on_issue:
            sys.exit(1)
        return

    ep_dir = Path(args.episode_dir).resolve()
    out_path = Path(args.out) if args.out else None
    if not generate_for_episode(ep_dir, args, out_path=out_path):
        sys.exit(1)


if __name__ == "__main__":
    main()
