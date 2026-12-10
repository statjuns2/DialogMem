#!/usr/bin/env python3
"""
Generate dialogue-oriented object social metadata per HM3D scene (GOAT objects).

Focuses on referential / social cues (owner, primary user, routines, aliases,
significance, role, shared use) plus update/correction *candidates* for dialogue.
Each object gets one fact per type (9 social_fact types) and two dynamic rows
(update + correction). LLM output is merged with template fill for any gap.

Uses the same object filter as generate_object_lifecycle_events.py (usable
lang_desc only) and household_persona.json per scene.

Output: <out_dir>/<scene_id>/object_social_metadata.json

Usage:
  python generate_object_social_metadata.py --profiles_dir ./scene_memory_profiles
  python generate_object_social_metadata.py --profiles_dir ./scene_memory_profiles --use_llm --max_scenes 2
  python generate_object_social_metadata.py --profiles_dir ./scene_memory_profiles --scene_id 1S7LAXRdDqK --use_llm --overwrite
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, desc=None, unit=None, **kwargs):
        return iterable

from generate_object_lifecycle_events import (
    GOAT_V1,
    OPENAI_PRICE_PER_1M,
    filter_objects_with_usable_lang_desc,
    get_goat_objects_by_scene,
    load_household_persona,
    stable_scene_seed,
    MIN_LANG_DESC_LEN,
)

SOCIAL_METADATA_SCHEMA_VERSION = 1

# --- Fact type constants (align with benchmark spec) ---
FACT_OWNER = "owner"
FACT_PRIMARY_USER = "primary_user"
FACT_ROUTINE_USE = "routine_use"
FACT_ALIAS = "alias"
FACT_SHARED_ALIAS = "shared_alias"
FACT_SIGNIFICANCE = "significance"
FACT_SHARED_USER = "shared_user"
FACT_ROLE = "role"
FACT_PERSONAL_ASSOCIATION = "personal_association"

DYNAMIC_UPDATE = "update_candidate"
DYNAMIC_CORRECTION = "correction_candidate"

ROLE_ENUM = ("guest_use", "emergency_use", "kids_use", "work_use")
ROLE_SET = set(ROLE_ENUM)
ALLOWED_FACT_TYPES = {
    FACT_OWNER,
    FACT_PRIMARY_USER,
    FACT_ROUTINE_USE,
    FACT_ALIAS,
    FACT_SHARED_ALIAS,
    FACT_SIGNIFICANCE,
    FACT_SHARED_USER,
    FACT_ROLE,
    FACT_PERSONAL_ASSOCIATION,
}
ALLOWED_DYNAMIC_TYPES = {DYNAMIC_UPDATE, DYNAMIC_CORRECTION}

# Every object must include exactly one fact of each type (stable JSON order).
FACT_ORDER: Tuple[str, ...] = (
    FACT_OWNER,
    FACT_PRIMARY_USER,
    FACT_ROUTINE_USE,
    FACT_ALIAS,
    FACT_SHARED_ALIAS,
    FACT_SIGNIFICANCE,
    FACT_SHARED_USER,
    FACT_ROLE,
    FACT_PERSONAL_ASSOCIATION,
)

# LLM: chunk size to reduce truncation on long scenes
LLM_OBJECTS_PER_CHUNK = 45

ROUTINE_VALUES = [
    "uses it every morning",
    "uses it when working from home",
    "mainly uses it on weekday evenings",
    "often uses it on weekends",
    "uses it when cooking",
    "uses it for quiet reading",
    "reaches for it after dinner",
    "keeps it by the desk for long sessions",
]

SIGNIFICANCE_VALUES_NO_NAME = [
    "especially treasured",
    "treats it as special and takes care of it",
    "only brought out for guests",
    "only uses for visitors",
    "reminder of an important trip",
    "reminder of a family milestone",
]

PERSONAL_ASSOCIATION_VALUES = [
    "bought on a trip and still keeps it",
    "packs it on every trip",
    "uses it every weekday before leaving",
    "talks about it as a lucky find",
    "saved up specifically for this piece",
]

# Simple color/appearance tokens from lang_desc for alias phrases
_DESC_STYLE_TOKENS = (
    "red",
    "blue",
    "green",
    "white",
    "black",
    "brown",
    "gray",
    "grey",
    "yellow",
    "orange",
    "small",
    "large",
    "big",
    "tall",
    "round",
    "wooden",
    "metal",
    "glass",
    "striped old",
    "folding",
    "standing",
    "wall-mounted",
)


def _persona_roles_and_relations(
    persona: Dict[str, Any],
) -> Tuple[Dict[str, str], List[Tuple[str, str, str]], Dict[str, str]]:
    members = persona.get("members", [])
    pid_to_role: Dict[str, str] = {}
    pid_to_name: Dict[str, str] = {}
    for m in members:
        pid = m.get("person_id")
        if not pid:
            continue
        pid_to_role[pid] = m.get("role", "") or ""
        pid_to_name[pid] = (m.get("name") or "").strip() or pid
    relations: List[Tuple[str, str, str]] = []
    for r in persona.get("relations", []) or []:
        if isinstance(r, dict) and r.get("from") and r.get("to") and r.get("type"):
            relations.append((r["from"], r["to"], r["type"]))
    return pid_to_role, relations, pid_to_name


def _role_weighted_choice(
    person_ids: List[str],
    pid_to_role: Dict[str, str],
    prefer_roles: Sequence[str],
    rng: random.Random,
) -> str:
    preferred = [p for p in person_ids if pid_to_role.get(p) in prefer_roles]
    pool = preferred if preferred else person_ids
    return rng.choice(pool)


def _category_label(obj: Dict[str, Any]) -> str:
    oid = obj.get("object_id") or ""
    cat = (obj.get("category") or "").strip()
    if not cat and "_" in oid:
        cat = oid.split("_", 1)[0]
    return (cat or "thing").lower().replace("_", " ")


def _style_from_desc(lang_desc: str, rng: random.Random) -> str:
    low = (lang_desc or "").lower()
    hits = [t for t in _DESC_STYLE_TOKENS if t.replace(" ", "") and t in low]
    if hits:
        return rng.choice(hits)
    return rng.choice(("blue", "small", "big", "wooden", "metal", "corner"))


def _another_person(person_ids: List[str], avoid: str, rng: random.Random) -> str:
    pool = [p for p in person_ids if p != avoid]
    return rng.choice(pool) if pool else avoid


def _gift_giver_for(
    owner_id: str,
    relations: List[Tuple[str, str, str]],
    person_ids: List[str],
    rng: random.Random,
) -> Optional[str]:
    candidates = []
    for from_id, to_id, rel_type in relations:
        if to_id != owner_id or from_id == owner_id:
            continue
        if from_id not in person_ids:
            continue
        if rel_type in (
            "parent_of",
            "grandparent_of",
            "uncle_of",
            "aunt_of",
            "spouse_of",
            "guardian_of",
        ):
            candidates.append(from_id)
    return rng.choice(candidates) if candidates else None


def build_social_facts_for_object(
    scene_id: str,
    obj_index: int,
    obj: Dict[str, Any],
    persona: Dict[str, Any],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Returns (social_facts, types_present). Every object gets one fact per type in FACT_ORDER
    (template / fallback path; LLM path merges against this shape).
    """
    members = persona.get("members", [])
    person_ids = [m["person_id"] for m in members if m.get("person_id")]
    if not person_ids:
        person_ids = [f"{scene_id}_p0"]

    pid_to_role, relations, pid_to_name = _persona_roles_and_relations(persona)
    parent_like = {"father", "mother", "single_parent", "grandfather", "grandmother", "guardian"}
    child_like = {"son", "daughter", "child"}

    lang_desc = (obj.get("lang_desc") or "").strip()
    cat = _category_label(obj)
    style = _style_from_desc(lang_desc, rng)

    owner = _role_weighted_choice(person_ids, pid_to_role, list(parent_like | child_like), rng)

    if rng.random() < 0.45:
        primary_user = owner
    else:
        primary_user = _role_weighted_choice(person_ids, pid_to_role, list(child_like), rng)
        if primary_user == owner and len(person_ids) > 1:
            primary_user = _another_person(person_ids, owner, rng)

    facts: List[Dict[str, Any]] = []
    types_present: List[str] = []

    def add_fact(ftype: str, payload: Dict[str, Any]) -> None:
        seq = len(facts)
        fact_id = f"{scene_id}_sf_{obj_index:04d}_{seq}"
        row: Dict[str, Any] = {"fact_id": fact_id, "type": ftype, **payload}
        facts.append(row)
        types_present.append(ftype)

    add_fact(FACT_OWNER, {"person_id": owner})
    add_fact(FACT_PRIMARY_USER, {"person_id": primary_user})

    ru_person = primary_user if rng.random() < 0.7 else owner
    add_fact(
        FACT_ROUTINE_USE,
        {"person_id": ru_person, "value": rng.choice(ROUTINE_VALUES)},
    )

    speaker = _another_person(person_ids, owner, rng) if len(person_ids) > 1 else owner
    alias_styles = [
        f"the {style} {cat}",
        f"my {cat}",
        f"the {cat} by the window",
        f"that {style} {cat}",
        f"the everyday {cat}",
    ]
    add_fact(FACT_ALIAS, {"speaker_id": speaker, "value": rng.choice(alias_styles)})

    shared_labels = [
        f"the {style} {cat}",
        f"the shared {cat}",
        f"the upstairs {cat}",
        f"the hallway {cat}",
        f"the guest {cat}",
    ]
    add_fact(FACT_SHARED_ALIAS, {"value": rng.choice(shared_labels)})

    sig_person = owner
    if rng.random() < 0.4:
        giver = _gift_giver_for(owner, relations, person_ids, rng)
        if giver:
            gname = pid_to_name.get(giver, giver)
            add_fact(
                FACT_SIGNIFICANCE,
                {"person_id": sig_person, "value": f"gift from {gname}"},
            )
        else:
            add_fact(
                FACT_SIGNIFICANCE,
                {"person_id": sig_person, "value": rng.choice(SIGNIFICANCE_VALUES_NO_NAME)},
            )
    else:
        add_fact(
            FACT_SIGNIFICANCE,
            {"person_id": sig_person, "value": rng.choice(SIGNIFICANCE_VALUES_NO_NAME)},
        )

    if len(person_ids) >= 2:
        a, b = rng.sample(person_ids, 2)
        add_fact(FACT_SHARED_USER, {"person_ids": sorted([a, b])})
    else:
        p0 = person_ids[0]
        add_fact(FACT_SHARED_USER, {"person_ids": [p0, p0]})

    add_fact(FACT_ROLE, {"role": rng.choice(ROLE_ENUM)})

    pa_person = rng.choice([owner, primary_user])
    add_fact(
        FACT_PERSONAL_ASSOCIATION,
        {"person_id": pa_person, "value": rng.choice(PERSONAL_ASSOCIATION_VALUES)},
    )

    return facts, list(FACT_ORDER)


def _plausible_speakers(person_ids: List[str], rng: random.Random, k: int = 3) -> List[str]:
    k = min(k, len(person_ids))
    return rng.sample(person_ids, k) if k else []


def build_dynamic_candidates(
    scene_id: str,
    obj_index: int,
    types_present: Sequence[str],
    facts: Sequence[Dict[str, Any]],
    person_ids: List[str],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Exactly one update_candidate and one correction_candidate per object."""
    present = set(types_present)
    speakers = _plausible_speakers(person_ids, rng)
    if not speakers and person_ids:
        speakers = [person_ids[0]]

    updatable = [t for t in (FACT_ROUTINE_USE, FACT_PRIMARY_USER, FACT_OWNER) if t in present]
    target = updatable[0] if updatable else FACT_OWNER
    eid_u = f"{scene_id}_dyn_{obj_index:04d}_u0"

    if target == FACT_ROUTINE_USE:
        rv = next((f for f in facts if f.get("type") == FACT_ROUTINE_USE), None)
        old_v = (rv or {}).get("value") or "uses it sometimes"
        new_v = rng.choice([v for v in ROUTINE_VALUES if v != old_v] or ROUTINE_VALUES)
        update_row: Dict[str, Any] = {
            "event_id": eid_u,
            "type": DYNAMIC_UPDATE,
            "target_fact_type": FACT_ROUTINE_USE,
            "old": old_v,
            "new": new_v,
            "plausible_speakers": speakers,
        }
    elif target == FACT_PRIMARY_USER:
        old_p = next((f["person_id"] for f in facts if f.get("type") == FACT_PRIMARY_USER), None)
        new_p = _another_person(person_ids, old_p or person_ids[0], rng) if old_p else person_ids[0]
        update_row = {
            "event_id": eid_u,
            "type": DYNAMIC_UPDATE,
            "target_fact_type": FACT_PRIMARY_USER,
            "old": "shared everyday use",
            "new": f"{new_p} mainly uses it now",
            "plausible_speakers": speakers,
        }
    else:
        old_p = next((f["person_id"] for f in facts if f.get("type") == FACT_OWNER), None)
        new_p = _another_person(person_ids, old_p or person_ids[0], rng) if old_p else person_ids[0]
        update_row = {
            "event_id": eid_u,
            "type": DYNAMIC_UPDATE,
            "target_fact_type": FACT_OWNER,
            "old": f"treated as {old_p}'s",
            "new": f"now {new_p}'s",
            "plausible_speakers": speakers,
        }

    al = next((f for f in facts if f.get("type") == FACT_ALIAS), None)
    if al and (al.get("value") or "").strip():
        term = str(al.get("value")).strip()
        corr_target = FACT_ALIAS
        incorrect_summary = f"said the big {term} when meaning another one"
        correct_summary = f"meant this one: {term}"
    else:
        pid = next((f["person_id"] for f in facts if f.get("type") == FACT_OWNER), person_ids[0])
        wrong_pid = _another_person(person_ids, pid, rng)
        corr_target = FACT_OWNER
        incorrect_summary = f"thought it was mainly {wrong_pid}'s"
        correct_summary = f"actually {pid}'s"

    correction_row: Dict[str, Any] = {
        "event_id": f"{scene_id}_dyn_{obj_index:04d}_c0",
        "type": DYNAMIC_CORRECTION,
        "target_fact_type": corr_target,
        "incorrect_summary": incorrect_summary,
        "correct_summary": correct_summary,
        "plausible_speakers": speakers,
    }
    return [update_row, correction_row]


def _generate_template_rows(
    scene_id: str,
    objects: List[Dict[str, Any]],
    persona: Dict[str, Any],
    base_seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(stable_scene_seed(scene_id, base_seed))
    members = persona.get("members", [])
    person_ids = [m["person_id"] for m in members if m.get("person_id")]
    if not person_ids:
        person_ids = [f"{scene_id}_p0"]

    object_rows: List[Dict[str, Any]] = []
    for i, obj in enumerate(objects):
        facts, types_present = build_social_facts_for_object(scene_id, i, obj, persona, rng)
        dyn = build_dynamic_candidates(scene_id, i, types_present, facts, person_ids, rng)
        object_rows.append(
            {
                "object_id": obj["object_id"],
                "desc": (obj.get("lang_desc") or "").strip() or None,
                "social_facts": facts,
                "dynamic_candidates": dyn,
            }
        )
    return object_rows


def _sanitize_person_list(val: Any, person_ids_set: set) -> List[str]:
    if not isinstance(val, list):
        return []
    out: List[str] = []
    for x in val:
        if isinstance(x, str) and x in person_ids_set and x not in out:
            out.append(x)
    return out


def _repair_social_fact_fixed(
    fact: Any,
    person_ids_set: set,
    first_person: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Same as _repair_social_fact but routine_use fallback without module-level rng."""
    if not isinstance(fact, dict):
        return None
    ftype = fact.get("type")
    if not isinstance(ftype, str) or ftype not in ALLOWED_FACT_TYPES:
        return None
    if ftype == FACT_OWNER:
        pid = fact.get("person_id")
        if not isinstance(pid, str) or pid not in person_ids_set:
            pid = first_person
        return {"type": FACT_OWNER, "person_id": pid}
    if ftype == FACT_PRIMARY_USER:
        pid = fact.get("person_id")
        if not isinstance(pid, str) or pid not in person_ids_set:
            pid = first_person
        return {"type": FACT_PRIMARY_USER, "person_id": pid}
    if ftype == FACT_ROUTINE_USE:
        pid = fact.get("person_id")
        if not isinstance(pid, str) or pid not in person_ids_set:
            pid = first_person
        val = fact.get("value")
        if not isinstance(val, str) or not val.strip():
            val = ROUTINE_VALUES[0]
        return {"type": FACT_ROUTINE_USE, "person_id": pid, "value": val.strip()}
    if ftype == FACT_ALIAS:
        sp = fact.get("speaker_id")
        if not isinstance(sp, str) or sp not in person_ids_set:
            sp = first_person
        val = fact.get("value")
        if not isinstance(val, str) or not val.strip():
            return None
        return {"type": FACT_ALIAS, "speaker_id": sp, "value": val.strip()}
    if ftype == FACT_SHARED_ALIAS:
        val = fact.get("value")
        if not isinstance(val, str) or not val.strip():
            return None
        return {"type": FACT_SHARED_ALIAS, "value": val.strip()}
    if ftype == FACT_SIGNIFICANCE:
        pid = fact.get("person_id")
        if not isinstance(pid, str) or pid not in person_ids_set:
            pid = first_person
        val = fact.get("value")
        if not isinstance(val, str) or not val.strip():
            return None
        return {"type": FACT_SIGNIFICANCE, "person_id": pid, "value": val.strip()}
    if ftype == FACT_SHARED_USER:
        raw = fact.get("person_ids")
        pids: List[str] = []
        if isinstance(raw, list):
            for x in raw:
                if isinstance(x, str) and x in person_ids_set:
                    pids.append(x)
        if len(pids) >= 2:
            return {"type": FACT_SHARED_USER, "person_ids": pids[:6]}
        if len(pids) == 1:
            p = pids[0]
            return {"type": FACT_SHARED_USER, "person_ids": [p, p]}
        if first_person:
            return {"type": FACT_SHARED_USER, "person_ids": [first_person, first_person]}
        return None
    if ftype == FACT_ROLE:
        role = fact.get("role")
        if isinstance(role, str) and role in ROLE_SET:
            return {"type": FACT_ROLE, "role": role}
        return None
    if ftype == FACT_PERSONAL_ASSOCIATION:
        pid = fact.get("person_id")
        if not isinstance(pid, str) or pid not in person_ids_set:
            pid = first_person
        val = fact.get("value")
        if not isinstance(val, str) or not val.strip():
            return None
        return {"type": FACT_PERSONAL_ASSOCIATION, "person_id": pid, "value": val.strip()}
    return None


def _repair_dynamic_candidate(
    dyn: Any,
    person_ids_set: set,
) -> Optional[Dict[str, Any]]:
    if not isinstance(dyn, dict):
        return None
    dtype = dyn.get("type")
    if dtype not in ALLOWED_DYNAMIC_TYPES:
        return None
    eid = dyn.get("event_id")
    if not isinstance(eid, str) or not eid.strip():
        eid = None
    tgt = dyn.get("target_fact_type")
    if not isinstance(tgt, str) or not tgt.strip():
        return None
    speakers = _sanitize_person_list(dyn.get("plausible_speakers"), person_ids_set)
    if dtype == DYNAMIC_UPDATE:
        old_v = dyn.get("old")
        new_v = dyn.get("new")
        if not isinstance(old_v, str) or not isinstance(new_v, str):
            return None
        if not old_v.strip() or not new_v.strip():
            return None
        row: Dict[str, Any] = {
            "event_id": eid or "dyn_u",
            "type": DYNAMIC_UPDATE,
            "target_fact_type": tgt.strip(),
            "old": old_v.strip(),
            "new": new_v.strip(),
            "plausible_speakers": speakers,
        }
        return row
    inc = dyn.get("incorrect_summary")
    cor = dyn.get("correct_summary")
    if not isinstance(inc, str) or not isinstance(cor, str):
        return None
    if not inc.strip() or not cor.strip():
        return None
    return {
        "event_id": eid or "dyn_c",
        "type": DYNAMIC_CORRECTION,
        "target_fact_type": tgt.strip(),
        "incorrect_summary": inc.strip(),
        "correct_summary": cor.strip(),
        "plausible_speakers": speakers,
    }


def _complete_facts_from_llm_and_template(
    scene_id: str,
    obj_index: int,
    obj: Dict[str, Any],
    persona: Dict[str, Any],
    llm_raw_facts: List[Any],
    person_ids_set: set,
    first_person: Optional[str],
) -> List[Dict[str, Any]]:
    """One fact per FACT_ORDER: prefer repaired LLM fact, else template."""
    llm_by_type: Dict[str, Dict[str, Any]] = {}
    for f in llm_raw_facts:
        if not isinstance(f, dict):
            continue
        r = _repair_social_fact_fixed(f, person_ids_set, first_person)
        if r:
            t = r["type"]
            if t not in llm_by_type:
                llm_by_type[t] = r
    rng_t = random.Random((stable_scene_seed(scene_id, 424242) ^ (obj_index * 100003)) % (2**32))
    template_facts, _ = build_social_facts_for_object(scene_id, obj_index, obj, persona, rng_t)
    tpl_by_type = {f["type"]: f for f in template_facts}
    out: List[Dict[str, Any]] = []
    for t in FACT_ORDER:
        r = llm_by_type.get(t)
        if not r:
            tpl = tpl_by_type.get(t)
            if tpl:
                body = {k: v for k, v in tpl.items() if k != "fact_id"}
                r = _repair_social_fact_fixed(body, person_ids_set, first_person)
        if r:
            out.append(r)
    return out


def _complete_dynamic_from_llm_and_template(
    scene_id: str,
    obj_index: int,
    raw_dyn: List[Any],
    facts_complete: List[Dict[str, Any]],
    person_ids: List[str],
    person_ids_set: set,
    first_person: Optional[str],
) -> List[Dict[str, Any]]:
    """Exactly update + correction: prefer valid LLM entries, else template."""
    repaired_u: Optional[Dict[str, Any]] = None
    repaired_c: Optional[Dict[str, Any]] = None
    for d in raw_dyn:
        rd = _repair_dynamic_candidate(d, person_ids_set)
        if not rd:
            continue
        if rd["type"] == DYNAMIC_UPDATE and repaired_u is None:
            repaired_u = rd
        elif rd["type"] == DYNAMIC_CORRECTION and repaired_c is None:
            repaired_c = rd
    rng_d = random.Random((stable_scene_seed(scene_id, 535353) ^ (obj_index * 100003)) % (2**32))
    types_list = [f["type"] for f in facts_complete]
    template_dyn = build_dynamic_candidates(
        scene_id, obj_index, types_list, facts_complete, person_ids, rng_d
    )
    u_t = template_dyn[0] if len(template_dyn) > 0 else None
    c_t = template_dyn[1] if len(template_dyn) > 1 else None
    u = repaired_u or u_t
    c = repaired_c or c_t
    out: List[Dict[str, Any]] = []
    for row in (u, c):
        if not row:
            continue
        d = dict(row)
        d.pop("event_id", None)
        if not d.get("plausible_speakers") and first_person:
            d["plausible_speakers"] = [first_person]
        out.append(d)
    return out


def _renumber_ids(
    scene_id: str,
    obj_index: int,
    facts: List[Dict[str, Any]],
    dynamics: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    new_facts: List[Dict[str, Any]] = []
    for j, f in enumerate(facts):
        row = dict(f)
        row["fact_id"] = f"{scene_id}_sf_{obj_index:04d}_{j}"
        new_facts.append(row)
    new_dyn: List[Dict[str, Any]] = []
    for k, d in enumerate(dynamics):
        row = dict(d)
        row["event_id"] = f"{scene_id}_dyn_{obj_index:04d}_{k}"
        new_dyn.append(row)
    return new_facts, new_dyn


def normalize_llm_social_rows(
    scene_id: str,
    objects: List[Dict[str, Any]],
    raw_rows: List[Any],
    persona: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    """Validate LLM output shape; repair IDs; stable fact_id / event_id."""
    members = persona.get("members", [])
    person_ids_set = {m["person_id"] for m in members if m.get("person_id")}
    if not person_ids_set:
        person_ids_set = {f"{scene_id}_p0"}
    first_person = next(iter(person_ids_set), None)
    person_ids_list = [m["person_id"] for m in members if m.get("person_id")]
    if not person_ids_list and first_person:
        person_ids_list = [first_person]

    if len(raw_rows) != len(objects):
        return None
    by_oid: Dict[str, Dict[str, Any]] = {}
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        oid = row.get("object_id")
        if isinstance(oid, str) and oid:
            by_oid[oid] = row
    oid_expected = {o["object_id"] for o in objects}
    if by_oid.keys() != oid_expected:
        return None

    out: List[Dict[str, Any]] = []
    for i, obj in enumerate(objects):
        oid = obj["object_id"]
        row = by_oid.get(oid)
        if not isinstance(row, dict):
            return None
        desc = (obj.get("lang_desc") or "").strip() or None
        raw_facts = row.get("social_facts")
        if not isinstance(raw_facts, list):
            raw_facts = []
        facts_clean = _complete_facts_from_llm_and_template(
            scene_id, i, obj, persona, raw_facts, person_ids_set, first_person
        )
        raw_dyn = row.get("dynamic_candidates")
        if not isinstance(raw_dyn, list):
            raw_dyn = []
        dyn_merged = _complete_dynamic_from_llm_and_template(
            scene_id,
            i,
            raw_dyn[:8],
            facts_clean,
            person_ids_list,
            person_ids_set,
            first_person,
        )
        facts_n, dyn_n = _renumber_ids(scene_id, i, facts_clean, dyn_merged)
        out.append(
            {
                "object_id": oid,
                "desc": desc,
                "social_facts": facts_n,
                "dynamic_candidates": dyn_n,
            }
        )
    return out


def _parse_json_array_from_text(text: str) -> Optional[List[Any]]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("objects", "items", "results"):
                v = data.get(key)
                if isinstance(v, list):
                    return v
    except json.JSONDecodeError:
        pass
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
        return data if isinstance(data, list) else None
    except json.JSONDecodeError:
        return None


def _llm_social_metadata_chunk(
    scene_id: str,
    objects: List[Dict[str, Any]],
    persona: Dict[str, Any],
    model: str,
    seed: int,
    temperature: float,
    chunk_label: str,
) -> Optional[List[Dict[str, Any]]]:
    try:
        from openai import OpenAI
    except Exception:
        return None
    try:
        from openai_key_loader import get_openai_api_key
    except ImportError:
        import os

        def get_openai_api_key() -> Optional[str]:
            return os.environ.get("OPENAI_API_KEY", "").strip() or None

    api_key = get_openai_api_key()
    if not api_key:
        return None
    client = OpenAI(api_key=api_key)

    members = persona.get("members", [])
    household_members_with_traits: List[Dict[str, Any]] = []
    for m in members:
        entry = {
            "person_id": m.get("person_id", ""),
            "name": m.get("name", ""),
            "role": m.get("role", ""),
        }
        if m.get("age"):
            entry["age"] = m["age"]
        if m.get("speech_style"):
            entry["speech_style"] = m["speech_style"]
        if m.get("personality"):
            entry["personality"] = m["personality"]
        household_members_with_traits.append(entry)
    person_list = [
        f"{m.get('person_id','')} ({m.get('name','')}, role={m.get('role','')})" for m in members
    ]
    relations_raw = persona.get("relations", []) or []
    relations_list = [
        {"from": r["from"], "to": r["to"], "type": r["type"]}
        for r in relations_raw
        if isinstance(r, dict) and r.get("from") and r.get("to") and r.get("type")
    ]

    objects_summary = [
        {
            "object_id": o["object_id"],
            "category": o.get("category"),
            "lang_desc": (o.get("lang_desc") or ""),
        }
        for o in objects
    ]

    # Explicit definitions so the model separates similar types (owner vs primary_user, alias vs shared_alias, etc.)
    social_fact_type_definitions: Dict[str, Any] = {
        "owner": {
            "definition": (
                "Who socially 'has' the object (possession / whose item it is). Strong referential cue, "
                "e.g. dialogue like 'that's Lucas's chair'."
            ),
            "json_shape": {"type": "owner", "person_id": "<household person_id>"},
            "coverage": "REQUIRED: exactly one owner fact per object.",
        },
        "primary_user": {
            "definition": (
                "Who actually uses the object most in daily life. Can differ from owner (e.g. parents own it, "
                "teen uses it most). Everyday cue: 'the mug Ethan always grabs'."
            ),
            "json_shape": {"type": "primary_user", "person_id": "<household person_id>"},
            "coverage": "REQUIRED: exactly one primary_user per object; may equal owner when realistic.",
        },
        "routine_use": {
            "definition": (
                "Habitual when/how/why someone uses it—preference or routine, weaker than ownership. "
                "value = short English phrase (e.g. 'uses it every morning', 'only when working late')."
            ),
            "json_shape": {"type": "routine_use", "person_id": "<household person_id>", "value": "<string>"},
            "coverage": "REQUIRED: exactly one per object; vary wording across objects.",
        },
        "alias": {
            "definition": (
                "Speaker-conditioned name: how ONE specific household member refers to this object in speech. "
                "Private to that speaker—not necessarily what others say."
            ),
            "json_shape": {"type": "alias", "speaker_id": "<household person_id>", "value": "<spoken phrase>"},
            "coverage": "REQUIRED: exactly one per object; natural spoken phrase.",
        },
        "shared_alias": {
            "definition": (
                "Household-wide nickname everyone (or most) uses for the same object—contrast with alias "
                "(one speaker only). e.g. 'the window chair', 'the guest slippers' as family shorthand."
            ),
            "json_shape": {"type": "shared_alias", "value": "<string>"},
            "coverage": "REQUIRED: exactly one per object; must differ in wording from that object's alias.",
        },
        "significance": {
            "definition": (
                "Why the object matters emotionally or socially to someone: gift, heirloom, guest-only item, "
                "cherished, 'only brought out when…'. Richer than bare ownership."
            ),
            "json_shape": {"type": "significance", "person_id": "<household person_id>", "value": "<string>"},
            "coverage": "REQUIRED: exactly one per object; one short phrase, no long backstory.",
        },
        "shared_user": {
            "definition": (
                "The object is jointly used by multiple members (shared resource), not tied to a single user. "
                "person_ids must list at least two entries (repeat the same person_id twice only if the household has a single member)."
            ),
            "json_shape": {"type": "shared_user", "person_ids": ["<id>", "<id>", "..."]},
            "coverage": "REQUIRED: exactly one per object; 2+ person_ids from household.",
        },
        "role": {
            "definition": (
                "Social function of the object in the home (not the object's physical category). "
                "Use enum role exactly as below."
            ),
            "json_shape": {"type": "role", "role": "<enum>"},
            "role_enum": list(ROLE_ENUM),
            "role_meanings": {
                "guest_use": "intended for visitors (e.g. guest slippers, guest towels)",
                "emergency_use": "kept for emergencies (e.g. first-aid box)",
                "kids_use": "mainly for children (homework chair, toy bin)",
                "work_use": "mainly for work/study at home",
            },
            "coverage": "REQUIRED: exactly one per object; pick the best-matching enum.",
        },
        "personal_association": {
            "definition": (
                "Short narrative link between one person and the object—slightly more story-like than "
                "significance, but still one line."
            ),
            "json_shape": {"type": "personal_association", "person_id": "<household person_id>", "value": "<string>"},
            "coverage": "REQUIRED: exactly one per object; one line distinct from significance when possible.",
        },
    }
    dynamic_type_definitions: Dict[str, Any] = {
        "update_candidate": {
            "definition": (
                "NOT a current fact. A plausible *later* change in the household story: something that used "
                "to be true (old) becomes replaced by new information (new). For dialogue like "
                "'actually now X uses it' or 'it used to be shared but now it's Y's'."
            ),
            "json_shape": {
                "type": "update_candidate",
                "target_fact_type": "<one of: owner | primary_user | routine_use | alias | ...>",
                "old": "<short string, prior belief>",
                "new": "<short string, updated belief>",
                "plausible_speakers": ["<person_id>", "..."],
            },
            "coverage": "REQUIRED: exactly one update_candidate per object; must reference a plausible change to an existing social fact.",
        },
        "correction_candidate": {
            "definition": (
                "NOT a current fact. A pair of statements: what someone might wrongly say first "
                "(incorrect_summary) vs the accurate fix (correct_summary)—for dialogue corrections "
                "('I misspoke—the small blue cup is his, not the big one')."
            ),
            "json_shape": {
                "type": "correction_candidate",
                "target_fact_type": "<fact type being corrected>",
                "incorrect_summary": "<string>",
                "correct_summary": "<string>",
                "plausible_speakers": ["<person_id>", "..."],
            },
            "coverage": "REQUIRED: exactly one correction_candidate per object; tie to a plausible mix-up for this object.",
        },
    }
    generation_policy = (
        "For EVERY object: social_facts must contain exactly one entry for EACH type in social_fact_type_definitions "
        "(9 types total: owner, primary_user, routine_use, alias, shared_alias, significance, shared_user, role, personal_association). "
        "dynamic_candidates must contain exactly two items: one update_candidate and one correction_candidate (in any order). "
        "Use dialogue-ready English; person_id / speaker_id / person_ids must be valid household IDs. "
        "Keep facts consistent (shared_user compatible with owner/primary_user; shared_alias wording distinct from alias). "
        "Ground in category and lang_desc when possible; reflect household_persona. "
        "Skip purchased_at and other low-priority provenance unless one short phrase inside significance/personal_association."
    )

    prompt = {
        "task": "Generate dialogue-oriented social metadata: social_facts (current beliefs) and dynamic_candidates (hypothetical updates/corrections only).",
        "social_fact_type_definitions": social_fact_type_definitions,
        "dynamic_type_definitions": dynamic_type_definitions,
        "generation_policy": generation_policy,
        "chunk": chunk_label,
        "scene_id": scene_id,
        "household_members": person_list,
        "household_persona": household_members_with_traits,
        "household_relations": relations_list,
        "objects": objects_summary,
        "output_format": (
            "Single JSON array only, no markdown. Length must equal len(objects). "
            "Each array element must include every object_id from 'objects' exactly once (order may differ). "
            "Shape per element: {object_id, social_facts: [9 items, one per required type], "
            "dynamic_candidates: [2 items: update_candidate + correction_candidate]}. "
            "Omit 'desc' (filled from lang_desc downstream). "
            "Do not put event_id or fact_id; the pipeline assigns stable IDs."
        ),
    }

    max_tokens = min(16384, 5200 + 520 * len(objects))

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You output one JSON array of object social-metadata rows. "
                        "Follow the user JSON: social_fact_type_definitions (current facts), "
                        "dynamic_type_definitions (hypothetical update_candidate / correction_candidate only), "
                        "and generation_policy. "
                        "Each row: object_id, social_facts (exactly 9 facts, one per type), "
                        "dynamic_candidates (exactly 2: one update_candidate, one correction_candidate). "
                        "No markdown fences. person_id / speaker_id / person_ids must be exact IDs from household_members."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed % (2**31 - 1),
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            print(
                f"[LLM social] scene={scene_id} chunk={chunk_label} "
                f"prompt_tokens={pt} completion_tokens={ct}"
            )
            if model in OPENAI_PRICE_PER_1M:
                p = OPENAI_PRICE_PER_1M[model]
                cost_usd = (pt / 1e6) * p["input"] + (ct / 1e6) * p["output"]
                print(f"[LLM social cost] ~${cost_usd:.4f} USD")
        text = (resp.choices[0].message.content or "").strip()
        parsed = _parse_json_array_from_text(text)
        if not parsed:
            return None
        rows: List[Dict[str, Any]] = []
        for item in parsed:
            if not isinstance(item, dict):
                return None
            rows.append(item)
        if len(rows) != len(objects):
            return None
        return rows
    except Exception:
        return None


def llm_generate_social_metadata(
    scene_id: str,
    objects: List[Dict[str, Any]],
    persona: Dict[str, Any],
    model: str,
    seed: int,
    temperature: float = 0.78,
) -> Optional[List[Dict[str, Any]]]:
    """
    Call OpenAI to produce social_facts + dynamic_candidates per object.
    Long scenes are split into chunks; returns None on any failure (caller may fall back to template).
    """
    if not objects:
        return []
    chunks: List[List[Dict[str, Any]]] = []
    for start in range(0, len(objects), LLM_OBJECTS_PER_CHUNK):
        chunks.append(objects[start : start + LLM_OBJECTS_PER_CHUNK])

    merged_raw: List[Dict[str, Any]] = []
    for ci, chunk in enumerate(chunks):
        chunk_seed = seed + ci * 9973
        label = f"{ci + 1}/{len(chunks)}"
        part = _llm_social_metadata_chunk(
            scene_id, chunk, persona, model, chunk_seed, temperature, label
        )
        if part is None:
            return None
        merged_raw.extend(part)

    return normalize_llm_social_rows(scene_id, objects, merged_raw, persona)


def generate_scene_social_metadata(
    scene_id: str,
    objects: List[Dict[str, Any]],
    persona: Dict[str, Any],
    base_seed: int,
    *,
    use_llm: bool = False,
    llm_model: str = "gpt-4o",
    llm_temperature: float = 0.78,
) -> Dict[str, Any]:
    source = "template"
    if use_llm:
        llm_rows = llm_generate_social_metadata(
            scene_id,
            objects,
            persona,
            llm_model,
            stable_scene_seed(scene_id, base_seed) % (2**31 - 1),
            llm_temperature,
        )
        if llm_rows is not None:
            object_rows = llm_rows
            source = "llm"
        else:
            object_rows = _generate_template_rows(scene_id, objects, persona, base_seed)
            source = "template_fallback"
    else:
        object_rows = _generate_template_rows(scene_id, objects, persona, base_seed)

    return {
        "schema_version": SOCIAL_METADATA_SCHEMA_VERSION,
        "scene_id": scene_id,
        "objects_count": len(objects),
        "objects": object_rows,
        "generation": {
            "source": source,
            "llm_model": llm_model if use_llm else None,
            "llm_temperature": llm_temperature if use_llm else None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "object_filter": "usable_lang_desc_only",
            "min_lang_desc_len": MIN_LANG_DESC_LEN,
            "social_facts_shape": "one_per_type_all_9",
            "dynamic_candidates_shape": "update_candidate_plus_correction_candidate",
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate object social metadata per scene")
    p.add_argument("--goat_root", type=str, default=str(GOAT_V1), help="GOAT v1 root")
    p.add_argument(
        "--goat_splits",
        type=str,
        default="val_seen,val_unseen,train",
        help="Comma-separated splits",
    )
    p.add_argument(
        "--profiles_dir",
        type=str,
        default="./scene_memory_profiles",
        help="Directory with <scene_id>/household_persona.json",
    )
    p.add_argument("--out_dir", type=str, default=None, help="Output root (default: profiles_dir)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_scenes", type=int, default=0, help="0 = all (ignored if --scene_id is set)")
    p.add_argument(
        "--scene_id",
        type=str,
        default=None,
        help="Run only this HM3D scene id (must exist in GOAT merge and have household_persona.json)",
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--use_llm", action="store_true", help="Generate with OpenAI (falls back to template on failure)")
    p.add_argument("--llm_model", type=str, default="gpt-4o")
    p.add_argument("--llm_temperature", type=float, default=0.78, help="Higher = more diverse social situations")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    goat_root = Path(args.goat_root).resolve()
    profiles_dir = Path(args.profiles_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else profiles_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.goat_splits.split(",") if s.strip()]
    scene_to_objects = get_goat_objects_by_scene(goat_root, splits)
    scene_ids = sorted(scene_to_objects.keys())
    if args.scene_id:
        sid = args.scene_id.strip()
        if sid not in scene_to_objects:
            print(
                f"Unknown scene_id {sid!r} (not found in GOAT merge under {goat_root}).",
                file=sys.stderr,
            )
            sys.exit(1)
        scene_ids = [sid]
    elif args.max_scenes > 0:
        scene_ids = scene_ids[: args.max_scenes]

    if not scene_ids:
        print("No scenes with GOAT objects found.", file=sys.stderr)
        sys.exit(1)

    index: List[Dict[str, Any]] = []
    created = 0
    skipped = 0
    for scene_id in tqdm(scene_ids, desc="object_social_metadata", unit="scene"):
        objects = filter_objects_with_usable_lang_desc(scene_to_objects[scene_id])
        if not objects:
            skipped += 1
            index.append({"scene_id": scene_id, "status": "no_usable_desc"})
            continue
        persona = load_household_persona(profiles_dir, scene_id)
        if not persona:
            skipped += 1
            index.append({"scene_id": scene_id, "status": "no_persona"})
            continue

        scene_out = out_dir / scene_id
        scene_out.mkdir(parents=True, exist_ok=True)
        out_path = scene_out / "object_social_metadata.json"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            index.append({"scene_id": scene_id, "path": str(out_path), "status": "existing"})
            continue

        payload = generate_scene_social_metadata(
            scene_id,
            objects,
            persona,
            args.seed,
            use_llm=args.use_llm,
            llm_model=args.llm_model,
            llm_temperature=args.llm_temperature,
        )
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        created += 1
        index.append({"scene_id": scene_id, "path": str(out_path), "status": "created"})

    index_path = out_dir / "object_social_metadata_index.json"
    index_path.write_text(
        json.dumps(
            {
                "goat_root": str(goat_root),
                "profiles_dir": str(profiles_dir),
                "created": created,
                "skipped": skipped,
                "count": len(index),
                "items": index,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Done. created={created}, skipped={skipped}, total={len(index)}")
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
