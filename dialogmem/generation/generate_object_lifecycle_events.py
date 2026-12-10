#!/usr/bin/env python3
"""
Generate object lifecycle events per HM3D scene (GOAT annotation objects).

Reads household_persona.json and GOAT content per scene, then assigns
state-static facts to each object: required owner, purchased_at; optional
purchased_from, gift_from, placed_by, who_uses_most, chosen_by, moved_in_with,
preferred_use, used_for, memory_note, style_note; optional locate/relate fields
room_hint, placement_note, near_object_id, relate (no state-changing events).

Only objects whose GOAT lang_desc is non-trivial (not generic "{category} object", min length)
are included in the output file.

Output file <out_dir>/<scene_id>/object_lifecycle_events.json uses schema_version 2: each event is
nested (acquisition, locate, relate, prefer, aliases, updates, corrections, contrast, significance).
Templates and the LLM still produce flat rows internally; they are validated, then converted with
finalize_lifecycle_events_v2_from_flat() before write.

Generation:
- --use_llm: LLM generates events using GOAT desc/lang_desc as hint.
- Default: template-based (deterministic per scene seed).

Usage:
  python generate_object_lifecycle_events.py --profiles_dir ./scene_memory_profiles
  python generate_object_lifecycle_events.py --profiles_dir ./scene_memory_profiles --use_llm --max_scenes 2
"""

import argparse
import gzip
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc=None, unit=None, **kwargs):
        return iterable

GOAT_V1 = Path("/path/to/workspace/goat-bench/data/datasets/goat_bench/v1")

# OpenAI price per 1M tokens (USD): input, cached_input, output. Used for cost estimate.
OPENAI_PRICE_PER_1M: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "gpt-4.1": {"input": 2.00, "cached_input": 0.50, "output": 8.00},
}

# Relative time phrases (state-static; no environment change).
PURCHASED_AT_PHRASES = [
    "last_week",
    "last_month",
    "two_months_ago",
    "three_months_ago",
    "six_months_ago",
    "last_year",
    "two_years_ago",
    "when_we_moved_in",
    "when_we_renovated",
    "when_we_first_got_married",
    "when_the_kids_were_small",
    "a_few_years_ago",
    "years_ago",
    "a_long_time_ago",
]

PURCHASED_FROM_PHRASES = [
    "IKEA",
    "online",
    "a_local_store",
    "a_flea_market",
    "a_gift_shop",
    "a_department_store",
    "a_furniture_store",
    "a_thrift_shop",
    "Amazon",
    "a_antique_shop",
    "a_hardware_store",
    "a_bookstore",
    "a_secondhand_store",
]

# Optional state-static fact types (no environment state change). Keys and sample values for template.
OPTIONAL_FACT_PHRASES: Dict[str, List[str]] = {
    "placed_by": [],
    "who_uses_most": [],
    "chosen_by": [],
    "moved_in_with": [],
    "preferred_use": [
        "for reading",
        "for display",
        "for storage",
        "for work",
        "for relaxation",
        "for dining",
        "for decoration",
        "for special occasions",
        "for studying",
        "for hobbies",
        "for guests",
        "for the kids",
        "for the bedroom",
        "for the living room",
    ],
    "used_for": [
        "daily use",
        "decoration",
        "special occasions",
        "guest use",
        "kids use",
        "work from home",
        "storage",
        "display only",
        "reading",
        "eating",
    ],
    "memory_note": [
        "grandma's favorite",
        "from our wedding",
        "from our trip abroad",
        "inherited from family",
        "first thing we bought for the house",
        "reminds us of the old place",
        "from our honeymoon",
        "passed down from my parents",
        "we got it on our anniversary",
        "from the old apartment",
        "a housewarming gift",
        "from a trip to Japan",
        "grandpa used to use it",
        "from our first place together",
    ],
    "style_note": [
        "matches the living room",
        "vintage style",
        "minimalist",
        "handmade",
        "modern",
        "scandinavian",
        "industrial",
        "classic",
        "retro",
        "matches the kitchen",
    ],
}

# memory_note implying not bought recently by household (substring match; avoid listing every phrase).
MEMORY_NOTE_IMPLIES_OLD_OR_GIFT = ("inherited", "passed down", "grandma", "grandpa", "handed down")

# Desc-based memory_note: templates with {category}, and keyword-triggered phrases for variety.
MEMORY_NOTE_BASE = [
    "grandma's favorite",
    "from our wedding",
    "from our trip abroad",
    "inherited from family",
    "first thing we bought for the house",
    "reminds us of the old place",
    "from our honeymoon",
    "passed down from my parents",
    "we got it on our anniversary",
    "from the old apartment",
    "a housewarming gift",
    "from a trip to Japan",
    "grandpa used to use it",
    "from our first place together",
]
MEMORY_NOTE_DESC_TEMPLATES = [
    "this {category} from our wedding",
    "the {category} we got when we moved in",
    "we've had this {category} for years",
    "the {category} from our honeymoon",
    "this {category} reminds us of the old place",
    "our favorite {category} from the old apartment",
    "the {category} we bought for the house",
    "this {category} was a housewarming gift",
    "the {category} from our anniversary",
    "we picked this {category} on our trip",
    "this {category} from when the kids were small",
    "the {category} we got when we renovated",
]
# Keywords in desc -> extra memory_note phrases (desc-based diversity).
MEMORY_NOTE_DESC_KEYWORDS: Dict[str, List[str]] = {
    "wooden": ["the wooden one from our old place", "we've had this wooden piece for years", "wooden find from a flea market"],
    "antique": ["antique piece from grandma", "picked up this antique when we moved", "antique find from a trip"],
    "vintage": ["vintage piece from the old apartment", "this vintage one reminds us of our first place", "vintage find from a thrift shop"],
    "modern": ["we got this modern one when we renovated", "modern piece we bought for the new place", "this modern one was a housewarming gift"],
    "white": ["the white one we got for the house", "this white piece from when we moved in"],
    "blue": ["the blue one from our trip", "we picked this blue one together"],
    "red": ["the red one grandma gave us", "this red piece from our anniversary"],
    "small": ["this small one from the old apartment", "the small piece we've had for years"],
    "large": ["the large one we bought when we moved", "this large piece from the renovation"],
    "round": ["the round one we got on our trip", "this round piece from our first place"],
    "metal": ["metal piece we've had since we moved in", "this metal one from a flea market"],
    "glass": ["the glass one from our anniversary", "glass piece we got when we renovated"],
    "kitchen": ["for the kitchen when we moved in", "we got this for the kitchen when we renovated"],
    "living": ["for the living room when we moved", "this one we chose for the living room"],
    "bedroom": ["for the bedroom from our first place", "we've had this in the bedroom for years"],
}


def _memory_note_pool_from_desc(lang_desc: str, category: str, exclude_old_or_gift: bool) -> List[str]:
    """Build a diverse memory_note pool from base phrases + desc/category-based options."""
    pool = list(MEMORY_NOTE_BASE)
    cat = (category or "item").lower().replace("_", " ")
    for t in MEMORY_NOTE_DESC_TEMPLATES:
        try:
            pool.append(t.format(category=cat))
        except Exception:
            pass
    desc_lower = (lang_desc or "").lower()
    for keyword, phrases in MEMORY_NOTE_DESC_KEYWORDS.items():
        if keyword in desc_lower:
            pool.extend(phrases)
    if exclude_old_or_gift:
        pool = [p for p in pool if not any(m in p.lower() for m in MEMORY_NOTE_IMPLIES_OLD_OR_GIFT)]
    return pool

# Category-appropriate use: preferred_use/used_for must match typical object purpose (e.g. bed not "for dining").
# Keys are category substrings (from object_id or category); value is list of allowed phrases for preferred_use and used_for.
CATEGORY_ALLOWED_PREFERRED_USE: Dict[str, List[str]] = {
    "bed": ["for relaxation", "for the bedroom", "for guests", "for the kids"],
    "sofa": ["for relaxation", "for the living room", "for reading", "for guests"],
    "chair": ["for relaxation", "for work", "for dining", "for the living room", "for reading"],
    "table": ["for dining", "for work", "for the living room", "for studying"],
    "desk": ["for work", "for studying", "for the bedroom", "for reading"],
    "cabinet": ["for storage", "for display", "for the living room", "for the bedroom"],
    "shelf": ["for storage", "for display", "for decoration"],
    "vase": ["for display", "for decoration", "for the living room"],
    "lamp": ["for reading", "for the bedroom", "for the living room", "for work", "for display"],
    "painting": ["for display", "for decoration", "for the living room"],
    "mirror": ["for display", "for the bedroom", "for decoration"],
    "monitor": ["for work", "for studying", "for display"],
}
CATEGORY_ALLOWED_USED_FOR: Dict[str, List[str]] = {
    "bed": ["daily use", "guest use", "storage"],
    "sofa": ["daily use", "reading", "guest use"],
    "chair": ["daily use", "work from home", "eating", "reading"],
    "table": ["daily use", "work from home", "eating", "storage"],
    "desk": ["work from home", "storage", "reading", "daily use"],
    "cabinet": ["storage", "display only", "daily use"],
    "shelf": ["storage", "display only", "decoration"],
    "vase": ["decoration", "display only"],
    "lamp": ["daily use", "reading", "decoration", "display only"],
    "painting": ["decoration", "display only"],
    "mirror": ["daily use", "decoration", "display only"],
    "monitor": ["work from home", "display only", "daily use"],
}
PURCHASED_AT_OLD = [
    "when_we_moved_in",
    "when_we_renovated",
    "when_we_first_got_married",
    "when_the_kids_were_small",
    "a_few_years_ago",
    "years_ago",
    "a_long_time_ago",
]
RECENT_PURCHASED_AT = {
    "last_week",
    "last_month",
    "two_months_ago",
    "three_months_ago",
    "six_months_ago",
    "last_year",
    "two_years_ago",
}

# Predefined template cases: (gift_prob, purchased_from_prob, n_extra_min, n_extra_max, prefer_person_keys, prefer_string_keys).
# Randomly pick one per object for diversity without LLM.
TEMPLATE_CASES = [
    {"gift_prob": 0.0, "purchased_from_prob": 0.9, "n_extra": (2, 4), "prefer": ["chosen_by", "preferred_use", "purchased_from"]},
    {"gift_prob": 0.3, "purchased_from_prob": 0.0, "n_extra": (1, 3), "prefer": ["gift_from", "memory_note"]},
    {"gift_prob": 0.15, "purchased_from_prob": 0.7, "n_extra": (0, 2), "prefer": ["placed_by", "used_for"]},
    {"gift_prob": 0.25, "purchased_from_prob": 0.3, "n_extra": (2, 4), "prefer": ["who_uses_most", "style_note", "memory_note"]},
    {"gift_prob": 0.1, "purchased_from_prob": 0.8, "n_extra": (1, 3), "prefer": ["chosen_by", "purchased_from", "preferred_use"]},
    {"gift_prob": 0.4, "purchased_from_prob": 0.0, "n_extra": (2, 4), "prefer": ["gift_from", "memory_note", "used_for"]},
    {"gift_prob": 0.0, "purchased_from_prob": 0.5, "n_extra": (3, 5), "prefer": ["moved_in_with", "placed_by", "who_uses_most", "style_note"]},
    {"gift_prob": 0.2, "purchased_from_prob": 0.4, "n_extra": (1, 4), "prefer": ["chosen_by", "preferred_use", "used_for"]},
    {"gift_prob": 0.35, "purchased_from_prob": 0.0, "n_extra": (2, 3), "prefer": ["gift_from", "who_uses_most", "memory_note"]},
    {"gift_prob": 0.05, "purchased_from_prob": 0.9, "n_extra": (0, 2), "prefer": ["purchased_from", "placed_by"]},
    {"gift_prob": 0.5, "purchased_from_prob": 0.0, "n_extra": (1, 3), "prefer": ["gift_from", "memory_note", "preferred_use"]},
    {"gift_prob": 0.0, "purchased_from_prob": 0.6, "n_extra": (2, 4), "prefer": ["chosen_by", "who_uses_most", "style_note", "used_for"]},
    {"gift_prob": 0.2, "purchased_from_prob": 0.5, "n_extra": (1, 4), "prefer": ["moved_in_with", "memory_note", "preferred_use"]},
    {"gift_prob": 0.1, "purchased_from_prob": 0.4, "n_extra": (3, 5), "prefer": ["placed_by", "chosen_by", "used_for", "style_note", "memory_note"]},
    {"gift_prob": 0.45, "purchased_from_prob": 0.0, "n_extra": (2, 4), "prefer": ["gift_from", "used_for", "memory_note", "who_uses_most"]},
]

# Optional keys that take person_id (value must be from household).
OPTIONAL_PERSON_KEYS = {"placed_by", "who_uses_most", "chosen_by", "moved_in_with", "gift_from"}
# Optional keys that take free-form string.
OPTIONAL_STRING_KEYS = {"preferred_use", "used_for", "memory_note", "style_note", "purchased_from"}
ALLOWED_EXTRA_KEYS = OPTIONAL_PERSON_KEYS | OPTIONAL_STRING_KEYS

# Fixed schema: every object lifecycle entry has exactly these keys (optional fields are null when not set).
FIXED_LIFECYCLE_KEYS = [
    "object_id",
    "desc",
    "fact_id",
    "owner",
    "purchased_at",
    "purchased_from",
    "gift_from",
    "placed_by",
    "who_uses_most",
    "chosen_by",
    "moved_in_with",
    "preferred_use",
    "used_for",
    "memory_note",
    "style_note",
    # From lang_desc when inferable (LLM); template leaves null / relate [].
    "room_hint",
    "placement_note",
    "near_object_id",
    "relate",
]

# Defaults for required fields when LLM or template leaves them null (used by v1 and v1->v2 migration).
DEFAULT_PURCHASED_AT = "a_few_years_ago"
DEFAULT_MEMORY_NOTE = "we've had this for a while"

# Minimum lang_desc length; generic "{category} object" placeholders are excluded.
MIN_LANG_DESC_LEN = 12


def object_has_usable_lang_desc(obj: Dict[str, Any], min_len: int = MIN_LANG_DESC_LEN) -> bool:
    """True if GOAT lang_desc is long enough and not the trivial '{category} object' line."""
    raw = (obj.get("lang_desc") or "").strip()
    if len(raw) < min_len:
        return False
    cat = (obj.get("category") or "").strip().lower().replace("_", " ")
    if not cat:
        oid = str(obj.get("object_id") or "")
        if "_" in oid:
            cat = oid.split("_", 1)[0].lower().replace("_", " ")
    generic = f"{cat} object".strip().lower() if cat else ""
    if generic and raw.lower() == generic:
        return False
    return True


def filter_objects_with_usable_lang_desc(objects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [o for o in objects if object_has_usable_lang_desc(o)]

# --- Schema v2 (nested; for turn schedulers + NL surface; see module docstring) ---
LIFECYCLE_SCHEMA_VERSION = 2

# Top-level keys on each object entry after v1 -> v2 migration (ordered for stable JSON).
FIXED_LIFECYCLE_KEYS_V2 = [
    "schema_version",
    "object_id",
    "desc",
    "fact_id",
    "owner",
    "acquisition",
    "locate",
    "relate",
    "prefer",
    "aliases",
    "updates",
    "corrections",
    "contrast",
    "significance",
]

# Sub-object shapes (documentation + default builders):
# acquisition:  provenance / who brought / gift (v1 flat fields folded here)
# locate:       room + free-text placement + optional nearby GOAT object_id
# relate:       list of { relation_type, target_object_id?, episode_anchor?, note? }
# prefer:       who_uses_most, preferred_use, used_for, habit_note
# aliases:      list of { speaker_id, term }  (speaker-specific naming)
# updates:      list of { kind, note, time_phrase? }  (static narrative "state story", not sim events)
# corrections:  list of { overrides_field, previous_summary, current_summary }
# contrast:     distractor disambiguation vs another object
# significance: { summary, style_note? }  — summary replaces v1 memory_note semantically


def _empty_locate_v2() -> Dict[str, Any]:
    return {"room_hint": None, "placement_note": None, "near_object_id": None}


def _empty_prefer_v2() -> Dict[str, Any]:
    return {
        "who_uses_most": None,
        "preferred_use": None,
        "used_for": None,
        "habit_note": None,
    }


def _empty_contrast_v2() -> Dict[str, Any]:
    return {"confusable_with_object_id": None, "disambiguation_note": None}


def _empty_significance_v2() -> Dict[str, Any]:
    return {"summary": "", "style_note": None}


def migrate_lifecycle_entry_v1_to_v2(entry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Map one v1 row (FIXED_LIFECYCLE_KEYS) to a v2 object profile.
    New slots (locate, relate, aliases, updates, corrections, contrast) default empty;
    fill later via LLM, templates, or episode-aware enrichment.
    """
    oid = entry.get("object_id")
    desc = entry.get("desc")
    fid = entry.get("fact_id")
    owner = entry.get("owner")
    memory_note = (entry.get("memory_note") or "").strip()
    sig = _empty_significance_v2()
    sig["summary"] = memory_note or DEFAULT_MEMORY_NOTE
    sig["style_note"] = entry.get("style_note")

    return {
        "schema_version": LIFECYCLE_SCHEMA_VERSION,
        "object_id": oid,
        "desc": desc if desc is not None else None,
        "fact_id": fid,
        "owner": owner,
        "acquisition": {
            "purchased_at": entry.get("purchased_at"),
            "purchased_from": entry.get("purchased_from"),
            "gift_from": entry.get("gift_from"),
            "placed_by": entry.get("placed_by"),
            "chosen_by": entry.get("chosen_by"),
            "moved_in_with": entry.get("moved_in_with"),
        },
        "locate": {
            "room_hint": entry.get("room_hint"),
            "placement_note": entry.get("placement_note"),
            "near_object_id": entry.get("near_object_id"),
        },
        "relate": entry.get("relate") if isinstance(entry.get("relate"), list) else [],
        "prefer": {
            "who_uses_most": entry.get("who_uses_most"),
            "preferred_use": entry.get("preferred_use"),
            "used_for": entry.get("used_for"),
            "habit_note": None,
        },
        "aliases": [],
        "updates": [],
        "corrections": [],
        "contrast": _empty_contrast_v2(),
        "significance": sig,
    }


def migrate_lifecycle_events_v1_to_v2(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [migrate_lifecycle_entry_v1_to_v2(e) for e in events]


# Stable key order inside nested objects (JSON readability and diff-friendly output).
_ACQUISITION_KEYS = [
    "purchased_at",
    "purchased_from",
    "gift_from",
    "placed_by",
    "chosen_by",
    "moved_in_with",
]
_LOCATE_KEYS = ["room_hint", "placement_note", "near_object_id"]
_PREFER_KEYS = ["who_uses_most", "preferred_use", "used_for", "habit_note"]
_SIGNIFICANCE_KEYS = ["summary", "style_note"]
_CONTRAST_KEYS = ["confusable_with_object_id", "disambiguation_note"]


def _ordered_mapping(key_order: List[str], src: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    src = src if isinstance(src, dict) else {}
    return {k: src.get(k) for k in key_order}


def normalize_and_order_v2_entry(v2: Dict[str, Any]) -> Dict[str, Any]:
    """Return one schema-v2 lifecycle row with stable key order for JSON output."""
    rel = v2.get("relate")
    if not isinstance(rel, list):
        rel = []
    aliases = v2.get("aliases")
    if not isinstance(aliases, list):
        aliases = []
    updates = v2.get("updates")
    if not isinstance(updates, list):
        updates = []
    corrections = v2.get("corrections")
    if not isinstance(corrections, list):
        corrections = []
    return {
        "schema_version": int(v2.get("schema_version") or LIFECYCLE_SCHEMA_VERSION),
        "object_id": v2.get("object_id"),
        "desc": v2.get("desc"),
        "fact_id": v2.get("fact_id"),
        "owner": v2.get("owner"),
        "acquisition": _ordered_mapping(_ACQUISITION_KEYS, v2.get("acquisition")),
        "locate": _ordered_mapping(_LOCATE_KEYS, v2.get("locate")),
        "relate": rel,
        "prefer": _ordered_mapping(_PREFER_KEYS, v2.get("prefer")),
        "aliases": aliases,
        "updates": updates,
        "corrections": corrections,
        "contrast": _ordered_mapping(_CONTRAST_KEYS, v2.get("contrast")),
        "significance": _ordered_mapping(_SIGNIFICANCE_KEYS, v2.get("significance")),
    }


def finalize_lifecycle_events_v2_from_flat(flat_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert validated flat rows to ordered schema v2 for file output."""
    return [
        normalize_and_order_v2_entry(migrate_lifecycle_entry_v1_to_v2(e))
        for e in flat_events
    ]


def _normalize_lifecycle_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure entry has exactly FIXED_LIFECYCLE_KEYS; missing optional keys set to None ([] for relate)."""
    out: Dict[str, Any] = {}
    for k in FIXED_LIFECYCLE_KEYS:
        if k == "relate":
            v = entry.get(k) if k in entry else None
            if v is None:
                out[k] = []
            elif isinstance(v, list):
                out[k] = v
            else:
                out[k] = []
        else:
            out[k] = entry.get(k) if k in entry else None
    return out


def _ensure_required_lifecycle_fields(events: List[Dict[str, Any]], person_ids: set) -> None:
    """In-place: ensure every event has non-null owner, purchased_at, and memory_note. Required must never be null in output."""
    if not person_ids:
        return
    first_person = next(iter(person_ids))
    for e in events:
        if not e.get("owner") or e["owner"] not in person_ids:
            e["owner"] = first_person
        if not e.get("purchased_at"):
            e["purchased_at"] = DEFAULT_PURCHASED_AT
        if not (e.get("memory_note") or "").strip():
            e["memory_note"] = DEFAULT_MEMORY_NOTE


def load_goat_content(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def get_goat_objects_by_scene(goat_root: Path, splits: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Build scene_id -> list of {object_id, category, lang_desc} by merging objects from all splits.

    If a scene appears in multiple splits (val_seen, val_unseen, ...), the goal sets can differ per split.
    memory_benchmark uses a single goat_split, so the lifecycle merges objects across all splits.
    main() records only objects with sufficiently specific lang_desc into object_lifecycle_events.json.
    """
    scene_to_objects: Dict[str, List[Dict[str, Any]]] = {}
    for split in splits:
        content_dir = goat_root / split / "content"
        if not content_dir.exists():
            continue
        for gz_path in sorted(content_dir.glob("*.json.gz")):
            scene_id = gz_path.stem.replace(".json", "")
            if not scene_id:
                continue
            try:
                content = load_goat_content(gz_path)
            except Exception:
                continue
            goals = content.get("goals", {})
            objects = []
            seen = set()
            for key, instances in goals.items():
                if not isinstance(instances, list):
                    continue
                for inst in instances:
                    oid = inst.get("object_id")
                    if not oid or oid in seen:
                        continue
                    seen.add(oid)
                    cat = inst.get("object_category", (oid.split("_")[0] if "_" in oid else "object"))
                    lang_desc = inst.get("lang_desc") or inst.get("desc") or ""
                    if not lang_desc and cat:
                        lang_desc = f"{cat} object"
                    objects.append({
                        "object_id": oid,
                        "category": cat,
                        "lang_desc": (lang_desc or "").strip()[:200],
                    })
            if not objects:
                continue
            # Merge with existing: same scene from another split may have different objects
            oid_to_entry = {o["object_id"]: o for o in scene_to_objects.get(scene_id, [])}
            for o in objects:
                if o["object_id"] not in oid_to_entry:
                    oid_to_entry[o["object_id"]] = o
            scene_to_objects[scene_id] = list(oid_to_entry.values())
    return scene_to_objects


def stable_scene_seed(scene_id: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"lifecycle_{scene_id}:{base_seed}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def load_household_persona(profiles_dir: Path, scene_id: str) -> Optional[Dict[str, Any]]:
    path = profiles_dir / scene_id / "household_persona.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _optional_candidates_for_object(
    entry: Dict[str, Any],
    case_prefer: List[str],
    rng: random.Random,
) -> List[Tuple[str, str]]:
    """Build list of (type, key) for optional facts. type is 'person' or 'string'."""
    person_keys_avail = [
        k for k in OPTIONAL_PERSON_KEYS
        if k != "gift_from" and (k != "chosen_by" or not entry.get("gift_from"))
    ]
    string_keys_avail = [
        k for k in OPTIONAL_STRING_KEYS
        if k != "purchased_from" and OPTIONAL_FACT_PHRASES.get(k)
    ]
    seen = set()
    candidates = []
    for k in case_prefer:
        if k in seen:
            continue
        if k in OPTIONAL_PERSON_KEYS and k in person_keys_avail and entry.get(k) is None:
            candidates.append(("person", k))
            seen.add(k)
        elif k in OPTIONAL_STRING_KEYS and k in string_keys_avail and entry.get(k) is None:
            if k == "purchased_from" and entry.get("purchased_from"):
                continue
            candidates.append(("string", k))
            seen.add(k)
    for k in person_keys_avail:
        if k not in seen and entry.get(k) is None:
            candidates.append(("person", k))
            seen.add(k)
    for k in string_keys_avail:
        if k not in seen and entry.get(k) is None:
            if k == "purchased_from" and entry.get("purchased_from"):
                continue
            candidates.append(("string", k))
            seen.add(k)
    rng.shuffle(candidates)
    return candidates


def _persona_roles_and_relations(persona: Dict[str, Any]) -> Tuple[Dict[str, str], List[Tuple[str, str, str]]]:
    """Return (person_id -> role, list of (from_id, to_id, relation_type))."""
    members = persona.get("members", [])
    pid_to_role: Dict[str, str] = {m["person_id"]: m.get("role", "") for m in members if m.get("person_id")}
    relations: List[Tuple[str, str, str]] = []
    for r in persona.get("relations", []) or []:
        if isinstance(r, dict) and r.get("from") and r.get("to") and r.get("type"):
            relations.append((r["from"], r["to"], r["type"]))
    return pid_to_role, relations


def _plausible_gift_giver(owner_id: str, relations: List[Tuple[str, str, str]], person_ids: List[str], rng: random.Random) -> Optional[str]:
    """If relations exist, prefer gift_from = someone in a giver-like relation to owner (e.g. parent_of, spouse). Else random."""
    if not relations or not person_ids or owner_id not in person_ids:
        return None
    candidates = []
    for from_id, to_id, rel_type in relations:
        if to_id != owner_id:
            continue
        if from_id in person_ids and from_id != owner_id:
            if rel_type in ("parent_of", "grandparent_of", "uncle_of", "aunt_of", "spouse_of", "guardian_of"):
                candidates.append(from_id)
    if candidates:
        return rng.choice(candidates)
    return None


def _role_weighted_choice(person_ids: List[str], pid_to_role: Dict[str, str], prefer_roles: List[str], rng: random.Random) -> str:
    """Pick one person; prefer those with role in prefer_roles if any."""
    preferred = [p for p in person_ids if pid_to_role.get(p) in prefer_roles]
    pool = preferred if preferred else person_ids
    return rng.choice(pool)


def generate_template_lifecycle(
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

    pid_to_role, relations = _persona_roles_and_relations(persona)
    parent_like_roles = {"father", "mother", "single_parent", "grandfather", "grandmother", "guardian"}
    child_like_roles = {"son", "daughter", "child"}

    events = []
    for i, obj in enumerate(objects):
        case = rng.choice(TEMPLATE_CASES)
        n_min, n_max = case["n_extra"]
        n_extra = rng.randint(n_min, n_max)
        prefer = case["prefer"]

        oid = obj["object_id"]
        cat_lower = (obj.get("category") or (oid.split("_")[0] if "_" in oid else oid)).lower()
        fact_id = f"{scene_id}_obj_{i}"
        owner = _role_weighted_choice(person_ids, pid_to_role, list(parent_like_roles | child_like_roles) or list(pid_to_role.values()), rng)
        purchased_at = rng.choice(PURCHASED_AT_PHRASES)
        use_gift = rng.random() < case["gift_prob"] and len(person_ids) >= 2
        if use_gift:
            gift_from = _plausible_gift_giver(owner, relations, person_ids, rng)
            if gift_from is None:
                gift_from = rng.choice([p for p in person_ids if p != owner])
        else:
            gift_from = None
        purchased_from = (
            rng.choice(PURCHASED_FROM_PHRASES)
            if not use_gift and rng.random() < case["purchased_from_prob"]
            else None
        )
        entry = {
            "object_id": oid,
            "desc": (obj.get("lang_desc") or "").strip(),
            "fact_id": fact_id,
            "owner": owner,
            "purchased_at": purchased_at,
            "purchased_from": purchased_from,
            "gift_from": gift_from,
        }
        candidates = _optional_candidates_for_object(entry, prefer, rng)
        added = 0
        for typ, k in candidates:
            if added >= n_extra:
                break
            if typ == "person":
                if k in ("placed_by", "chosen_by"):
                    entry[k] = _role_weighted_choice(person_ids, pid_to_role, list(parent_like_roles), rng)
                elif k == "who_uses_most":
                    entry[k] = _role_weighted_choice(person_ids, pid_to_role, list(child_like_roles) or list(pid_to_role.values()), rng)
                elif k == "moved_in_with":
                    entry[k] = rng.choice(person_ids)
                else:
                    entry[k] = rng.choice(person_ids)
                added += 1
            else:
                if k == "memory_note":
                    exclude_old = bool(entry.get("purchased_from") and entry.get("purchased_at") in RECENT_PURCHASED_AT)
                    pool = _memory_note_pool_from_desc(
                        obj.get("lang_desc") or "",
                        obj.get("category") or (oid.split("_")[0] if "_" in oid else oid),
                        exclude_old_or_gift=exclude_old,
                    )
                    if pool:
                        entry[k] = rng.choice(pool)
                        added += 1
                elif k == "preferred_use":
                    pool = CATEGORY_ALLOWED_PREFERRED_USE.get(cat_lower) or OPTIONAL_FACT_PHRASES[k]
                    pool = [p for p in pool if p in OPTIONAL_FACT_PHRASES[k]]
                    if pool:
                        entry[k] = rng.choice(pool)
                        added += 1
                elif k == "used_for":
                    pool = CATEGORY_ALLOWED_USED_FOR.get(cat_lower) or OPTIONAL_FACT_PHRASES[k]
                    pool = [p for p in pool if p in OPTIONAL_FACT_PHRASES[k]]
                    if pool:
                        entry[k] = rng.choice(pool)
                        added += 1
                else:
                    entry[k] = rng.choice(OPTIONAL_FACT_PHRASES[k])
                    added += 1
        # memory_note is required: always set if not already set.
        if not entry.get("memory_note"):
            exclude_old = bool(entry.get("purchased_from") and entry.get("purchased_at") in RECENT_PURCHASED_AT)
            pool = _memory_note_pool_from_desc(
                obj.get("lang_desc") or "",
                obj.get("category") or (oid.split("_")[0] if "_" in oid else oid),
                exclude_old_or_gift=exclude_old,
            )
            if pool:
                entry["memory_note"] = rng.choice(pool)
            else:
                entry["memory_note"] = rng.choice(MEMORY_NOTE_BASE) if MEMORY_NOTE_BASE else "we've had this for a while"
        # Consistency: avoid any field contradicting another.
        mn = (entry.get("memory_note") or "").lower()
        if any(m in mn for m in MEMORY_NOTE_IMPLIES_OLD_OR_GIFT):
            entry.pop("purchased_from", None)
            entry["purchased_at"] = rng.choice(PURCHASED_AT_OLD)
        if entry.get("gift_from"):
            entry.pop("purchased_from", None)
        if entry.get("gift_from") == entry.get("owner") and len(person_ids) >= 2:
            entry["gift_from"] = rng.choice([p for p in person_ids if p != entry["owner"]])
        events.append(_normalize_lifecycle_entry(entry))
    return events


def _sanitize_relate_list(val: Any, oid_set: set) -> List[Dict[str, Any]]:
    """Keep only dict items; drop target_object_id not in this scene's object list."""
    if val is None or not isinstance(val, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in val:
        if not isinstance(item, dict):
            continue
        tid = item.get("target_object_id")
        if tid is not None and tid not in oid_set:
            tid = None
        rtype = item.get("relation_type")
        if not isinstance(rtype, str) or not rtype.strip():
            rtype = "related_to"
        out.append({
            "relation_type": rtype.strip(),
            "target_object_id": tid,
            "episode_anchor": item.get("episode_anchor") if isinstance(item.get("episode_anchor"), str) else None,
            "note": item.get("note") if isinstance(item.get("note"), str) else None,
        })
    return out


def llm_generate_lifecycle(
    scene_id: str,
    objects: List[Dict[str, Any]],
    persona: Dict[str, Any],
    model: str,
    seed: int,
) -> Optional[List[Dict[str, Any]]]:
    try:
        from openai import OpenAI
    except Exception:
        return None
    try:
        from openai_key_loader import get_openai_api_key
    except ImportError:
        import os
        get_openai_api_key = lambda: os.environ.get("OPENAI_API_KEY", "").strip() or None

    api_key = get_openai_api_key()
    if not api_key:
        return None
    client = OpenAI(api_key=api_key)

    members = persona.get("members", [])
    # Include full LLM persona (age, speech_style, personality) so object history aligns with persona.
    household_members_with_traits = []
    for m in members:
        entry = {"person_id": m.get("person_id", ""), "name": m.get("name", ""), "role": m.get("role", "")}
        if m.get("age"):
            entry["age"] = m["age"]
        if m.get("speech_style"):
            entry["speech_style"] = m["speech_style"]
        if m.get("personality"):
            entry["personality"] = m["personality"]
        household_members_with_traits.append(entry)
    person_list = [f"{m.get('person_id','')} ({m.get('name','')}, role={m.get('role','')})" for m in members]
    relations_raw = persona.get("relations", []) or []
    relations_list = [{"from": r["from"], "to": r["to"], "type": r["type"]} for r in relations_raw if isinstance(r, dict) and r.get("from") and r.get("to") and r.get("type")]

    # Cap objects sent to LLM; if filtered scene still has more than max_objs, skip LLM (template fills full list in main).
    max_objs = 120
    if len(objects) > max_objs:
        return None
    batch = objects
    allowed_oids = [o["object_id"] for o in batch]
    objects_summary = [
        {"object_id": o["object_id"], "category": o["category"], "lang_desc": (o.get("lang_desc") or "")[:]}
        for o in batch
    ]

    locate_from_desc_help = (
        "Each object includes lang_desc from GOAT (often spatial: room region, relative position, nearby objects). "
        "Extract what is explicitly supported by that text—do not invent layout. "
        "Fill optional locate fields when desc supports them: "
        "room_hint (short snake_case or phrase, e.g. living_room, kitchen, bedroom, bathroom, hallway—only if desc implies a room/area), "
        "placement_note (one short English phrase paraphrasing where it sits, e.g. 'mounted above the fireplace', 'to the right of the bed'), "
        "near_object_id (another object's object_id from this scene's list ONLY when desc names a co-occurring object type you can map to one id—else null). "
        "relate: JSON array of 0–3 items; each item has relation_type (e.g. left_of, right_of, above, below, next_to, near, same_wall_as), "
        "target_object_id (must be in allowed_object_ids or null), episode_anchor (optional short phrase tying to household time/story), note (optional clarifying phrase). "
        "If desc mentions no spatial relation to another listed object, use relate: [] and null near_object_id. "
        "memory_note should stay consistent with placement_note / relate (no contradiction)."
    )

    optional_fact_help = (
        "You may add variety by including optional state-static fields per object (use only when natural): "
        "purchased_from (string), gift_from (person_id), placed_by (person_id), who_uses_most (person_id), "
        "chosen_by (person_id), moved_in_with (person_id), preferred_use (string), used_for (string), style_note (string). "
        "Do NOT use any state-changing events (no spill, move, break, clean, open/close)."
    )
    memory_note_required_help = (
        "memory_note is REQUIRED for every object (never null). Write a concrete, specific sentence for each object: "
        "reference the object's desc (e.g. 'the cooker we use every day in the kitchen', 'the chair by the window we read in'), "
        "or its origin (e.g. 'we got this when we renovated', 'from our trip to Japan'), or who uses it (e.g. 'the one the kids use for homework'). "
        "Each memory_note must be different and object-specific—no generic copy-paste. One short sentence per object."
    )
    role_relation_help = (
        "Use members' roles and relations when assigning person fields: e.g. gift_from is often from parent/grandparent to child, or between spouses; "
        "placed_by/chosen_by often the head of household or parent roles; who_uses_most can match role (e.g. child for kids' items, parent for shared furniture); "
        "moved_in_with the person who brought it when they moved (align with role/relation if plausible)."
    )
    persona_traits_help = (
        "Reflect each member's age, personality, and speech_style when assigning object history: "
        "e.g. thoughtful/patient members may be gift_from for heirlooms or memory_note items; "
        "practical/serious members may be placed_by or chosen_by for furniture; "
        "energetic/cheerful members may be who_uses_most for hobby or kids' items; "
        "elderly members may own or gift traditional items; roommates may own or share items consistent with age/personality. "
        "Keep owner, gift_from, placed_by, who_uses_most, chosen_by, moved_in_with consistent with the given persona traits."
    )
    consistency_rule = (
        "Ensure every field in each entry is mutually consistent (no logical contradiction between any fields): "
        "e.g. gift_from must not equal owner; do not mix purchased_from with inherited/gift memory_note; "
        "purchased_at must align with memory_note and purchased_from; person fields and preferred_use/used_for must be coherent. "
        "preferred_use and used_for must match the object's typical purpose (e.g. bed → sleep/relaxation/bedroom, not dining; table/desk → dining or work; vase/painting → display or decoration; do not assign uses that don't fit the object category)."
    )
    prompt = {
        "task": "Assign state-static lifecycle facts to each object. Required: owner (person_id), purchased_at (relative time), memory_note (string, one concrete sentence per object—never null). Optionally add: purchased_from, gift_from, placed_by, who_uses_most, chosen_by, moved_in_with, preferred_use, used_for, style_note. For each object, generate plausible, object-specific characteristics using the object's category and desc (lang_desc). preferred_use and used_for must fit the object's normal use. "
        + memory_note_required_help
        + " Consider roles and relations: "
        + role_relation_help
        + " Also reflect each household member's persona (age, personality, speech_style from household_persona): "
        + persona_traits_help
        + " "
        + consistency_rule
        + " "
        + optional_fact_help
        + " "
        + locate_from_desc_help,
        "scene_id": scene_id,
        "household_members": person_list,
        "household_persona": household_members_with_traits,
        "household_relations": relations_list,
        "objects": objects_summary,
        "allowed_object_ids": allowed_oids,
        "output_schema": (
            "Fixed keys per entry (same keys for every object; null or [] when not applicable): "
            "object_id, desc, fact_id, owner, purchased_at, purchased_from, gift_from, placed_by, who_uses_most, chosen_by, moved_in_with, "
            "preferred_use, used_for, memory_note (REQUIRED string, never null), style_note, "
            "room_hint, placement_note, near_object_id, relate (array of {relation_type, target_object_id, episode_anchor, note}). "
            "desc must be copied exactly from input lang_desc for that object_id. "
            "near_object_id and relate[].target_object_id must be null or one of allowed_object_ids. "
            "fact_id = scene_id + '_obj_' + zero-based index in output array order. Person fields = person_id from household_persona."
        ),
        # "allowed_purchased_at": PURCHASED_AT_PHRASES,
        # "optional_string_examples": {k: v[:3] for k, v in OPTIONAL_FACT_PHRASES.items() if v},
        "notes": "Output a single JSON array only. No markdown. One entry per input object (same count and order as objects list). Every entry must contain exactly the same keys. Required: owner, purchased_at, memory_note. Use lang_desc to fill room_hint, placement_note, near_object_id, relate only when grounded in that text. near_object_id / relate[].target_object_id must be in allowed_object_ids or null.",
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": (
                    "You output a valid JSON array of object lifecycle entries. Fixed keys per entry: object_id, desc, fact_id, owner, "
                    "purchased_at, purchased_from, gift_from, placed_by, who_uses_most, chosen_by, moved_in_with, preferred_use, used_for, "
                    "memory_note, style_note, room_hint, placement_note, near_object_id, relate. "
                    "Required (never null): owner, purchased_at, memory_note. relate must be an array (use [] if none). "
                    "Copy desc from the input lang_desc for that object_id. "
                    "Infer room_hint, placement_note, near_object_id, and relate ONLY from lang_desc; do not invent spatial facts. "
                    "near_object_id and relate[].target_object_id must be null or from the provided allowed_object_ids list. "
                    "No state-changing events. Person fields must be person_id from household_persona."
                )},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=0.4,
            max_tokens=4000,
            seed=seed,
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            tt = getattr(usage, "total_tokens", 0) or (pt + ct)
            print(f"[LLM tokens] scene={scene_id} prompt_tokens={pt} completion_tokens={ct} total_tokens={tt}")
            if model in OPENAI_PRICE_PER_1M:
                p = OPENAI_PRICE_PER_1M[model]
                cost_usd = (pt / 1e6) * p["input"] + (ct / 1e6) * p["output"]
                print(f"[LLM cost] scene={scene_id} model={model} estimated=${cost_usd:.4f} USD")
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            return None
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return None
        events = json.loads(text[start : end + 1])
        if not isinstance(events, list):
            return None
        oid_set = {o["object_id"] for o in batch}
        oid_to_desc = {o["object_id"]: (o.get("lang_desc") or "").strip() for o in batch}
        person_ids_set = {m["person_id"] for m in members if m.get("person_id")}
        first_person = next(iter(person_ids_set), None) if person_ids_set else None
        out = []
        for i, e in enumerate(events):
            if not isinstance(e, dict):
                continue
            oid = e.get("object_id")
            if oid not in oid_set:
                continue
            owner = e.get("owner")
            if not owner or (person_ids_set and owner not in person_ids_set):
                owner = first_person
            purchased_at = e.get("purchased_at")
            if not purchased_at:
                purchased_at = DEFAULT_PURCHASED_AT
            memory_note = (e.get("memory_note") or "").strip()
            if not memory_note:
                memory_note = "we've had this for a while"
            row = {
                "object_id": oid,
                "desc": oid_to_desc.get(oid, ""),
                "fact_id": e.get("fact_id", f"{scene_id}_obj_{i}"),
                "owner": owner,
                "purchased_at": purchased_at,
                "memory_note": memory_note,
            }
            for key in {"purchased_from", "gift_from"} | ALLOWED_EXTRA_KEYS:
                if key in e and e[key] is not None:
                    row[key] = e[key]
            nh = e.get("room_hint")
            row["room_hint"] = nh.strip() if isinstance(nh, str) and nh.strip() else None
            pn = e.get("placement_note")
            row["placement_note"] = pn.strip() if isinstance(pn, str) and pn.strip() else None
            no = e.get("near_object_id")
            row["near_object_id"] = no if isinstance(no, str) and no in oid_set else None
            row["relate"] = _sanitize_relate_list(e.get("relate"), oid_set)
            out.append(_normalize_lifecycle_entry(row))
        if len(out) != len(batch):
            return None
        return out
    except Exception:
        return None


def validate_events(events: List[Dict], objects: List[Dict], person_ids: set) -> Tuple[bool, str]:
    if len(events) != len(objects):
        return False, "event count mismatch"
    oid_set = {o["object_id"] for o in objects}
    for e in events:
        if e.get("object_id") not in oid_set:
            return False, "unknown object_id"
        if not e.get("owner") or e["owner"] not in person_ids:
            return False, "invalid or missing owner"
        if not e.get("purchased_at"):
            return False, "missing purchased_at"
        for pk in OPTIONAL_PERSON_KEYS:
            if e.get(pk) is not None and e[pk] not in person_ids:
                return False, f"invalid person in {pk}"
        no = e.get("near_object_id")
        if no is not None and no not in oid_set:
            return False, "invalid near_object_id"
        rel = e.get("relate")
        if rel is not None:
            if not isinstance(rel, list):
                return False, "relate must be a list"
            for item in rel:
                if not isinstance(item, dict):
                    return False, "relate items must be objects"
                tid = item.get("target_object_id")
                if tid is not None and tid not in oid_set:
                    return False, "invalid relate.target_object_id"
    return True, "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate object lifecycle events per scene")
    parser.add_argument("--goat_root", type=str, default=str(GOAT_V1), help="GOAT v1 root")
    parser.add_argument("--goat_splits", type=str, default="val_seen,val_unseen,train", help="Comma-separated splits to scan for objects")
    parser.add_argument("--profiles_dir", type=str, default="./scene_memory_profiles", help="Directory with <scene_id>/household_persona.json")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default: same as profiles_dir)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_scenes", type=int, default=0, help="Limit scenes (0 = all)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--use_llm", action="store_true")
    parser.add_argument("--llm_model", type=str, default="gpt-4o")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    goat_root = Path(args.goat_root).resolve()
    profiles_dir = Path(args.profiles_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else profiles_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.goat_splits.split(",") if s.strip()]
    scene_to_objects = get_goat_objects_by_scene(goat_root, splits)
    scene_ids = sorted(scene_to_objects.keys())
    if args.max_scenes > 0:
        scene_ids = scene_ids[: args.max_scenes]

    if not scene_ids:
        print("No scenes with GOAT objects found.", file=sys.stderr)
        sys.exit(1)

    index = []
    created = 0
    skipped = 0
    for scene_id in tqdm(scene_ids, desc="object_lifecycle_events", unit="scene"):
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

        person_ids = {m["person_id"] for m in persona.get("members", []) if m.get("person_id")}
        if not person_ids:
            person_ids = {f"{scene_id}_p0"}

        scene_out = out_dir / scene_id
        scene_out.mkdir(parents=True, exist_ok=True)
        out_path = scene_out / "object_lifecycle_events.json"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            index.append({"scene_id": scene_id, "path": str(out_path), "status": "existing"})
            continue

        events = None
        if args.use_llm:
            events = llm_generate_lifecycle(
                scene_id=scene_id,
                objects=objects,
                persona=persona,
                model=args.llm_model,
                seed=stable_scene_seed(scene_id, args.seed) % (2**31 - 1),
            )

        if events is None:
            events = generate_template_lifecycle(scene_id, objects, persona, args.seed)

        valid, reason = validate_events(events, objects, person_ids)
        if not valid:
            events = generate_template_lifecycle(scene_id, objects, persona, args.seed)
            valid, reason = validate_events(events, objects, person_ids)
        if not valid:
            skipped += 1
            index.append({"scene_id": scene_id, "status": f"invalid_{reason}"})
            continue

        _ensure_required_lifecycle_fields(events, person_ids)
        events_v2 = finalize_lifecycle_events_v2_from_flat(events)
        payload = {
            "schema_version": LIFECYCLE_SCHEMA_VERSION,
            "scene_id": scene_id,
            "objects_count": len(objects),
            "events": events_v2,
            "generation": {
                "source": "llm" if args.use_llm else "template",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "object_filter": "usable_lang_desc_only",
                "min_lang_desc_len": MIN_LANG_DESC_LEN,
                "lifecycle_row_schema": "v2_nested",
            },
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        created += 1
        index.append({"scene_id": scene_id, "path": str(out_path), "status": "created"})

    index_path = out_dir / "object_lifecycle_events_index.json"
    index_path.write_text(json.dumps({
        "goat_root": str(goat_root),
        "profiles_dir": str(profiles_dir),
        "created": created,
        "skipped": skipped,
        "count": len(index),
        "items": index,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. created={created}, skipped={skipped}, total={len(index)}")
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
