#!/usr/bin/env python3
"""
Generate household members per HM3D scene.

This script scans GOAT-Bench content files to discover scene ids, then creates
one household persona profile per scene:
  <out_dir>/<scene_id>/household_persona.json

Generation mode:
- Default: deterministic template-based generator (no external dependency)
- Optional: LLM-based generator with strict JSON contract and local validation
            (fallbacks to template mode when LLM is unavailable/invalid)

Usage:
  python generate_household_persona.py --out_dir ./memory_scene_profiles
  python generate_household_persona.py --goat_splits val_seen,val_unseen --use_llm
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


GOAT_V1 = Path("/path/to/workspace/goat-bench/data/datasets/goat_bench/v1")

# OpenAI price per 1M tokens (USD): input, cached_input, output. Used for cost estimate.
OPENAI_PRICE_PER_1M: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "gpt-4.1": {"input": 2.00, "cached_input": 0.50, "output": 8.00},
}

VALID_REL_TYPES = {
    "parent_of",
    "child_of",
    "spouse_of",
    "sibling_of",
    "grandparent_of",
    "grandchild_of",
    "uncle_of",
    "aunt_of",
    "nephew_of",
    "niece_of",
    "cousin_of",
    "step_parent_of",
    "step_child_of",
    "roommate_of",
}
ROLE_LIST = [
    "father",
    "mother",
    "step_father",
    "step_mother",
    "grandfather",
    "grandmother",
    "uncle",
    "aunt",
    "son",
    "daughter",
    "child",
    "brother",
    "sister",
    "cousin",
    "nephew",
    "niece",
    "roommate",
]

FIRST_NAMES = [
    "Alice", "Bob", "Chloe", "Paul", "Mina", "Jisoo", "Noah", "Emma",
    "Ethan", "Luna", "Sora", "Leo", "Iris", "Ava", "Mason", "Nora",
    "Liam", "Olivia", "Jackson", "Sophia", "Lucas", "Amelia", "Elijah", "Harper",
    "James", "Charlotte", "Benjamin", "Evelyn", "Henry", "Abigail", "Sebastian", "Ella",
    "Daniel", "Scarlett", "Michael", "Aria", "Owen", "Grace", "Samuel", "Zoey",
    "Hana", "Yuna", "Jiho", "Minho", "Seojun", "Yejin", "Daehyun", "Sujin",
    "Kenji", "Yuki", "Satoshi", "Aiko", "Ren", "Mei", "Riku", "Nana",
    "Mateo", "Santiago", "Valentina", "Camila", "Isabella", "Diego", "Emilia", "Julian",
]

# Per-member traits (speaking style, age, personality)
SPEECH_STYLES = [
    "formal", "casual", "warm and gentle", "brief and direct", "polite",
    "friendly", "reserved", "warm", "blunt", "soft-spoken", "expressive",
]
AGE_PHRASES = [
    "20s", "30s", "40s", "50s", "60s", "70s", "elderly", "teen", "child",
    "mid-20s", "late 30s", "early 40s", "late 50s",
]
# Role-appropriate age ranges (role → list of plausible age phrases)
ROLE_AGE_PHRASES: Dict[str, List[str]] = {
    "grandfather": ["60s", "70s", "elderly"],
    "grandmother": ["60s", "70s", "elderly"],
    "father": ["30s", "40s", "50s", "late 30s", "early 40s", "late 50s"],
    "mother": ["30s", "40s", "50s", "late 30s", "early 40s", "late 50s"],
    "step_father": ["30s", "40s", "50s", "late 30s", "early 40s"],
    "step_mother": ["30s", "40s", "50s", "late 30s", "early 40s"],
    "uncle": ["30s", "40s", "50s"],
    "aunt": ["30s", "40s", "50s"],
    "son": ["child", "teen", "20s", "mid-20s"],
    "daughter": ["child", "teen", "20s", "mid-20s"],
    "child": ["child", "teen"],
    "brother": ["teen", "20s", "mid-20s"],
    "sister": ["teen", "20s", "mid-20s"],
    "cousin": ["teen", "20s", "mid-20s", "child"],
    "nephew": ["child", "teen", "20s"],
    "niece": ["child", "teen", "20s"],
    "roommate": ["20s", "30s", "mid-20s"],
}
PERSONALITY_PHRASES = [
    "cheerful", "calm", "meticulous", "outgoing", "reserved", "easygoing",
    "thoughtful", "practical", "quiet", "energetic", "patient", "curious",
    "cautious", "warm", "independent", "supportive", "humorous", "serious",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate household personas for HM3D scenes")
    parser.add_argument("--goat_root", type=str, default=str(GOAT_V1), help="GOAT v1 root")
    parser.add_argument(
        "--goat_splits",
        type=str,
        default="train,val_seen,val_unseen,val_seen_synonyms",
        help="Comma-separated GOAT splits to scan",
    )
    parser.add_argument("--out_dir", type=str, default="./memory_scene_profiles", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Global seed")
    parser.add_argument("--min_members", type=int, default=3, help="Minimum household size")
    parser.add_argument("--max_members", type=int, default=6, help="Maximum household size")
    parser.add_argument("--max_scenes", type=int, default=0, help="Limit scenes (0 = all)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing household_persona.json")
    parser.add_argument("--use_llm", action="store_true", help="Use LLM to generate persona JSON")
    parser.add_argument("--llm_model", type=str, default="gpt-4o", help="OpenAI model name")
    return parser.parse_args()


def stable_scene_seed(scene_id: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{scene_id}:{base_seed}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def load_scene_ids(goat_root: Path, splits: List[str]) -> List[str]:
    scene_ids = set()
    for split in splits:
        content_dir = goat_root / split / "content"
        if not content_dir.exists():
            continue
        for gz_path in sorted(content_dir.glob("*.json.gz")):
            scene_id = gz_path.stem.replace(".json", "")
            if scene_id:
                scene_ids.add(scene_id)
    return sorted(scene_ids)


def _sample_unique_names(rng: random.Random, n: int) -> List[str]:
    pool = list(FIRST_NAMES)
    if n <= len(pool):
        rng.shuffle(pool)
        return pool[:n]
    names = []
    for i in range(n):
        base = pool[i % len(pool)]
        suffix = (i // len(pool)) + 1
        names.append(base if suffix == 1 else f"{base}_{suffix}")
    rng.shuffle(names)
    return names


def _build_relations_from_roles(members: List[Dict[str, str]]) -> List[Dict[str, str]]:
    relations: List[Dict[str, str]] = []
    id_by_role: Dict[str, List[str]] = {}
    for m in members:
        id_by_role.setdefault(m["role"], []).append(m["person_id"])

    parent_ids = id_by_role.get("father", []) + id_by_role.get("mother", []) + id_by_role.get("single_parent", [])
    child_ids = id_by_role.get("son", []) + id_by_role.get("daughter", []) + id_by_role.get("child", [])

    # Parent-child bidirectional edges.
    for p in parent_ids:
        for c in child_ids:
            relations.append({"from": p, "to": c, "type": "parent_of"})
            relations.append({"from": c, "to": p, "type": "child_of"})

    # Spouse between father and mother if both exist.
    if id_by_role.get("father") and id_by_role.get("mother"):
        f = id_by_role["father"][0]
        m = id_by_role["mother"][0]
        relations.append({"from": f, "to": m, "type": "spouse_of"})
        relations.append({"from": m, "to": f, "type": "spouse_of"})

    # Sibling relation among children.
    for i in range(len(child_ids)):
        for j in range(i + 1, len(child_ids)):
            a, b = child_ids[i], child_ids[j]
            relations.append({"from": a, "to": b, "type": "sibling_of"})
            relations.append({"from": b, "to": a, "type": "sibling_of"})

    return relations


def generate_template_household(scene_id: str, min_members: int, max_members: int, base_seed: int) -> Dict[str, Any]:
    rng = random.Random(stable_scene_seed(scene_id, base_seed))
    size = rng.randint(min_members, max_members)
    roles = rng.choices(ROLE_LIST, k=size)

    names = _sample_unique_names(rng, size)
    members = []
    for i in range(size):
        role = roles[i]
        age_pool = ROLE_AGE_PHRASES.get(role, AGE_PHRASES)
        members.append(
            {
                "person_id": f"{scene_id}_p{i}",
                "name": names[i],
                "role": role,
                "speech_style": rng.choice(SPEECH_STYLES),
                "age": rng.choice(age_pool),
                "personality": rng.choice(PERSONALITY_PHRASES),
            }
        )

    relations = _build_relations_from_roles(members)
    now = datetime.now(timezone.utc).isoformat()
    return {
        "scene_id": scene_id,
        "household_id": f"{scene_id}_household",
        "members": members,
        "relations": relations,
        "generation": {
            "source": "template",
            "created_at": now,
        },
    }


def llm_generate_household(
    scene_id: str,
    min_members: int,
    max_members: int,
    model: str,
    seed: int,
) -> Optional[Dict[str, Any]]:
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
    num_members = random.randint(min_members, max_members)
    client = OpenAI(api_key=api_key)
    prompt = {
        "task": "Create a fictional but realistic household profile for one HM3D scene. For each member, include speech_style, age, and personality.",
        "constraints": {
            "scene_id": scene_id,
            "num_members": num_members,
            "member_fields": ["person_id", "name", "role", "speech_style", "age", "personality"],
            "name": "must be a unique and memorable name(e.g Alice, Bob, Chloe, Paul, Mina, Jisoo, Noah, Emma, Ethan, Luna, Sora, Leo, Iris, Ava, Mason, Nora, Liam, Olivia, Jackson, Sophia, Lucas, Amelia, Elijah, Harper, James, Charlotte, Benjamin, Evelyn, Henry, Abigail, Sebastian, Ella, Daniel, Scarlett, Michael, Aria, Owen, Grace, Samuel, Zoey, Hana, Yuna, Jiho, Minho, Seojun, Yejin, Daehyun, Sujin, Kenji, Yuki, Satoshi, Aiko, Ren, Mei, Riku, Nana, Mateo, Santiago, Valentina, Camila, Isabella, Diego, Emilia, Julian)",
            "role": "must be a valid role(e.g grandfather, grandmother, father, mother, step_father, step_mother, uncle, aunt, son, daughter, child, brother, sister, cousin, nephew, niece, roommate)",
            "speech_style": "how they tend to speak usually",
            "age": "must fit the role: grandparent→60s/70s/elderly; parent/step_parent/uncle/aunt→30s-50s; son/daughter/child/nephew/niece→child/teen/20s; brother/sister/cousin→teen/20s; roommate→20s/30s",
            "personality": "description of their personality",
            "relation_fields": ["from", "to", "type"],
            "allowed_relation_types": sorted(VALID_REL_TYPES),
            "forbidden": [
                "state-changing events",
                "object history",
                "any field outside required schema",
            ],
            "person_id_format": f"{scene_id}_p<index>",
        },
        "output_schema": {
            "scene_id": scene_id,
            "household_id": f"{scene_id}_household",
            "members": [
                {
                    "person_id": "string",
                    "name": "string",
                    "role": "string",
                    "speech_style": "string",
                    "age": "string",
                    "personality": "string",
                }
            ],
            "relations": [{"from": "person_id", "to": "person_id", "type": "relation_type"}],
        },
        "notes": "Output JSON only. No markdown. Keep it concise and internally consistent. Every member must have speech_style, age, and personality.",
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You produce strictly valid JSON that follows requested schema. Each member must have: person_id, name, role, speech_style, age, personality. Age must match role: grandparent→60s/70s/elderly; parent/uncle/aunt→30s-50s; son/daughter/child/nephew/niece→child/teen/20s; sibling/cousin→teen/20s; roommate→20s/30s. Keep traits short and consistent with role.",
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=0.7,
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
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        payload = json.loads(text[start : end + 1])
        payload["scene_id"] = scene_id
        payload["household_id"] = f"{scene_id}_household"
        # Ensure every member has speech_style, age, personality (fill defaults if LLM omitted)
        for m in payload.get("members") or []:
            if not m.get("speech_style") or not isinstance(m["speech_style"], str):
                m["speech_style"] = "casual"
            if not m.get("age") or not isinstance(m["age"], str):
                m["age"] = "30s"
            if not m.get("personality") or not isinstance(m["personality"], str):
                m["personality"] = "friendly"
        payload.setdefault("generation", {})
        payload["generation"]["source"] = "llm"
        payload["generation"]["model"] = model
        payload["generation"]["created_at"] = datetime.now(timezone.utc).isoformat()
        return payload
    except Exception:
        return None


def validate_household_profile(profile: Dict[str, Any], scene_id: str, min_members: int, max_members: int) -> Tuple[bool, str]:
    if not isinstance(profile, dict):
        return False, "profile is not a dict"
    if profile.get("scene_id") != scene_id:
        return False, "scene_id mismatch"

    members = profile.get("members")
    relations = profile.get("relations")
    if not isinstance(members, list) or not members:
        return False, "members missing"
    if not isinstance(relations, list):
        return False, "relations missing"
    if not (min_members <= len(members) <= max_members):
        return False, f"members out of range ({len(members)})"

    person_ids = set()
    optional_trait_keys = ("speech_style", "age", "personality")
    for m in members:
        if not isinstance(m, dict):
            return False, "member item invalid"
        pid = m.get("person_id")
        name = m.get("name")
        role = m.get("role")
        if not pid or not isinstance(pid, str):
            return False, "member person_id missing"
        if pid in person_ids:
            return False, "duplicate person_id"
        if not name or not isinstance(name, str):
            return False, "member name missing"
        if not role or not isinstance(role, str):
            return False, "member role missing"
        for key in optional_trait_keys:
            if key in m and m[key] is not None and not isinstance(m[key], str):
                return False, f"member {key} must be string if present"
        person_ids.add(pid)

    for rel in relations:
        if not isinstance(rel, dict):
            return False, "relation item invalid"
        src = rel.get("from")
        dst = rel.get("to")
        typ = rel.get("type")
        if src not in person_ids or dst not in person_ids:
            return False, "relation references unknown person"
        if src == dst:
            return False, "self relation is not allowed"
        if typ not in VALID_REL_TYPES:
            return False, f"invalid relation type: {typ}"
    return True, "ok"


def main() -> None:
    args = parse_args()
    goat_root = Path(args.goat_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.goat_splits.split(",") if s.strip()]
    scene_ids = load_scene_ids(goat_root, splits)
    if args.max_scenes > 0:
        scene_ids = scene_ids[: args.max_scenes]

    if not scene_ids:
        print(f"No scenes found under {goat_root} for splits={splits}", file=sys.stderr)
        sys.exit(1)

    total = len(scene_ids)
    print(f"Processing {total} scenes...")
    index = []
    created = 0
    skipped = 0
    for idx, scene_id in enumerate(scene_ids, start=1):
        scene_dir = out_dir / scene_id
        scene_dir.mkdir(parents=True, exist_ok=True)
        out_path = scene_dir / "household_persona.json"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            index.append({"scene_id": scene_id, "path": str(out_path), "status": "existing"})
            print(f"  [{idx}/{total}] {scene_id} skipped (existing)")
            continue

        print(f"  [{idx}/{total}] {scene_id} generating...", flush=True)
        profile = None
        if args.use_llm:
            profile = llm_generate_household(
                scene_id=scene_id,
                min_members=args.min_members,
                max_members=args.max_members,
                model=args.llm_model,
                seed=stable_scene_seed(scene_id, args.seed) % (2**31 - 1),
            )

        if profile is None:
            profile = generate_template_household(
                scene_id=scene_id,
                min_members=args.min_members,
                max_members=args.max_members,
                base_seed=args.seed,
            )

        valid, reason = validate_household_profile(
            profile,
            scene_id=scene_id,
            min_members=args.min_members,
            max_members=args.max_members,
        )
        if not valid:
            # Hard fallback to deterministic template.
            profile = generate_template_household(
                scene_id=scene_id,
                min_members=args.min_members,
                max_members=args.max_members,
                base_seed=args.seed,
            )
            valid, reason = validate_household_profile(
                profile,
                scene_id=scene_id,
                min_members=args.min_members,
                max_members=args.max_members,
            )
            if not valid:
                print(f"  [{idx}/{total}] {scene_id} skipped (invalid: {reason})", file=sys.stderr)
                skipped += 1
                index.append({"scene_id": scene_id, "path": str(out_path), "status": "invalid"})
                continue

        out_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        created += 1
        index.append({"scene_id": scene_id, "path": str(out_path), "status": "created"})
        print(f"  [{idx}/{total}] {scene_id} created")

    index_path = out_dir / "household_persona_index.json"
    index_payload = {
        "goat_root": str(goat_root),
        "splits": splits,
        "created": created,
        "skipped": skipped,
        "count": len(index),
        "items": index,
    }
    index_path.write_text(json.dumps(index_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. created={created}, skipped={skipped}, total={len(index)}")
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
