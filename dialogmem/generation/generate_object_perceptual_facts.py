#!/usr/bin/env python3
"""
Generate and persist LLM-parsed perceptual facts per scene (cached in scene_memory_profiles).

Key requirements:
- Extract ONLY what is explicitly supported by `desc` text (no hallucination).
- Default: chunked LLM calls for speed/cost; optional `--llm_per_object` for one call per object.
- Persist results under: scene_memory_profiles/<scene_id>/object_perceptual_facts.json
  so downstream pipelines can load and reuse them.

Input:
- scene_memory_profiles/<scene_id>/object_social_metadata.json
  (we reuse its objects[].desc and object_id list; no GOAT re-scan needed)

Output:
- scene_memory_profiles/<scene_id>/object_perceptual_facts.json
- scene_memory_profiles/object_perceptual_facts_index.json

Per-object output:
  perceptual_facts: [
    { perceptual_fact_id, type:"attribute", key, value, evidence_quote },
    { perceptual_fact_id, type:"relation", subject, relation, object, evidence_quote },
  ]
  Relation triple: `subject` is this row's object (prefer object_id), `relation` is the predicate,
  `object` is the other entity as phrased in desc (not required to match objects[].object_id).

Hard grounding enforcement:
- Each fact MUST include evidence_quote, and it MUST be a substring of the object's desc.
  Otherwise the fact is dropped.

Usage:
  python generate_object_perceptual_facts.py --profiles_dir ./scene_memory_profiles --use_llm --overwrite
  python generate_object_perceptual_facts.py --profiles_dir ./scene_memory_profiles --scene_id zt1RVoi7PcG --use_llm --overwrite
  # One OpenAI call per object (slower, no cross-object batching):
  python generate_object_perceptual_facts.py --profiles_dir ./scene_memory_profiles --scene_id zt1RVoi7PcG --use_llm --llm_per_object --overwrite
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from generate_object_lifecycle_events import OPENAI_PRICE_PER_1M


PERCEPTUAL_SCHEMA_VERSION = 2
PERCEPTUAL_TYPES = ("attribute", "relation")

# Chunk size for LLM calls
LLM_OBJECTS_PER_CHUNK = 40


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _sanitize_for_id(s: str) -> str:
    out = []
    for ch in str(s):
        out.append(ch if ch.isalnum() else "_")
    res = "".join(out).strip("_")
    while "__" in res:
        res = res.replace("__", "_")
    return res or "x"


def _get_openai_client() -> Optional[Any]:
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
    return OpenAI(api_key=api_key)


def _parse_json_array_from_text(text: str) -> Optional[List[Any]]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            v = data.get("objects")
            if isinstance(v, list):
                return v
            v = data.get("perceptual_facts")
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


def llm_perceptual_facts_chunk(
    client: Any,
    model: str,
    scene_id: str,
    objects: List[Dict[str, str]],
    seed: int,
    temperature: float,
) -> Optional[List[Dict[str, Any]]]:
    """
    Returns list of rows:
      { object_id, perceptual_facts: [...] }
    Length must match objects length.
    """
    prompt = {
        "task": (
            "For each object, extract perceptual facts ONLY from its desc text. "
            "The subject of each row is that object's object_id. "
            "Do not infer or invent. Every fact MUST include evidence_quote copied exactly as a substring from desc. "
            "If you cannot support a fact with an exact quote, do not output it.\n\n"
            "Output JSON array, same length/order as input objects. "
            "Each array element MUST be an object with keys: object_id, perceptual_facts.\n\n"
            "row schema: {object_id: <string>, perceptual_facts: <array>}\n\n"
            "perceptual_facts item schema:\n"
            "- attribute: {type:'attribute', key:'color|material|size|pattern|shape|style|location_hint|other', value:'<short phrase>', evidence_quote:'<exact substring from desc>'}\n"
            "- relation: {type:'relation', subject:'<THIS object: use the row object_id>', "
            "relation:'<predicate, prefer snake_case: left_of, right_of, above, below, near, next_to, on, under, in_front_of, behind, between, ...>', "
            "object:'<the other entity as named in desc, e.g. fireplace or mirror — NOT required to be a database object_id>', "
            "evidence_quote:'<exact substring from desc>'}\n\n"
            "Relation facts: only if desc explicitly states how THIS object relates to another entity. "
            "`subject` must be exactly this row's object_id. "
            "Use plain-language names for `object` (the object of the triple) as they appear in desc; do NOT require matching any id list.\n"
            "Return at most 8 perceptual_facts per object."
        ),
        "scene_id": scene_id,
        "objects": objects,
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You output valid JSON only. No markdown."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=temperature,
            max_tokens=6000,
            seed=seed % (2**31 - 1),
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            print(f"[LLM perceptual] scene={scene_id} prompt_tokens={pt} completion_tokens={ct}")
            if model in OPENAI_PRICE_PER_1M:
                p = OPENAI_PRICE_PER_1M[model]
                cost_usd = (pt / 1e6) * p["input"] + (ct / 1e6) * p["output"]
                print(f"[LLM perceptual cost] scene={scene_id} ~${cost_usd:.4f} USD")

        text = (resp.choices[0].message.content or "").strip()
        arr = _parse_json_array_from_text(text)
        if not isinstance(arr, list) or len(arr) != len(objects):
            return None
        rows: List[Dict[str, Any]] = []
        for item in arr:
            if not isinstance(item, dict):
                return None
            if not isinstance(item.get("object_id"), str):
                return None
            rows.append(item)
        return rows
    except Exception:
        return None


def llm_perceptual_facts_per_object(
    client: Any,
    model: str,
    scene_id: str,
    object_id: str,
    desc: str,
    seed: int,
    temperature: float,
) -> Optional[List[Dict[str, Any]]]:
    """
    One LLM call for a single object. Returns raw perceptual_facts list (unvalidated), or None on failure.
    Same item schema as llm_perceptual_facts_chunk.
    """
    prompt = {
        "task": (
            "Extract perceptual facts ONLY from this object's desc text. "
            "The subject is THIS object (object_id). "
            "Do not infer or invent. Every fact MUST include evidence_quote copied exactly as a substring from desc. "
            "If you cannot support a fact with an exact quote, do not output it.\n\n"
            "Output a JSON array of perceptual_facts only (not wrapped in an object; no object_id key on the outer array).\n\n"
            "perceptual_facts item schema:\n"
            "- attribute: {type:'attribute', key:'color|material|size|pattern|shape|style|location_hint|other', value:'<short phrase>', evidence_quote:'<exact substring from desc>'}\n"
            "- relation: {type:'relation', subject:'<use object_id from the prompt>', "
            "relation:'<predicate, prefer snake_case: left_of, right_of, above, below, near, next_to, on, under, in_front_of, behind, between, ...>', "
            "object:'<other entity as named in desc — NOT required to be a database object_id>', "
            "evidence_quote:'<exact substring from desc>'}\n\n"
            "Relation facts: only if desc explicitly states how THIS object relates to another entity. "
            "`subject` must be exactly the given object_id. "
            "Use names from desc for `object` (the object of the triple); do NOT require matching any id list.\n"
            "Return at most 8 perceptual_facts."
        ),
        "scene_id": scene_id,
        "object": {"object_id": object_id, "desc": desc},
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You output valid JSON only. No markdown."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=temperature,
            max_tokens=2500,
            seed=seed % (2**31 - 1),
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            print(f"[LLM perceptual per-object] scene={scene_id} oid={object_id} prompt_tokens={pt} completion_tokens={ct}")
            if model in OPENAI_PRICE_PER_1M:
                p = OPENAI_PRICE_PER_1M[model]
                cost_usd = (pt / 1e6) * p["input"] + (ct / 1e6) * p["output"]
                print(f"[LLM perceptual per-object cost] oid={object_id} ~${cost_usd:.4f} USD")

        text = (resp.choices[0].message.content or "").strip()
        arr = _parse_json_array_from_text(text)
        if not isinstance(arr, list):
            return None
        return arr
    except Exception:
        return None


def _validate_and_ground_facts(
    oid: str,
    desc: str,
    raw: Any,
    prefix: str,
) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, Any]] = []
    desc_text = desc or ""
    desc_lower = desc_text.lower()
    for item in raw[:12]:
        if not isinstance(item, dict):
            continue
        t = item.get("type")
        if t not in PERCEPTUAL_TYPES:
            continue
        quote = item.get("evidence_quote")
        if not isinstance(quote, str) or not quote.strip():
            continue
        quote = quote.strip()
        if quote not in desc_text:
            # Fall back to case-insensitive grounding; if found, replace with exact substring from desc.
            ql = quote.lower()
            idx = desc_lower.find(ql)
            if idx == -1:
                continue
            quote = desc_text[idx : idx + len(quote)]
        if t == "attribute":
            key = item.get("key")
            val = item.get("value")
            if not isinstance(key, str) or not key.strip():
                continue
            if not isinstance(val, str) or not val.strip():
                continue
            out.append(
                {
                    "type": "attribute",
                    "key": key.strip(),
                    "value": val.strip(),
                    "evidence_quote": quote,
                }
            )
        else:
            rel = (
                item.get("relation")
                or item.get("relation_type")
                or item.get("relation_text")
                or item.get("relation_description")
            )
            if not isinstance(rel, str) or not rel.strip():
                continue
            other = (
                item.get("object")
                or item.get("other")
                or item.get("other_object")
                or item.get("referent")
                or item.get("target_label")
            )
            if not isinstance(other, str) or not other.strip():
                tid = item.get("target_object_id")
                if isinstance(tid, str) and tid.strip():
                    other = tid.strip()
            if not isinstance(other, str) or not other.strip():
                continue
            # Triple is always anchored to this row: subject = this object's id.
            out.append(
                {
                    "type": "relation",
                    "subject": oid,
                    "relation": rel.strip(),
                    "object": other.strip(),
                    "evidence_quote": quote,
                }
            )

    oid_s = _sanitize_for_id(oid)
    for i, f in enumerate(out):
        f["perceptual_fact_id"] = f"{prefix}_pf_{oid_s}_{i}"
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate perceptual facts per scene (cached)")
    p.add_argument("--profiles_dir", type=str, default="./scene_memory_profiles")
    p.add_argument("--out_dir", type=str, default=None, help="Output root (default: profiles_dir)")
    p.add_argument("--scene_id", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--use_llm", action="store_true")
    p.add_argument(
        "--llm_per_object",
        action="store_true",
        help="One LLM call per object instead of chunked batch calls (same output schema and grounding)",
    )
    p.add_argument("--llm_model", type=str, default="gpt-4o")
    p.add_argument("--llm_temperature", type=float, default=0.2)
    p.add_argument("--max_scenes", type=int, default=0, help="0 = all (ignored if --scene_id is set)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    profiles_dir = Path(args.profiles_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else profiles_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover scenes from profiles_dir by presence of object_social_metadata.json
    scene_ids = sorted([p.name for p in profiles_dir.iterdir() if (p / "object_social_metadata.json").exists()])
    if args.scene_id:
        sid = args.scene_id.strip()
        scene_ids = [sid]
    elif args.max_scenes > 0:
        scene_ids = scene_ids[: args.max_scenes]

    if args.llm_per_object and not args.use_llm:
        raise SystemExit("--llm_per_object requires --use_llm")

    client = _get_openai_client() if args.use_llm else None
    if args.use_llm and client is None:
        raise SystemExit("OpenAI client unavailable (missing openai package or API key)")

    index: List[Dict[str, Any]] = []
    created = skipped = 0

    for sid in scene_ids:
        in_path = profiles_dir / sid / "object_social_metadata.json"
        if not in_path.exists():
            index.append({"scene_id": sid, "status": "no_social_metadata"})
            skipped += 1
            continue
        scene_social = _read_json(in_path)
        objs = scene_social.get("objects")
        if not isinstance(objs, list) or not objs:
            index.append({"scene_id": sid, "status": "no_objects"})
            skipped += 1
            continue

        object_rows: List[Dict[str, Any]] = []
        for o in objs:
            if not isinstance(o, dict):
                continue
            oid = o.get("object_id")
            desc = o.get("desc")
            if isinstance(oid, str) and oid and isinstance(desc, str):
                object_rows.append({"object_id": oid, "desc": desc})

        out_scene_dir = out_dir / sid
        out_scene_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_scene_dir / "object_perceptual_facts.json"
        if out_path.exists() and not args.overwrite:
            index.append({"scene_id": sid, "path": str(out_path), "status": "existing"})
            skipped += 1
            continue

        prefix = _sanitize_for_id(sid)

        # Default: no LLM → empty facts (still write a file to standardize)
        by_oid: Dict[str, List[Dict[str, Any]]] = {r["object_id"]: [] for r in object_rows}

        if args.use_llm:
            if args.llm_per_object:
                for j, r in enumerate(object_rows):
                    oid = r["object_id"]
                    desc_one = r["desc"]
                    raw_list = llm_perceptual_facts_per_object(
                        client=client,
                        model=args.llm_model,
                        scene_id=sid,
                        object_id=oid,
                        desc=desc_one,
                        seed=4242 + j * 7919,
                        temperature=args.llm_temperature,
                    )
                    if raw_list is None:
                        continue
                    by_oid[oid] = _validate_and_ground_facts(
                        oid=oid,
                        desc=desc_one,
                        raw=raw_list,
                        prefix=prefix,
                    )
            else:
                for start in range(0, len(object_rows), LLM_OBJECTS_PER_CHUNK):
                    chunk = object_rows[start : start + LLM_OBJECTS_PER_CHUNK]
                    llm_in = [{"object_id": r["object_id"], "desc": r["desc"]} for r in chunk]
                    resp_rows = llm_perceptual_facts_chunk(
                        client=client,
                        model=args.llm_model,
                        scene_id=sid,
                        objects=llm_in,
                        seed=4242 + start,
                        temperature=args.llm_temperature,
                    )
                    if resp_rows is None:
                        continue
                    for i, rr in enumerate(resp_rows):
                        expected_oid = chunk[i]["object_id"]
                        if not isinstance(rr, dict) or rr.get("object_id") != expected_oid:
                            continue
                        raw_facts = rr.get("perceptual_facts")
                        grounded = _validate_and_ground_facts(
                            oid=expected_oid,
                            desc=chunk[i]["desc"],
                            raw=raw_facts,
                            prefix=prefix,
                        )
                        by_oid[expected_oid] = grounded

        payload = {
            "schema_version": PERCEPTUAL_SCHEMA_VERSION,
            "scene_id": sid,
            "objects_count": len(object_rows),
            "objects": [
                {"object_id": r["object_id"], "desc": r["desc"], "perceptual_facts": by_oid.get(r["object_id"], [])}
                for r in object_rows
            ],
            "perceptual_fact_type_definitions": {
                "attribute": {
                    "definition": "Perceptual attributes explicitly supported by desc.",
                    "fields": {"perceptual_fact_id": "string", "type": "attribute", "key": "string", "value": "string", "evidence_quote": "string (substring of desc)"},
                },
                "relation": {
                    "definition": (
                        "Subject–predicate–object triple grounded in desc: how the subject object "
                        "is described relative to another entity. "
                        "`subject` is this object's id (objects[].object_id) or equivalent label. "
                        "`object` is plain language from desc for the other entity (not required to match objects[].object_id). "
                        "`relation` is a short predicate (prefer snake_case). "
                        "`evidence_quote` must be an exact substring of desc."
                    ),
                    "fields": {
                        "perceptual_fact_id": "string",
                        "type": "relation",
                        "subject": "string (this object; typically object_id)",
                        "relation": "string (predicate label)",
                        "object": "string (other entity as phrased in desc)",
                        "evidence_quote": "string (substring of desc)",
                    },
                },
            },
            "generation": {
                "source": "llm" if args.use_llm else "none",
                "llm_model": args.llm_model if args.use_llm else None,
                "llm_temperature": args.llm_temperature if args.use_llm else None,
                "llm_call_mode": ("per_object" if args.use_llm and args.llm_per_object else "chunk"),
                "chunk_size": (None if (args.use_llm and args.llm_per_object) else LLM_OBJECTS_PER_CHUNK),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "grounding_rule": "drop facts whose evidence_quote is not an exact substring of desc",
                "input_social_metadata": str(in_path),
            },
        }
        _write_json(out_path, payload)
        created += 1
        index.append({"scene_id": sid, "path": str(out_path), "status": "created"})

    index_path = out_dir / "object_perceptual_facts_index.json"
    _write_json(
        index_path,
        {
            "profiles_dir": str(profiles_dir),
            "out_dir": str(out_dir),
            "created": created,
            "skipped": skipped,
            "count": len(index),
            "items": index,
        },
    )
    print(f"Done. created={created}, skipped={skipped}, total={len(index)}")
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()

