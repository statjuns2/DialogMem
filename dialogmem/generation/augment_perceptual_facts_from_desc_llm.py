#!/usr/bin/env python3
"""
Augment an existing episode_object_social_metadata*.json (or scene-level object_social_metadata.json)
by adding LLM-generated `perceptual_facts` derived from `desc` (GOAT language description).

This script calls OpenAI and writes an augmented JSON file (no regeneration of social/episodic facts).

Per-object output:
  perceptual_facts: [
    { perceptual_fact_id, type: "attribute", claim, evidence? },
    { perceptual_fact_id, type: "relation", relation, object, evidence },
    ...
  ]
  Relation `object` is the other entity as phrased in desc (not required to match objects[].object_id).

Notes:
- Relation facts are grounded only in desc wording; do not require scene object_id alignment.
- Only extract what is supported by `desc`; do not invent details.

Usage:
  python augment_perceptual_facts_from_desc_llm.py \\
    --input_json ./memory_benchmark/zt1RVoi7PcG_2_7g/episode_object_social_metadata_v5.json \\
    --out_json   ./memory_benchmark/zt1RVoi7PcG_2_7g/episode_object_social_metadata_with_perceptual.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from generate_object_lifecycle_events import OPENAI_PRICE_PER_1M


PERCEPTUAL_SCHEMA_VERSION = 1
PERCEPTUAL_TYPES = ("attribute", "relation")


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _parse_json_array_from_text(text: str) -> Optional[List[Any]]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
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


def _get_openai_client() -> Optional[Tuple[Any, str]]:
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
    return OpenAI(api_key=api_key), api_key


def _sanitize_for_id(s: str) -> str:
    out = []
    for ch in s:
        out.append(ch if ch.isalnum() else "_")
    res = "".join(out).strip("_")
    while "__" in res:
        res = res.replace("__", "_")
    return res or "x"


def llm_perceptual_facts_for_object(
    client: Any,
    model: str,
    scene_id: str,
    object_id: str,
    desc: str,
    seed: int,
    temperature: float,
) -> Optional[List[Dict[str, Any]]]:
    prompt = {
        "task": (
            "Extract perceptual facts from an object's natural-language description (desc). "
            "The subject is THIS object (object_id). Return a JSON array of facts.\n"
            "Each fact must have 'type' exactly 'attribute' or 'relation'. "
            "Only include what desc explicitly supports; do not invent.\n\n"
            "Type 'attribute': salient perceptual detail about THIS object (material, size, pattern, parts, etc.). "
            "Prefer {type:'attribute', claim:'<short phrase>', evidence:'<optional quote from desc>'}.\n\n"
            "Type 'relation': how THIS object is placed relative to another entity mentioned in desc. "
            "Use a short predicate label for `relation` in snake_case when possible "
            "(e.g. left_of, right_of, above, below, on, under, near, next_to, in_front_of, behind, between). "
            "Use `object` for the other entity exactly as the reader would name it from desc "
            "(common noun phrase, e.g. 'fireplace', 'mirror', 'christmas tree'); do NOT require scene database ids.\n"
            "Each relation MUST include evidence: a short quote or tight paraphrase copied from desc that supports the relation.\n"
            "Schema: {type:'relation', relation:'<predicate>', object:'<other entity from desc>', evidence:'<quote from desc>'}.\n\n"
            "Example (for a mantle): desc mentions 'relative to the fireplace, it is located to the left' → "
            "{type:'relation', relation:'left_of', object:'fireplace', evidence:'relative to the fireplace, it is located to the left'}."
        ),
        "scene_id": scene_id,
        "object": {"object_id": object_id, "desc": desc},
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You output a single JSON array only. No markdown.",
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=temperature,
            max_tokens=1500,
            seed=seed % (2**31 - 1),
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            print(f"[LLM perceptual] oid={object_id} prompt_tokens={pt} completion_tokens={ct}")
            if model in OPENAI_PRICE_PER_1M:
                p = OPENAI_PRICE_PER_1M[model]
                cost_usd = (pt / 1e6) * p["input"] + (ct / 1e6) * p["output"]
                print(f"[LLM perceptual cost] oid={object_id} ~${cost_usd:.4f} USD")
        text = (resp.choices[0].message.content or "").strip()
        arr = _parse_json_array_from_text(text)
        if not isinstance(arr, list):
            return None
        out: List[Dict[str, Any]] = []

        def _evidence(item: Dict[str, Any]) -> Optional[str]:
            for k in ("evidence", "evidence_quote"):
                v = item.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()
            return None

        for item in arr:
            if not isinstance(item, dict):
                continue
            t = item.get("type")
            if t not in PERCEPTUAL_TYPES:
                continue
            if t == "attribute":
                claim = item.get("claim") or item.get("statement") or item.get("text")
                key = item.get("key")
                val = item.get("value")
                if not claim and isinstance(key, str) and key.strip() and isinstance(val, str) and val.strip():
                    claim = f"{key.strip()}: {val.strip()}"
                elif not claim and isinstance(val, str) and val.strip():
                    claim = val.strip()
                if not isinstance(claim, str) or not claim.strip():
                    continue
                row = {"type": "attribute", "claim": claim.strip()}
                if isinstance(key, str) and key.strip():
                    row["key"] = key.strip()
                if isinstance(val, str) and val.strip():
                    row["value"] = val.strip()
                ev = _evidence(item)
                if ev:
                    row["evidence"] = ev
                out.append(row)
            else:
                rel = (
                    item.get("relation")
                    or item.get("relation_text")
                    or item.get("relation_description")
                    or item.get("relation_type")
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
                # Legacy: scene id string stored as target_object_id (no longer validated against list)
                if not isinstance(other, str) or not other.strip():
                    tid = item.get("target_object_id")
                    if isinstance(tid, str) and tid.strip():
                        other = tid.strip()
                if not isinstance(other, str) or not other.strip():
                    continue
                ev = _evidence(item)
                if not ev:
                    continue
                row = {
                    "type": "relation",
                    "relation": rel.strip(),
                    "object": other.strip(),
                    "evidence": ev,
                }
                out.append(row)
        return out
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Augment JSON with perceptual_facts parsed from desc via LLM")
    p.add_argument("--input_json", type=str, required=True)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--llm_model", type=str, default="gpt-4o")
    p.add_argument("--llm_temperature", type=float, default=0.2)
    p.add_argument("--max_objects", type=int, default=0, help="0 = all; otherwise only first N objects")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input_json).resolve()
    out_path = Path(args.out_json).resolve()
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing file: {out_path} (use --overwrite)")

    payload = _read_json(in_path)
    objects = payload.get("objects")
    if not isinstance(objects, list):
        raise SystemExit("input_json missing objects[]")
    scene_id = payload.get("scene_id") or ""
    if not isinstance(scene_id, str):
        scene_id = ""

    allowed_object_ids = [o.get("object_id") for o in objects if isinstance(o, dict) and isinstance(o.get("object_id"), str)]
    allowed_object_ids = [x for x in allowed_object_ids if x]
    allowed_set = set(allowed_object_ids)

    client_tuple = _get_openai_client()
    if client_tuple is None:
        raise SystemExit("OpenAI client unavailable (missing openai package or API key)")
    client, _ = client_tuple

    n = len(objects) if args.max_objects <= 0 else min(len(objects), args.max_objects)
    for i in range(n):
        row = objects[i]
        if not isinstance(row, dict):
            continue
        oid = row.get("object_id")
        desc = row.get("desc") or ""
        if not isinstance(oid, str) or not oid or oid not in allowed_set:
            continue
        if not isinstance(desc, str) or not desc.strip():
            row["perceptual_facts"] = []
            continue

        facts = llm_perceptual_facts_for_object(
            client=client,
            model=args.llm_model,
            scene_id=scene_id,
            object_id=oid,
            desc=desc.strip(),
            seed=1337 + i * 17,
            temperature=args.llm_temperature,
        )
        if facts is None:
            facts = []

        # Assign stable ids
        ep_key = payload.get("episode_key")
        prefix = _sanitize_for_id(str(ep_key)) if ep_key else _sanitize_for_id(scene_id or "scene")
        oid_s = _sanitize_for_id(oid)
        for j, f in enumerate(facts):
            f["perceptual_fact_id"] = f"{prefix}_pf_{oid_s}_{j}"
        row["perceptual_facts"] = facts

    payload["perceptual_schema_version"] = PERCEPTUAL_SCHEMA_VERSION
    payload["perceptual_fact_type_definitions"] = {
        "attribute": {
            "definition": (
                "A salient perceptual detail about this object as stated in desc (appearance, material, size, "
                "pattern, parts, what is on it, etc.). Expressed as natural language in `claim`."
            ),
            "fields": {
                "perceptual_fact_id": "string",
                "type": "attribute",
                "claim": "string (main natural-language statement)",
                "key": "string? (optional legacy/slot name if model provides)",
                "value": "string? (optional legacy slot value)",
                "evidence": "string? (optional quote from desc)",
            },
        },
        "relation": {
            "definition": (
                "How THIS object (the row's object_id) is described relative to another entity named in desc. "
                "`object` names that other entity in plain language as in desc (not tied to objects[].object_id). "
                "`relation` is a short predicate (prefer snake_case: left_of, above, near, …). "
                "`evidence` is required: a quote from desc supporting the relation."
            ),
            "fields": {
                "perceptual_fact_id": "string",
                "type": "relation",
                "relation": "string (predicate label)",
                "object": "string (other entity as phrased in desc)",
                "evidence": "string (quote from desc)",
            },
        },
    }

    _write_json(out_path, payload)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()

