#!/usr/bin/env python3
"""
Fix `desc` fields in previously generated object_social_metadata.json files
WITHOUT regenerating (no LLM call).

Why this exists:
- Some pipelines truncate GOAT lang_desc when building object lists.
- object_social_metadata.json stores `desc` copied from that object list.

This script re-reads GOAT content json.gz and overwrites each object's `desc`
with the full GOAT `lang_desc` (fallback to `desc`).

Usage:
  python fix_object_social_metadata_descs.py --profiles_dir ./scene_memory_profiles
  python fix_object_social_metadata_descs.py --profiles_dir ./scene_memory_profiles --scene_id 1S7LAXRdDqK
  python fix_object_social_metadata_descs.py --profiles_dir ./scene_memory_profiles --dry_run
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from generate_object_lifecycle_events import GOAT_V1


def load_goat_gz(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def build_scene_object_desc_map(goat_root: Path, splits: List[str], scene_id: str) -> Dict[str, str]:
    """
    Return object_id -> full lang_desc (or desc) for the given scene_id.
    Merges across splits, preferring longer non-empty text.
    """
    best: Dict[str, str] = {}
    for split in splits:
        gz_path = goat_root / split / "content" / f"{scene_id}.json.gz"
        if not gz_path.exists():
            continue
        try:
            content = load_goat_gz(gz_path)
        except Exception:
            continue
        goals = content.get("goals", {}) or {}
        for _, instances in goals.items():
            if not isinstance(instances, list):
                continue
            for inst in instances:
                if not isinstance(inst, dict):
                    continue
                oid = inst.get("object_id")
                if not isinstance(oid, str) or not oid:
                    continue
                txt = inst.get("lang_desc") or inst.get("desc") or ""
                txt = str(txt).strip()
                if not txt:
                    continue
                prev = best.get(oid, "")
                # Prefer the longer one (usually the less-truncated one)
                if len(txt) > len(prev):
                    best[oid] = txt
    return best


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fix desc fields in object_social_metadata.json without regenerating")
    p.add_argument("--goat_root", type=str, default=str(GOAT_V1))
    p.add_argument("--goat_splits", type=str, default="val_seen,val_unseen,train")
    p.add_argument("--profiles_dir", type=str, default="./scene_memory_profiles")
    p.add_argument("--scene_id", type=str, default=None, help="Fix only this scene_id")
    p.add_argument("--dry_run", action="store_true", help="Compute changes but do not write files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    goat_root = Path(args.goat_root).resolve()
    profiles_dir = Path(args.profiles_dir).resolve()
    splits = [s.strip() for s in args.goat_splits.split(",") if s.strip()]

    if args.scene_id:
        scene_ids = [args.scene_id.strip()]
    else:
        # Fix any scene directory that already has object_social_metadata.json
        scene_ids = sorted([p.name for p in profiles_dir.iterdir() if p.is_dir()])

    changed_files = 0
    changed_objects = 0
    scanned_files = 0

    for sid in scene_ids:
        in_path = profiles_dir / sid / "object_social_metadata.json"
        if not in_path.exists():
            continue
        scanned_files += 1
        try:
            payload = json.loads(in_path.read_text(encoding="utf-8"))
        except Exception:
            print(f"[skip] cannot read json: {in_path}", file=sys.stderr)
            continue

        objs = payload.get("objects")
        if not isinstance(objs, list) or not objs:
            continue

        desc_map = build_scene_object_desc_map(goat_root, splits, sid)
        if not desc_map:
            print(f"[skip] no GOAT content found for scene: {sid}", file=sys.stderr)
            continue

        touched = False
        for row in objs:
            if not isinstance(row, dict):
                continue
            oid = row.get("object_id")
            if not isinstance(oid, str) or not oid:
                continue
            new_desc = desc_map.get(oid)
            if not new_desc:
                continue
            old_desc = row.get("desc")
            if old_desc != new_desc:
                row["desc"] = new_desc
                touched = True
                changed_objects += 1

        if touched:
            changed_files += 1
            if not args.dry_run:
                in_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    mode = "DRY_RUN" if args.dry_run else "WRITE"
    print(f"[{mode}] scanned_files={scanned_files} changed_files={changed_files} changed_objects={changed_objects}")


if __name__ == "__main__":
    main()

