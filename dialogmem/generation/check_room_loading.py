#!/usr/bin/env python3
"""
Check that room_id is loaded from HM3D .semantic.txt.
Run from navchat root or with paths to one scene's semantic.txt and one episode's facts_table.json.

  python check_room_loading.py \\
    --semantic_txt /path/to/Dd4bFSTQ8gi.semantic.txt \\
    --facts_table /path/to/Dd4bFSTQ8gi_3/facts_table.json

If facts_table has room_id other than "unknown_1", room loading works.
Also prints id_to_room sample from .semantic.txt.
"""

import argparse
import json
import sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic_txt", type=str, required=True, help="Path to scene .semantic.txt")
    ap.add_argument("--facts_table", type=str, default=None, help="Path to episode facts_table.json (optional)")
    args = ap.parse_args()

    semantic_txt = Path(args.semantic_txt)
    if not semantic_txt.exists():
        print(f"Missing: {semantic_txt}")
        return 1

    id_to_label = {}
    id_to_room = {}
    with open(semantic_txt, "r") as f:
        for line in f:
            line = line.strip()
            if line == "HM3D Semantic Annotations" or not line:
                continue
            parts = line.split(",")
            if len(parts) >= 4:
                obj_id = int(parts[0])
                id_to_label[obj_id] = parts[2].strip('"')
                id_to_room[obj_id] = parts[3].strip()
    print(f"Loaded {len(id_to_label)} labels, {len(id_to_room)} room assignments from {semantic_txt.name}")
    sample = list(id_to_room.items())[:10]
    print("Sample (semantic_id -> room_id):", sample)

    if args.facts_table:
        path = Path(args.facts_table)
        if not path.exists():
            print(f"Missing: {path}")
            return 1
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        facts = data.get("facts", data) if isinstance(data, dict) else data
        rooms = [f.get("room_id") for f in facts]
        unknown = sum(1 for r in rooms if r in (None, "unknown_1", "unknown", ""))
        print(f"facts_table: {len(facts)} facts, room_id unknown count: {unknown}, sample: {rooms[:5]}")
        if unknown < len(rooms):
            print("OK: at least some room_id are set.")
        else:
            print("All room_id are unknown — check that build uses semantic_txt and semantic sensor returns non-zero IDs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
