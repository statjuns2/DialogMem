#!/usr/bin/env python3
"""Reconstruct oracle prompts and representative images for sampled failures."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


class _BBoxProxy:
    def __init__(self, center=None):
        self.center = center


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa_csv", required=True, type=Path)
    parser.add_argument("--nav_csv", required=True, type=Path)
    parser.add_argument("--benchmark_dir", required=True, type=Path)
    parser.add_argument("--snapshot_cache_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--prompt_h", type=int, default=360)
    parser.add_argument("--prompt_w", type=int, default=360)
    parser.add_argument("--object_memory_max_events_per_object", type=int, default=12)
    parser.add_argument("--oracle_include_speaker_attribution", action="store_true")
    return parser.parse_args()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index_rows(rows: List[Dict[str, str]]) -> Dict[tuple, Dict[str, str]]:
    out: Dict[tuple, Dict[str, str]] = {}
    for row in rows:
        episode = str(row.get("episode") or "").strip()
        spec_id = str(row.get("spec_id") or "").strip()
        if episode and spec_id:
            out[(episode, spec_id)] = row
    return out


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def cache_path_for_episode(snapshot_cache_dir: Path, episode: str) -> Path:
    paths = sorted(glob.glob(str(snapshot_cache_dir / episode / "phase1_*.pkl")))
    if not paths:
        raise FileNotFoundError(f"No phase1 cache found for episode {episode}")
    return Path(paths[-1])


def load_phase1_cache(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return pickle.load(f)


def load_episode_bundle(benchmark_dir: Path, episode: str) -> Dict[str, Any]:
    ep_dir = benchmark_dir / episode
    dialogue_data = {}
    for name in ["dialogue_metadata.json", "dialogue.json", "dialogue_history.json"]:
        p = ep_dir / name
        if p.is_file():
            dialogue_data = load_json(p)
            break
    object_meta = load_json(ep_dir / "episode_object_social_metadata_with_perceptual.json")
    qa_items = {str(x["spec_id"]): x for x in load_json(ep_dir / "qa.json").get("qa", [])}
    nav_items = {
        str(x["spec_id"]): x
        for x in load_json(ep_dir / "navigation_instructions.json").get("instructions", [])
    }
    object_rows = {}
    for row in object_meta.get("objects") or []:
        object_id = str(row.get("object_id") or "").strip()
        if object_id:
            object_rows[object_id] = row
    return {
        "episode_dir": str(ep_dir),
        "dialogue_data": dialogue_data,
        "object_rows": object_rows,
        "qa_items": qa_items,
        "nav_items": nav_items,
    }


def build_cfg(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_h=args.prompt_h,
        prompt_w=args.prompt_w,
        object_memory_max_events_per_object=args.object_memory_max_events_per_object,
        oracle_include_speaker_attribution=args.oracle_include_speaker_attribution,
    )


def oracle_entry_text(entry: Dict[str, Any], max_events: int) -> str:
    text = (
        f"Target object: {entry.get('class_name')}\n"
        f"Description: {entry.get('oracle_desc') or entry.get('class_name')}\n"
        f"Episodic summary: {entry.get('episodic_summary')}\n"
    )
    social_facts = entry.get("oracle_social_facts") or []
    if social_facts:
        text += "Social facts:\n"
        for row in social_facts[:max_events]:
            text += f"- {row}\n"
    dynamic_facts = entry.get("oracle_dynamic_facts") or []
    if dynamic_facts:
        text += "Dynamic facts:\n"
        for row in dynamic_facts[:max_events]:
            text += f"- {row}\n"
    episodic_facts = entry.get("oracle_episodic_facts") or []
    if episodic_facts:
        text += "Episodic facts:\n"
        for row in episodic_facts[:max_events]:
            text += f"- {row}\n"
    return text.rstrip()


def reconstruct_entries(
    bundle: Dict[str, Any],
    raw_frames: List[Dict[str, Any]],
    cfg: SimpleNamespace,
) -> Dict[str, Dict[str, Any]]:
    import sys

    sys.path.insert(0, "/path/to/project")
    from src.object_memory_oracle import build_object_memory_oracle

    entries = build_object_memory_oracle(bundle=bundle, raw_frames=raw_frames, cfg=cfg)
    return {str(entry.get("object_id")): entry for entry in entries}


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def qa_prompt(question: str, entry: Optional[Dict[str, Any]], max_events: int) -> Dict[str, str]:
    sys_prompt = (
        "You are an embodied memory agent. Answer the user's question using only the provided "
        "oracle structured memory entry and its representative phase-1 frame. If the evidence "
        "is insufficient, answer 'unknown'."
    )
    user_parts = [f"Question: {question}\n"]
    if entry is None:
        user_parts.append("No oracle object memory is available.\n")
    else:
        user_parts.append("Oracle target-object memory:\n")
        user_parts.append(oracle_entry_text(entry, max_events) + "\n")
    user_parts.append("Return only the final short answer.")
    return {"system": sys_prompt, "user": "".join(user_parts)}


def nav_prompt(instruction: str, entry: Optional[Dict[str, Any]], max_events: int) -> Dict[str, str]:
    sys_prompt = (
        "Task: You are an embodied memory agent in an indoor scene. You are given the oracle "
        "structured memory entry for the target object and its representative phase-1 frame. "
        "Decide whether this object matches the navigation instruction. Answer 'yes' if it does, "
        "otherwise answer 'unknown'."
    )
    user_parts = [f"Instruction: {instruction}\n"]
    if entry is None:
        user_parts.append("No oracle object memory is available.\n")
    else:
        user_parts.append("Oracle target-object memory:\n")
        user_parts.append(oracle_entry_text(entry, max_events) + "\n")
    user_parts.append("Answer with 'yes' or 'unknown'. You may explain the reason after a new line.")
    return {"system": sys_prompt, "user": "".join(user_parts)}


def write_case_markdown(path: Path, sections: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sections), encoding="utf-8")


def main() -> None:
    args = parse_args()
    sys.path.insert(0, "/path/to/project")
    cfg = build_cfg(args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    qa_rows = load_csv(args.qa_csv)
    nav_rows = load_csv(args.nav_csv)
    episodes = sorted({r["episode"] for r in qa_rows + nav_rows})

    qa_lookup: Dict[tuple, Dict[str, str]] = {}
    nav_lookup: Dict[tuple, Dict[str, str]] = {}
    if qa_rows:
        qa_source = args.qa_csv.parent.parent / "qa_failures.csv"
        if qa_source.is_file():
            qa_lookup = index_rows(load_csv(qa_source))
    if nav_rows:
        nav_source = args.nav_csv.parent.parent / "nav_failures.csv"
        if nav_source.is_file():
            nav_lookup = index_rows(load_csv(nav_source))

    bundle_cache: Dict[str, Dict[str, Any]] = {}
    entry_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for episode in episodes:
        bundle = load_episode_bundle(args.benchmark_dir, episode)
        cache = load_phase1_cache(cache_path_for_episode(args.snapshot_cache_dir, episode))
        raw_frames = cache["raw_frames"]
        bundle_cache[episode] = bundle
        entry_cache[episode] = reconstruct_entries(bundle, raw_frames, cfg)

    qa_artifacts = []
    for row in qa_rows:
        episode = row["episode"]
        spec_id = row["spec_id"]
        full_row = qa_lookup.get((episode, spec_id), {})
        bundle = bundle_cache[episode]
        item = bundle["qa_items"].get(spec_id, {})
        object_id = str(
            item.get("object_id_ref")
            or (item.get("target_metadata") or {}).get("object_id")
            or row.get("object_id")
            or ""
        )
        entry = entry_cache[episode].get(object_id)
        question = row.get("question", "") or full_row.get("question", "") or item.get("question", "")
        expected_answer = row.get("expected_answer", "") or full_row.get("expected_answer", "") or item.get("expected_answer", "")
        prediction = row.get("prediction", "") or full_row.get("prediction", "") or full_row.get("raw_model_response", "")
        prompt = qa_prompt(question, entry, cfg.object_memory_max_events_per_object)
        image_rel = ""
        if entry is not None and entry.get("image") is not None:
            image_rel = f"images/qa/{episode}__{spec_id}.png"
            save_image(output_dir / image_rel, entry["image"])
        artifact = {
            "episode": episode,
            "spec_id": spec_id,
            "object_id": object_id,
            "failure_group": row.get("failure_group", ""),
            "failure_taxonomy": row.get("failure_taxonomy", ""),
            "question": question,
            "expected_answer": expected_answer,
            "prediction": prediction,
            "system_prompt": prompt["system"],
            "user_prompt": prompt["user"],
            "image_path": image_rel,
        }
        qa_artifacts.append(artifact)

    nav_artifacts = []
    for row in nav_rows:
        episode = row["episode"]
        spec_id = row["spec_id"]
        full_row = nav_lookup.get((episode, spec_id), {})
        bundle = bundle_cache[episode]
        item = bundle["nav_items"].get(spec_id, {})
        object_id = str(
            item.get("object_id")
            or (item.get("target_metadata") or {}).get("object_id")
            or row.get("object_id")
            or ""
        )
        entry = entry_cache[episode].get(object_id)
        instruction = row.get("instruction", "") or full_row.get("instruction", "") or item.get("instruction_en", "") or item.get("instruction", "")
        raw_model_response = row.get("raw_model_response", "") or full_row.get("raw_model_response", "")
        prompt = nav_prompt(instruction, entry, cfg.object_memory_max_events_per_object)
        image_rel = ""
        if entry is not None and entry.get("image") is not None:
            image_rel = f"images/nav/{episode}__{spec_id}.png"
            save_image(output_dir / image_rel, entry["image"])
        artifact = {
            "episode": episode,
            "spec_id": spec_id,
            "object_id": object_id,
            "failure_group": row.get("failure_group", ""),
            "failure_taxonomy": row.get("failure_taxonomy", ""),
            "instruction": instruction,
            "raw_model_response": raw_model_response,
            "system_prompt": prompt["system"],
            "user_prompt": prompt["user"],
            "image_path": image_rel,
        }
        nav_artifacts.append(artifact)

    (output_dir / "qa_prompt_artifacts.json").write_text(json.dumps(qa_artifacts, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "nav_prompt_artifacts.json").write_text(json.dumps(nav_artifacts, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Oracle Prompt Reconstruction", ""]
    lines.append("## QA")
    lines.append("")
    for row in qa_artifacts:
        lines.append(f"### `{row['episode']} / {row['spec_id']}`")
        lines.append(f"- Failure group: `{row['failure_group']}`")
        lines.append(f"- Failure taxonomy: `{row['failure_taxonomy']}`")
        lines.append(f"- Question: {row['question']}")
        lines.append(f"- Expected: {row['expected_answer']}")
        lines.append(f"- Prediction: {row['prediction']}")
        if row["image_path"]:
            lines.append(f"- Representative image: `{row['image_path']}`")
        lines.append("")
        lines.append("System prompt:")
        lines.append("```text")
        lines.append(row["system_prompt"])
        lines.append("```")
        lines.append("User prompt:")
        lines.append("```text")
        lines.append(row["user_prompt"])
        lines.append("```")
        lines.append("")

    lines.append("## Navigation")
    lines.append("")
    for row in nav_artifacts:
        lines.append(f"### `{row['episode']} / {row['spec_id']}`")
        lines.append(f"- Failure group: `{row['failure_group']}`")
        lines.append(f"- Failure taxonomy: `{row['failure_taxonomy']}`")
        lines.append(f"- Instruction: {row['instruction']}")
        lines.append(f"- Response: {row['raw_model_response']}")
        if row["image_path"]:
            lines.append(f"- Representative image: `{row['image_path']}`")
        lines.append("")
        lines.append("System prompt:")
        lines.append("```text")
        lines.append(row["system_prompt"])
        lines.append("```")
        lines.append("User prompt:")
        lines.append("```text")
        lines.append(row["user_prompt"])
        lines.append("```")
        lines.append("")

    write_case_markdown(output_dir / "prompt_artifacts.md", lines)


if __name__ == "__main__":
    main()
