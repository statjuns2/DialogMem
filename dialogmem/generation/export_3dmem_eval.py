#!/usr/bin/env python3
"""Export generated memory benchmark tasks to 3D-Mem evaluation formats.

Outputs:
- A-EQA-style question list for qa.json files.
- GOAT-Bench-style content files for navigation_instructions.json files.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_3DMEM_DIR = SCRIPT_DIR.parents[2] / "third_party" / "3D-Mem"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def iter_episode_dirs(benchmark_dir: Path) -> Iterable[Path]:
    for ep_dir in sorted(benchmark_dir.iterdir()):
        if ep_dir.is_dir() and (ep_dir / "episode_info.json").exists():
            yield ep_dir


def scene_short_from_episode_name(name: str) -> str:
    return name.split("_", 1)[0]


def scene_dir_name_from_goat_scene_id(scene_id: str) -> Optional[str]:
    match = re.search(r"/(\d{5}-[^/]+)/[^/]+\.basis\.glb$", scene_id)
    return match.group(1) if match else None


def build_scene_name_map(base_goat_content_dir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for path in sorted(base_goat_content_dir.glob("*.json")):
        data = load_json(path)
        episodes = data.get("episodes") if isinstance(data, dict) else None
        if not episodes:
            continue
        full = scene_dir_name_from_goat_scene_id(str(episodes[0].get("scene_id") or ""))
        if full:
            out[path.stem] = full
    return out


def object_category_from_id(object_id: Any) -> str:
    text = str(object_id or "").strip()
    if "_" in text:
        return text.rsplit("_", 1)[0]
    return text


def index_goat_goals(goals: Dict[str, Any]) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    out: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for goal_list in goals.values():
        if not isinstance(goal_list, list):
            continue
        for goal in goal_list:
            if not isinstance(goal, dict):
                continue
            oid = str(goal.get("object_id") or "")
            if oid and oid not in out:
                out[oid] = (str(goal.get("object_category") or object_category_from_id(oid)), goal)
    return out


def truncate_words(text: str, max_words: int) -> str:
    words = str(text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def export_qa(
    benchmark_dir: Path,
    out_path: Path,
    scene_name_map: Dict[str, str],
    *,
    max_per_episode: Optional[int] = None,
) -> int:
    rows: List[Dict[str, Any]] = []
    for ep_dir in iter_episode_dirs(benchmark_dir):
        qa_path = ep_dir / "qa.json"
        if not qa_path.exists():
            continue
        episode_info = load_json(ep_dir / "episode_info.json")
        qa_data = load_json(qa_path)
        scene_short = str(qa_data.get("scene_id") or episode_info.get("scene_id") or scene_short_from_episode_name(ep_dir.name))
        episode_history = scene_name_map.get(scene_short)
        if not episode_history:
            continue
        items = qa_data.get("qa") or []
        if max_per_episode is not None:
            items = items[:max_per_episode]
        for item in items:
            question = str(item.get("question") or "").strip()
            answer = str(item.get("expected_answer") or "").strip()
            if not question or not answer:
                continue
            rows.append(
                {
                    "question": question,
                    "answer": answer,
                    "category": "dialogmem-memory-qa",
                    "question_id": f"{ep_dir.name}:{item.get('spec_id')}",
                    "episode_history": episode_history,
                    "position": episode_info.get("start_position"),
                    "rotation": episode_info.get("start_rotation"),
                    "object_id": item.get("object_id_ref"),
                    "class": object_category_from_id(item.get("object_id_ref")),
                    "metadata": {
                        "episode": ep_dir.name,
                        "scene_id": scene_short,
                        "spec_id": item.get("spec_id"),
                        "retrieval_cue": item.get("retrieval_cue"),
                        "answer_type": item.get("answer_type"),
                        "answer_domain": item.get("answer_domain"),
                        "answer_cue_type": item.get("answer_cue_type"),
                        "reasoning_difficulty": item.get("reasoning_difficulty"),
                    },
                }
            )
    rows.sort(key=lambda x: str(x["question_id"]))
    write_json(out_path, rows)
    return len(rows)


def export_navigation(
    benchmark_dir: Path,
    out_dir: Path,
    base_goat_content_dir: Path,
    *,
    max_per_episode: Optional[int] = None,
    max_instruction_words: int = 55,
) -> Tuple[int, int]:
    by_scene: Dict[str, List[Tuple[Path, Dict[str, Any], List[Dict[str, Any]]]]] = {}
    for ep_dir in iter_episode_dirs(benchmark_dir):
        nav_path = ep_dir / "navigation_instructions.json"
        if not nav_path.exists():
            continue
        episode_info = load_json(ep_dir / "episode_info.json")
        nav_data = load_json(nav_path)
        scene_short = str(nav_data.get("scene_id") or episode_info.get("scene_id") or scene_short_from_episode_name(ep_dir.name))
        items = nav_data.get("instructions") or nav_data.get("navigation_instructions") or []
        if max_per_episode is not None:
            items = items[:max_per_episode]
        by_scene.setdefault(scene_short, []).append((ep_dir, episode_info, items))

    n_episodes = 0
    n_tasks = 0
    for scene_short, episodes in sorted(by_scene.items()):
        base_path = base_goat_content_dir / f"{scene_short}.json"
        if not base_path.exists():
            continue
        base_data = load_json(base_path)
        goal_index = index_goat_goals(base_data.get("goals") or {})
        out_data = copy.deepcopy(base_data)
        out_episodes = []
        for ep_idx, (ep_dir, episode_info, items) in enumerate(episodes):
            tasks = []
            for item in items:
                object_id = str(item.get("object_id_ref") or "").strip()
                instruction = str(item.get("instruction_en") or "").strip()
                if not object_id or not instruction or object_id not in goal_index:
                    continue
                category, _ = goal_index[object_id]
                tasks.append(
                    [
                        category,
                        "description",
                        object_id,
                        truncate_words(instruction, max_instruction_words),
                    ]
                )
            if not tasks:
                continue
            base_episode = copy.deepcopy(base_data["episodes"][0])
            base_episode.update(
                {
                    "episode_id": ep_idx,
                    "start_position": episode_info.get("start_position"),
                    "start_rotation": episode_info.get("start_rotation"),
                    "tasks": tasks,
                    "dialogmem_episode": ep_dir.name,
                }
            )
            out_episodes.append(base_episode)
            n_episodes += 1
            n_tasks += len(tasks)
        if out_episodes:
            out_data["episodes"] = out_episodes
            write_json(out_dir / f"{scene_short}.json", out_data)
    return n_episodes, n_tasks


def write_configs(third_party_3dmem: Path, qa_path: Path, goat_dir: Path) -> None:
    cfg_dir = third_party_3dmem / "cfg"
    aeqa_text = (cfg_dir / "eval_aeqa.yaml").read_text(encoding="utf-8")
    aeqa_text = re.sub(r'exp_name:\s*".*"', 'exp_name: "exp_eval_dialogmem_aeqa"', aeqa_text)
    aeqa_text = re.sub(r"questions_list_path:\s*['\"].*['\"]", f"questions_list_path: '{qa_path.relative_to(third_party_3dmem)}'", aeqa_text)
    (cfg_dir / "eval_dialogmem_aeqa.yaml").write_text(aeqa_text, encoding="utf-8")

    goat_text = (cfg_dir / "eval_goatbench.yaml").read_text(encoding="utf-8")
    goat_text = re.sub(r'exp_name:\s*".*"', 'exp_name: "exp_eval_dialogmem_goatbench"', goat_text)
    goat_text = re.sub(r'test_data_dir:\s*".*"', f'test_data_dir: "{goat_dir.relative_to(third_party_3dmem)}/"', goat_text)
    (cfg_dir / "eval_dialogmem_goatbench.yaml").write_text(goat_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export generated DialogMem memory tasks to 3D-Mem eval formats.")
    parser.add_argument("--benchmark_dir", type=Path, required=True)
    parser.add_argument("--third_party_3dmem", type=Path, default=DEFAULT_3DMEM_DIR)
    parser.add_argument("--qa_out", type=Path, default=None)
    parser.add_argument("--goat_out_dir", type=Path, default=None)
    parser.add_argument("--base_goat_content_dir", type=Path, default=None)
    parser.add_argument("--max_qa_per_episode", type=int, default=None)
    parser.add_argument("--max_nav_per_episode", type=int, default=None)
    parser.add_argument("--write_configs", action="store_true")
    args = parser.parse_args()

    third_party = args.third_party_3dmem.resolve()
    benchmark_dir = args.benchmark_dir.resolve()
    base_goat_dir = (
        args.base_goat_content_dir.resolve()
        if args.base_goat_content_dir
        else third_party / "data" / "goat_bench" / "val_unseen" / "content"
    )
    qa_out = (
        args.qa_out.resolve()
        if args.qa_out
        else third_party / "data" / "dialogmem_aeqa_questions.json"
    )
    goat_out_dir = (
        args.goat_out_dir.resolve()
        if args.goat_out_dir
        else third_party / "data" / "dialogmem_goat_bench" / "content"
    )

    scene_name_map = build_scene_name_map(base_goat_dir)
    n_qa = export_qa(
        benchmark_dir,
        qa_out,
        scene_name_map,
        max_per_episode=args.max_qa_per_episode,
    )
    n_nav_episodes, n_nav_tasks = export_navigation(
        benchmark_dir,
        goat_out_dir,
        base_goat_dir,
        max_per_episode=args.max_nav_per_episode,
    )
    if args.write_configs:
        write_configs(third_party, qa_out, goat_out_dir)

    print(f"Wrote {n_qa} A-EQA questions to {qa_out}")
    print(f"Wrote {n_nav_tasks} GOAT navigation tasks across {n_nav_episodes} episodes to {goat_out_dir}")
    if args.write_configs:
        print(f"Wrote configs to {third_party / 'cfg' / 'eval_dialogmem_aeqa.yaml'}")
        print(f"Wrote configs to {third_party / 'cfg' / 'eval_dialogmem_goatbench.yaml'}")


if __name__ == "__main__":
    main()
