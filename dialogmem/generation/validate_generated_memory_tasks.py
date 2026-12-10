#!/usr/bin/env python3
"""
Validate generated navigation / QA tasks for hallucinations.

Two validation modes:
- rule-based: always available, fast
- llm-based: optional OpenAI review for supported / unsupported / uncertain judgment

Usage:
  python validate_generated_memory_tasks.py --episode_dir /path/to/benchmark/4ok3usBNeis_0_5g
  python validate_generated_memory_tasks.py --episode_dir ... --task navigation
  python validate_generated_memory_tasks.py --episode_dir ... --use_llm --model gpt-4.1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from generate_navigation_instructions import (
    SCRIPT_DIR,
    load_dialogue_data,
    load_episode_object_memory_metadata,
    load_facts_table,
    load_household_persona,
    load_json,
    load_openai_api_key,
)
from memory_task_validation import build_validation_context, run_task_surface_validation


def validate_task_file(
    ep_dir: Path,
    task: str,
    use_llm: bool,
    model: str,
) -> Dict[str, Any]:
    dialogue = load_dialogue_data(ep_dir) or {}
    episode_info = load_json(ep_dir / "episode_info.json") or {}
    facts = load_facts_table(ep_dir)
    scene_id = episode_info.get("scene_id", "")
    persona = load_household_persona(SCRIPT_DIR / "scene_memory_profiles", scene_id)
    memory_metadata = load_episode_object_memory_metadata(ep_dir) or {}
    context = build_validation_context(dialogue, episode_info, facts, persona, memory_metadata)
    path = ep_dir / ("navigation_instructions.json" if task == "navigation" else "qa.json")
    data = load_json(path) or {}
    key = "instructions" if task == "navigation" else "qa"
    items = data.get(key) or []
    api_key = load_openai_api_key() if use_llm else None
    validation, total_llm_usage = run_task_surface_validation(
        items,
        task=task,
        context=context,
        mode="all" if use_llm else "rules",
        api_key=api_key,
        model=model,
    )

    report = {
        "task": task,
        "episode": ep_dir.name,
        "source_file": path.name,
        "summary": (validation or {}).get("combined_summary") or {
            "critical": 0,
            "major": 0,
            "warning": 0,
            "info": 0,
        },
        "validation": validation,
    }
    if total_llm_usage:
        report["llm_validation_usage"] = total_llm_usage
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated navigation / QA tasks for hallucinations")
    parser.add_argument("--episode_dir", required=True, type=str)
    parser.add_argument("--task", choices=("navigation", "qa", "both"), default="both")
    parser.add_argument("--use_llm", action="store_true", help="Use OpenAI to review each generated item")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model for LLM validation")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path (default: episode_dir/task_validation_report.json)")
    args = parser.parse_args()

    ep_dir = Path(args.episode_dir).resolve()
    if not ep_dir.is_dir():
        print(f"Not a directory: {ep_dir}", file=sys.stderr)
        sys.exit(1)

    tasks = ["navigation", "qa"] if args.task == "both" else [args.task]
    reports = [validate_task_file(ep_dir, task, args.use_llm, args.model) for task in tasks]
    payload = {"episode": ep_dir.name, "reports": reports}
    out_path = Path(args.out) if args.out else ep_dir / "task_validation_report.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote validation report to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
