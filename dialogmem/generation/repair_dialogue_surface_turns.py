#!/usr/bin/env python3
"""
Re-generate spoken text only for turns flagged by surface_validation (major / critical).

- Merges structured_turns + turns from dialogue_metadata.json into full rows.
- Expands indices to include dynamic_misstatement ↔ dynamic_correction pairs.
- Reuses per-turn LLM routing (surface_regenerate_one_turn_text).
- After each repair pass, re-runs surface validation only on regenerated turn indices, then merges
  into the prior combined_issues (full pass still runs at the start of each pass to pick targets).
- Rebuilds timeline via build_unified_timeline.

Usage:
  cd .../goals
  python repair_dialogue_surface_turns.py --episode_dir /path/to/benchmark/Dd4bFSTQ8gi_0_13g
  python repair_dialogue_surface_turns.py --dialogue_json path/to/dialogue_metadata.json --max_passes 2
  python repair_dialogue_surface_turns.py --benchmark_dir /path/to/benchmark --max_episodes 0
  python repair_dialogue_surface_turns.py --benchmark_dir ... --quiet   # stderr progress off
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

def _progress_prefix(label: Optional[str]) -> str:
    return f"{label}: " if label else ""


def _progress_log(quiet: bool, label: Optional[str], msg: str) -> None:
    if quiet:
        return
    print(f"{_progress_prefix(label)}{msg}", file=sys.stderr, flush=True)


def _format_idx_list(idxs: List[int], max_show: int = 14) -> str:
    if len(idxs) <= max_show:
        return str(idxs)
    return str(idxs[:max_show]) + f" … +{len(idxs) - max_show} more"


from generate_metadata_dialogue import (
    OpenAIChatUsageTotals,
    _approx_openai_chat_cost_usd,
    _format_llm_usage_line,
    blocking_indices_from_surface_validation,
    build_llm_person_context,
    build_unified_timeline,
    expand_surface_repair_indices,
    index_objects,
    load_household_persona,
    merge_structured_with_enriched_turns,
    merge_surface_validation_after_repair,
    parse_start_datetime,
    resolve_openai_api_key,
    run_surface_hallucination_validation,
    surface_regenerate_one_turn_text,
    surface_repair_llm_feedback_for_turn,
    surface_validation_has_blocking_issues,
    strip_internal_fields_for_timeline,
    turns_enriched_to_transcript_txt,
)


def _load_dialogue_metadata(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _member_style_from_members(members: List[Dict[str, Any]]) -> Dict[str, str]:
    ms: Dict[str, str] = {}
    for m in members:
        pid = m.get("person_id")
        if pid:
            ms[str(pid)] = str(m.get("speech_style") or "")
    return ms


def repair_one_dialogue_file(
    dialogue_path: Path,
    *,
    episode_dir: Path,
    profiles_dir: Path,
    api_key: str,
    model: str,
    revalidate_mode: str,
    max_passes: int,
    dry_run: bool,
    fps: float,
    max_frames: Optional[int],
    start_datetime: Optional[str],
    force_robot_llm: bool,
    write_sidecar: bool,
    skip_clean_episodes: bool,
    progress_label: Optional[str] = None,
    quiet: bool = False,
) -> Tuple[bool, str]:
    ep_name = dialogue_path.parent.name
    _progress_log(quiet, progress_label, f"start ({ep_name}, {revalidate_mode})")
    data = _load_dialogue_metadata(dialogue_path)
    structured = data.get("structured_turns") or []
    turns_enriched = data.get("turns") or []
    if not structured or not turns_enriched:
        return False, "missing structured_turns or turns"
    try:
        rows = merge_structured_with_enriched_turns(structured, turns_enriched)
    except ValueError as e:
        return False, str(e)

    meta_path = Path(data.get("metadata_source") or (episode_dir / "episode_object_social_metadata_with_perceptual.json"))
    if not meta_path.is_file():
        return False, f"missing metadata: {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    objects_by_id = index_objects(meta)

    scene_id = str(data.get("scene_id") or meta.get("scene_id") or "")
    if not scene_id:
        return False, "missing scene_id"
    id_to_name, members = load_household_persona(profiles_dir, scene_id)
    member_style = _member_style_from_members(members)
    person_ctx = data.get("household_person_context") or build_llm_person_context(
        id_to_name, members
    )
    speaker_pool = data.get("options", {}).get("speaker_pool")
    if not isinstance(speaker_pool, list):
        speaker_pool = [str(m.get("person_id")) for m in members if m.get("person_id")]

    ep_info_path = episode_dir / "episode_info.json"
    if not ep_info_path.is_file():
        return False, f"missing {ep_info_path}"
    ep_info = json.loads(ep_info_path.read_text(encoding="utf-8"))
    path_wp = ep_info.get("path_waypoints_3d") or []
    total_frames = max_frames if max_frames is not None else max(1, len(path_wp))
    start_dt = parse_start_datetime(start_datetime)

    usage = OpenAIChatUsageTotals()
    repair_log: List[Dict[str, Any]] = []
    latest_sv: Optional[Dict[str, Any]] = None

    for pass_i in range(max_passes):
        _progress_log(
            quiet,
            progress_label,
            f"pass {pass_i + 1}/{max_passes} — running surface validation…",
        )
        sv = run_surface_hallucination_validation(
            rows,
            meta,
            members,
            id_to_name,
            mode=revalidate_mode,
            api_key=api_key,
            model=model,
            speaker_pool=[str(x) for x in speaker_pool],
            objects_by_id=objects_by_id,
            usage_totals=usage,
        )
        if sv is None:
            return False, "surface validation returned None"
        latest_sv = sv
        before = dict((sv.get("combined_summary") or {}))
        raw_idx = blocking_indices_from_surface_validation(sv)
        if not raw_idx:
            repair_log.append({"pass": pass_i + 1, "status": "clean", "summary": before})
            _progress_log(
                quiet,
                progress_label,
                f"pass {pass_i + 1} — clean (major={before.get('major', 0)} critical={before.get('critical', 0)})",
            )
            if skip_clean_episodes:
                _progress_log(
                    quiet,
                    progress_label,
                    "[skip_clean] no major/critical — leaving files unchanged.",
                )
                return True, "skipped_clean (no major/critical; no file write)"
            break
        expanded = expand_surface_repair_indices(rows, raw_idx)
        sv_before_regen = sv
        repair_log.append(
            {
                "pass": pass_i + 1,
                "status": "regenerate",
                "raw_indices": sorted(raw_idx),
                "expanded_indices": expanded,
                "before_summary": before,
            }
        )
        _progress_log(
            quiet,
            progress_label,
            f"pass {pass_i + 1} — major={before.get('major', 0)} critical={before.get('critical', 0)} "
            f"→ regenerate {len(expanded)} turn(s) idx={_format_idx_list(expanded)}",
        )
        for ni, idx in enumerate(expanded, start=1):
            _progress_log(
                quiet,
                progress_label,
                f"  LLM turn {ni}/{len(expanded)} (idx={idx})…",
            )
            fb = surface_repair_llm_feedback_for_turn(
                sv, idx, raw_flagged_indices=raw_idx
            )
            new_text = surface_regenerate_one_turn_text(
                rows,
                idx,
                api_key=api_key,
                model=model,
                person_context=person_ctx,
                member_style=member_style,
                usage_totals=usage,
                force_llm_for_robot_template_kinds=force_robot_llm,
                surface_validation_feedback=fb or None,
            )
            if new_text:
                rows[idx]["text"] = new_text
        _progress_log(quiet, progress_label, f"pass {pass_i + 1} — re-validating repaired turns only…")
        sv2_partial = run_surface_hallucination_validation(
            rows,
            meta,
            members,
            id_to_name,
            mode=revalidate_mode,
            api_key=api_key,
            model=model,
            speaker_pool=[str(x) for x in speaker_pool],
            objects_by_id=objects_by_id,
            usage_totals=usage,
            only_turn_indices=set(expanded),
        )
        sv2 = merge_surface_validation_after_repair(
            sv_before_regen, sv2_partial, set(expanded)
        )
        after = dict((sv2 or {}).get("combined_summary") or {})
        repair_log[-1]["after_summary"] = after
        latest_sv = sv2
        data["surface_validation"] = sv2
        _progress_log(
            quiet,
            progress_label,
            f"pass {pass_i + 1} — after repair major={after.get('major', 0)} critical={after.get('critical', 0)}",
        )
        if not surface_validation_has_blocking_issues(sv2):
            break

    if latest_sv is not None:
        data["surface_validation"] = latest_sv

    _progress_log(quiet, progress_label, "rebuilding timeline…")
    timeline_turns = strip_internal_fields_for_timeline(rows)
    timeline, turns_out = build_unified_timeline(
        path_wp,
        timeline_turns,
        total_frames=total_frames,
        fps=fps,
        start_datetime=start_dt,
        path_poses_full=ep_info.get("path_poses"),
    )
    data["turns"] = turns_out
    data["timeline"] = timeline
    existing = data.get("surface_validation_turn_repair") or []
    if not isinstance(existing, list):
        existing = []
    data["surface_validation_turn_repair"] = existing + repair_log
    data.setdefault("options", {})
    if usage.requests > 0:
        prev = data["options"].get("llm_usage") or {}
        if isinstance(prev, dict):
            data["options"]["llm_usage"] = {
                "requests": int(prev.get("requests", 0) or 0) + usage.requests,
                "prompt_tokens": int(prev.get("prompt_tokens", 0) or 0) + usage.prompt_tokens,
                "completion_tokens": int(prev.get("completion_tokens", 0) or 0)
                + usage.completion_tokens,
                "total_tokens": int(prev.get("total_tokens", 0) or 0) + usage.total_tokens,
            }
        else:
            data["options"]["llm_usage"] = usage.to_dict()
        est = _approx_openai_chat_cost_usd(
            model, usage.prompt_tokens, usage.completion_tokens
        )
        if est is not None:
            prev_usd = float(data["options"].get("llm_usage_estimated_usd") or 0)
            data["options"]["llm_usage_estimated_usd"] = round(prev_usd + est, 6)

    msg = f"passes={len(repair_log)} llm_requests+={usage.requests}"
    if dry_run:
        _progress_log(quiet, progress_label, f"[dry_run] would write dialogue_metadata + txt; {msg}")
        return True, msg

    dialogue_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    if write_sidecar:
        stem = dialogue_path.parent.name
        side = dialogue_path.parent / f"{stem}_surface_validation.json"
        if data.get("surface_validation") is not None:
            side.write_text(
                json.dumps(data["surface_validation"], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    txt_path = dialogue_path.parent / f"{dialogue_path.parent.name}_dialogue.txt"
    if txt_path.parent.is_dir():
        txt_path.write_text(turns_enriched_to_transcript_txt(turns_out), encoding="utf-8")
    _progress_log(quiet, progress_label, f"done — wrote {dialogue_path.name} ({msg})")
    if usage.requests > 0:
        _progress_log(
            quiet,
            progress_label,
            f"[llm_cost] {_format_llm_usage_line(model, usage)}",
        )
    return True, msg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Repair dialogue surface for major/critical validation turns")
    p.add_argument("--episode_dir", type=str, default=None, help="Episode folder with dialogue_metadata.json")
    p.add_argument("--dialogue_json", type=str, default=None, help="Explicit path to dialogue_metadata.json")
    p.add_argument("--benchmark_dir", type=str, default=None, help="Run all episodes under this dir")
    p.add_argument("--max_episodes", type=int, default=0, help="0 = all (with --benchmark_dir)")
    p.add_argument(
        "--profiles_dir",
        type=str,
        default=None,
        help="Scene profiles (default: goals/scene_memory_profiles)",
    )
    p.add_argument("--openai_api_key", type=str, default=None)
    p.add_argument(
        "--model",
        type=str,
        default="gpt-5.4-mini",
        help="OpenAI chat model (e.g. gpt-5.4-mini, gpt-4.1-mini, gpt-4o-mini)",
    )
    p.add_argument(
        "--revalidate_mode",
        type=str,
        default="all",
        help="off | rules | llm | all (same as generate_metadata_dialogue --surface_validate)",
    )
    p.add_argument("--max_passes", type=int, default=3)
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--start_datetime", type=str, default=None)
    p.add_argument(
        "--no_force_robot_llm",
        action="store_true",
        help="Use template-only for robot turns outside the usual robot LLM kinds (not recommended for repair)",
    )
    p.add_argument("--no_sidecar", action="store_true", help="Do not write *_surface_validation.json")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument(
        "--skip_clean",
        action="store_true",
        help=(
            "If first validation has no major/critical turns, skip timeline rebuild and "
            "do not write dialogue_metadata.json (saves time/API vs default)."
        ),
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress lines (errors and final summary still print)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api_key = resolve_openai_api_key(args.openai_api_key)
    if not api_key:
        print("No OpenAI API key (env, --openai_api_key, or goals/.openai_key).", file=sys.stderr)
        sys.exit(1)
    profiles_dir = Path(args.profiles_dir or (SCRIPT_DIR / "scene_memory_profiles")).resolve()

    jobs: List[Tuple[Path, Path]] = []
    if args.dialogue_json:
        dj = Path(args.dialogue_json).resolve()
        ep = dj.parent
        jobs.append((dj, ep))
    elif args.episode_dir:
        ep = Path(args.episode_dir).resolve()
        dj = ep / "dialogue_metadata.json"
        jobs.append((dj, ep))
    elif args.benchmark_dir:
        root = Path(args.benchmark_dir).resolve()
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            dj = d / "dialogue_metadata.json"
            if dj.is_file():
                jobs.append((dj, d))
        if args.max_episodes > 0:
            jobs = jobs[: args.max_episodes]
    else:
        print("Provide --episode_dir, --dialogue_json, or --benchmark_dir", file=sys.stderr)
        sys.exit(1)

    n_jobs = len(jobs)
    quiet = bool(args.quiet)
    if not quiet:
        print(
            f"[repair_dialogue_surface_turns] {n_jobs} episode(s), model={args.model}, "
            f"max_passes={max(1, int(args.max_passes))}, skip_clean={bool(args.skip_clean)}",
            file=sys.stderr,
            flush=True,
        )

    ok = fail = 0
    for ji, (dialogue_path, episode_dir) in enumerate(jobs, start=1):
        progress_label = f"[{ji}/{n_jobs}] {episode_dir.name}" if n_jobs > 1 else episode_dir.name
        if not dialogue_path.is_file():
            print(f"Skip (no dialogue_metadata.json): {episode_dir}", file=sys.stderr, flush=True)
            fail += 1
            continue
        good, reason = repair_one_dialogue_file(
            dialogue_path,
            episode_dir=episode_dir,
            profiles_dir=profiles_dir,
            api_key=api_key,
            model=args.model,
            revalidate_mode=args.revalidate_mode,
            max_passes=max(1, int(args.max_passes)),
            dry_run=bool(args.dry_run),
            fps=float(args.fps),
            max_frames=args.max_frames,
            start_datetime=args.start_datetime,
            force_robot_llm=not bool(args.no_force_robot_llm),
            write_sidecar=not bool(args.no_sidecar),
            skip_clean_episodes=bool(args.skip_clean),
            progress_label=progress_label,
            quiet=quiet,
        )
        if good:
            ok += 1
        else:
            print(f"Fail {dialogue_path.parent.name}: {reason}", file=sys.stderr, flush=True)
            fail += 1
    print(f"Done. ok={ok} fail={fail}", file=sys.stderr, flush=True)
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
