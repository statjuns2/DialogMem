#!/usr/bin/env python3
"""
Build phase-2 style evaluation tasks for memory benchmarks: **targets are fixed first**
(GOAT-bench objects only), then navigation instructions and QA strings are attached.

Each target row includes 3D position for navigation success (default: GOAT content position),
semantic_id when known from the episode, and optional template or LLM-generated language.

Outputs (per episode_dir by default):
  memory_eval_tasks.json — list of targets + nav + QA + eval metadata

Does not modify episode_info.json; safe to run on existing memory_benchmark_* folders.

Usage:
  cd .../goals
  python build_memory_eval_tasks.py --episode_dir /path/to/benchmark/4ok3usBNeis_0_5g
  python build_memory_eval_tasks.py --benchmark_dir /path/to/benchmark --max_targets 8
  python build_memory_eval_tasks.py --episode_dir ... --use_llm --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent

GOAT_V1_DEFAULT = Path("/path/to/workspace/goat-bench/data/datasets/goat_bench/v1")


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_goat_content(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def get_goat_meta_by_scene(goat_root: Path, splits: List[str]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """scene_id -> object_id -> { position, lang_desc, object_category } (merged across splits)."""
    scene_objects: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for split in splits:
        content_dir = goat_root / split / "content"
        if not content_dir.is_dir():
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
            by_oid = scene_objects.setdefault(scene_id, {})
            for _key, instances in goals.items():
                if not isinstance(instances, list):
                    instances = (
                        [instances]
                        if isinstance(instances, dict) and instances.get("object_id")
                        else []
                    )
                for inst in instances:
                    if not isinstance(inst, dict):
                        continue
                    oid = inst.get("object_id")
                    if not isinstance(oid, str) or not oid:
                        continue
                    lang = inst.get("lang_desc")
                    if not isinstance(lang, str) or not lang.strip():
                        continue
                    pos = inst.get("position")
                    if not isinstance(pos, list) or len(pos) < 3:
                        continue
                    if oid in by_oid:
                        continue
                    by_oid[oid] = {
                        "position": [float(pos[0]), float(pos[1]), float(pos[2])],
                        "lang_desc": lang.strip(),
                        "object_category": inst.get("object_category"),
                    }
    return scene_objects


def _snippet(text: str, max_len: int = 120) -> str:
    t = (text or "").strip().replace("\n", " ")
    if len(t) <= max_len:
        return t
    return t[: max_len - 3].rsplit(" ", 1)[0] + "..."


def _category_from_object_id(oid: str) -> str:
    if "_" in oid:
        return oid.rsplit("_", 1)[0].replace("_", " ")
    return oid


def collect_episode_signals(
    ep: Dict[str, Any], object_id: str
) -> Dict[str, Any]:
    """semantic_id, room_id, label from phase1 / facts / observed_list."""
    out: Dict[str, Any] = {"object_id": object_id}
    for g in ep.get("phase1_goals") or []:
        if isinstance(g, dict) and g.get("object_id") == object_id:
            if g.get("semantic_id") is not None:
                out["semantic_id"] = int(g["semantic_id"])
            if g.get("label"):
                out["episode_label"] = g["label"]
            break
    if "semantic_id" not in out:
        for row in (ep.get("facts_table") or []):
            if isinstance(row, dict) and row.get("object_id") == object_id:
                sid = row.get("semantic_id")
                if sid is not None:
                    out["semantic_id"] = int(sid)
                if row.get("room_id"):
                    out["room_id"] = row["room_id"]
                break
    if "semantic_id" not in out:
        for o in ep.get("observed_list") or []:
            if isinstance(o, dict) and o.get("object_id") == object_id:
                sid = o.get("semantic_id")
                if sid is not None:
                    out["semantic_id"] = int(sid)
                if o.get("room_id"):
                    out["room_id"] = o["room_id"]
                if o.get("label") and "episode_label" not in out:
                    out["episode_label"] = o.get("label")
                break
    return out


def enumerate_goat_targets_for_episode(
    ep: Dict[str, Any],
    goat_by_oid: Dict[str, Dict[str, Any]],
    *,
    include_phase1: bool,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Ordered candidates: phase2_goal_candidates (shuffled), then optional phase1 goals."""
    out: List[Dict[str, Any]] = []

    p2 = [dict(x) for x in (ep.get("phase2_goal_candidates") or []) if isinstance(x, dict)]
    p2 = [x for x in p2 if x.get("object_id") in goat_by_oid]
    rng.shuffle(p2)
    for row in p2:
        oid = row["object_id"]
        out.append(
            {
                "object_id": oid,
                "source": "phase2_candidate",
                "phase1_goal_id": None,
                "episode_hint_position": row.get("position"),
            }
        )

    if include_phase1:
        phase1_goals = [g for g in (ep.get("phase1_goals") or []) if isinstance(g, dict)]
        phase1_ids_list = [g.get("object_id") for g in phase1_goals if g.get("object_id") in goat_by_oid]
        rng.shuffle(phase1_ids_list)
        gid_map = ep.get("goal_id_to_object_id") or {}
        inv = {v: k for k, v in gid_map.items() if isinstance(k, str) and isinstance(v, str)}
        for oid in phase1_ids_list:
            if oid not in goat_by_oid:
                continue
            out.append(
                {
                    "object_id": oid,
                    "source": "phase1_goal",
                    "phase1_goal_id": inv.get(oid),
                    "episode_hint_position": next(
                        (g.get("position") for g in phase1_goals if g.get("object_id") == oid), None
                    ),
                }
            )
    return out


def template_navigation_instruction(oid: str, lang_desc: str) -> str:
    cat = _category_from_object_id(oid)
    snip = _snippet(lang_desc, 100)
    return f'Go to the {cat} described as: "{snip}"'


def template_qa(oid: str, lang_desc: str) -> Tuple[str, str, str]:
    """Returns (question_en, gold_object_id, gold_answer_short_nl)."""
    snip = _snippet(lang_desc, 160)
    q = (
        f'Using memory from this episode (not current view alone), which object_id corresponds to '
        f'the GOAT object described as: "{snip}"? Answer with the object_id token.'
    )
    cat = _category_from_object_id(oid)
    nl = f"The {cat} matching that description ({oid})."
    return q, oid, nl


def load_openai_key() -> Optional[str]:
    import os

    k = os.environ.get("OPENAI_API_KEY")
    if k:
        return k
    p = SCRIPT_DIR / ".openai_key"
    if p.is_file():
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        if lines and lines[0].strip():
            return lines[0].strip()
    return None


def llm_refine_tasks(
    targets_payload: List[Dict[str, Any]],
    episode_stem: str,
    model: str,
    temperature: float,
) -> Optional[List[Dict[str, Any]]]:
    """Optional: rewrite navigation.instruction_en and qa.question_en / gold_answer_nl per target_id."""
    api_key = load_openai_key()
    if not api_key:
        print("[build_memory_eval_tasks] No API key; skipping --use_llm", file=sys.stderr)
        return None
    try:
        from openai import OpenAI
    except ImportError:
        print("[build_memory_eval_tasks] openai package missing", file=sys.stderr)
        return None

    system = """You refine evaluation tasks for a robot memory benchmark.
You receive a JSON array of targets; each has target_id, object_id, goat_lang_desc, template_navigation_instruction, template_qa.
Rules:
- Keep the SAME object_id as the only correct navigation/QA target.
- Produce natural English: navigation_instruction (imperative, memory-grounded where appropriate),
  qa_question (should require episode memory to answer, not vision alone), qa_gold_answer_nl (no object_id token; short phrase).
- Output ONLY a JSON array of objects: {"target_id": "...", "navigation_instruction": "...", "qa_question": "...", "qa_gold_answer_nl": "..."}
"""
    client = OpenAI(api_key=api_key)
    user = json.dumps(targets_payload, ensure_ascii=False, indent=2)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=2500,
    )
    raw = (resp.choices[0].message.content or "").strip()
    m = re.search(r"\[[\s\S]*\]", raw)
    arr = json.loads(m.group(0) if m else raw)
    if not isinstance(arr, list):
        return None
    return arr


def build_tasks_for_episode_dir(
    ep_dir: Path,
    goat_root: Path,
    goat_splits: List[str],
    *,
    max_targets: int,
    include_phase1: bool,
    seed: int,
    success_radius_m: float,
    use_llm: bool,
    llm_model: str,
    llm_temperature: float,
    out_path: Optional[Path] = None,
) -> Optional[Path]:
    ep_path = ep_dir / "episode_info.json"
    raw = load_json(ep_path)
    if not raw:
        print(f"Missing episode_info.json: {ep_dir}", file=sys.stderr)
        return None
    scene_id = raw.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id:
        print(f"Missing scene_id in {ep_path}", file=sys.stderr)
        return None

    goat_index = get_goat_meta_by_scene(goat_root, goat_splits)
    goat_by_oid = goat_index.get(scene_id) or {}
    if not goat_by_oid:
        print(f"No GOAT objects for scene {scene_id} under {goat_root} splits={goat_splits}", file=sys.stderr)
        return None

    rng = random.Random(seed)
    candidates = enumerate_goat_targets_for_episode(
        raw, goat_by_oid, include_phase1=include_phase1, rng=rng
    )
    if max_targets > 0:
        candidates = candidates[:max_targets]

    if not candidates:
        print(f"No GOAT-filtered targets in {ep_dir}", file=sys.stderr)
        return None

    targets_out: List[Dict[str, Any]] = []
    llm_batch: List[Dict[str, Any]] = []

    for i, c in enumerate(candidates):
        oid = c["object_id"]
        gmeta = goat_by_oid[oid]
        lang = gmeta["lang_desc"]
        pos_eval = list(gmeta["position"])
        sig = collect_episode_signals(raw, oid)

        tid = f"{ep_dir.name}_t{i}"
        nav_t = template_navigation_instruction(oid, lang)
        q_t, gold_id, nl_t = template_qa(oid, lang)

        row: Dict[str, Any] = {
            "target_id": tid,
            "object_id": oid,
            "goat": {
                "lang_desc": lang,
                "object_category": gmeta.get("object_category"),
                "position_3d": pos_eval,
            },
            "source": c["source"],
            "phase1_goal_id": c.get("phase1_goal_id"),
            "episode_signals": {k: v for k, v in sig.items() if k != "object_id"},
            "evaluation": {
                "position_3d": pos_eval,
                "success_radius_m": success_radius_m,
                "success_metric": "euclidean_distance_m_xyz",
            },
            "navigation": {
                "instruction_en": nav_t,
                "memory_dependent": True,
            },
            "qa": {
                "question_en": q_t,
                "gold_object_id": gold_id,
                "gold_answer_nl": nl_t,
            },
        }
        targets_out.append(row)
        llm_batch.append(
            {
                "target_id": tid,
                "object_id": oid,
                "goat_lang_desc": lang,
                "template_navigation_instruction": nav_t,
                "template_qa": q_t,
            }
        )

    if use_llm:
        refined = llm_refine_tasks(llm_batch, ep_dir.name, llm_model, llm_temperature)
        if refined:
            by_id = {x.get("target_id"): x for x in refined if isinstance(x, dict)}
            for row in targets_out:
                r = by_id.get(row["target_id"])
                if not r:
                    continue
                if r.get("navigation_instruction"):
                    row["navigation"]["instruction_en"] = str(r["navigation_instruction"]).strip()
                    row["navigation"]["llm_refined"] = True
                if r.get("qa_question"):
                    row["qa"]["question_en"] = str(r["qa_question"]).strip()
                if r.get("qa_gold_answer_nl"):
                    row["qa"]["gold_answer_nl"] = str(r["qa_gold_answer_nl"]).strip()
                    row["qa"]["llm_refined"] = True

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "episode_stem": ep_dir.name,
        "episode_dir": str(ep_dir.resolve()),
        "scene_id": scene_id,
        "scene_dataset_config": raw.get("scene_dataset_config"),
        "start_position": raw.get("start_position"),
        "start_rotation": raw.get("start_rotation"),
        "path_poses_ref": "episode_info.path_poses",
        "path_waypoints_3d_ref": "episode_info.path_waypoints_3d",
        "goat": {"root": str(goat_root.resolve()), "splits": goat_splits},
        "generation": {
            "seed": seed,
            "max_targets": max_targets,
            "include_phase1": include_phase1,
            "use_llm": use_llm,
            "llm_model": llm_model if use_llm else None,
        },
        "evaluation_notes": (
            "Navigation success: agent final position within success_radius_m of evaluation.position_3d "
            "(GOAT object center). Uses Habitat world XYZ."
        ),
        "targets": targets_out,
    }

    out = out_path or (ep_dir / "memory_eval_tasks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(targets_out)} targets -> {out}", file=sys.stderr)
    return out


def discover_episode_dirs(benchmark_dir: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(benchmark_dir.iterdir()):
        if p.is_dir() and (p / "episode_info.json").is_file():
            out.append(p)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build memory_eval_tasks.json with GOAT-only targets + nav/QA")
    p.add_argument("--episode_dir", type=str, default=None)
    p.add_argument("--benchmark_dir", type=str, default=None)
    p.add_argument("--goat_root", type=str, default=str(GOAT_V1_DEFAULT))
    p.add_argument(
        "--goat_splits",
        type=str,
        default="val_seen,val_unseen",
        help="Comma-separated splits (same as build_memory_benchmark)",
    )
    p.add_argument("--max_targets", type=int, default=12, help="Cap targets per episode; 0 = no cap")
    p.add_argument("--include_phase1", action="store_true", help="Also add phase1 GOAT goals as targets")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--success_radius_m", type=float, default=1.0)
    p.add_argument("--out", type=str, default=None, help="Output path when using --episode_dir")
    p.add_argument("--use_llm", action="store_true", help="Refine instructions/QA with OpenAI")
    p.add_argument("--model", type=str, default="gpt-4o")
    p.add_argument("--llm_temperature", type=float, default=0.3)
    p.add_argument(
        "--write_index",
        type=str,
        default=None,
        help="When using --benchmark_dir, optional path for summary index JSON",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    goat_root = Path(args.goat_root).resolve()
    splits = [s.strip() for s in args.goat_splits.split(",") if s.strip()]

    if args.episode_dir:
        ep_dirs = [Path(args.episode_dir).resolve()]
    elif args.benchmark_dir:
        ep_dirs = discover_episode_dirs(Path(args.benchmark_dir).resolve())
    else:
        print("Provide --episode_dir or --benchmark_dir", file=sys.stderr)
        sys.exit(1)

    max_t = args.max_targets
    ok = 0
    index_rows: List[Dict[str, Any]] = []

    for ep_dir in ep_dirs:
        out_p = Path(args.out).resolve() if args.out and len(ep_dirs) == 1 else None
        path = build_tasks_for_episode_dir(
            ep_dir,
            goat_root,
            splits,
            max_targets=max_t,
            include_phase1=args.include_phase1,
            seed=args.seed,
            success_radius_m=args.success_radius_m,
            use_llm=args.use_llm,
            llm_model=args.model,
            llm_temperature=args.llm_temperature,
            out_path=out_p,
        )
        if path:
            ok += 1
            data = load_json(path)
            index_rows.append(
                {
                    "episode_dir": str(ep_dir),
                    "memory_eval_tasks": str(path),
                    "n_targets": len((data or {}).get("targets") or []),
                    "scene_id": (data or {}).get("scene_id"),
                }
            )

    if args.benchmark_dir and args.write_index:
        ip = Path(args.write_index).resolve()
        ip.parent.mkdir(parents=True, exist_ok=True)
        ip.write_text(
            json.dumps(
                {
                    "benchmark_dir": str(Path(args.benchmark_dir).resolve()),
                    "episodes_ok": ok,
                    "episodes_total": len(ep_dirs),
                    "items": index_rows,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Index -> {ip}", file=sys.stderr)

    if ok == 0:
        sys.exit(1)
    print(f"Done. episodes_ok={ok}/{len(ep_dirs)}", file=sys.stderr)


if __name__ == "__main__":
    main()
