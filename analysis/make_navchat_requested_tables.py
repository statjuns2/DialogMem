#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


ROOT = Path("/path/to/workspace")
sys.path.insert(0, str(ROOT / "3D-Mem"))

from src.dialogue_grounding_filter import filter_dialogue_grounded_qa_items

DEFAULT_BENCHMARK_DIR = (
    ROOT
    / "/path/to/benchmark"
)
DEFAULT_RESULTS_DIR = ROOT / "3D-Mem/results_smoke"
DEFAULT_VERB_CSV = (
    ROOT
    / "3D-Mem/results_analysis/navchat_memory_suite_keyframe_delayed_dynamic/qa_verbalization_full/qa_full_verbalization_features.csv"
)


METHODS = [
    ("Dialogue", "exp_eval_navchat_memory_suite_dialogue"),
    ("Frames", "exp_eval_navchat_memory_suite_frames"),
    ("Frames+Dialogue", "exp_eval_navchat_memory_suite_frames_dialogue"),
    # ("3D-Mem+Dial", "exp_eval_navchat_memory_suite_3dmem"),
    # ("3D-Mem", "exp_eval_navchat_memory_suite_3dmem_no_dialogue"),
    ("3D-Mem+Dial", "exp_eval_navchat_memory_suite_3dmem_lowlevel"),
    ("3D-Mem", "exp_eval_navchat_memory_suite_3dmem_no_dialogue"),
    ("ConceptGraph+Dial", "exp_eval_navchat_memory_suite_conceptgraph"),
    ("ConceptGraph", "exp_eval_navchat_memory_suite_conceptgraph_no_dialogue"),
    # ("Object-Mem", "exp_eval_navchat_memory_suite_object_memory_simple"),
    # ("Oracle", "exp_eval_navchat_memory_suite_object_memory_oracle_frame_pose")
    
    # ("ConceptGraph_frontier_subset_small", "exp_eval_navchat_memory_suite_conceptgraph_frontier_subset_small"),
    # ("ConceptGraph_wofrontier_subset_small", "exp_eval_navchat_memory_suite_conceptgraph_subset_small"),
]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _item_list(data: Any, key: str) -> List[Dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get(key), list):
        return [x for x in data[key] if isinstance(x, dict)]
    return []


def _mean(values: Iterable[float]) -> Optional[float]:
    vals = list(values)
    return mean(vals) if vals else None


def _score(value: Optional[float]) -> str:
    if value is None:
        return "--"
    return f"{value:.1f}"


def _pct(value: Optional[float]) -> str:
    if value is None:
        return "--"
    return f"{value * 100.0:.1f}"


def _result_path(exp_dir: Path, stem: str) -> Path:
    return exp_dir / f"{stem}.json"


def _load_results(exp_dir: Path, stem: str) -> List[Dict[str, Any]]:
    path = _result_path(exp_dir, stem)
    if path.exists():
        data = _load_json(path)
        return data if isinstance(data, list) else []

    rows: List[Dict[str, Any]] = []
    shard_paths = sorted(exp_dir.glob(f"{stem}_shard_*.json"))
    for shard_path in shard_paths:
        data = _load_json(shard_path)
        if isinstance(data, list):
            rows.extend(x for x in data if isinstance(x, dict))
    return rows


def _dedupe_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("episode")), str(row.get("spec_id")))
        if not key[0] or not key[1]:
            continue
        deduped[key] = row
    return list(deduped.values())


def _load_manifest(path: str) -> Dict[str, Set[Tuple[str, str]]]:
    if not path:
        return {"qa": set(), "nav": set()}
    data = _load_json(Path(path))
    out: Dict[str, Set[Tuple[str, str]]] = {"qa": set(), "nav": set()}
    for task in ("qa", "nav"):
        for row in data.get(task) or []:
            episode = row.get("episode")
            spec_id = row.get("spec_id")
            if episode and spec_id:
                out[task].add((str(episode), str(spec_id)))
    return out


def _filter_rows_by_manifest(rows: List[Dict[str, Any]], allowed: Set[Tuple[str, str]]) -> List[Dict[str, Any]]:
    if not allowed:
        return rows
    out = []
    for row in rows:
        key = (str(row.get("episode")), str(row.get("spec_id")))
        if key in allowed:
            out.append(row)
    return out


def _cue_bucket(cue: Dict[str, Any]) -> str:
    if bool(cue.get("compositional")):
        return "compositional"
    domains = [str(x) for x in (cue.get("domains") or [])]
    if not domains:
        return "unknown"
    if len(domains) == 1:
        return domains[0]
    return "compositional"


DOMAIN_ABBR = {
    "perceptual": "P",
    "episodic": "E",
    "social": "S",
}


def _retrieval_domain_combo(cue: Dict[str, Any]) -> str:
    domains = [str(x) for x in (cue.get("domains") or []) if str(x)]
    if not domains:
        return "U"
    order = {"episodic": 0, "perceptual": 1, "social": 2}
    unique_domains = sorted(set(domains), key=lambda d: order.get(d, 99))
    return "+".join(DOMAIN_ABBR.get(domain, domain[:1].upper()) for domain in unique_domains)


def _answer_domain_abbr(item: Dict[str, Any]) -> str:
    answer_domain = str(item.get("answer_domain") or item.get("answer_type") or "unknown")
    return DOMAIN_ABBR.get(answer_domain, answer_domain[:1].upper())


def _normalize_evidence_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _object_category(object_id: str) -> str:
    object_id = str(object_id or "")
    if "_" not in object_id:
        return object_id
    return object_id.rsplit("_", 1)[0]


def _evidence_text_set(rows: Any) -> Tuple[str, ...]:
    if not isinstance(rows, list):
        return ()
    return tuple(
        sorted(
            {
                normalized
                for row in rows
                if isinstance(row, dict)
                for normalized in [_normalize_evidence_text(row.get("evidence_text") or "")]
                if normalized
            }
        )
    )


def _ambiguity_mode(mode: str) -> str:
    mode = str(mode or "retrieval_cue").strip().lower()
    aliases = {
        "off": "none",
        "false": "none",
        "disabled": "none",
        "cue": "retrieval_cue",
        "retrieval": "retrieval_cue",
        "text": "exact_text",
        "exact": "exact_text",
        "full": "full_evidence",
    }
    return aliases.get(mode, mode)


def _qa_ambiguity_key(item: Dict[str, Any], mode: str) -> Tuple[Any, ...]:
    object_id = str(item.get("object_id_ref") or "")
    if mode == "exact_text":
        return (_normalize_evidence_text(item.get("question") or ""),)
    if mode == "retrieval_cue":
        return (
            _object_category(object_id),
            _evidence_text_set(item.get("retrieval_evidence") or []),
        )
    if mode == "full_evidence":
        return (
            _object_category(object_id),
            _evidence_text_set(item.get("retrieval_evidence") or []),
            _evidence_text_set(item.get("answer_evidence") or []),
        )
    raise ValueError(f"Unknown QA ambiguity mode: {mode}")


def _nav_ambiguity_key(item: Dict[str, Any], mode: str) -> Tuple[Any, ...]:
    object_id = str(item.get("object_id") or "")
    if mode == "exact_text":
        return (_normalize_evidence_text(item.get("instruction_en") or ""),)
    if mode in {"retrieval_cue", "full_evidence"}:
        return (
            _object_category(object_id),
            _evidence_text_set(item.get("evidence") or []),
        )
    raise ValueError(f"Unknown navigation ambiguity mode: {mode}")


def _keep_one_per_ambiguity_group(items: List[Dict[str, Any]], *, task: str, mode: str) -> List[Dict[str, Any]]:
    mode = _ambiguity_mode(mode)
    if mode == "none":
        return items
    if task == "qa":
        key_fn = _qa_ambiguity_key
        object_id_key = "object_id_ref"
    elif task == "nav":
        key_fn = _nav_ambiguity_key
        object_id_key = "object_id"
    else:
        raise ValueError(f"Unknown task: {task}")

    groups: Dict[Tuple[Any, ...], Set[str]] = {}
    for item in items:
        key = key_fn(item, mode)
        groups.setdefault(key, set()).add(str(item.get(object_id_key) or ""))
    ambiguous_keys = {key for key, object_ids in groups.items() if len(object_ids) > 1}
    if not ambiguous_keys:
        return items

    kept_keys: Set[Tuple[Any, ...]] = set()
    filtered: List[Dict[str, Any]] = []
    for item in items:
        key = key_fn(item, mode)
        if key in ambiguous_keys:
            if key in kept_keys:
                continue
            kept_keys.add(key)
        filtered.append(item)
    return filtered


def _phase1_bucket(num_goals: int) -> str:
    if num_goals <= 6:
        return "short"
    if num_goals <= 9:
        return "med"
    return "long"


def _build_benchmark_meta(
    benchmark_dir: Path,
    manifest: Optional[Dict[str, Set[Tuple[str, str]]]] = None,
    *,
    qa_ambiguity_filter: str = "retrieval_cue",
    nav_ambiguity_filter: str = "retrieval_cue",
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]], Dict[str, str]]:
    qa_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
    nav_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
    ep_bucket: Dict[str, str] = {}
    for ep_dir in sorted(p for p in benchmark_dir.iterdir() if p.is_dir()):
        episode = ep_dir.name
        info_path = ep_dir / "episode_info.json"
        num_goals = 0
        if info_path.exists():
            info = _load_json(info_path)
            phase1_goals = info.get("phase1_goals") if isinstance(info, dict) else None
            if isinstance(phase1_goals, list):
                num_goals = len(phase1_goals)
        ep_bucket[episode] = _phase1_bucket(num_goals)
        qa_path = ep_dir / "qa.json"
        if qa_path.exists():
            qa_data = _load_json(qa_path)
            dialogue_data = _load_json(ep_dir / "dialogue_metadata.json") if (ep_dir / "dialogue_metadata.json").exists() else {}
            qa_items = filter_dialogue_grounded_qa_items(_item_list(qa_data, "qa"), dialogue_data)
            qa_items = _keep_one_per_ambiguity_group(
                qa_items,
                task="qa",
                mode=qa_ambiguity_filter,
            )
            for item in qa_items:
                key = (episode, str(item.get("spec_id")))
                if manifest is not None and manifest["qa"] and key not in manifest["qa"]:
                    continue
                qa_meta[(episode, str(item.get("spec_id")))] = {
                    "cue_bucket": _cue_bucket(item.get("retrieval_cue") or {}),
                    "retrieval_domain_combo": _retrieval_domain_combo(item.get("retrieval_cue") or {}),
                    "answer_bucket": _answer_domain_abbr(item),
                    "phase1_bucket": ep_bucket[episode],
                }
        nav_path = ep_dir / "navigation_instructions.json"
        if nav_path.exists():
            nav_items = _keep_one_per_ambiguity_group(
                _item_list(_load_json(nav_path), "instructions"),
                task="nav",
                mode=nav_ambiguity_filter,
            )
            for item in nav_items:
                key = (episode, str(item.get("spec_id")))
                if manifest is not None and manifest["nav"] and key not in manifest["nav"]:
                    continue
                nav_meta[(episode, str(item.get("spec_id")))] = {
                    "cue_bucket": _cue_bucket(item.get("retrieval_cue") or {}),
                    "phase1_bucket": ep_bucket[episode],
                }
    return qa_meta, nav_meta, ep_bucket


def _build_verbalization_index(verb_csv: Path) -> Dict[Tuple[str, str], bool]:
    out = {}
    for row in _read_csv(verb_csv):
        out[(str(row["episode"]), str(row["spec_id"]))] = str(row.get("answer_evidence_verbalized") or "").strip() == "True"
    return out


def _qa_metrics(rows: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    tok = []
    llm = []
    for row in rows:
        match = row.get("match") or {}
        llm_match = row.get("llm_match") or {}
        if isinstance(match.get("token_f1"), (int, float)):
            tok.append(float(match["token_f1"]) * 100.0)
        if isinstance(llm_match.get("score_0_100"), (int, float)):
            llm.append(float(llm_match["score_0_100"]))
    return _mean(tok), _mean(llm)


def _nav_metrics(rows: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    sel = []
    geo = []
    for row in rows:
        if row.get("selection_success") is not None:
            sel.append(1.0 if row.get("selection_success") else 0.0)
        if row.get("geodesic_success") is not None:
            geo.append(1.0 if row.get("geodesic_success") else 0.0)
    return _mean(sel), _mean(geo)


def _combo_label(retrieval_bucket: str, answer_bucket: str) -> str:
    return f"{retrieval_bucket} -> {answer_bucket}"


def _filter_qa_result_rows(rows: List[Dict[str, Any]], qa_meta: Dict[Tuple[str, str], Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        key = (str(row.get("episode")), str(row.get("spec_id")))
        if key in qa_meta:
            out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the requested paper-facing tables directly from benchmark metadata and result JSON files."
    )
    parser.add_argument("--benchmark_dir", default=str(DEFAULT_BENCHMARK_DIR))
    parser.add_argument("--results_dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--verb_csv", default=str(DEFAULT_VERB_CSV))
    parser.add_argument("--item_manifest", default="")
    parser.add_argument("--output_md", default="")
    parser.add_argument(
        "--ambiguity_filter",
        default="retrieval_cue",
        choices=("none", "exact_text", "retrieval_cue", "full_evidence"),
        help="Default ambiguity filter applied before table aggregation.",
    )
    parser.add_argument(
        "--qa_ambiguity_filter",
        default="",
        choices=("", "none", "exact_text", "retrieval_cue", "full_evidence"),
        help="QA-specific ambiguity filter. Defaults to --ambiguity_filter.",
    )
    parser.add_argument(
        "--nav_ambiguity_filter",
        default="",
        choices=("", "none", "exact_text", "retrieval_cue", "full_evidence"),
        help="Navigation-specific ambiguity filter. Defaults to --ambiguity_filter.",
    )
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    results_dir = Path(args.results_dir)
    manifest = _load_manifest(args.item_manifest)
    qa_ambiguity_filter = args.qa_ambiguity_filter or args.ambiguity_filter
    nav_ambiguity_filter = args.nav_ambiguity_filter or args.ambiguity_filter
    qa_meta, nav_meta, _ = _build_benchmark_meta(
        benchmark_dir,
        manifest=manifest if args.item_manifest else None,
        qa_ambiguity_filter=qa_ambiguity_filter,
        nav_ambiguity_filter=nav_ambiguity_filter,
    )
    verb_index = _build_verbalization_index(Path(args.verb_csv))
    cue_order = ["perceptual", "episodic", "social", "compositional"]
    phase_order = ["short", "med", "long"]

    lines: List[str] = []

    # Main table
    lines.append("## Main Table Values")
    lines.append("")
    lines.append(
        f"Ambiguity filter: QA=`{qa_ambiguity_filter}`, Navigation=`{nav_ambiguity_filter}`"
    )
    lines.append("")
    lines.append("| Memory | QA Tok-F1 | QA LLM-match | Nav Sel. | Nav Geo. |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    cached_rows = {}
    for label, dirname in METHODS:
        exp_dir = results_dir / dirname
        qa_rows = _dedupe_rows(_load_results(exp_dir, "navchat_qa_results"))
        nav_rows = _dedupe_rows(_load_results(exp_dir, "navchat_nav_results"))
        if args.item_manifest:
            qa_rows = _filter_rows_by_manifest(qa_rows, manifest["qa"])
            nav_rows = _filter_rows_by_manifest(nav_rows, manifest["nav"])
        qa_rows = _filter_qa_result_rows(qa_rows, qa_meta)
        nav_rows = [row for row in nav_rows if (str(row.get("episode")), str(row.get("spec_id"))) in nav_meta]
        qa_tok, qa_llm = _qa_metrics(qa_rows)
        nav_sel, nav_geo = _nav_metrics(nav_rows)
        cached_rows[label] = (qa_rows, nav_rows)
        lines.append(f"| {label} | {_score(qa_tok)} | {_score(qa_llm)} | {_pct(nav_sel)} | {_pct(nav_geo)} |")

    # QA cue table
    lines.append("")
    lines.append("## QA Retrieval Cue Table Values (F1, LLM-match)")
    lines.append("")
    lines.append("| Memory | Metric | Perc. | Epis. | Soc. | Comp. |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for label, _ in METHODS:
        qa_rows, _ = cached_rows[label]
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in qa_rows:
            key = (str(row.get("episode")), str(row.get("spec_id")))
            meta = qa_meta.get(key)
            if not meta:
                continue
            grouped[meta["cue_bucket"]].append(row)
        tok_cells = []
        llm_cells = []
        for bucket in cue_order:
            tok, llm = _qa_metrics(grouped.get(bucket, []))
            tok_cells.append(_score(tok))
            llm_cells.append(_score(llm))
        lines.append(f"| {label} | Tok-F1 | " + " | ".join(tok_cells) + " |")
        lines.append(f"| {label} | LLM-match | " + " | ".join(llm_cells) + " |")

    # Navigation cue table
    lines.append("")
    lines.append("## Navigation Content Table Values (Selection Success, Geodesic Success)")
    lines.append("")
    lines.append("| Memory | Metric | Perc. | Epis. | Soc. | Comp. |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for label, _ in METHODS:
        _, nav_rows = cached_rows[label]
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in nav_rows:
            key = (str(row.get("episode")), str(row.get("spec_id")))
            meta = nav_meta.get(key)
            if not meta:
                continue
            grouped[meta["cue_bucket"]].append(row)
        sel_cells = []
        geo_cells = []
        for bucket in cue_order:
            sel, geo = _nav_metrics(grouped.get(bucket, []))
            sel_cells.append(_pct(sel))
            geo_cells.append(_pct(geo))
        lines.append(f"| {label} | Sel. | " + " | ".join(sel_cells) + " |")
        lines.append(f"| {label} | Geo. | " + " | ".join(geo_cells) + " |")

    # Answer-in-dialogue table
    lines.append("")
    lines.append("## Answer-in-Dialogue Table Values (QA LLM-match)")
    lines.append("")
    lines.append("| Memory | Answer evidence in dialogue | Answer evidence not in dialogue |")
    lines.append("| --- | ---: | ---: |")
    for label, _ in METHODS:
        qa_rows, _ = cached_rows[label]
        grouped = defaultdict(list)
        for row in qa_rows:
            key = (str(row.get("episode")), str(row.get("spec_id")))
            grouped[verb_index.get(key, False)].append(row)
        lines.append(
            f"| {label} | {_score(_qa_metrics(grouped.get(True, []))[1])} | {_score(_qa_metrics(grouped.get(False, []))[1])} |"
        )

    # Answer-in-dialogue by retrieval->answer combination
    combo_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for meta in qa_meta.values():
        combo_counts[(meta["retrieval_domain_combo"], meta["answer_bucket"])] += 1
    all_combos = sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))

    lines.append("")
    lines.append("## Answer-in-Dialogue by Retrieval -> Answer Combination (QA LLM-match)")
    lines.append("")
    lines.append("| Retrieval -> Answer | Answer in Dialogue | Count | " + " | ".join(label for label, _ in METHODS) + " |")
    lines.append("| --- | --- | ---: | " + " | ".join("---:" for _ in METHODS) + " |")
    for (retrieval_bucket, answer_bucket), count in all_combos:
        for verbalized in (True, False):
            row_cells = []
            row_count = 0
            for label, _ in METHODS:
                qa_rows, _ = cached_rows[label]
                filtered = []
                for row in qa_rows:
                    key = (str(row.get("episode")), str(row.get("spec_id")))
                    meta = qa_meta.get(key)
                    if not meta:
                        continue
                    if (
                        meta["retrieval_domain_combo"] == retrieval_bucket
                        and meta["answer_bucket"] == answer_bucket
                        and verb_index.get(key, False) == verbalized
                    ):
                        filtered.append(row)
                if label == METHODS[0][0]:
                    row_count = len(filtered)
                row_cells.append(_score(_qa_metrics(filtered)[1]))
            lines.append(
                f"| {_combo_label(retrieval_bucket, answer_bucket)} | "
                f"{'Yes' if verbalized else 'No'} | {row_count} | "
                + " | ".join(row_cells)
                + " |"
            )

    # Phase-1 length table
    lines.append("")
    lines.append("## Phase-1 Length Table Values")
    lines.append("")
    lines.append("| Memory | QA Short | QA Med. | QA Long | Nav Geo. Short | Nav Geo. Med. | Nav Geo. Long |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, _ in METHODS:
        qa_rows, nav_rows = cached_rows[label]
        qa_grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        nav_grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in qa_rows:
            key = (str(row.get("episode")), str(row.get("spec_id")))
            meta = qa_meta.get(key)
            if meta:
                qa_grouped[meta["phase1_bucket"]].append(row)
        for row in nav_rows:
            key = (str(row.get("episode")), str(row.get("spec_id")))
            meta = nav_meta.get(key)
            if meta:
                nav_grouped[meta["phase1_bucket"]].append(row)
        qa_cells = [_score(_qa_metrics(qa_grouped.get(bucket, []))[1]) for bucket in phase_order]
        nav_cells = [_pct(_nav_metrics(nav_grouped.get(bucket, []))[1]) for bucket in phase_order]
        lines.append(f"| {label} | " + " | ".join(qa_cells + nav_cells) + " |")

    # Retrieval -> answer combination table
    top_combos = all_combos

    lines.append("")
    lines.append("## Retrieval Cue -> Answer Evidence Combination Values (QA LLM-match)")
    lines.append("")
    lines.append("All combinations by benchmark count:")
    lines.append("")
    for (retrieval_bucket, answer_bucket), count in top_combos:
        lines.append(f"- `{_combo_label(retrieval_bucket, answer_bucket)}`: `{count}` items")
    lines.append("")
    header = "| Retrieval -> Answer | Count | " + " | ".join(label for label, _ in METHODS) + " |"
    divider = "| --- | ---: | " + " | ".join("---:" for _ in METHODS) + " |"
    lines.append(header)
    lines.append(divider)
    for (retrieval_bucket, answer_bucket), count in top_combos:
        row_cells = []
        for label, _ in METHODS:
            qa_rows, _ = cached_rows[label]
            filtered = []
            for row in qa_rows:
                key = (str(row.get("episode")), str(row.get("spec_id")))
                meta = qa_meta.get(key)
                if not meta:
                    continue
                if (
                    meta["retrieval_domain_combo"] == retrieval_bucket
                    and meta["answer_bucket"] == answer_bucket
                ):
                    filtered.append(row)
            row_cells.append(_score(_qa_metrics(filtered)[1]))
        lines.append(
            f"| {_combo_label(retrieval_bucket, answer_bucket)} | {count} | "
            + " | ".join(row_cells)
            + " |"
        )

    text = "\n".join(lines)
    print(text)
    if args.output_md:
        Path(args.output_md).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
