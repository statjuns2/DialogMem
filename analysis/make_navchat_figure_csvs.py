#!/usr/bin/env python3
"""Build sorted/filtered CSVs for cue-domain/type figures.

Input: output directory from analyze_navchat_memory_results.py
Output: figure-ready CSV files under <analysis_dir>/figure_csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _to_float(v: Optional[str]) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _to_int(v: Optional[str]) -> int:
    f = _to_float(v)
    if f is None:
        return 0
    return int(round(f))


def _filter_methods(
    rows: Iterable[Dict[str, str]],
    include_methods: Sequence[str],
    exclude_methods: Sequence[str],
) -> List[Dict[str, str]]:
    include = set(m.strip() for m in include_methods if m.strip())
    exclude = set(m.strip() for m in exclude_methods if m.strip())
    out: List[Dict[str, str]] = []
    for row in rows:
        m = (row.get("method") or "").strip()
        if include and m not in include:
            continue
        if m in exclude:
            continue
        out.append(row)
    return out


def _method_rank(method: str) -> Tuple[int, str]:
    order = {
        "blind": 0,
        "dialogue": 1,
        "frames": 2,
        "frames_dialogue": 3,
        "conceptgraph": 4,
        "3dmem": 5,
    }
    return (order.get(method, 100), method)


def _build_domain_csv(
    rows: List[Dict[str, str]],
    domain_key: str,
    score_key: str,
    out_path: Path,
) -> None:
    out = []
    for r in rows:
        score = _to_float(r.get(score_key))
        if score is None:
            continue
        out.append(
            {
                "method": r["method"],
                domain_key: r[domain_key],
                "num_items": _to_int(r.get("num_items")),
                score_key: round(score, 6),
            }
        )
    out.sort(key=lambda x: (x[domain_key], _method_rank(str(x["method"]))))
    _write_csv(out_path, out, ["method", domain_key, "num_items", score_key])


def _top_k_cue_types(
    rows: List[Dict[str, str]],
    cue_type_key: str,
    score_key: str,
    min_items_per_cell: int,
    top_k: int,
) -> List[str]:
    by_type: Dict[str, List[float]] = {}
    for r in rows:
        n = _to_int(r.get("num_items"))
        if n < min_items_per_cell:
            continue
        score = _to_float(r.get(score_key))
        cue_t = r.get(cue_type_key) or "unknown"
        if score is None:
            continue
        by_type.setdefault(cue_t, []).append(score)
    ranked = sorted(
        by_type.items(),
        key=lambda kv: (len(kv[1]), sum(kv[1]) / len(kv[1])),
        reverse=True,
    )
    return [k for k, _ in ranked[:top_k]]


def _build_type_csv(
    rows: List[Dict[str, str]],
    cue_type_key: str,
    score_key: str,
    min_items_per_cell: int,
    top_k: int,
    out_path: Path,
) -> None:
    keep_types = set(_top_k_cue_types(rows, cue_type_key, score_key, min_items_per_cell, top_k))
    out = []
    for r in rows:
        cue_t = r.get(cue_type_key) or "unknown"
        if cue_t not in keep_types:
            continue
        n = _to_int(r.get("num_items"))
        if n < min_items_per_cell:
            continue
        score = _to_float(r.get(score_key))
        if score is None:
            continue
        out.append(
            {
                "method": r["method"],
                cue_type_key: cue_t,
                "num_items": n,
                score_key: round(score, 6),
            }
        )
    out.sort(key=lambda x: (x[cue_type_key], _method_rank(str(x["method"]))))
    _write_csv(out_path, out, ["method", cue_type_key, "num_items", score_key])


def _build_compositional_csv(
    rows: List[Dict[str, str]],
    comp_key: str,
    score_key: str,
    out_path: Path,
) -> None:
    out = []
    for r in rows:
        score = _to_float(r.get(score_key))
        if score is None:
            continue
        out.append(
            {
                "method": r["method"],
                comp_key: r[comp_key],
                "num_items": _to_int(r.get("num_items")),
                score_key: round(score, 6),
            }
        )
    comp_order = {"single": 0, "compositional": 1}
    out.sort(key=lambda x: (comp_order.get(str(x[comp_key]), 9), _method_rank(str(x["method"]))))
    _write_csv(out_path, out, ["method", comp_key, "num_items", score_key])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--analysis_dir",
        required=True,
        help="Directory containing qa/nav analysis CSVs from analyze_navchat_memory_results.py",
    )
    p.add_argument(
        "--include_methods",
        nargs="*",
        default=[],
        help="Optional allow-list of methods.",
    )
    p.add_argument(
        "--exclude_methods",
        nargs="*",
        default=["3dmem"],
        help="Methods to exclude (default excludes partial 3dmem).",
    )
    p.add_argument(
        "--min_items_per_cell",
        type=int,
        default=30,
        help="Minimum num_items per (method, cue_type) cell for type figures.",
    )
    p.add_argument(
        "--top_k_types",
        type=int,
        default=12,
        help="Number of cue types to keep for type figures.",
    )
    p.add_argument(
        "--out_subdir",
        default="figure_csv",
        help="Subdirectory name under analysis_dir for outputs.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = Path(args.analysis_dir)
    out = base / args.out_subdir

    qa_dom = _filter_methods(_read_csv(base / "qa_by_cue_domain.csv"), args.include_methods, args.exclude_methods)
    qa_typ = _filter_methods(_read_csv(base / "qa_by_retrieval_type.csv"), args.include_methods, args.exclude_methods)
    qa_cmp = _filter_methods(_read_csv(base / "qa_by_compositionality.csv"), args.include_methods, args.exclude_methods)
    nav_dom = _filter_methods(_read_csv(base / "nav_by_cue_domain.csv"), args.include_methods, args.exclude_methods)
    nav_typ = _filter_methods(_read_csv(base / "nav_by_retrieval_type.csv"), args.include_methods, args.exclude_methods)
    nav_cmp = _filter_methods(_read_csv(base / "nav_by_compositionality.csv"), args.include_methods, args.exclude_methods)

    _build_domain_csv(qa_dom, "cue_domain", "llm_match_score", out / "qa_cue_domain_llm_match.csv")
    _build_domain_csv(qa_dom, "cue_domain", "token_f1", out / "qa_cue_domain_token_f1.csv")
    _build_domain_csv(nav_dom, "cue_domain", "navigation_success", out / "nav_cue_domain_navigation_success.csv")
    _build_domain_csv(nav_dom, "cue_domain", "selection_success", out / "nav_cue_domain_selection_success.csv")

    _build_type_csv(
        qa_typ,
        "cue_type",
        "llm_match_score",
        args.min_items_per_cell,
        args.top_k_types,
        out / "qa_cue_type_llm_match_topk.csv",
    )
    _build_type_csv(
        qa_typ,
        "cue_type",
        "token_f1",
        args.min_items_per_cell,
        args.top_k_types,
        out / "qa_cue_type_token_f1_topk.csv",
    )
    _build_type_csv(
        nav_typ,
        "cue_type",
        "navigation_success",
        args.min_items_per_cell,
        args.top_k_types,
        out / "nav_cue_type_navigation_success_topk.csv",
    )
    _build_type_csv(
        nav_typ,
        "cue_type",
        "selection_success",
        args.min_items_per_cell,
        args.top_k_types,
        out / "nav_cue_type_selection_success_topk.csv",
    )

    _build_compositional_csv(
        qa_cmp, "cue_compositionality", "llm_match_score", out / "qa_compositionality_llm_match.csv"
    )
    _build_compositional_csv(
        qa_cmp, "cue_compositionality", "token_f1", out / "qa_compositionality_token_f1.csv"
    )
    _build_compositional_csv(
        nav_cmp, "cue_compositionality", "navigation_success", out / "nav_compositionality_navigation_success.csv"
    )
    _build_compositional_csv(
        nav_cmp, "cue_compositionality", "selection_success", out / "nav_compositionality_selection_success.csv"
    )

    print(f"Wrote figure CSVs under: {out}")


if __name__ == "__main__":
    main()

