#!/usr/bin/env python3
"""(1) Verbalized/not-verbalized distribution over the full QA and nav benchmarks.
(2) Answer-verbalization split of QA LLM-match for the diag500 subset probes
    (no-link, 8B, snapmeta, oracle selection, oracle position), averaged over
    available seeds, using the same keep-one filtering as the published probe numbers.

Labels: original CSV where available (11,338 QA items); v5 reconstruction
(tools/reconstruct_verbalization_labels.py) for order/frequency QA items and all
nav items. Original labels always win on overlap.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from make_navchat_requested_tables import (  # noqa: E402
    _build_benchmark_meta,
    _dedupe_rows,
    _load_manifest,
    _load_results,
    _qa_metrics,
)

BENCH = Path(
    "/path/to/benchmark"
)
ORIG_CSV = ROOT / (
    "results_analysis/navchat_memory_suite_keyframe_delayed_dynamic/"
    "qa_verbalization_full/qa_full_verbalization_features.csv"
)
RECON = ROOT / "results_analysis/verbalization_reconstructed_labels.json"
AMBIG = ROOT / "results_analysis/ambiguous_items_dropall.json"
SUBSET = ROOT / "results_analysis/diag_subset_q500_n500_v2/subset_items.json"
RESULTS = ROOT / "results_smoke"

PROBES = [
    ("no-link (4B)", "diag500_3dmem_qwen3"),
    ("linker 8B", "diag500_3dmem_qwen3_8b"),
    ("snapshot metadata", "diag500_3dmem_snapmeta_oracle"),
    ("oracle selection", "diag500_oracle_metadata"),
    ("oracle position", "diag500_oracle_gt_pose"),
]
SEED_SUFFIXES = ["", "_seed7", "_seed123"]


def load_labels():
    """(episode, task, spec_id) -> {answer, retrieval, source}; original wins."""
    labels = {}
    for r in json.load(open(RECON)):
        labels[(r["episode"], r["task"], r["spec_id"])] = {
            "answer": r["answer_evidence_verbalized"],
            "retrieval": r["retrieval_evidence_verbalized"],
            "answer_type": r["answer_type"],
            "source": "reconstructed",
        }
    n_orig = 0
    for r in csv.DictReader(open(ORIG_CSV)):
        key = (r["episode"], "qa", r["spec_id"])
        if key in labels:
            labels[key].update(
                answer=r["answer_evidence_verbalized"].strip() == "True",
                retrieval=r["retrieval_evidence_verbalized"].strip() == "True",
                source="original",
            )
            n_orig += 1
    print(f"labels: total {len(labels)}, original {n_orig}, reconstructed {len(labels) - n_orig}")
    return labels


def benchmark_keys():
    qa_raw, nav_raw = set(), set()
    for ep_dir in sorted(BENCH.iterdir()):
        if (ep_dir / "qa.json").is_file():
            for it in json.load(open(ep_dir / "qa.json"))["qa"]:
                qa_raw.add((ep_dir.name, str(it["spec_id"])))
        if (ep_dir / "navigation_instructions.json").is_file():
            for it in json.load(open(ep_dir / "navigation_instructions.json"))["instructions"]:
                nav_raw.add((ep_dir.name, str(it["spec_id"])))
    return qa_raw, nav_raw


def grounded_qa_keys():
    from src.dialogue_grounding_filter import filter_dialogue_grounded_qa_items

    keys = set()
    for ep_dir in sorted(BENCH.iterdir()):
        qa_path = ep_dir / "qa.json"
        if not qa_path.is_file():
            continue
        dd_path = ep_dir / "dialogue_metadata.json"
        dialogue_data = json.load(open(dd_path)) if dd_path.is_file() else {}
        for it in filter_dialogue_grounded_qa_items(
            json.load(open(qa_path))["qa"], dialogue_data
        ):
            keys.add((ep_dir.name, str(it["spec_id"])))
    return keys


def dist(keys, labels, task, axis):
    t = f_ = miss = 0
    src_orig = 0
    for k in keys:
        lab = labels.get((k[0], task, k[1]))
        if lab is None or lab[axis] is None:
            miss += 1
            continue
        if lab["source"] == "original":
            src_orig += 1
        if lab[axis]:
            t += 1
        else:
            f_ += 1
    n = len(keys)
    return (
        f"n={n}: verbalized {t} ({100*t/n:.1f}%), not {f_} ({100*f_/n:.1f}%)"
        + (f", unlabeled {miss}" if miss else "")
        + f" [original labels {src_orig}, reconstructed {n - miss - src_orig}]"
    )


def main() -> None:
    labels = load_labels()
    qa_raw, nav_raw = benchmark_keys()
    grounded = grounded_qa_keys()
    ambig = json.load(open(AMBIG))["orig"]
    qa_ambig = {tuple(x) for x in ambig["qa"]}
    nav_ambig = {tuple(x) for x in ambig["nav"]}
    qa_final = grounded - qa_ambig
    nav_final = nav_raw - nav_ambig

    print("\n== QA distribution (answer-evidence verbalized) ==")
    print("raw     ", dist(qa_raw, labels, "qa", "answer"))
    print("grounded", dist(grounded, labels, "qa", "answer"))
    print("final   ", dist(qa_final, labels, "qa", "answer"))
    print("\n== QA distribution (retrieval-evidence verbalized) ==")
    print("raw     ", dist(qa_raw, labels, "qa", "retrieval"))
    print("final   ", dist(qa_final, labels, "qa", "retrieval"))
    print("\n== Nav distribution (retrieval/instruction-evidence verbalized; all labels reconstructed) ==")
    print("raw     ", dist(nav_raw, labels, "nav", "retrieval"))
    print("final   ", dist(nav_final, labels, "nav", "retrieval"))

    # ---- probes ----
    manifest = _load_manifest(str(SUBSET))
    qa_meta, _, _ = _build_benchmark_meta(
        BENCH, manifest=manifest, qa_ambiguity_filter="retrieval_cue",
        nav_ambiguity_filter="retrieval_cue",
    )
    meta_keys = set(qa_meta)
    lab_t = {k for k in meta_keys if labels.get((k[0], "qa", k[1]), {}).get("answer") is True}
    lab_f = {k for k in meta_keys if labels.get((k[0], "qa", k[1]), {}).get("answer") is False}
    n_sub_orig = sum(
        1 for k in meta_keys if labels.get((k[0], "qa", k[1]), {}).get("source") == "original"
    )
    print(
        f"\n== Subset probes (keep-one QA n={len(meta_keys)}; "
        f"verbalized {len(lab_t)} / not {len(lab_f)}; original labels {n_sub_orig}) =="
    )
    print(f"{'probe':<20} {'seeds':>5} {'all':>6} {'verb':>6} {'not-verb':>8}")
    for name, base in PROBES:
        per_seed_all, per_seed_t, per_seed_f = [], [], []
        used = []
        for suf in SEED_SUFFIXES:
            d = RESULTS / f"{base}{suf}"
            if not (d / "navchat_qa_results.json").is_file():
                continue
            rows = _dedupe_rows(_load_results(d, "navchat_qa_results"))
            rows = [
                r for r in rows if (str(r.get("episode")), str(r.get("spec_id"))) in meta_keys
            ]
            if not rows:
                continue
            rt = [r for r in rows if (str(r.get("episode")), str(r.get("spec_id"))) in lab_t]
            rf = [r for r in rows if (str(r.get("episode")), str(r.get("spec_id"))) in lab_f]
            per_seed_all.append(_qa_metrics(rows)[1])
            per_seed_t.append(_qa_metrics(rt)[1])
            per_seed_f.append(_qa_metrics(rf)[1])
            used.append(suf or "base")
        if not per_seed_all:
            print(f"{name:<20} no results")
            continue

        def m(vals):
            vals = [v for v in vals if v is not None]
            return f"{mean(vals):.1f}" if vals else "--"

        print(
            f"{name:<20} {len(used):>5} {m(per_seed_all):>6} "
            f"{m(per_seed_t):>6} {m(per_seed_f):>8}"
        )


if __name__ == "__main__":
    main()
