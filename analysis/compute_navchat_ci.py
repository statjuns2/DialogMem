"""Bootstrap CIs + paired significance tests for the DialogMem main-table numbers.

- Uses the same dialogue-grounding + retrieval-cue ambiguity filtering as
  make_navchat_requested_tables.py (paper numbers: 14,775 QA / 12,270 nav).
- Episode-level cluster bootstrap (items within an episode are correlated).
- Paired tests for the dialogue-augmentation claims:
  nav geodesic: exact McNemar (binomial on discordant pairs)
  QA LLM-match: paired mean difference with cluster-bootstrap CI.

Usage: python tools/compute_navchat_ci.py [--n_boot 2000]
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from make_navchat_requested_tables import (  # noqa: E402
    METHODS,
    _build_benchmark_meta,
    _load_results,
)

DEFAULT_BENCHMARK = Path("/path/to/benchmark")
PAIRS = [
    ("3D-Mem+Dial", "3D-Mem"),
    ("ConceptGraph+Dial", "ConceptGraph"),
    ("Frames+Dialogue", "Frames"),
]


def _episode_arrays(values_by_key):
    """Group per-item values by episode -> (sum, count) arrays for fast bootstrap."""
    by_ep = defaultdict(list)
    for (ep, _spec), v in values_by_key.items():
        by_ep[ep].append(v)
    eps = sorted(by_ep)
    sums = np.array([float(np.sum(by_ep[e])) for e in eps])
    counts = np.array([float(len(by_ep[e])) for e in eps])
    return eps, sums, counts


def cluster_bootstrap_mean(values_by_key, n_boot, rng):
    eps, sums, counts = _episode_arrays(values_by_key)
    n = len(eps)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    point = sums.sum() / counts.sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, lo, hi


def cluster_bootstrap_diff(a_by_key, b_by_key, n_boot, rng):
    """Paired difference (a - b) over common items, bootstrap over episodes."""
    common = sorted(set(a_by_key) & set(b_by_key))
    diff_by_key = {k: a_by_key[k] - b_by_key[k] for k in common}
    point, lo, hi = cluster_bootstrap_mean(diff_by_key, n_boot, rng)
    return point, lo, hi, len(common)


def mcnemar_exact(a_by_key, b_by_key):
    common = sorted(set(a_by_key) & set(b_by_key))
    b01 = sum(1 for k in common if a_by_key[k] and not b_by_key[k])  # a wins
    b10 = sum(1 for k in common if b_by_key[k] and not a_by_key[k])  # b wins
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    from scipy import stats
    p = float(stats.binomtest(min(b01, b10), n, 0.5).pvalue)
    return b01, b10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_dir", default=str(DEFAULT_BENCHMARK))
    ap.add_argument("--results_dir", default=str(ROOT / "results_smoke"))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_dir", default=str(ROOT / "results_analysis/ci_significance"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("building filtered item sets (paper filtering)...")
    qa_meta, nav_meta, _ = _build_benchmark_meta(Path(args.benchmark_dir))
    qa_keys, nav_keys = set(qa_meta), set(nav_meta)
    print(f"filtered items: qa={len(qa_keys)} nav={len(nav_keys)}")

    qa_scores = {}   # method -> {key: score_0_100}
    nav_geo = {}     # method -> {key: 0/1}
    for label, exp in METHODS:
        exp_dir = Path(args.results_dir) / exp
        qa_rows = _load_results(exp_dir, "navchat_qa_results")
        nav_rows = _load_results(exp_dir, "navchat_nav_results")
        qa_scores[label] = {
            (r["episode"], str(r["spec_id"])): float(r["llm_match"]["score_0_100"])
            for r in qa_rows
            if (r["episode"], str(r.get("spec_id"))) in qa_keys
            and r.get("llm_match") and r["llm_match"].get("score_0_100") is not None
        }
        nav_geo[label] = {
            (r["episode"], str(r["spec_id"])): 1.0 if r.get("geodesic_success") else 0.0
            for r in nav_rows
            if (r["episode"], str(r.get("spec_id"))) in nav_keys
            and r.get("geodesic_success") is not None  # match tables script: mean over scored rows
        }
        print(f"  {label}: qa={len(qa_scores[label])} nav={len(nav_geo[label])}")

    lines = ["# Main-table bootstrap CIs (episode-cluster, 95%)", "",
             f"n_boot={args.n_boot}, filtered items qa={len(qa_keys)} nav={len(nav_keys)}", "",
             "| Method | QA LLM-match [CI] | Nav Geo. [CI] |", "| --- | --- | --- |"]
    csv_rows = ["method,metric,point,ci_lo,ci_hi,n_items"]
    for label, _ in METHODS:
        q, ql, qh = cluster_bootstrap_mean(qa_scores[label], args.n_boot, rng)
        g, gl, gh = cluster_bootstrap_mean(nav_geo[label], args.n_boot, rng)
        lines.append(f"| {label} | {q:.1f} [{ql:.1f}, {qh:.1f}] | {g*100:.1f} [{gl*100:.1f}, {gh*100:.1f}] |")
        csv_rows.append(f"{label},qa_llm_match,{q:.3f},{ql:.3f},{qh:.3f},{len(qa_scores[label])}")
        csv_rows.append(f"{label},nav_geodesic,{g*100:.3f},{gl*100:.3f},{gh*100:.3f},{len(nav_geo[label])}")

    lines += ["", "# Paired dialogue-augmentation tests", "",
              "| Pair | Metric | Δ (aug − base) [CI] | McNemar (win/lose, p) | n |",
              "| --- | --- | --- | --- | --- |"]
    for a, b in PAIRS:
        d, dl, dh, n = cluster_bootstrap_diff(qa_scores[a], qa_scores[b], args.n_boot, rng)
        lines.append(f"| {a} vs {b} | QA | {d:+.2f} [{dl:+.2f}, {dh:+.2f}] | — | {n} |")
        csv_rows.append(f"{a}_vs_{b},qa_diff,{d:.3f},{dl:.3f},{dh:.3f},{n}")
        d, dl, dh, n = cluster_bootstrap_diff(nav_geo[a], nav_geo[b], args.n_boot, rng)
        w, l, p = mcnemar_exact(nav_geo[a], nav_geo[b])
        sig = "significant" if p < 0.05 else "n.s."
        lines.append(f"| {a} vs {b} | Nav Geo | {d*100:+.2f} [{dl*100:+.2f}, {dh*100:+.2f}] | {w}/{l}, p={p:.3g} ({sig}) | {n} |")
        csv_rows.append(f"{a}_vs_{b},nav_geo_diff,{d*100:.3f},{dl*100:.3f},{dh*100:.3f},{n}")
        csv_rows.append(f"{a}_vs_{b},nav_mcnemar_p,{p:.6g},,,{w + l}")

    report = "\n".join(lines)
    print("\n" + report)
    (out_dir / "main_table_ci.md").write_text(report + "\n")
    (out_dir / "main_table_ci.csv").write_text("\n".join(csv_rows) + "\n")
    print(f"\nwrote {out_dir}/main_table_ci.md and .csv")


if __name__ == "__main__":
    main()
