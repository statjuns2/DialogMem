#!/usr/bin/env python
"""Aggregates 3-seed (77/7/123) mean and std for each sweep point (QA / Nav geodesic with None=failure).

seed77 = the existing unsuffixed run. Incomplete runs are shown with their progress.
"""
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
RS = ROOT / "results_smoke"
POINTS = ["w000", "w020", "w040", "w060", "w080",
          "d000", "d020", "d040", "d060", "d080", "p100"]
SUFFIX = ["", "_seed7", "_seed123"]


def load(tag):
    d = RS / f"diag500_3dmem_synlink_{tag}"
    try:
        q = json.load(open(d / "navchat_qa_results.json"))
        n = json.load(open(d / "navchat_nav_results.json"))
    except FileNotFoundError:
        return None
    qa = [x["llm_match"]["score_0_100"] for x in q
          if x.get("llm_match") and x["llm_match"].get("score_0_100") is not None]
    nav = [1.0 if x.get("geodesic_success") is True else 0.0 for x in n]  # None=failure
    if not qa or not nav:
        return None
    return {"qa": st.mean(qa), "nav": 100 * st.mean(nav),
            "nq": len(qa), "nn": len(n), "done": len(qa) >= 500 and len(n) >= 500}


print(f"{'point':6s} {'QA mean±std':>16s} {'Nav mean±std':>16s}  seeds(done)")
for tag in POINTS:
    runs = {}
    for sfx in SUFFIX:
        r = load(tag + sfx)
        if r:
            runs[sfx or "_seed77"] = r
    done = {k: v for k, v in runs.items() if v["done"]}
    label = ",".join(k.replace("_seed", "") for k in done)
    if len(done) >= 2:
        qa = [v["qa"] for v in done.values()]
        nav = [v["nav"] for v in done.values()]
        print(f"{tag:6s} {st.mean(qa):7.1f}±{st.stdev(qa):4.1f}   {st.mean(nav):7.1f}±{st.stdev(nav):4.1f}   ({label})")
    else:
        prog = {k.replace('_seed', ''): f"{v['nq']}/{v['nn']}" for k, v in runs.items()}
        print(f"{tag:6s} {'incomplete':>16s} {'':>16s}  progress: {prog}")
