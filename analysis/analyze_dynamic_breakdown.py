"""Breakdown of QA/nav performance on dynamic (updated/corrected) facts vs static facts.

The benchmark injects ownership/usage *changes* into dialogue (misbelief -> correction,
'used to belong to James, now Evelyn's'). This script splits the paper's filtered item
set by whether the item depends on such updated facts:
- QA answer:   answer_cue_type == 'dynamics'  (the answer IS the updated fact)
- QA cue:      'dynamics' in retrieval_cue.types (target identified via the updated fact)
- Nav cue:     'dynamics' in retrieval_cue.types

Static-social comparison group: shared-reference / routine-use / personal-association /
significance (social facts that never change during the episode).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from make_navchat_requested_tables import (  # noqa: E402
    METHODS,
    _build_benchmark_meta,
    _item_list,
    _load_json,
    _load_results,
)

BENCHMARK = Path("/path/to/benchmark")
STATIC_SOCIAL = {"shared-reference", "routine-use", "personal-association", "significance"}


def build_flags():
    qa_flags, nav_flags = {}, {}
    for ep_dir in sorted(p for p in BENCHMARK.iterdir() if p.is_dir()):
        qa_path = ep_dir / "qa.json"
        if qa_path.exists():
            for it in _item_list(_load_json(qa_path), "qa"):
                key = (ep_dir.name, str(it.get("spec_id")))
                types = set((it.get("retrieval_cue") or {}).get("types") or [])
                qa_flags[key] = {
                    "cue_dynamic": "dynamics" in types,
                    "cue_static_social": bool(types & STATIC_SOCIAL),
                    "ans_dynamic": it.get("answer_cue_type") == "dynamics",
                    "ans_static_social": it.get("answer_cue_type") in
                        {t.replace("-", "-") for t in STATIC_SOCIAL},
                }
        nav_path = ep_dir / "navigation_instructions.json"
        if nav_path.exists():
            for it in _item_list(_load_json(nav_path), "instructions"):
                key = (ep_dir.name, str(it.get("spec_id")))
                types = set((it.get("retrieval_cue") or {}).get("types") or [])
                nav_flags[key] = {
                    "cue_dynamic": "dynamics" in types,
                    "cue_static_social": bool(types & STATIC_SOCIAL),
                }
    return qa_flags, nav_flags


def main():
    out_dir = ROOT / "results_analysis/dynamic_breakdown"
    out_dir.mkdir(parents=True, exist_ok=True)

    qa_meta, nav_meta, _ = _build_benchmark_meta(BENCHMARK)
    qa_keys, nav_keys = set(qa_meta), set(nav_meta)
    qa_flags, nav_flags = build_flags()

    def group_mean(vals):
        return sum(vals) / len(vals) if vals else float("nan")

    lines = ["# Dynamic (updated/corrected) vs static facts — filtered item set", ""]
    lines += ["## QA LLM-match by answer type", "",
              "| Method | dynamic answer | static-social answer | Δ | n_dyn/n_stat |",
              "| --- | --- | --- | --- | --- |"]
    nav_lines = ["## Navigation geodesic by identification cue", "",
                 "| Method | dynamic cue | static-social cue | Δ | n_dyn/n_stat |",
                 "| --- | --- | --- | --- | --- |"]
    qa_cue_lines = ["## QA LLM-match by identification cue", "",
                    "| Method | dynamic cue | static-social cue | Δ | n_dyn/n_stat |",
                    "| --- | --- | --- | --- | --- |"]

    for label, exp in METHODS:
        exp_dir = ROOT / "results_smoke" / exp
        qa_rows = _load_results(exp_dir, "navchat_qa_results")
        nav_rows = _load_results(exp_dir, "navchat_nav_results")

        groups = defaultdict(list)
        for r in qa_rows:
            key = (r["episode"], str(r.get("spec_id")))
            if key not in qa_keys or not r.get("llm_match"):
                continue
            s = r["llm_match"].get("score_0_100")
            if s is None:
                continue
            f = qa_flags.get(key) or {}
            if f.get("ans_dynamic"):
                groups["ans_dyn"].append(s)
            elif f.get("ans_static_social"):
                groups["ans_stat"].append(s)
            if f.get("cue_dynamic"):
                groups["cue_dyn"].append(s)
            elif f.get("cue_static_social"):
                groups["cue_stat"].append(s)
        d, st = group_mean(groups["ans_dyn"]), group_mean(groups["ans_stat"])
        lines.append(f"| {label} | {d:.1f} | {st:.1f} | {d-st:+.1f} | "
                     f"{len(groups['ans_dyn'])}/{len(groups['ans_stat'])} |")
        d, st = group_mean(groups["cue_dyn"]), group_mean(groups["cue_stat"])
        qa_cue_lines.append(f"| {label} | {d:.1f} | {st:.1f} | {d-st:+.1f} | "
                            f"{len(groups['cue_dyn'])}/{len(groups['cue_stat'])} |")

        ng = defaultdict(list)
        for r in nav_rows:
            key = (r["episode"], str(r.get("spec_id")))
            if key not in nav_keys or r.get("geodesic_success") is None:
                continue
            v = 100.0 if r.get("geodesic_success") else 0.0
            f = nav_flags.get(key) or {}
            if f.get("cue_dynamic"):
                ng["dyn"].append(v)
            elif f.get("cue_static_social"):
                ng["stat"].append(v)
        d, st = group_mean(ng["dyn"]), group_mean(ng["stat"])
        nav_lines.append(f"| {label} | {d:.1f} | {st:.1f} | {d-st:+.1f} | "
                         f"{len(ng['dyn'])}/{len(ng['stat'])} |")

    report = "\n".join(lines + [""] + qa_cue_lines + [""] + nav_lines)
    print(report)
    (out_dir / "dynamic_vs_static.md").write_text(report + "\n")
    print(f"\nwrote {out_dir}/dynamic_vs_static.md")


if __name__ == "__main__":
    main()
