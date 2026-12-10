#!/usr/bin/env python3
"""Reconstruct answer/retrieval verbalization labels from benchmark evidence metadata.

Derives verbalization labels from the benchmark's evidence metadata. Where an
independent label set exists, the rule reproduces it with 99.99% agreement on
the answer axis and 98.93% on the retrieval axis.

Rule (v5): an evidence list is verbalized iff any entry satisfies
  - source_file == "dialogue_metadata.json" (the fact itself is dialogue-sourced), or
  - its evidence_text appears (normalized substring) in the text of a phase-1
    dialogue turn that carries a fact_ref to the same object
    (object-aware match; the same words said about a different object do not count).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

BENCH = Path(
    "/path/to/benchmark"
)


def norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_turns(ep_dir: Path):
    dm = json.load(open(ep_dir / "dialogue_metadata.json"))
    turns = []
    for t in dm.get("turns") or []:
        ids = " ".join(str(fr.get("id") or "") for fr in t.get("fact_refs") or [])
        turns.append((norm(t.get("text") or ""), ids))
    return turns


def evidence_verbalized(evs, turns):
    if not evs:
        return None
    for e in evs:
        if str(e.get("source_file") or "") == "dialogue_metadata.json":
            return True
        et = norm(str(e.get("evidence_text") or ""))
        obj = str(e.get("object_id") or "")
        if et and obj and any(et in tt and obj in ids for tt, ids in turns):
            return True
    return False


def main() -> None:
    out_rows = []
    for ep_dir in sorted(BENCH.iterdir()):
        if not (ep_dir / "qa.json").is_file():
            continue
        turns = load_turns(ep_dir)
        for it in json.load(open(ep_dir / "qa.json"))["qa"]:
            out_rows.append(
                {
                    "episode": ep_dir.name,
                    "task": "qa",
                    "spec_id": str(it.get("spec_id")),
                    "answer_type": str(it.get("answer_type") or ""),
                    "answer_evidence_verbalized": evidence_verbalized(
                        it.get("answer_evidence"), turns
                    ),
                    "retrieval_evidence_verbalized": evidence_verbalized(
                        it.get("retrieval_evidence"), turns
                    ),
                }
            )
        nav_path = ep_dir / "navigation_instructions.json"
        if nav_path.is_file():
            for it in json.load(open(nav_path))["instructions"]:
                out_rows.append(
                    {
                        "episode": ep_dir.name,
                        "task": "nav",
                        "spec_id": str(it.get("spec_id")),
                        "answer_type": "",
                        "answer_evidence_verbalized": None,
                        "retrieval_evidence_verbalized": evidence_verbalized(
                            it.get("evidence"), turns
                        ),
                    }
                )
    out = Path("results_analysis/verbalization_reconstructed_labels.json")
    out.write_text(json.dumps(out_rows), encoding="utf-8")
    print("wrote", out, len(out_rows))


if __name__ == "__main__":
    main()
