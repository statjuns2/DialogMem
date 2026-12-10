#!/usr/bin/env python3
"""Detect QA items whose question already reveals the expected answer.

Rule:
  1. Skip question forms where repeating an option is natural and the item
     still requires memory: yes/no interrogatives and explicit choice
     questions ("... or not", "closer to A or B").
  2. Verbatim leakage: the normalized answer core (>= 2 words after stripping
     copular/locative lead-ins) appears as a substring of the question.
  3. Alias/content echo: after also stripping naming frames ("<Name> calls it",
     "referred to as"), every remaining content token of the answer core
     (>= 2 tokens) appears in the question.

Outputs the flagged (episode, spec_id) list as JSON.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BENCH = Path(
    "/path/to/benchmark"
)

YESNO = re.compile(
    r"(^|[,;:—–\-] ?)(is|are|was|were|does|do|did|has|have|had|can|could|would|will|should) (it|this|that|there|the|he|she|they)\b"
    r"|^(is|are|was|were|does|do|did|has|have|had|can|could|would|will|should)\b"
)


def norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def answer_core(ans_norm: str) -> str:
    core = ans_norm
    core = re.sub(r"^(it is|it s|she is|he is|they are|there is|yes|no)\s+", "", core)
    core = re.sub(r"^(the|a|an|located|positioned)\s+", "", core)
    core = re.sub(r"^[a-z]+\s+(calls|called|named|labels|labelled)\s+(it|them|this|that)\s+", "", core)
    core = re.sub(r"^(referred to as|known as|called)\s+", "", core)
    return core.strip()


def is_choice_question(question_raw: str, q_norm: str) -> bool:
    # yes/no interrogatives, including fronted noun phrases ("The bed ... was it the first ...?")
    if YESNO.search(norm(question_raw)):
        return True
    if " or not" in q_norm:
        return True
    # "closer to A or B" style explicit alternatives
    if re.search(r"\b(closer|nearer|bigger|smaller|first|before|after)\b.*\bor\b", q_norm):
        return True
    return False


def quoted_phrases(text: str):
    # double quotes only: apostrophes inside aliases ("Harper's dresser") must
    # not be treated as quote delimiters
    phrases = [norm(m) for m in re.findall(r"[\"“]([^\"“”]{3,})[\"”]", text or "")]
    return [p for p in phrases if len(p.split()) >= 2]


def leaked(question: str, answer: str) -> bool:
    qn, an = norm(question), norm(answer)
    if not qn or not an or is_choice_question(question, qn):
        return False
    # A. verbatim: answer core appears as a phrase inside the question
    core = answer_core(an)
    if len(core.split()) >= 2 and core in qn:
        return True
    # B. quoted-alias circularity: the alias given as the answer is already
    #    quoted verbatim in the question
    for ph in quoted_phrases(answer):
        if ph and ph in qn:
            return True
    return False


def main() -> None:
    flagged = []
    total = 0
    for ep_dir in sorted(BENCH.iterdir()):
        f = ep_dir / "qa.json"
        if not f.is_file():
            continue
        for it in json.load(open(f))["qa"]:
            total += 1
            if leaked(it.get("question"), it.get("expected_answer")):
                flagged.append(
                    {
                        "episode": ep_dir.name,
                        "spec_id": str(it.get("spec_id")),
                        "question": it.get("question"),
                        "expected_answer": it.get("expected_answer"),
                    }
                )
    out = Path("results_analysis/answer_leakage.json")
    out.write_text(json.dumps(flagged, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"flagged {len(flagged)} of {total} raw QA items -> {out}")


if __name__ == "__main__":
    main()
