#!/usr/bin/env python3
"""
Validation helpers for generated navigation instructions and QA tasks.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple


FORBIDDEN_PATTERNS = [
    re.compile(r"\brank\s*\d+\b", re.I),
    re.compile(r"\bgoal\s*segment\b", re.I),
    re.compile(r"\bpose\s*index\b", re.I),
    re.compile(r"\bobject_id\b", re.I),
    re.compile(r"\bphase1_\d+\b", re.I),
    re.compile(r"\b[a-zA-Z]+_\d+\b"),
    re.compile(r"\b[a-zA-Z]+\s+\d+\b"),
]

FIRST_PERSON_DEICTIC_PATTERN = re.compile(r"\b(i|i'm|i’m|me|my|mine|our|ours)\b", re.I)

STOPWORDS = {
    "a", "an", "the", "to", "of", "and", "or", "in", "on", "at", "for", "by", "with",
    "it", "is", "was", "were", "be", "that", "this", "we", "you", "they", "he", "she",
    "what", "which", "who", "where", "when", "how", "why", "from", "as", "after", "before",
    "during", "while", "into", "their", "his", "her", "our", "your", "its", "there",
    "go", "locate", "find", "identify", "object", "thing", "one", "sentence", "using",
    "specified", "cues", "memory", "robot", "but", "though", "has", "have", "had",
}

CUE_PARAPHRASE_TOKENS = {
    "across", "actually", "because", "called", "calls", "came", "changed", "claimed",
    "being", "call", "charge", "clarify", "dealing", "display", "does", "eighth", "family",
    "fifth", "first", "four", "fourth", "fridge", "handled", "handy", "important", "item",
    "keeps", "kind", "main", "manages", "mean", "mention", "mentioned", "mostly", "moved",
    "navigate", "ninth", "noticed",
    "now", "once", "only", "previously", "reminds", "saw", "seen", "second",
    "seventh", "significant", "sixth", "special", "talk", "tenth", "times", "type", "usual",
    "usually", "warm", "three", "third", "five", "twice",
    "appliance", "belong", "belongs", "belonged", "did", "encountered", "pattern", "purpose",
    "refer", "refers", "referred", "save", "see", "store", "stores", "storing", "started", "starting",
    "checked", "used", "use", "uses", "year", "yearly", "every", "learning", "learns", "top", "been",
    "appeared", "en", "episode", "involving", "part", "route", "same", "segment", "way",
}

LLM_REVIEW_SYSTEM = """You review generated embodied-memory benchmark tasks for hallucination.

You are given a batch of generated tasks. For each task, compare its surface text against:
- retrieval_cue metadata
- cue_summary
- evidence rows
- target metadata

Mark a task unsupported if it introduces any concrete fact, object name, person name, relation,
event, temporal detail, ownership claim, social claim, or answer content that is not reasonably
entailed by the provided evidence bundle.

Also mark unsupported if the surface leaks internal metadata-like shortcuts such as raw ids,
database suffixes, ranks, phase1_* strings, or pose indices.

Allowed:
- Natural paraphrases of the same grounded fact
- Short function words not present in evidence
- Rewording that does not add new factual content

Output ONLY valid JSON:
{"verdicts":[
  {"i":0,"unsupported":false,"reason":"","unsupported_spans":[]},
  ...
]}
The verdicts array must have exactly one entry per input item in the same order."""


def estimate_openai_cost(model: str, prompt_tokens: int, completion_tokens: int) -> Optional[float]:
    m = str(model or "").lower()
    table: List[Tuple[str, float, float]] = [
        ("gpt-4.1-mini", 0.4, 1.6),
        ("gpt-4.1", 2.0, 8.0),
        ("gpt-4o-mini", 0.15, 0.6),
        ("gpt-4o", 2.5, 10.0),
        ("gpt-4-turbo", 10.0, 30.0),
        ("gpt-3.5-turbo", 0.5, 1.5),
    ]
    for prefix, inp, outp in table:
        if m.startswith(prefix):
            return prompt_tokens * (inp / 1_000_000) + completion_tokens * (outp / 1_000_000)
    return None


def _tokens(text: str) -> Set[str]:
    out: Set[str] = set()
    normalized = re.sub(r"[’`]", "'", text or "")
    for tok in re.findall(r"[A-Za-z][A-Za-z'\-]+", normalized):
        tok = tok.lower().strip("'")
        if tok.endswith("'s"):
            tok = tok[:-2]
        if len(tok) >= 3 and tok not in STOPWORDS:
            out.add(tok)
    return out


def _humanize_object_ref(object_id: Optional[str]) -> str:
    text = str(object_id or "").strip()
    if not text:
        return ""
    text = re.sub(r"[_\s]+\d+$", "", text)
    text = text.replace("_", " ").strip()
    return text


def _normalize_cue_type(cue_type: Any) -> str:
    return str(cue_type or "").strip().lower().replace("_", "-")


def _answer_cue_signature(answer_type: Any) -> Tuple[str, str]:
    typ = _normalize_cue_type(answer_type)
    if typ.startswith("perceptual-"):
        return "perceptual", typ[len("perceptual-") :]
    if typ in {"attribute", "relation"}:
        return "perceptual", typ
    social_mapping = {
        "alias": "shared-reference",
        "shared-alias": "shared-reference",
        "shared-reference": "shared-reference",
        "owner": "ownership",
        "ownership": "ownership",
        "primary-user": "primary-user",
        "shared-user": "shared-users",
        "shared-users": "shared-users",
        "significance": "significance",
        "personal-association": "personal-association",
        "routine-use": "routine-use",
        "dynamics": "dynamics",
        "dynamic": "dynamics",
    }
    if typ in social_mapping:
        return "social", social_mapping[typ]
    if typ in {"episodic-anchor", "frequency", "order", "relative-order"}:
        return "episodic", typ
    return "", typ


def person_id_to_name(persona: Optional[Dict[str, Any]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for member in (persona or {}).get("members") or []:
        pid = str(member.get("person_id") or "").strip()
        name = str(member.get("name") or "").strip()
        if pid and name:
            out[pid] = name
    return out


def build_validation_context(
    dialogue: Dict[str, Any],
    episode_info: Dict[str, Any],
    facts: List[Dict[str, Any]],
    persona: Optional[Dict[str, Any]],
    memory_metadata: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "dialogue": dialogue or {},
        "episode_info": episode_info or {},
        "facts": facts or [],
        "memory_metadata": memory_metadata or {},
        "pid2name": person_id_to_name(persona),
    }


def _allowed_surface_tokens(context: Dict[str, Any], object_id: Optional[str]) -> Set[str]:
    allowed: Set[str] = set()
    pid2name = context.get("pid2name") or {}
    for name in pid2name.values():
        allowed |= _tokens(name)
    if object_id:
        allowed |= _tokens(_humanize_object_ref(object_id))
    for row in context.get("facts") or []:
        if object_id and row.get("object_id") != object_id:
            continue
        allowed |= _tokens(row.get("description") or "")
        for attr in row.get("salient_attributes") or []:
            allowed |= _tokens(str(attr))
        for rel in row.get("relations") or []:
            allowed |= _tokens(str(rel).replace("_", " "))
    for row in (context.get("memory_metadata") or {}).get("objects") or []:
        if object_id and row.get("object_id") != object_id:
            continue
        allowed |= _tokens(row.get("desc") or "")
        for fact in row.get("social_facts") or []:
            allowed |= _tokens(str(fact.get("value") or ""))
            allowed |= _tokens(pid2name.get(fact.get("person_id"), fact.get("person_id") or ""))
        for fact in row.get("episodic_facts") or []:
            allowed |= _tokens(_humanize_object_ref(fact.get("anchor_object_id")))
            allowed |= _tokens(str(fact.get("value") or ""))
        for fact in row.get("perceptual_facts") or []:
            allowed |= _tokens(str(fact.get("value") or ""))
            allowed |= _tokens(str(fact.get("object") or ""))
            allowed |= _tokens(str(fact.get("evidence_quote") or ""))
        for fact in row.get("dynamic_candidates") or []:
            allowed |= _tokens(str(fact.get("old") or ""))
            allowed |= _tokens(str(fact.get("new") or ""))
            allowed |= _tokens(str(fact.get("correct_summary") or ""))
    for turn in (context.get("dialogue") or {}).get("turns") or []:
        grounded = set(turn.get("content_object_ids") or []) | set(turn.get("grounded_object_ids") or [])
        if object_id and object_id not in grounded:
            continue
        allowed |= _tokens(turn.get("text") or "")
    return allowed


def _allowed_evidence_tokens(item: Dict[str, Any], context: Dict[str, Any]) -> Set[str]:
    """Tokens directly supported by the item's attached evidence bundle."""
    allowed: Set[str] = set()
    pid2name = context.get("pid2name") or {}
    for name in pid2name.values():
        allowed |= _tokens(name)
    object_id = item.get("object_id") or item.get("object_id_ref")
    if object_id:
        allowed |= _tokens(_humanize_object_ref(object_id))
    rows: List[Dict[str, Any]] = []
    for key in ("evidence", "retrieval_evidence", "answer_evidence"):
        rows.extend([r for r in (item.get(key) or []) if isinstance(r, dict)])
    for row in rows:
        allowed |= _tokens(row.get("evidence_text") or "")
        allowed |= _tokens(row.get("fact_type") or "")
    return allowed


def rule_validate_item(item: Dict[str, Any], task: str, context: Dict[str, Any]) -> Dict[str, Any]:
    text_parts = []
    if task == "navigation":
        text_parts.append(item.get("instruction_en") or "")
    else:
        text_parts.append(item.get("question") or "")
        text_parts.append(item.get("expected_answer") or "")
    surface_text = " ".join(text_parts).strip()

    findings: List[Dict[str, Any]] = []
    for pat in FORBIDDEN_PATTERNS:
        m = pat.search(surface_text)
        if m:
            findings.append(
                {
                    "severity": "critical",
                    "type": "forbidden_metadata_surface",
                    "detail": m.group(0),
                }
            )

    m = FIRST_PERSON_DEICTIC_PATTERN.search(surface_text)
    if m:
        findings.append(
            {
                "severity": "major",
                "type": "first_person_deictic_reference",
                "detail": m.group(0),
            }
        )

    evidence_rows = item.get("evidence") or []
    if not evidence_rows:
        findings.append(
            {
                "severity": "critical",
                "type": "missing_evidence",
                "detail": "No evidence rows attached.",
            }
        )

    object_id = item.get("object_id") or item.get("object_id_ref")
    allowed = _allowed_surface_tokens(context, object_id)
    surface_tokens = _tokens(surface_text)
    unsupported = sorted(tok for tok in surface_tokens if tok not in allowed)
    unsupported = [tok for tok in unsupported if tok not in CUE_PARAPHRASE_TOKENS]
    if unsupported:
        findings.append(
            {
                "severity": "warning",
                "type": "unsupported_surface_tokens",
                "detail": unsupported[:12],
            }
        )

    evidence_allowed = _allowed_evidence_tokens(item, context)
    evidence_stop = {
        "about", "answer", "based", "because", "described", "destination", "head",
        "locate", "memory", "mentioned", "question", "remember", "target", "using",
        "which", "whose",
        *CUE_PARAPHRASE_TOKENS,
    }
    if evidence_allowed:
        evidence_unsupported = sorted(
            tok
            for tok in surface_tokens
            if tok not in evidence_allowed and tok not in evidence_stop
        )
        if evidence_unsupported:
            findings.append(
                {
                    "severity": "warning",
                    "type": "unsupported_by_attached_evidence_tokens",
                    "detail": evidence_unsupported[:12],
                }
            )

    if task == "qa":
        retrieval_cue = item.get("retrieval_cue") if isinstance(item.get("retrieval_cue"), dict) else {}
        retrieval_domains = {
            str(x or "").strip().lower()
            for x in (retrieval_cue.get("domains") if isinstance(retrieval_cue.get("domains"), list) else [])
            if str(x or "").strip()
        }
        retrieval_types = {
            _normalize_cue_type(x)
            for x in (retrieval_cue.get("types") if isinstance(retrieval_cue.get("types"), list) else [])
            if str(x or "").strip()
        }
        answer_domain = str(item.get("answer_domain") or "").strip().lower()
        answer_cue_type = _normalize_cue_type(item.get("answer_cue_type"))
        if not answer_domain or not answer_cue_type:
            answer_domain, answer_cue_type = _answer_cue_signature(item.get("answer_type"))
        if answer_cue_type and answer_cue_type in retrieval_types:
            findings.append(
                {
                    "severity": "major",
                    "type": "qa_answer_overlaps_retrieval_type",
                    "detail": answer_cue_type,
                }
            )
        if len(retrieval_domains) == 1 and answer_domain in retrieval_domains:
            findings.append(
                {
                    "severity": "major",
                    "type": "qa_answer_same_single_retrieval_domain",
                    "detail": answer_domain,
                }
            )

        answer_text = str(item.get("expected_answer") or "")
        answer_tokens = _tokens(answer_text)
        answer_allowed: Set[str] = set()
        for row in item.get("answer_evidence") or []:
            if isinstance(row, dict):
                answer_allowed |= _tokens(row.get("evidence_text") or "")
                answer_allowed |= _tokens(row.get("fact_type") or "")
        if answer_tokens and answer_allowed:
            bad_answer = sorted(tok for tok in answer_tokens if tok not in answer_allowed)
            if bad_answer:
                findings.append(
                    {
                        "severity": "major",
                        "type": "qa_answer_not_supported_by_answer_evidence",
                        "detail": bad_answer[:12],
                    }
                )

    if "social" in ((item.get("retrieval_cue") or {}).get("domains") or []):
        if not any(
            (ev.get("source_file") or "").startswith("dialogue")
            or ev.get("fact_type") in {
                "ownership",
                "primary-user",
                "shared-reference",
                "significance",
                "shared-users",
                "dynamics",
            }
            for ev in evidence_rows
        ):
            findings.append(
                {
                    "severity": "warning",
                    "type": "weak_social_grounding",
                    "detail": "Social cue present but evidence does not clearly show dialogue-grounded social support.",
                }
            )

    summary = {"critical": 0, "major": 0, "warning": 0, "info": 0}
    for finding in findings:
        sev = str(finding.get("severity") or "info")
        if sev in summary:
            summary[sev] += 1
    return {
        "valid": summary["critical"] == 0,
        "findings": findings,
        "summary": summary,
    }


def _parse_llm_verdicts(raw: str, n: int) -> Optional[List[Dict[str, Any]]]:
    text = (raw or "").strip()
    if not text:
        return None
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
    if not isinstance(data, dict):
        return None
    verdicts = data.get("verdicts")
    if not isinstance(verdicts, list) or len(verdicts) != n:
        return None
    out: List[Dict[str, Any]] = []
    for idx, verdict in enumerate(verdicts):
        if not isinstance(verdict, dict):
            return None
        if int(verdict.get("i", -1)) != idx:
            return None
        out.append(
            {
                "i": idx,
                "unsupported": bool(verdict.get("unsupported")),
                "reason": str(verdict.get("reason") or ""),
                "unsupported_spans": list(verdict.get("unsupported_spans") or []),
            }
        )
    return out


def llm_validate_items(
    items: List[Dict[str, Any]],
    *,
    task: str,
    model: str,
    api_key: Optional[str],
    chunk_size: int = 12,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not api_key:
        return {
            "kind": "llm",
            "skipped": True,
            "reason": "no API key",
            "issues": [],
            "summary": {"critical": 0, "major": 0, "warning": 0, "info": 0},
        }, None
    try:
        from openai import OpenAI
    except ImportError:
        return {
            "kind": "llm",
            "skipped": True,
            "reason": "openai package not installed",
            "issues": [],
            "summary": {"critical": 0, "major": 0, "warning": 0, "info": 0},
        }, None

    client = OpenAI(api_key=api_key)
    issues: List[Dict[str, Any]] = []
    usage_total: Optional[Dict[str, Any]] = None
    base = 0
    while base < len(items):
        batch = items[base : base + chunk_size]
        payload = {"task": task, "items": []}
        for j, item in enumerate(batch):
            if task == "navigation":
                surface = {"instruction_en": item.get("instruction_en"), "reason": item.get("reason")}
            else:
                surface = {
                    "question": item.get("question"),
                    "expected_answer": item.get("expected_answer"),
                    "reason": item.get("reason"),
                }
            payload["items"].append(
                {
                    "i": j,
                    "surface": surface,
                    "retrieval_cue": item.get("retrieval_cue") or {},
                    "target_metadata": item.get("target_metadata") or {},
                    "evidence": item.get("evidence") or [],
                    "retrieval_evidence": item.get("retrieval_evidence") or [],
                    "answer_evidence": item.get("answer_evidence") or [],
                }
            )
        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": LLM_REVIEW_SYSTEM},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                "temperature": 0,
            }
            if not str(model).startswith("gpt-5"):
                kwargs["max_tokens"] = min(4096, 260 * len(batch) + 300)
            resp = client.chat.completions.create(**kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            verdicts = _parse_llm_verdicts(raw, len(batch))
            u = getattr(resp, "usage", None)
            if u is not None:
                pt = int(getattr(u, "prompt_tokens", 0) or 0)
                ct = int(getattr(u, "completion_tokens", 0) or 0)
                tt = int(getattr(u, "total_tokens", 0) or 0) or (pt + ct)
                if usage_total is None:
                    usage_total = {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    }
                usage_total["prompt_tokens"] += pt
                usage_total["completion_tokens"] += ct
                usage_total["total_tokens"] += tt
            if verdicts is None:
                issues.append(
                    {
                        "severity": "warning",
                        "code": "H_AUDITOR_PARSE",
                        "item_idx": base,
                        "message": "LLM auditor returned invalid JSON for a batch.",
                    }
                )
            else:
                for verdict in verdicts:
                    if verdict.get("unsupported"):
                        issues.append(
                            {
                                "severity": "major",
                                "code": "H_LLM_UNGROUNDED",
                                "item_idx": base + int(verdict["i"]),
                                "message": "LLM auditor found unsupported factual content.",
                                "reason": (verdict.get("reason") or "")[:300],
                                "unsupported_spans": verdict.get("unsupported_spans") or [],
                            }
                        )
        except Exception as exc:
            issues.append(
                {
                    "severity": "warning",
                    "code": "H_AUDITOR_API",
                    "item_idx": base,
                    "message": f"LLM auditor API error: {exc}",
                }
            )
        base += chunk_size

    if usage_total is not None:
        cost = estimate_openai_cost(
            model,
            int(usage_total.get("prompt_tokens", 0) or 0),
            int(usage_total.get("completion_tokens", 0) or 0),
        )
        if cost is not None:
            usage_total["estimated_cost_usd"] = round(cost, 6)
    summary = {"critical": 0, "major": 0, "warning": 0, "info": 0}
    for issue in issues:
        sev = str(issue.get("severity") or "info")
        if sev in summary:
            summary[sev] += 1
    return {"kind": "llm", "issues": issues, "summary": summary}, usage_total


def run_task_surface_validation(
    items: List[Dict[str, Any]],
    *,
    task: str,
    context: Dict[str, Any],
    mode: str,
    api_key: Optional[str],
    model: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    mode = str(mode or "off").strip().lower()
    if mode in ("", "off", "none", "false"):
        return None, None

    out: Dict[str, Any] = {"mode": mode, "rules": None, "llm": None, "combined_issues": []}
    if mode in ("rules", "all"):
        rule_rows = []
        for idx, item in enumerate(items):
            rb = rule_validate_item(item, task, context)
            rule_rows.append(
                {
                    "index": idx,
                    "object_id": item.get("object_id") or item.get("object_id_ref"),
                    "result": rb,
                }
            )
            for finding in rb.get("findings") or []:
                out["combined_issues"].append(
                    {
                        "severity": finding.get("severity"),
                        "code": finding.get("type"),
                        "item_idx": idx,
                        "detail": finding.get("detail"),
                    }
                )
        rule_summary = {"critical": 0, "major": 0, "warning": 0, "info": 0}
        for issue in out["combined_issues"]:
            sev = str(issue.get("severity") or "info")
            if sev in rule_summary:
                rule_summary[sev] += 1
        out["rules"] = {"kind": "rules", "rows": rule_rows, "summary": rule_summary}

    usage = None
    if mode in ("llm", "all"):
        llm_report, usage = llm_validate_items(items, task=task, model=model, api_key=api_key)
        out["llm"] = llm_report
        if llm_report:
            out["combined_issues"].extend(llm_report.get("issues") or [])

    combined_summary = {"critical": 0, "major": 0, "warning": 0, "info": 0}
    for issue in out["combined_issues"]:
        sev = str(issue.get("severity") or "info")
        if sev in combined_summary:
            combined_summary[sev] += 1
    out["combined_summary"] = combined_summary
    return out, usage
