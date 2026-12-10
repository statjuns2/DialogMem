#!/usr/bin/env python3
"""Analyze NavChat oracle failures with coarse taxonomy and plots.

This script is purpose-built for the structured oracle backends. It reads
oracle QA/navigation results, joins benchmark metadata, reconstructs the text
content exposed by the oracle memory, and writes:

- per-item CSVs for QA/nav failures
- JSON summaries
- a short Markdown report
- simple PNG plots for failure taxonomy and breakdowns

It also optionally compares oracle outcomes against a baseline run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _cfg_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"true", "1", "yes"}:
            return True
        if s in {"false", "0", "no"}:
            return False
    return None


def _cue_domains(cue: Any) -> str:
    if not isinstance(cue, dict):
        return "unknown"
    domains = cue.get("domains") or []
    if not domains:
        return "unknown"
    return "+".join(sorted(str(x) for x in domains))


def _first_line(text: Any) -> str:
    if text is None:
        return ""
    return str(text).strip().splitlines()[0].strip()


def _object_category(object_id: Any) -> str:
    if not object_id:
        return "unknown"
    return re.sub(r"_\d+$", "", str(object_id)).strip() or "unknown"


def _parse_semantic_id(object_id: Any) -> Optional[int]:
    match = re.search(r"_(\d+)$", str(object_id or "").strip())
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _fact_text(row: Dict[str, Any], object_desc_map: Optional[Dict[str, str]] = None) -> Optional[str]:
    fact_type = str(row.get("type") or "").strip()
    value = str(row.get("value") or "").strip()
    role = str(row.get("role") or "").strip()
    old = str(row.get("old") or "").strip()
    new = str(row.get("new") or "").strip()
    target_fact_type = str(row.get("target_fact_type") or "").strip()

    if fact_type in {"alias", "shared_alias", "routine_use", "significance", "personal_association"} and value:
        return f"{fact_type}: {value}"
    if fact_type == "role" and role:
        return f"role: {role}"
    if fact_type == "owner":
        return "owner fact available"
    if fact_type == "primary_user":
        return "primary user fact available"
    if fact_type == "shared_user":
        return "shared users fact available"
    if fact_type == "shared_reference":
        return "shared reference fact available"
    if fact_type == "order":
        rank = row.get("first_seen_rank")
        if rank is not None:
            return f"order: it was the {rank}th object noticed"
    if fact_type == "frequency":
        count = row.get("n_distinct_observation_poses") or row.get("n_observation_entries")
        if count is not None:
            return f"frequency: observed multiple times ({count})"
    if fact_type == "episodic_anchor":
        anchor_object_id = str(row.get("anchor_object_id") or "").strip()
        anchor_desc = ""
        if object_desc_map and anchor_object_id:
            anchor_desc = str(object_desc_map.get(anchor_object_id) or "").strip()
        relation = str(row.get("relation") or "").strip()
        if anchor_desc and relation:
            return f"episodic anchor: {relation} with {anchor_desc}"
        if anchor_desc:
            return f"episodic anchor: {anchor_desc}"
        anchor = row.get("anchor_goal_id") or relation
        if anchor:
            return f"episodic anchor: {anchor}"
    if row.get("type") in {"update_candidate", "correction_candidate"}:
        if old or new:
            bits = [bit for bit in [old, new] if bit]
            return f"dynamic {target_fact_type or 'fact'}: " + " -> ".join(bits)
    return None


def _dialogue_grounded_ids(dialogue_data: Dict[str, Any]) -> Dict[str, set]:
    ids = {"social": set(), "dynamic": set()}
    turns = []
    if isinstance(dialogue_data, dict):
        turns = dialogue_data.get("dialogue_turns") or dialogue_data.get("turns") or []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        for ref in turn.get("fact_refs") or []:
            if not isinstance(ref, dict):
                continue
            kind = str(ref.get("kind") or "").strip()
            if kind == "social":
                ref_id = ref.get("id")
                if ref_id:
                    ids["social"].add(str(ref_id))
            elif kind == "dynamic":
                ref_id = ref.get("id")
                if ref_id:
                    ids["dynamic"].add(str(ref_id))
                payload = ref.get("payload") or {}
                if isinstance(payload, dict) and payload.get("event_id"):
                    ids["dynamic"].add(str(payload.get("event_id")))
    return ids


def _evidence_text_candidates(evidence: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for key in ["evidence_text", "value", "summary", "expected_answer"]:
        if evidence.get(key):
            out.append(str(evidence.get(key)))
    for key in ["old", "new", "incorrect_summary", "correct_summary"]:
        if evidence.get(key):
            out.append(str(evidence.get(key)))
    payload = evidence.get("payload")
    if isinstance(payload, dict):
        for key in ["old", "new", "incorrect_summary", "correct_summary", "value"]:
            if payload.get(key):
                out.append(str(payload.get(key)))
    return [x for x in out if str(x).strip()]


def _normalized_fact_type(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def _evidence_structural_keys(evidence: Dict[str, Any]) -> List[str]:
    source = str(evidence.get("source_file") or "").strip().lower()
    fact_type = _normalized_fact_type(evidence.get("fact_type"))
    keys: List[str] = []

    if source == "dialogue_metadata.json":
        if fact_type:
            keys.append(f"social:{fact_type}")
            if fact_type in {"owner", "primary-user", "primary_user", "shared-user", "shared_user", "routine-use", "routine_use"}:
                base = fact_type.replace("_", "-")
                if base == "routine-use":
                    keys.append("dynamic:routine-use")
                else:
                    keys.append(f"dynamic:{base}")
        return keys

    if source == "episode_object_social_metadata_with_perceptual.json":
        if fact_type in {"dynamics", "dynamic"}:
            keys.append("dynamic:*")
        elif fact_type in {"episodic-anchor", "order", "frequency", "relative-order"}:
            if fact_type == "episodic-anchor":
                keys.append("episodic:episodic-anchor")
            else:
                keys.append(f"episodic:{fact_type}")
        elif fact_type in {"attribute", "perceptual-attribute"}:
            keys.append("perceptual:attribute")
        elif fact_type in {"relation", "perceptual-relation"}:
            keys.append("perceptual:relation")
        elif fact_type:
            keys.append(fact_type)
    return keys


def _evidence_id_candidates(evidence: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for key in ["fact_id", "event_id", "episodic_fact_id", "perceptual_fact_id"]:
        value = evidence.get(key)
        if value:
            out.append(str(value))
    payload = evidence.get("payload")
    if isinstance(payload, dict):
        for key in ["fact_id", "event_id", "episodic_fact_id", "perceptual_fact_id"]:
            value = payload.get(key)
            if value:
                out.append(str(value))
    return out


def _evidence_object_id(evidence: Dict[str, Any], item: Dict[str, Any]) -> str:
    object_id = evidence.get("object_id")
    if object_id:
        return str(object_id)
    return str(
        item.get("object_id_ref")
        or item.get("object_id")
        or (item.get("target_metadata") or {}).get("object_id")
        or ""
    )


def _load_episode_dialogue(ep_dir: Path) -> Dict[str, Any]:
    path = ep_dir / "dialogue_metadata.json"
    if not path.is_file():
        return {"turns": []}
    data = _load_json(path)
    turns = data.get("turns") if isinstance(data, dict) else None
    return {"turns": turns if isinstance(turns, list) else []}


def _load_episode_object_meta(ep_dir: Path) -> Dict[str, Any]:
    path = ep_dir / "episode_object_social_metadata_with_perceptual.json"
    if not path.is_file():
        return {"objects": []}
    return _load_json(path)


def _load_item_file(path: Path, list_keys: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    data = _load_json(path)
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
    elif isinstance(data, dict):
        items = []
        for key in list_keys:
            value = data.get(key)
            if isinstance(value, list):
                items = [x for x in value if isinstance(x, dict)]
                break
    else:
        items = []
    out: Dict[str, Dict[str, Any]] = {}
    for item in items:
        spec_id = item.get("spec_id")
        if spec_id:
            out[str(spec_id)] = item
    return out


def _oracle_memory_for_object(
    object_row: Dict[str, Any],
    dialogue_data: Dict[str, Any],
    object_desc_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    grounded_ids = _dialogue_grounded_ids(dialogue_data)
    episodic = object_row.get("episodic") or {}
    class_name = str(episodic.get("category") or _object_category(object_row.get("object_id")))
    desc = str(object_row.get("desc") or "").strip()
    filtered_social_facts = [
        row
        for row in (object_row.get("social_facts") or [])
        if str(row.get("fact_id") or "") in grounded_ids["social"]
    ]
    filtered_dynamic_facts = [
        row
        for row in (object_row.get("dynamic_candidates") or [])
        if str(row.get("event_id") or "") in grounded_ids["dynamic"]
    ]
    social_texts = [text for text in (_fact_text(row, object_desc_map) for row in filtered_social_facts) if text]
    dynamic_texts = [text for text in (_fact_text(row, object_desc_map) for row in filtered_dynamic_facts) if text]
    episodic_texts = [
        text
        for text in (_fact_text(row, object_desc_map) for row in (object_row.get("episodic_facts") or []))
        if text
    ]
    perceptual_rows = [row for row in (object_row.get("perceptual_facts") or []) if isinstance(row, dict)]
    summary_bits = []
    if episodic.get("first_seen_rank") is not None:
        summary_bits.append(f"first seen rank {episodic.get('first_seen_rank')}")
    if episodic.get("room_id"):
        summary_bits.append(f"room {episodic.get('room_id')}")
    if episodic.get("coverage_max") is not None:
        try:
            summary_bits.append(f"max coverage {float(episodic.get('coverage_max')):.3f}")
        except Exception:
            pass
    episodic_summary = ", ".join(summary_bits) if summary_bits else "oracle object memory entry"
    memory_sections = [
        f"Target object: {class_name}",
        f"Description: {desc or class_name}",
        f"Episodic summary: {episodic_summary}",
    ]
    if social_texts:
        memory_sections.append("Social facts:\n- " + "\n- ".join(social_texts))
    if dynamic_texts:
        memory_sections.append("Dynamic facts:\n- " + "\n- ".join(dynamic_texts))
    if episodic_texts:
        memory_sections.append("Episodic facts:\n- " + "\n- ".join(episodic_texts))
    memory_text = "\n".join(memory_sections).strip()
    included_ids = set()
    included_keys = set()
    for row in filtered_social_facts:
        if row.get("fact_id"):
            included_ids.add(str(row.get("fact_id")))
        fact_type = _normalized_fact_type(row.get("type"))
        if fact_type:
            included_keys.add(f"social:{fact_type}")
    for row in filtered_dynamic_facts:
        if row.get("event_id"):
            included_ids.add(str(row.get("event_id")))
        target_fact_type = _normalized_fact_type(row.get("target_fact_type"))
        if target_fact_type:
            included_keys.add(f"dynamic:{target_fact_type}")
        included_keys.add("dynamic:*")
    for row in object_row.get("episodic_facts") or []:
        if not isinstance(row, dict):
            continue
        if row.get("episodic_fact_id"):
            included_ids.add(str(row.get("episodic_fact_id")))
        fact_type = _normalized_fact_type(row.get("type"))
        if fact_type:
            included_keys.add(f"episodic:{fact_type}")
    for row in perceptual_rows:
        if row.get("perceptual_fact_id"):
            included_ids.add(str(row.get("perceptual_fact_id")))
        fact_type = _normalized_fact_type(row.get("type"))
        if fact_type:
            included_keys.add(f"perceptual:{fact_type}")
    return {
        "class_name": class_name,
        "object_id": object_row.get("object_id"),
        "desc": desc,
        "episodic_summary": episodic_summary,
        "social_texts": social_texts,
        "dynamic_texts": dynamic_texts,
        "episodic_texts": episodic_texts,
        "included_fact_ids": sorted(included_ids),
        "included_structural_keys": sorted(included_keys),
        "memory_text": memory_text,
    }


def _dialogue_turn_snippets_for_item(item: Dict[str, Any], turns: List[Dict[str, Any]]) -> List[str]:
    seen = set()
    snippets: List[str] = []
    target_fact_ids = set()
    target_event_ids = set()
    for key in ["answer_evidence", "retrieval_evidence", "evidence"]:
        for evidence in item.get(key) or []:
            if not isinstance(evidence, dict):
                continue
            if evidence.get("fact_id"):
                target_fact_ids.add(str(evidence.get("fact_id")))
            if evidence.get("event_id"):
                target_event_ids.add(str(evidence.get("event_id")))
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        refs = turn.get("fact_refs") or []
        matched = False
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            ref_id = ref.get("id")
            if ref_id and str(ref_id) in target_fact_ids:
                matched = True
                break
            payload = ref.get("payload") or {}
            event_id = payload.get("event_id") if isinstance(payload, dict) else None
            if event_id and str(event_id) in target_event_ids:
                matched = True
                break
        if not matched:
            continue
        text = str(turn.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        snippets.append(f"[turn {idx}] {text}")
    return snippets


def _load_episode_bundle(benchmark_dir: Path, episode: str) -> Dict[str, Any]:
    ep_dir = benchmark_dir / episode
    dialogue_data = _load_episode_dialogue(ep_dir)
    object_meta = _load_episode_object_meta(ep_dir)
    qa_items = _load_item_file(ep_dir / "qa.json", ["qa"])
    nav_items = _load_item_file(ep_dir / "navigation_instructions.json", ["instructions", "navigation"])
    object_rows = {}
    object_desc_map = {}
    if isinstance(object_meta, dict):
        for row in object_meta.get("objects") or []:
            if isinstance(row, dict) and row.get("object_id"):
                object_rows[str(row.get("object_id"))] = row
                object_desc_map[str(row.get("object_id"))] = str(row.get("desc") or "").strip()
    return {
        "episode_dir": ep_dir,
        "dialogue_data": dialogue_data,
        "object_meta": object_meta,
        "object_rows": object_rows,
        "object_desc_map": object_desc_map,
        "qa_items": qa_items,
        "nav_items": nav_items,
    }


def _result_files(exp_dir: Path, stem: str) -> List[Path]:
    canonical = exp_dir / f"{stem}.json"
    if canonical.is_file():
        return [canonical]
    paths = sorted(exp_dir.glob(f"{stem}_shard_*.json"))
    if paths:
        return paths
    return sorted(exp_dir.glob(f"{stem}*.json"))


def _load_results(exp_dir: Path, stem: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in _result_files(exp_dir, stem):
        data = _load_json(path)
        if isinstance(data, list):
            rows.extend(x for x in data if isinstance(x, dict))
    dedup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("episode") or ""), str(row.get("spec_id") or ""))
        if key == ("", ""):
            continue
        dedup[key] = row
    return [dedup[k] for k in sorted(dedup)]


def _llm_score(row: Dict[str, Any]) -> Optional[float]:
    llm = row.get("llm_match")
    if isinstance(llm, dict) and isinstance(llm.get("score_0_100"), (int, float)):
        return float(llm.get("score_0_100"))
    return None


def _qa_success(row: Dict[str, Any], mode: str) -> bool:
    if mode == "exact":
        return _cfg_bool((row.get("match") or {}).get("exact")) is True
    if mode == "contains":
        return _cfg_bool((row.get("match") or {}).get("contains")) is True
    if mode == "llm_75":
        score = _llm_score(row)
        if score is None:
            return _cfg_bool((row.get("match") or {}).get("contains")) is True
        return score >= 75.0
    if mode == "llm_100":
        score = _llm_score(row)
        if score is None:
            return _cfg_bool((row.get("match") or {}).get("contains")) is True
        return score >= 100.0
    raise ValueError(f"Unknown QA success mode: {mode}")


def _compare_label(
    oracle_success: bool,
    baseline_row: Optional[Dict[str, Any]],
    task: str,
    qa_mode: str,
) -> str:
    if baseline_row is None:
        return "no_baseline"
    if task == "qa":
        baseline_success = _qa_success(baseline_row, qa_mode)
    else:
        baseline_success = _cfg_bool(baseline_row.get("navigation_success")) is True
    if oracle_success and baseline_success:
        return "both_success"
    if oracle_success and not baseline_success:
        return "oracle_only_success"
    if (not oracle_success) and baseline_success:
        return "oracle_only_failure"
    return "both_fail"


def _evidence_presence(
    item: Dict[str, Any],
    oracle_memory: Dict[str, Any],
    expected_answer: Optional[str] = None,
) -> Dict[str, Any]:
    oracle_memory_text = oracle_memory.get("memory_text") or ""
    norm_memory = _normalize_text(oracle_memory_text)
    expected_norm = _normalize_text(expected_answer)
    included_ids = set(str(x) for x in (oracle_memory.get("included_fact_ids") or []))
    included_keys = set(str(x) for x in (oracle_memory.get("included_structural_keys") or []))

    def _scan(key: str) -> Dict[str, Any]:
        texts: List[str] = []
        matched: List[str] = []
        matched_ids: List[str] = []
        matched_keys: List[str] = []
        for evidence in item.get(key) or []:
            if not isinstance(evidence, dict):
                continue
            structural_hit = False
            for candidate_id in _evidence_id_candidates(evidence):
                if candidate_id in included_ids:
                    matched_ids.append(candidate_id)
                    structural_hit = True
            for structural_key in _evidence_structural_keys(evidence):
                if structural_key in included_keys:
                    matched_keys.append(structural_key)
                    structural_hit = True
            for text in _evidence_text_candidates(evidence):
                texts.append(text)
                if structural_hit:
                    matched.append(text)
                elif _normalize_text(text) and _normalize_text(text) in norm_memory:
                    matched.append(text)
        return {
            f"{key}_texts": texts,
            f"{key}_matched_texts": matched,
            f"{key}_matched_ids": sorted(set(matched_ids)),
            f"{key}_matched_keys": sorted(set(matched_keys)),
            f"{key}_present": bool(matched),
        }

    out = {}
    for key in ["answer_evidence", "retrieval_evidence", "evidence"]:
        out.update(_scan(key))
    out["expected_answer_present"] = bool(expected_norm and expected_norm in norm_memory)
    return out


def _qa_taxonomy(
    row: Dict[str, Any],
    item: Dict[str, Any],
    oracle_memory_text: str,
    presence: Dict[str, Any],
) -> str:
    prediction = str(row.get("prediction") or "").strip()
    pred_norm = _normalize_text(prediction)
    memory_norm = _normalize_text(oracle_memory_text)
    prediction_unknown = pred_norm in {"", "unknown", "dont know", "i dont know", "not sure"}
    prediction_in_memory = bool(pred_norm and pred_norm in memory_norm)
    answer_present = bool(
        presence.get("expected_answer_present")
        or presence.get("answer_evidence_present")
    )
    retrieval_present = bool(presence.get("retrieval_evidence_present"))
    if not answer_present:
        return "schema_missing_info"
    if prediction_unknown:
        return "memory_present_but_unanswered"
    if prediction_in_memory:
        return "wrong_fact_same_object"
    if retrieval_present:
        return "reasoning_or_extraction_failure"
    return "other_or_eval_issue"


def _nav_taxonomy(
    row: Dict[str, Any],
    item: Dict[str, Any],
    oracle_memory_text: str,
    presence: Dict[str, Any],
    nav_success_distance: float,
) -> str:
    selection_made = _cfg_bool(row.get("selection_made")) is True
    raw_first = _first_line(row.get("raw_model_response")).lower()
    selected_distance = row.get("selected_distance_to_target")
    target_visible = _cfg_bool(row.get("target_visible_from_selected_frame_semantic")) is True
    evidence_present = bool(presence.get("evidence_present") or presence.get("retrieval_evidence_present"))
    if not selection_made:
        if not evidence_present:
            return "schema_missing_info"
        if raw_first.startswith("unknown") or raw_first == "":
            return "object_match_failed"
        return "format_or_parser_issue"
    if isinstance(selected_distance, (int, float)) and float(selected_distance) > nav_success_distance:
        if target_visible:
            return "frame_pose_far"
        return "representative_pose_gap"
    return "other_or_eval_issue"


def _top_examples(rows: List[Dict[str, Any]], key: str, limit: int = 3) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key) or "unknown")].append(row)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for label, items in grouped.items():
        out[label] = items[:limit]
    return out


def _aggregate_counter(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, int]:
    counter = Counter(str(row.get(key) or "unknown") for row in rows)
    return dict(counter.most_common())


def _mean_num(rows: Iterable[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
    return mean(vals) if vals else None


def _plot_bar(path: Path, title: str, values: Dict[str, int], xlabel: str = "count") -> None:
    if not values:
        return
    from PIL import Image, ImageDraw, ImageFont

    labels = list(values.keys())
    counts = [values[k] for k in labels]
    width = 1000
    row_h = 28
    left = 320
    top = 50
    right_pad = 80
    bottom = 35
    height = top + bottom + row_h * len(labels)
    max_count = max(counts) or 1
    plot_w = width - left - right_pad
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    title_font = font
    draw.text((width // 2 - len(title) * 3, 10), title, fill="black", font=title_font)
    draw.text((width // 2 - len(xlabel) * 3, height - 18), xlabel, fill="black", font=font)
    for i, (label, value) in enumerate(zip(labels, counts)):
        y = top + i * row_h
        bar_w = 0 if max_count <= 0 else (value / max_count) * plot_w
        draw.text((8, y + 6), label, fill="black", font=font)
        draw.rectangle([left, y + 4, left + int(bar_w), y + 20], fill="#4C78A8")
        draw.text((left + int(bar_w) + 6, y + 6), str(value), fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _plot_hist(path: Path, title: str, values: List[float], xlabel: str) -> None:
    if not values:
        return
    from PIL import Image, ImageDraw, ImageFont

    bins = min(20, max(5, int(math.sqrt(len(values)) + 1)))
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        hi = lo + 1.0
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = min(bins - 1, max(0, int((v - lo) / step)))
        counts[idx] += 1
    width = 900
    height = 420
    left = 60
    right = 20
    top = 45
    bottom = 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_count = max(counts) or 1
    bar_w = plot_w / bins
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((width // 2 - len(title) * 3, 10), title, fill="black", font=font)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="black", width=1)
    draw.line((left, top, left, top + plot_h), fill="black", width=1)
    draw.text((width // 2 - len(xlabel) * 3, height - 18), xlabel, fill="black", font=font)
    for i, count in enumerate(counts):
        x = left + i * bar_w
        h = 0 if max_count <= 0 else (count / max_count) * plot_h
        y = top + plot_h - h
        draw.rectangle([x + 1, y, x + max(1.0, bar_w - 2), y + h], fill="#F58518")
    for tick in range(5):
        frac = tick / 4 if 4 else 0
        x = left + frac * plot_w
        val = lo + frac * (hi - lo)
        draw.text((x - 10, top + plot_h + 6), f"{val:.2f}", fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _plot_grouped_bar(path: Path, title: str, data: Dict[str, Dict[str, int]]) -> None:
    if not data:
        return
    from PIL import Image, ImageDraw, ImageFont

    groups = list(data.keys())
    sublabels = sorted({k for v in data.values() for k in v.keys()})
    width = 1000
    height = 480
    left = 60
    right = 20
    top = 45
    bottom = 100
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_count = max((max(v.values()) if v else 0) for v in data.values()) or 1
    group_w = plot_w / max(1, len(groups))
    bar_w = (group_w * 0.75) / max(1, len(sublabels))
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((width // 2 - len(title) * 3, 10), title, fill="black", font=font)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="black", width=1)
    draw.line((left, top, left, top + plot_h), fill="black", width=1)
    for gi, group in enumerate(groups):
        group_x = left + gi * group_w
        draw.text((group_x + group_w / 2 - len(group) * 3, top + plot_h + 40), group, fill="black", font=font)
        for sj, sub in enumerate(sublabels):
            value = data[group].get(sub, 0)
            h = 0 if max_count <= 0 else (value / max_count) * plot_h
            x = group_x + group_w * 0.125 + sj * bar_w
            y = top + plot_h - h
            color = palette[sj % len(palette)]
            draw.rectangle([x, y, x + max(1.0, bar_w - 2), y + h], fill=color)
    legend_y = height - 55
    for sj, sub in enumerate(sublabels):
        color = palette[sj % len(palette)]
        lx = left + sj * 145
        draw.rectangle([lx, legend_y, lx + 14, legend_y + 14], fill=color)
        draw.text((lx + 20, legend_y + 2), sub, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def analyze(
    oracle_result_dir: Path,
    benchmark_dir: Path,
    output_dir: Path,
    qa_mode: str,
    nav_success_distance: float,
    baseline_result_dir: Optional[Path],
) -> Dict[str, Any]:
    oracle_qa_rows = _load_results(oracle_result_dir, "navchat_qa_results")
    oracle_nav_rows = _load_results(oracle_result_dir, "navchat_nav_results")

    baseline_qa_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    baseline_nav_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if baseline_result_dir is not None:
        for row in _load_results(baseline_result_dir, "navchat_qa_results"):
            baseline_qa_map[(str(row.get("episode")), str(row.get("spec_id")))] = row
        for row in _load_results(baseline_result_dir, "navchat_nav_results"):
            baseline_nav_map[(str(row.get("episode")), str(row.get("spec_id")))] = row

    episodes = sorted(
        {
            str(row.get("episode"))
            for row in oracle_qa_rows + oracle_nav_rows
            if row.get("episode")
        }
    )
    episode_cache = {episode: _load_episode_bundle(benchmark_dir, episode) for episode in episodes}

    qa_failures: List[Dict[str, Any]] = []
    nav_failures: List[Dict[str, Any]] = []
    compare_rows: List[Dict[str, Any]] = []

    for row in oracle_qa_rows:
        episode = str(row.get("episode"))
        spec_id = str(row.get("spec_id"))
        bundle = episode_cache.get(episode, {})
        item = (bundle.get("qa_items") or {}).get(spec_id, {})
        object_id = str(
            item.get("object_id_ref")
            or (item.get("target_metadata") or {}).get("object_id")
            or ""
        )
        object_row = (bundle.get("object_rows") or {}).get(object_id, {})
        oracle_memory = _oracle_memory_for_object(
            object_row,
            bundle.get("dialogue_data") or {},
            bundle.get("object_desc_map") or {},
        )
        turns = (bundle.get("dialogue_data") or {}).get("turns") or []
        presence = _evidence_presence(item, oracle_memory, row.get("expected_answer"))
        success = _qa_success(row, qa_mode)
        compare = _compare_label(success, baseline_qa_map.get((episode, spec_id)), "qa", qa_mode)
        compare_rows.append(
            {
                "task": "qa",
                "episode": episode,
                "spec_id": spec_id,
                "compare_label": compare,
            }
        )
        if success:
            continue
        taxonomy = _qa_taxonomy(row, item, oracle_memory["memory_text"], presence)
        qa_failures.append(
            {
                "episode": episode,
                "spec_id": spec_id,
                "scene_id": row.get("scene_id"),
                "question": row.get("question"),
                "expected_answer": row.get("expected_answer"),
                "prediction": row.get("prediction"),
                "llm_score_0_100": _llm_score(row),
                "match_exact": _cfg_bool((row.get("match") or {}).get("exact")),
                "match_contains": _cfg_bool((row.get("match") or {}).get("contains")),
                "match_token_f1": (row.get("match") or {}).get("token_f1"),
                "qa_success_mode": qa_mode,
                "failure_taxonomy": taxonomy,
                "compare_label": compare,
                "reasoning_difficulty": row.get("reasoning_difficulty"),
                "answer_domain": row.get("answer_domain") or item.get("answer_domain"),
                "retrieval_domains": _cue_domains(row.get("retrieval_cue") or item.get("retrieval_cue")),
                "object_id": object_id,
                "object_category": _object_category(object_id),
                "oracle_desc": oracle_memory.get("desc"),
                "oracle_memory_text": oracle_memory.get("memory_text"),
                "oracle_social_facts": " | ".join(oracle_memory.get("social_texts") or []),
                "oracle_dynamic_facts": " | ".join(oracle_memory.get("dynamic_texts") or []),
                "oracle_episodic_facts": " | ".join(oracle_memory.get("episodic_texts") or []),
                "expected_answer_present": presence.get("expected_answer_present"),
                "answer_evidence_present": presence.get("answer_evidence_present"),
                "retrieval_evidence_present": presence.get("retrieval_evidence_present"),
                "answer_evidence_texts": " | ".join(presence.get("answer_evidence_texts") or []),
                "answer_evidence_matched_texts": " | ".join(presence.get("answer_evidence_matched_texts") or []),
                "retrieval_evidence_texts": " | ".join(presence.get("retrieval_evidence_texts") or []),
                "retrieval_evidence_matched_texts": " | ".join(presence.get("retrieval_evidence_matched_texts") or []),
                "dialogue_turn_snippets": " || ".join(_dialogue_turn_snippets_for_item(item, turns)),
                "raw_model_response": row.get("raw_model_response"),
            }
        )

    for row in oracle_nav_rows:
        episode = str(row.get("episode"))
        spec_id = str(row.get("spec_id"))
        bundle = episode_cache.get(episode, {})
        item = (bundle.get("nav_items") or {}).get(spec_id, {})
        object_id = str(
            item.get("object_id")
            or (item.get("target_metadata") or {}).get("object_id")
            or row.get("target_object_id")
            or ""
        )
        object_row = (bundle.get("object_rows") or {}).get(object_id, {})
        oracle_memory = _oracle_memory_for_object(
            object_row,
            bundle.get("dialogue_data") or {},
            bundle.get("object_desc_map") or {},
        )
        turns = (bundle.get("dialogue_data") or {}).get("turns") or []
        presence = _evidence_presence(item, oracle_memory, None)
        success = _cfg_bool(row.get("navigation_success")) is True
        compare = _compare_label(success, baseline_nav_map.get((episode, spec_id)), "nav", qa_mode)
        compare_rows.append(
            {
                "task": "navigation",
                "episode": episode,
                "spec_id": spec_id,
                "compare_label": compare,
            }
        )
        if success:
            continue
        taxonomy = _nav_taxonomy(row, item, oracle_memory["memory_text"], presence, nav_success_distance)
        nav_failures.append(
            {
                "episode": episode,
                "spec_id": spec_id,
                "scene_id": row.get("scene_id"),
                "instruction": row.get("instruction"),
                "failure_taxonomy": taxonomy,
                "compare_label": compare,
                "reasoning_difficulty": row.get("reasoning_difficulty"),
                "retrieval_domains": _cue_domains(row.get("retrieval_cue") or item.get("retrieval_cue")),
                "object_id": object_id,
                "object_category": _object_category(object_id),
                "selection_made": _cfg_bool(row.get("selection_made")),
                "selection_success": _cfg_bool(row.get("selection_success")),
                "geodesic_success": _cfg_bool(row.get("geodesic_success")),
                "navigation_success": _cfg_bool(row.get("navigation_success")),
                "selected_distance_to_target": row.get("selected_distance_to_target"),
                "geodesic_distance_to_target": row.get("geodesic_distance_to_target"),
                "distance_source": row.get("distance_source"),
                "choice_type": row.get("choice_type"),
                "choice_category": row.get("choice_category"),
                "target_visible_from_selected_frame_semantic": _cfg_bool(row.get("target_visible_from_selected_frame_semantic")),
                "target_observed_from_selected_frame": _cfg_bool(row.get("target_observed_from_selected_frame")),
                "selected_frame_target_pixel_ratio": row.get("selected_frame_target_pixel_ratio"),
                "oracle_desc": oracle_memory.get("desc"),
                "oracle_memory_text": oracle_memory.get("memory_text"),
                "oracle_social_facts": " | ".join(oracle_memory.get("social_texts") or []),
                "oracle_dynamic_facts": " | ".join(oracle_memory.get("dynamic_texts") or []),
                "oracle_episodic_facts": " | ".join(oracle_memory.get("episodic_texts") or []),
                "evidence_present": presence.get("evidence_present"),
                "retrieval_evidence_present": presence.get("retrieval_evidence_present"),
                "evidence_texts": " | ".join(presence.get("evidence_texts") or []),
                "evidence_matched_texts": " | ".join(presence.get("evidence_matched_texts") or []),
                "dialogue_turn_snippets": " || ".join(_dialogue_turn_snippets_for_item(item, turns)),
                "raw_model_response": row.get("raw_model_response"),
            }
        )

    summary = {
        "oracle_result_dir": str(oracle_result_dir),
        "benchmark_dir": str(benchmark_dir),
        "baseline_result_dir": None if baseline_result_dir is None else str(baseline_result_dir),
        "qa_success_mode": qa_mode,
        "nav_success_distance": nav_success_distance,
        "oracle_qa_items": len(oracle_qa_rows),
        "oracle_nav_items": len(oracle_nav_rows),
        "qa_failures": len(qa_failures),
        "nav_failures": len(nav_failures),
        "qa_failure_taxonomy": _aggregate_counter(qa_failures, "failure_taxonomy"),
        "nav_failure_taxonomy": _aggregate_counter(nav_failures, "failure_taxonomy"),
        "qa_failure_answer_domains": _aggregate_counter(qa_failures, "answer_domain"),
        "qa_failure_retrieval_domains": _aggregate_counter(qa_failures, "retrieval_domains"),
        "nav_failure_retrieval_domains": _aggregate_counter(nav_failures, "retrieval_domains"),
        "qa_compare_labels": _aggregate_counter([r for r in compare_rows if r["task"] == "qa"], "compare_label"),
        "nav_compare_labels": _aggregate_counter([r for r in compare_rows if r["task"] == "navigation"], "compare_label"),
        "nav_failure_selected_distance_mean": _mean_num(nav_failures, "selected_distance_to_target"),
        "nav_failure_geodesic_distance_mean": _mean_num(nav_failures, "geodesic_distance_to_target"),
        "qa_examples_by_taxonomy": _top_examples(qa_failures, "failure_taxonomy", limit=3),
        "nav_examples_by_taxonomy": _top_examples(nav_failures, "failure_taxonomy", limit=3),
    }

    _write_csv(output_dir / "qa_failures.csv", qa_failures)
    _write_csv(output_dir / "nav_failures.csv", nav_failures)
    _write_csv(output_dir / "oracle_vs_baseline_compare.csv", compare_rows)
    _write_json(output_dir / "summary.json", summary)

    _plot_bar(output_dir / "plots" / "qa_failure_taxonomy.png", "Oracle QA Failure Taxonomy", summary["qa_failure_taxonomy"])
    _plot_bar(output_dir / "plots" / "nav_failure_taxonomy.png", "Oracle Navigation Failure Taxonomy", summary["nav_failure_taxonomy"])
    _plot_bar(output_dir / "plots" / "qa_failure_answer_domain.png", "Oracle QA Failures by Answer Domain", summary["qa_failure_answer_domains"])
    _plot_bar(output_dir / "plots" / "nav_failure_retrieval_domain.png", "Oracle Navigation Failures by Retrieval Domain", summary["nav_failure_retrieval_domains"])
    if baseline_result_dir is not None:
        _plot_grouped_bar(
            output_dir / "plots" / "oracle_vs_baseline_compare.png",
            "Oracle vs Baseline Outcome Comparison",
            {
                "qa": summary["qa_compare_labels"],
                "navigation": summary["nav_compare_labels"],
            },
        )
    _plot_hist(
        output_dir / "plots" / "nav_failure_selected_distance_hist.png",
        "Oracle Navigation Failures: Selected Distance",
        [float(row["selected_distance_to_target"]) for row in nav_failures if isinstance(row.get("selected_distance_to_target"), (int, float))],
        "selected distance to target (m)",
    )

    report = []
    report.append("# Oracle Failure Analysis\n")
    report.append(f"- oracle result dir: `{oracle_result_dir}`")
    report.append(f"- benchmark dir: `{benchmark_dir}`")
    report.append(f"- baseline result dir: `{baseline_result_dir}`" if baseline_result_dir else "- baseline result dir: none")
    report.append(f"- QA success mode: `{qa_mode}`")
    report.append(f"- nav success distance: `{nav_success_distance}`")
    report.append("")
    report.append("## Counts")
    report.append(f"- oracle QA items: {len(oracle_qa_rows)}")
    report.append(f"- oracle nav items: {len(oracle_nav_rows)}")
    report.append(f"- QA failures: {len(qa_failures)}")
    report.append(f"- nav failures: {len(nav_failures)}")
    report.append("")
    report.append("## QA Failure Taxonomy")
    for key, value in summary["qa_failure_taxonomy"].items():
        report.append(f"- {key}: {value}")
    report.append("")
    report.append("## Navigation Failure Taxonomy")
    for key, value in summary["nav_failure_taxonomy"].items():
        report.append(f"- {key}: {value}")
    report.append("")
    report.append("## Oracle vs Baseline")
    report.append("### QA")
    for key, value in summary["qa_compare_labels"].items():
        report.append(f"- {key}: {value}")
    report.append("### Navigation")
    for key, value in summary["nav_compare_labels"].items():
        report.append(f"- {key}: {value}")
    report.append("")
    report.append("## Example QA Failures")
    for label, rows in summary["qa_examples_by_taxonomy"].items():
        report.append(f"### {label}")
        for row in rows:
            report.append(
                f"- `{row['episode']}/{row['spec_id']}` expected=`{row.get('expected_answer')}` "
                f"prediction=`{row.get('prediction')}`"
            )
    report.append("")
    report.append("## Example Navigation Failures")
    for label, rows in summary["nav_examples_by_taxonomy"].items():
        report.append(f"### {label}")
        for row in rows:
            report.append(
                f"- `{row['episode']}/{row['spec_id']}` choice=`{row.get('choice_type')}` "
                f"selected_dist={row.get('selected_distance_to_target')}"
            )
    _write_text(output_dir / "report.md", "\n".join(report) + "\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle_result_dir", type=Path, required=True)
    parser.add_argument("--benchmark_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--baseline_result_dir", type=Path, default=None)
    parser.add_argument(
        "--qa_success_mode",
        choices=["llm_100", "llm_75", "contains", "exact"],
        default="llm_100",
        help="How to define QA success before extracting failures.",
    )
    parser.add_argument(
        "--nav_success_distance",
        type=float,
        default=1.5,
        help="Distance threshold used for taxonomy heuristics on navigation failures.",
    )
    args = parser.parse_args()

    summary = analyze(
        oracle_result_dir=args.oracle_result_dir,
        benchmark_dir=args.benchmark_dir,
        output_dir=args.output_dir,
        qa_mode=args.qa_success_mode,
        nav_success_distance=args.nav_success_distance,
        baseline_result_dir=args.baseline_result_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
