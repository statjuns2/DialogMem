#!/usr/bin/env python3
"""Analyze agreement between NavChat human validation labels and LLM validation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from openpyxl import load_workbook


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_xlsx(path: Path) -> List[Dict[str, Any]]:
    wb = load_workbook(path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(v) if v is not None else "" for v in rows[0]]
    output: List[Dict[str, Any]] = []
    for row in rows[1:]:
        if row is None:
            continue
        values = list(row)
        if not any(v is not None and str(v).strip() != "" for v in values):
            continue
        item = {}
        for idx, header in enumerate(headers):
            item[header] = values[idx] if idx < len(values) else None
        output.append(item)
    return output


def _as_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "na", "n/a", "none", "null", "unknown"}:
        return None
    if text in {"1", "true", "yes", "y", "valid", "correct", "supported"}:
        return True
    if text in {"0", "false", "no", "n", "invalid", "incorrect", "unsupported"}:
        return False
    return None


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None or str(value).strip() == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _majority(values: Iterable[Optional[bool]]) -> Optional[bool]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    true_count = sum(clean)
    false_count = len(clean) - true_count
    if true_count == false_count:
        return None
    return true_count > false_count


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _human_valid(task: str, row: Dict[str, Any]) -> Optional[bool]:
    if task == "qa":
        cue_grounded = _as_bool(row.get("retrieval_cue_grounded"))
        answer_grounded = _as_bool(row.get("answer_evidence_grounded"))
        hallucination = _as_bool(row.get("hallucination"))
        quality = _as_float(row.get("overall_quality_1_5"))
        if None in {cue_grounded, answer_grounded, hallucination}:
            return None
        return bool(cue_grounded and answer_grounded and not hallucination and (quality is None or quality >= 4))
    if task == "navigation":
        target_grounded = _as_bool(row.get("target_grounded"))
        hallucination = _as_bool(row.get("hallucination"))
        quality = _as_float(row.get("instruction_quality_1_5"))
        if None in {target_grounded, hallucination}:
            return None
        return bool(target_grounded and not hallucination and (quality is None or quality >= 4))
    if task == "dialogue":
        fact_grounded = _as_bool(row.get("fact_grounded"))
        quality = _as_float(row.get("dialogue_quality_1_5"))
        if fact_grounded is None:
            return None
        return bool(fact_grounded and (quality is None or quality >= 4))
    return None


def _human_hallucination(task: str, rows: List[Dict[str, str]]) -> Optional[bool]:
    if task not in {"qa", "navigation"}:
        return None
    return _majority(_as_bool(row.get("hallucination")) for row in rows)


def _quality_field(task: str) -> str:
    if task == "navigation":
        return "instruction_quality_1_5"
    if task == "dialogue":
        return "dialogue_quality_1_5"
    return "overall_quality_1_5"


def _llm_hallucination(llm_features: Dict[str, Any]) -> Optional[bool]:
    if not llm_features:
        return None
    issue_codes = {str(code) for code in (llm_features.get("issue_codes") or [])}
    num_major = llm_features.get("num_major")
    try:
        num_major_value = int(num_major or 0)
    except (TypeError, ValueError):
        num_major_value = 0
    return bool(num_major_value > 0 or "H_LLM_UNGROUNDED" in issue_codes)


def _cohen_kappa(pairs: List[Tuple[bool, bool]]) -> Optional[float]:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    a_counts = Counter(a for a, _ in pairs)
    b_counts = Counter(b for _, b in pairs)
    pe = sum((a_counts[label] / n) * (b_counts[label] / n) for label in {True, False})
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(1 - po) < 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def _accuracy(pairs: List[Tuple[bool, bool]]) -> Optional[float]:
    if not pairs:
        return None
    return sum(a == b for a, b in pairs) / len(pairs)


def _f1(pairs: List[Tuple[bool, bool]]) -> Optional[float]:
    if not pairs:
        return None
    tp = sum(h and l for h, l in pairs)
    fp = sum((not h) and l for h, l in pairs)
    fn = sum(h and (not l) for h, l in pairs)
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else None


def _rank(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    return _pearson(_rank(xs), _rank(ys))


def _load_samples(paths: List[str]) -> Dict[str, Dict[str, Any]]:
    samples = {}
    for path_str in paths:
        path = Path(path_str)
        for row in _read_jsonl(path):
            samples[row["annotation_id"]] = row
    return samples


def _load_human_rows(paths: List[str]) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for path_str in paths:
        path = Path(path_str)
        if path.suffix.lower() == ".xlsx":
            rows = _read_xlsx(path)
        else:
            rows = _read_csv(path)
        for row in rows:
            annotation_id = row.get("annotation_id")
            if annotation_id:
                grouped[annotation_id].append(row)
    return grouped


def analyze(samples: Dict[str, Dict[str, Any]], human_rows: Dict[str, List[Dict[str, str]]]) -> Dict[str, Any]:
    per_item = []
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for annotation_id, sample in samples.items():
        rows = human_rows.get(annotation_id) or []
        if not rows:
            continue
        task = sample.get("task")
        human_valid = _majority(_human_valid(task, row) for row in rows)
        human_hallucination = _human_hallucination(str(task), rows)
        quality_field = _quality_field(str(task))
        overall = _mean(_as_float(row.get(quality_field)) for row in rows)
        llm_features = ((sample.get("llm_validation") or {}).get("features") or {})
        llm_valid = llm_features.get("llm_valid_binary")
        llm_quality = llm_features.get("quality_score_1_5")
        llm_hallucination = _llm_hallucination(llm_features)
        record = {
            "annotation_id": annotation_id,
            "task": task,
            "num_human_annotations": len(rows),
            "human_valid": human_valid,
            "human_hallucination": human_hallucination,
            "human_overall_quality_mean": overall,
            "llm_valid_binary": llm_valid,
            "llm_hallucination": llm_hallucination,
            "llm_quality_score_1_5": llm_quality,
            "llm_num_major": llm_features.get("num_major"),
            "llm_num_warning": llm_features.get("num_warning"),
        }
        per_item.append(record)
        by_task[str(task)].append(record)

    def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        binary_pairs = [
            (r["human_valid"], r["llm_valid_binary"])
            for r in records
            if r.get("human_valid") is not None and r.get("llm_valid_binary") is not None
        ]
        quality_pairs = [
            (float(r["human_overall_quality_mean"]), float(r["llm_quality_score_1_5"]))
            for r in records
            if r.get("human_overall_quality_mean") is not None and r.get("llm_quality_score_1_5") is not None
        ]
        hallucination_pairs = [
            (r["human_hallucination"], r["llm_hallucination"])
            for r in records
            if r.get("human_hallucination") is not None and r.get("llm_hallucination") is not None
        ]
        human_q = [x for x, _ in quality_pairs]
        llm_q = [y for _, y in quality_pairs]
        return {
            "num_items_with_human_labels": len(records),
            "num_binary_pairs": len(binary_pairs),
            "human_valid_rate": (
                sum(r["human_valid"] is True for r in records if r.get("human_valid") is not None)
                / sum(r.get("human_valid") is not None for r in records)
                if any(r.get("human_valid") is not None for r in records)
                else None
            ),
            "llm_valid_rate_on_labeled": (
                sum(r["llm_valid_binary"] is True for r in records if r.get("llm_valid_binary") is not None)
                / sum(r.get("llm_valid_binary") is not None for r in records)
                if any(r.get("llm_valid_binary") is not None for r in records)
                else None
            ),
            "accuracy": _accuracy(binary_pairs),
            "cohen_kappa": _cohen_kappa(binary_pairs),
            "f1_valid_as_positive": _f1(binary_pairs),
            "num_quality_pairs": len(quality_pairs),
            "pearson_quality": _pearson(human_q, llm_q),
            "spearman_quality": _spearman(human_q, llm_q),
            "num_hallucination_pairs": len(hallucination_pairs),
            "hallucination_accuracy": _accuracy(hallucination_pairs),
            "hallucination_cohen_kappa": _cohen_kappa(hallucination_pairs),
            "f1_hallucination_as_positive": _f1(hallucination_pairs),
        }

    return {
        "overall": summarize(per_item),
        "by_task": {task: summarize(records) for task, records in sorted(by_task.items())},
        "per_item": per_item,
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample_jsonl", nargs="+", required=True)
    parser.add_argument("--human_csv", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args.sample_jsonl)
    human_rows = _load_human_rows(args.human_csv)
    result = analyze(samples, human_rows)
    (output_dir / "human_llm_agreement_summary.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "per_item"}, indent=2),
        encoding="utf-8",
    )
    _write_csv(output_dir / "human_llm_agreement_per_item.csv", result["per_item"])
    print(json.dumps({k: v for k, v in result.items() if k != "per_item"}, indent=2))


if __name__ == "__main__":
    main()
