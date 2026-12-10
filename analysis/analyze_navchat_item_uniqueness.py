#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Tuple


def normalize_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = text.replace("'", "'").replace("'", "'").replace(""", '"').replace(""", '"')
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def iter_episode_dirs(root: Path) -> Iterable[Path]:
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "qa.json").exists() and (path / "navigation_instructions.json").exists():
            yield path


def object_category(object_id: str) -> str:
    object_id = str(object_id or "")
    if "_" not in object_id:
        return object_id
    return object_id.rsplit("_", 1)[0]


def evidence_text_set(evidence: Iterable[Dict[str, Any]]) -> Tuple[str, ...]:
    return tuple(
        sorted(
            normalize_text(ev.get("evidence_text") or "")
            for ev in (evidence or [])
            if normalize_text(ev.get("evidence_text") or "")
        )
    )


def cue_domains(item: Dict[str, Any]) -> str:
    cue = item.get("retrieval_cue") if isinstance(item.get("retrieval_cue"), dict) else {}
    return "+".join(sorted(str(x) for x in cue.get("domains", []) if x)) or "unknown"


def cue_types(item: Dict[str, Any]) -> str:
    cue = item.get("retrieval_cue") if isinstance(item.get("retrieval_cue"), dict) else {}
    return "+".join(sorted(str(x) for x in cue.get("types", []) if x)) or "unknown"


def collision_groups(
    rows: List[Dict[str, Any]],
    *,
    task: str,
    key_kind: str,
) -> List[Dict[str, Any]]:
    grouped: DefaultDict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        object_id = str(row.get("object_id") or row.get("object_id_ref") or "")
        if task == "qa":
            if key_kind == "exact_text":
                key = (normalize_text(row.get("question") or ""),)
            elif key_kind == "retrieval_cue":
                key = (object_category(object_id), evidence_text_set(row.get("retrieval_evidence") or []))
            else:
                raise ValueError(key_kind)
        else:
            if key_kind == "exact_text":
                key = (normalize_text(row.get("instruction_en") or ""),)
            elif key_kind == "retrieval_cue":
                key = (object_category(object_id), evidence_text_set(row.get("evidence") or []))
            else:
                raise ValueError(key_kind)
        grouped[key].append(row)

    out: List[Dict[str, Any]] = []
    for key, group_rows in grouped.items():
        object_ids = sorted({str(row.get("object_id") or row.get("object_id_ref") or "") for row in group_rows})
        if len(object_ids) <= 1:
            continue
        episode = str(group_rows[0].get("episode") or "")
        sample = group_rows[0]
        out.append(
            {
                "task": task,
                "key_kind": key_kind,
                "episode": episode,
                "category": object_category(object_ids[0]),
                "num_items": len(group_rows),
                "num_objects": len(object_ids),
                "object_ids": object_ids,
                "cue_domains": cue_domains(sample),
                "cue_types": cue_types(sample),
                "cue_summary": sample.get("cue_summary") or "",
                "example_text": sample.get("question") or sample.get("instruction_en") or "",
                "evidence_texts": list(key[1]) if key_kind == "retrieval_cue" and len(key) > 1 else [],
                "spec_ids": [row.get("spec_id") for row in group_rows],
            }
        )
    out.sort(key=lambda row: (-row["num_objects"], -row["num_items"], row["episode"], row["example_text"]))
    return out


def load_rows(root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    qa_rows: List[Dict[str, Any]] = []
    nav_rows: List[Dict[str, Any]] = []
    for ep_dir in iter_episode_dirs(root):
        episode = ep_dir.name
        qa_data = json.loads((ep_dir / "qa.json").read_text(encoding="utf-8"))
        for row in qa_data.get("qa", []):
            copied = dict(row)
            copied["episode"] = episode
            qa_rows.append(copied)
        nav_data = json.loads((ep_dir / "navigation_instructions.json").read_text(encoding="utf-8"))
        for row in nav_data.get("instructions", []):
            copied = dict(row)
            copied["episode"] = episode
            nav_rows.append(copied)
    return qa_rows, nav_rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "task",
        "key_kind",
        "episode",
        "category",
        "num_items",
        "num_objects",
        "object_ids",
        "cue_domains",
        "cue_types",
        "cue_summary",
        "example_text",
        "evidence_texts",
        "spec_ids",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["object_ids"] = json.dumps(out.get("object_ids", []), ensure_ascii=False)
            out["evidence_texts"] = json.dumps(out.get("evidence_texts", []), ensure_ascii=False)
            out["spec_ids"] = json.dumps(out.get("spec_ids", []), ensure_ascii=False)
            writer.writerow(out)


def summarize(total: int, groups: List[Dict[str, Any]]) -> Dict[str, Any]:
    ambiguous_items = sum(row["num_items"] for row in groups)
    return {
        "total_items": total,
        "ambiguous_groups": len(groups),
        "ambiguous_items": ambiguous_items,
        "ambiguous_item_rate": round(ambiguous_items / total, 6) if total else 0.0,
        "episodes_affected": len({row["episode"] for row in groups}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze whether QA questions and navigation instructions uniquely identify an object within each episode."
    )
    parser.add_argument("--benchmark_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sample_limit", type=int, default=10)
    args = parser.parse_args()

    root = Path(args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qa_rows, nav_rows = load_rows(root)
    qa_exact = collision_groups(qa_rows, task="qa", key_kind="exact_text")
    qa_retrieval = collision_groups(qa_rows, task="qa", key_kind="retrieval_cue")
    nav_exact = collision_groups(nav_rows, task="nav", key_kind="exact_text")
    nav_retrieval = collision_groups(nav_rows, task="nav", key_kind="retrieval_cue")

    write_csv(out_dir / "qa_exact_text_collisions.csv", qa_exact)
    write_csv(out_dir / "qa_retrieval_cue_collisions.csv", qa_retrieval)
    write_csv(out_dir / "nav_exact_text_collisions.csv", nav_exact)
    write_csv(out_dir / "nav_retrieval_cue_collisions.csv", nav_retrieval)

    summary = {
        "qa_exact_text": summarize(len(qa_rows), qa_exact),
        "qa_retrieval_cue": summarize(len(qa_rows), qa_retrieval),
        "nav_exact_text": summarize(len(nav_rows), nav_exact),
        "nav_retrieval_cue": summarize(len(nav_rows), nav_retrieval),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["# NavChat Item Uniqueness Analysis", ""]
    for name, stats in summary.items():
        lines.append(f"## {name}")
        lines.append(f"- total items: {stats['total_items']}")
        lines.append(f"- ambiguous groups: {stats['ambiguous_groups']}")
        lines.append(f"- ambiguous items: {stats['ambiguous_items']} ({stats['ambiguous_item_rate'] * 100:.2f}%)")
        lines.append(f"- episodes affected: {stats['episodes_affected']}")
        lines.append("")
    for title, rows in [
        ("QA retrieval-cue collision examples", qa_retrieval),
        ("Nav retrieval-cue collision examples", nav_retrieval),
        ("QA exact-text collision examples", qa_exact),
        ("Nav exact-text collision examples", nav_exact),
    ]:
        lines.append(f"## {title}")
        for row in rows[: args.sample_limit]:
            lines.append(
                f"- `{row['episode']}` {row['category']} objects={row['object_ids']} specs={row['spec_ids']}"
            )
            lines.append(f"  - text: {row['example_text']}")
            if row["evidence_texts"]:
                lines.append(f"  - evidence: {row['evidence_texts']}")
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"wrote: {out_dir}")


if __name__ == "__main__":
    main()
