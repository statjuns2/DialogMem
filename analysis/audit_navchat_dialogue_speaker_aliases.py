#!/usr/bin/env python3
"""Audit and optionally repair speaker mismatches in NavChat alias facts.

The common failure this catches is:

    Yuna: I always call that my bunk.
    fact_refs[0].speaker_id == Lucas

Downstream QA/navigation generation may then produce "Lucas calls it ...",
which is unsupported by the dialogue surface.  By default this script only
reports issues.  With --apply it repairs first-person singular alias facts in
dialogue/object metadata, and with --repair_generated_items it also rewrites
generated QA/navigation surfaces that cite the wrong speaker.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


FIRST_PERSON_SINGULAR_RE = re.compile(r"\b(i|my|mine|i'm|i’ve|i'd|i’ll)\b", re.IGNORECASE)
FIRST_PERSON_PLURAL_RE = re.compile(r"\b(we|our|ours|we're|we’ve|we'd|we’ll)\b", re.IGNORECASE)


@dataclass
class AliasIssue:
    episode: str
    turn_index: int
    fact_id: str
    object_id: str
    value: str
    text: str
    actual_speaker_id: str
    actual_speaker: str
    recorded_speaker_id: str
    recorded_speaker: str
    singular_first_person: bool
    plural_first_person: bool
    safe_auto_fix: bool


@dataclass
class AffectedItem:
    episode: str
    file: str
    index: int
    spec_id: str
    object_id: str
    recorded_speaker: str
    actual_speaker: str
    value: str
    old_alias_surface: str
    new_alias_surface: str
    old_evidence_text: str
    new_evidence_text: str


def load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def person_name_map(dialogue: Dict[str, Any]) -> Dict[str, str]:
    context = dialogue.get("household_person_context") or {}
    mapping = dict(context.get("person_id_to_display_name") or {})
    for member in context.get("household_members") or []:
        pid = member.get("person_id")
        name = member.get("display_name")
        if pid and name:
            mapping.setdefault(pid, name)
    return mapping


def possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def alias_surface(name: str, value: str) -> str:
    value = str(value or "").strip()
    lower = value.lower()
    if lower.startswith("my "):
        return f"{possessive(name)} {value[3:]}"
    if lower == "mine":
        return possessive(name)
    if lower.startswith("our "):
        return f"{possessive(name)} {value[4:]}"
    if lower == "ours":
        return possessive(name)
    return value


def evidence_text(name: str, value: str) -> str:
    return f'{name} calls it "{alias_surface(name, value)}"'


def ref_object_id(ref: Dict[str, Any]) -> str:
    for key in ("subject_object_id", "object_id", "target_object_id"):
        if ref.get(key):
            return str(ref[key])
    return ""


def object_id_by_social_fact(ep_dir: Path) -> Dict[str, str]:
    data = load_json(ep_dir / "episode_object_social_metadata_with_perceptual.json", {})
    objects = data.get("objects") or data.get("memory_objects") or []
    mapping: Dict[str, str] = {}
    for obj in objects:
        object_id = str(obj.get("object_id") or "")
        if not object_id:
            continue
        for fact in obj.get("social_facts") or []:
            fact_id = fact.get("fact_id") or fact.get("id")
            if fact_id:
                mapping[str(fact_id)] = object_id
    return mapping


def iter_episode_dirs(root: Path) -> Iterable[Path]:
    for ep_dir in sorted(root.iterdir()):
        if ep_dir.is_dir() and (ep_dir / "dialogue_metadata.json").is_file():
            yield ep_dir


def find_alias_issues(ep_dir: Path, *, include_plural: bool = False) -> List[AliasIssue]:
    dialogue = load_json(ep_dir / "dialogue_metadata.json", {})
    names = person_name_map(dialogue)
    object_by_fact = object_id_by_social_fact(ep_dir)
    surface_turns = dialogue.get("turns") or []
    issues: List[AliasIssue] = []
    for idx, turn in enumerate(dialogue.get("structured_turns") or []):
        actual_id = turn.get("speaker_person_id")
        if not actual_id:
            continue
        actual_name = names.get(actual_id) or turn.get("speaker") or actual_id
        text = turn.get("text") or turn.get("utterance") or turn.get("content") or ""
        if not text and idx < len(surface_turns):
            text = (
                surface_turns[idx].get("text")
                or surface_turns[idx].get("utterance")
                or surface_turns[idx].get("content")
                or ""
            )
        singular = bool(FIRST_PERSON_SINGULAR_RE.search(text))
        plural = bool(FIRST_PERSON_PLURAL_RE.search(text))
        for ref in turn.get("fact_refs") or []:
            if ref.get("type") != "alias" or not ref.get("speaker_id"):
                continue
            recorded_id = ref.get("speaker_id")
            if recorded_id == actual_id:
                continue
            value = str(ref.get("value") or "")
            fact_id = str(ref.get("id") or ref.get("fact_id") or "")
            object_id = ref_object_id(ref) or object_by_fact.get(fact_id) or ""
            if not object_id:
                ids = turn.get("content_object_ids") or turn.get("mentioned_object_ids") or []
                if len(ids) == 1:
                    object_id = str(ids[0])
            value_singular = value.lower().startswith("my ") or value.lower() == "mine"
            value_plural = value.lower().startswith("our ") or value.lower() == "ours"
            safe = bool(singular or value_singular or (include_plural and (plural or value_plural)))
            issues.append(
                AliasIssue(
                    episode=ep_dir.name,
                    turn_index=idx,
                    fact_id=fact_id,
                    object_id=object_id,
                    value=value,
                    text=text,
                    actual_speaker_id=str(actual_id),
                    actual_speaker=str(actual_name),
                    recorded_speaker_id=str(recorded_id),
                    recorded_speaker=str(names.get(recorded_id) or recorded_id),
                    singular_first_person=bool(singular or value_singular),
                    plural_first_person=bool(plural or value_plural),
                    safe_auto_fix=safe,
                )
            )
    return issues


def issue_key(issue: AliasIssue) -> Tuple[str, str, str]:
    return issue.fact_id, issue.object_id, issue.value


def repair_dialogue_metadata(ep_dir: Path, issues: List[AliasIssue]) -> int:
    if not issues:
        return 0
    safe = {issue_key(issue): issue for issue in issues if issue.safe_auto_fix}
    if not safe:
        return 0
    object_by_fact = object_id_by_social_fact(ep_dir)
    path = ep_dir / "dialogue_metadata.json"
    data = load_json(path, {})
    changed = 0
    for section in ("structured_turns", "turns"):
        for turn in data.get(section) or []:
            for ref in turn.get("fact_refs") or []:
                if ref.get("type") != "alias":
                    continue
                key = (
                    str(ref.get("id") or ref.get("fact_id") or ""),
                    ref_object_id(ref)
                    or object_by_fact.get(str(ref.get("id") or ref.get("fact_id") or ""), ""),
                    str(ref.get("value") or ""),
                )
                issue = safe.get(key)
                if issue and ref.get("speaker_id") != issue.actual_speaker_id:
                    ref["speaker_id"] = issue.actual_speaker_id
                    changed += 1
    if changed:
        dump_json(path, data)
    return changed


def repair_object_metadata(ep_dir: Path, issues: List[AliasIssue]) -> int:
    path = ep_dir / "episode_object_social_metadata_with_perceptual.json"
    data = load_json(path, {})
    objects = data.get("objects") or data.get("memory_objects") or []
    by_fact_id = {issue.fact_id: issue for issue in issues if issue.safe_auto_fix and issue.fact_id}
    changed = 0
    for obj in objects:
        for fact in obj.get("social_facts") or []:
            if fact.get("type") != "alias":
                continue
            issue = by_fact_id.get(str(fact.get("fact_id") or fact.get("id") or ""))
            if issue and fact.get("speaker_id") != issue.actual_speaker_id:
                fact["speaker_id"] = issue.actual_speaker_id
                changed += 1
    if changed:
        dump_json(path, data)
    return changed


def strings_in_item(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from strings_in_item(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from strings_in_item(item)


def replace_strings(obj: Any, replacements: List[Tuple[str, str]]) -> Any:
    if isinstance(obj, str):
        text = obj
        for old, new in replacements:
            if old:
                text = text.replace(old, new)
        return text
    if isinstance(obj, list):
        return [replace_strings(item, replacements) for item in obj]
    if isinstance(obj, dict):
        return {key: replace_strings(value, replacements) for key, value in obj.items()}
    return obj


def affected_item_for_issue(item: Dict[str, Any], issue: AliasIssue) -> Optional[AffectedItem]:
    object_id = item.get("object_id_ref") or item.get("object_id") or ""
    if object_id != issue.object_id:
        return None
    old_alias = alias_surface(issue.recorded_speaker, issue.value)
    new_alias = alias_surface(issue.actual_speaker, issue.value)
    old_evidence = evidence_text(issue.recorded_speaker, issue.value)
    new_evidence = evidence_text(issue.actual_speaker, issue.value)
    joined = "\n".join(strings_in_item(item))
    if old_evidence not in joined and old_alias not in joined:
        return None
    return AffectedItem(
        episode=issue.episode,
        file="",
        index=-1,
        spec_id=str(item.get("spec_id") or item.get("instruction_id") or item.get("id") or ""),
        object_id=issue.object_id,
        recorded_speaker=issue.recorded_speaker,
        actual_speaker=issue.actual_speaker,
        value=issue.value,
        old_alias_surface=old_alias,
        new_alias_surface=new_alias,
        old_evidence_text=old_evidence,
        new_evidence_text=new_evidence,
    )


def repair_generated_items(ep_dir: Path, issues: List[AliasIssue]) -> Tuple[int, List[AffectedItem]]:
    affected: List[AffectedItem] = []
    changed_items = 0
    safe_issues = [issue for issue in issues if issue.safe_auto_fix]
    for filename, key in (("qa.json", "qa"), ("navigation_instructions.json", "instructions")):
        path = ep_dir / filename
        data = load_json(path, None)
        if not isinstance(data, dict):
            continue
        rows = data.get(key)
        if not isinstance(rows, list):
            continue
        new_rows = []
        changed = False
        for idx, item in enumerate(rows):
            updated = item
            item_changed = False
            for issue in safe_issues:
                hit = affected_item_for_issue(updated, issue)
                if not hit:
                    continue
                hit.file = filename
                hit.index = idx
                affected.append(hit)
                replacements = [
                    (hit.old_evidence_text, hit.new_evidence_text),
                    (hit.old_alias_surface, hit.new_alias_surface),
                    (f"What does {issue.recorded_speaker} call", f"What does {issue.actual_speaker} call"),
                    (f"{issue.recorded_speaker} calls it", f"{issue.actual_speaker} calls it"),
                    (f"{issue.recorded_speaker} calls", f"{issue.actual_speaker} calls"),
                    (issue.recorded_speaker, issue.actual_speaker),
                ]
                updated = replace_strings(updated, replacements)
                item_changed = True
            if item_changed:
                changed_items += 1
                changed = True
            new_rows.append(updated)
        if changed:
            data[key] = new_rows
            dump_json(path, data)
    return changed_items, affected


def scan_generated_items(ep_dir: Path, issues: List[AliasIssue]) -> List[AffectedItem]:
    affected: List[AffectedItem] = []
    safe_issues = [issue for issue in issues if issue.safe_auto_fix]
    for filename, key in (("qa.json", "qa"), ("navigation_instructions.json", "instructions")):
        path = ep_dir / filename
        data = load_json(path, None)
        if not isinstance(data, dict):
            continue
        rows = data.get(key)
        if not isinstance(rows, list):
            continue
        for idx, item in enumerate(rows):
            for issue in safe_issues:
                hit = affected_item_for_issue(item, issue)
                if hit:
                    hit.file = filename
                    hit.index = idx
                    affected.append(hit)
    return affected


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/navchat_dialogue_speaker_alias_audit"))
    parser.add_argument("--include_plural", action="store_true", help="Also auto-fix we/our alias mismatches.")
    parser.add_argument("--apply", action="store_true", help="Rewrite dialogue/object metadata for safe auto-fix issues.")
    parser.add_argument(
        "--repair_generated_items",
        action="store_true",
        help="Also rewrite QA/navigation strings that cite repaired alias speakers.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_issues: List[AliasIssue] = []
    all_affected: List[AffectedItem] = []
    changed_dialogue_refs = 0
    changed_object_facts = 0
    changed_generated_items = 0
    episodes = 0

    for ep_dir in iter_episode_dirs(args.benchmark_dir):
        episodes += 1
        issues = find_alias_issues(ep_dir, include_plural=args.include_plural)
        all_issues.extend(issues)
        if args.apply:
            changed_dialogue_refs += repair_dialogue_metadata(ep_dir, issues)
            changed_object_facts += repair_object_metadata(ep_dir, issues)
        if args.apply and args.repair_generated_items:
            n_changed, affected = repair_generated_items(ep_dir, issues)
            changed_generated_items += n_changed
            all_affected.extend(affected)
        else:
            all_affected.extend(scan_generated_items(ep_dir, issues))

    issue_rows = [asdict(issue) for issue in all_issues]
    affected_rows = [asdict(row) for row in all_affected]
    summary = {
        "benchmark_dir": str(args.benchmark_dir),
        "episodes_scanned": episodes,
        "alias_speaker_mismatch_count": len(all_issues),
        "safe_auto_fix_count": sum(1 for issue in all_issues if issue.safe_auto_fix),
        "singular_first_person_count": sum(1 for issue in all_issues if issue.singular_first_person),
        "plural_first_person_count": sum(1 for issue in all_issues if issue.plural_first_person),
        "affected_generated_item_refs": len(all_affected),
        "affected_generated_items_unique": len({(row.episode, row.file, row.index) for row in all_affected}),
        "applied": bool(args.apply),
        "repair_generated_items": bool(args.repair_generated_items),
        "changed_dialogue_fact_refs": changed_dialogue_refs,
        "changed_object_social_facts": changed_object_facts,
        "changed_generated_items": changed_generated_items,
    }

    dump_json(args.output_dir / "summary.json", summary)
    dump_json(args.output_dir / "alias_speaker_mismatches.json", issue_rows)
    dump_json(args.output_dir / "affected_generated_items.json", affected_rows)
    write_csv(args.output_dir / "alias_speaker_mismatches.csv", issue_rows)
    write_csv(args.output_dir / "affected_generated_items.csv", affected_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote audit files to {args.output_dir}")


if __name__ == "__main__":
    main()
