import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def load_json(path: os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def iter_episode_dirs(benchmark_dir: os.PathLike) -> List[Path]:
    root = Path(benchmark_dir)
    out: List[Path] = []
    for ep_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (ep_dir / "episode_info.json").is_file():
            continue
        if not (ep_dir / "qa.json").is_file() and not (
            ep_dir / "navigation_instructions.json"
        ).is_file():
            continue
        out.append(ep_dir)
    return out


def resolve_hm3d_scene_id(scene_data_path: str, short_scene_id: str) -> str:
    """Map a NavChat scene id such as 4ok3usBNeis to HM3D's 00877-4ok3usBNeis."""
    for split in ("train", "val"):
        split_dir = Path(scene_data_path) / split
        if not split_dir.is_dir():
            continue
        for scene_dir in split_dir.iterdir():
            if scene_dir.is_dir() and scene_dir.name.endswith(f"-{short_scene_id}"):
                return scene_dir.name
    raise FileNotFoundError(
        f"Could not resolve HM3D scene id for {short_scene_id} under {scene_data_path}"
    )


def _sorted_by_spec_id(items: Iterable[Dict[str, Any]], prefix: str) -> List[Dict[str, Any]]:
    def key(item: Dict[str, Any]) -> int:
        match = re.match(rf"^{re.escape(prefix)}_(\d+)$", str(item.get("spec_id") or ""))
        return int(match.group(1)) if match else 10**9

    return sorted(items, key=key)


def load_episode_bundle(ep_dir: os.PathLike) -> Dict[str, Any]:
    ep_path = Path(ep_dir)
    episode_info = load_json(ep_path / "episode_info.json")

    qa_items: List[Dict[str, Any]] = []
    qa_path = ep_path / "qa.json"
    if qa_path.is_file():
        qa_data = load_json(qa_path)
        qa_items = _sorted_by_spec_id(qa_data.get("qa") or [], "qa")

    nav_items: List[Dict[str, Any]] = []
    nav_path = ep_path / "navigation_instructions.json"
    if nav_path.is_file():
        nav_data = load_json(nav_path)
        nav_items = _sorted_by_spec_id(nav_data.get("instructions") or [], "nav")

    dialogue_text = ""
    dialogue_turns: List[str] = []
    dialogue_data: Dict[str, Any] = {}
    dialogue_path = ep_path / "dialogue_metadata.json"
    if dialogue_path.is_file():
        dialogue = load_json(dialogue_path)
        dialogue_data = dialogue
        rows = []
        turns = dialogue.get("dialogue_turns") or dialogue.get("turns") or []
        for turn in turns:
            speaker = str(turn.get("speaker") or "").strip()
            text = str(turn.get("text") or "").strip()
            if speaker and text:
                rows.append(f"{speaker}: {text}")
        dialogue_text = "\n".join(rows)
        dialogue_turns = rows
    else:
        txt_path = ep_path / f"{ep_path.name}_dialogue.txt"
        if txt_path.is_file():
            dialogue_text = txt_path.read_text(encoding="utf-8")
            dialogue_turns = [line for line in dialogue_text.splitlines() if line.strip()]

    return {
        "episode_dir": str(ep_path),
        "episode": ep_path.name,
        "scene_id": episode_info["scene_id"],
        "episode_info": episode_info,
        "qa": qa_items,
        "navigation": nav_items,
        "dialogue_data": dialogue_data,
        "dialogue_text": dialogue_text,
        "dialogue_turns": dialogue_turns,
    }


def normalize_answer(text: Any) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def answer_match(prediction: Any, expected: Any) -> Dict[str, Any]:
    pred = normalize_answer(prediction)
    gold = normalize_answer(expected)
    exact = bool(pred and gold and pred == gold)
    contains = bool(pred and gold and (gold in pred or pred in gold))
    token_f1 = 0.0
    if pred and gold:
        pred_tokens = pred.split()
        gold_tokens = gold.split()
        overlap = len(set(pred_tokens) & set(gold_tokens))
        if overlap:
            precision = overlap / max(1, len(pred_tokens))
            recall = overlap / max(1, len(gold_tokens))
            token_f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {
        "normalized_prediction": pred,
        "normalized_expected": gold,
        "exact": exact,
        "contains": contains,
        "token_f1": token_f1,
    }
