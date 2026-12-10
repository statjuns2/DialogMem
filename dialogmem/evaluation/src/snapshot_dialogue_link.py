"""Formation-time linking of dialogue turns to 3D-Mem snapshots.

Baselines that bind each Phase-1 dialogue turn to snapshot(s) during memory
formation, so that at evaluation each snapshot carries the utterances associated
with its objects (instead of a single global transcript appended at eval time).

Linkers (all training-free, input-stream only -- detector labels / observed
images / dialogue text; never ground-truth object-utterance associations):
  * clip : cosine(CLIP-text(turn), CLIP-image(snapshot scene image)), top-K.
  * vlm  : ask the reasoner VLM which object (among co-observed / recent
           candidates in snapshot memory) the turn refers to; link the turn to
           the snapshot(s) containing that object.
"""
import logging
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np


def _cfg_value(cfg, key, default=None):
    if cfg is None:
        return default
    try:
        val = cfg[key]
    except Exception:
        val = getattr(cfg, key, default)
    return default if val is None else val


def _frame_index_from_name(image_id) -> Optional[int]:
    m = re.search(r"phase1_(\d+)", str(image_id or ""))
    return int(m.group(1)) if m else None


def _dialogue_rows(dialogue_data, dialogue_turns) -> List[Dict[str, Any]]:
    """Normalize dialogue into rows with text/speaker (mirror object_memory_simple)."""
    rows: List[Dict[str, Any]] = []
    turns = None
    if isinstance(dialogue_data, dict):
        turns = dialogue_data.get("dialogue_turns") or dialogue_data.get("turns")
    if turns:
        for i, t in enumerate(turns):
            if isinstance(t, dict):
                text = str(t.get("text") or t.get("utterance") or "").strip()
                spk = str(t.get("speaker") or "").strip()
            else:
                text, spk = str(t).strip(), ""
            if text:
                rows.append({"turn_id": i, "speaker": spk, "text": text})
    else:
        for i, t in enumerate(dialogue_turns or []):
            text = str(t).strip()
            if text:
                # "Speaker: text" heuristic
                spk = ""
                if ":" in text[:40]:
                    spk, _, rest = text.partition(":")
                    spk, text = spk.strip(), rest.strip()
                rows.append({"turn_id": i, "speaker": spk, "text": text})
    return rows


def _turn_text(row: Dict[str, Any]) -> str:
    spk = row.get("speaker") or ""
    txt = row.get("text") or ""
    return f"{spk}: {txt}" if spk else txt


def _snapshot_frame_index(rgb_id) -> Optional[int]:
    return _frame_index_from_name(rgb_id)


# --------------------------------------------------------------------------- #
# CLIP linker
# --------------------------------------------------------------------------- #
_CLIP_CACHE = {}


def _get_clip():
    """Lazily load an off-the-shelf CLIP (open_clip ViT-B-32), cached module-wide.
    The cache-replay scene carries only a no-op CLIP, so the linker loads its own."""
    if "model" not in _CLIP_CACHE:
        import torch
        import open_clip
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", "laion2b_s34b_b79k")
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        model = model.to(device).eval()
        _CLIP_CACHE.update(model=model, preprocess=preprocess, tokenizer=tokenizer, device=device)
        logging.info("CLIP linker: loaded own ViT-B-32 on %s", device)
    return _CLIP_CACHE["model"], _CLIP_CACHE["preprocess"], _CLIP_CACHE["tokenizer"], _CLIP_CACHE["device"]


def _link_clip(scene, turn_rows, cfg) -> Dict[str, List[Dict[str, Any]]]:
    import torch

    clip_model, clip_preprocess, clip_tokenizer, device = _get_clip()

    rgb_ids = [rid for rid in scene.snapshots.keys() if scene.all_observations.get(rid) is not None]
    if not rgb_ids or not turn_rows:
        return {}

    from PIL import Image

    # snapshot image features
    imgs = []
    for rid in rgb_ids:
        arr = scene.all_observations.get(rid)
        imgs.append(clip_preprocess(Image.fromarray(np.asarray(arr)).convert("RGB")))
    img_batch = torch.stack(imgs).to(device)

    texts = [_turn_text(r) for r in turn_rows]
    tok = clip_tokenizer(texts).to(device)

    with torch.no_grad():
        img_feats = clip_model.encode_image(img_batch).float()
        txt_feats = clip_model.encode_text(tok).float()
    img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sim = (txt_feats @ img_feats.t()).cpu().numpy()  # [n_turns, n_snapshots]

    top_k = int(_cfg_value(cfg, "snapshot_link_top_k", 2) or 2)
    links: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ti, row in enumerate(turn_rows):
        order = np.argsort(-sim[ti])[:top_k]
        for si in order:
            rid = rgb_ids[int(si)]
            links[rid].append({**row, "link_score": float(sim[ti, si])})
    return links


# --------------------------------------------------------------------------- #
# VLM linker (naive): ask the reasoner which object a turn refers to
# --------------------------------------------------------------------------- #
def _link_vlm(scene, turn_rows, raw_frames, cfg) -> Dict[str, List[Dict[str, Any]]]:
    from src.eval_utils_gpt_goatbench import call_openai_api

    # object_id -> class_name, and object_id -> snapshots containing it
    obj_name = {int(oid): str(o.get("class_name") or "object") for oid, o in scene.objects.items()}
    obj_to_snaps: Dict[int, List[str]] = defaultdict(list)
    for rid, snap in scene.snapshots.items():
        for oid in getattr(snap, "cluster", []) or []:
            obj_to_snaps[int(oid)].append(rid)
    if not obj_to_snaps or not turn_rows:
        return {}

    # frame -> visible detected objects (for candidate gating by co-observation)
    frame_visible: Dict[int, List[int]] = {}
    for rid, frame in getattr(scene, "frames", {}).items():
        fi = _frame_index_from_name(rid)
        if fi is None:
            continue
        frame_visible[fi] = [int(o) for o in (getattr(frame, "full_obj_list", {}) or {}).keys()]
    sorted_frames = sorted(frame_visible.keys())
    n_frames = len(sorted_frames)

    window = int(_cfg_value(cfg, "snapshot_link_candidate_window", 6) or 6)
    max_cands = int(_cfg_value(cfg, "snapshot_link_max_candidates", 12) or 12)

    def candidates_for_turn(idx: int) -> List[int]:
        # proportional (GT-free) anchor into the observed frame sequence
        if n_frames == 0:
            return list(obj_to_snaps.keys())[:max_cands]
        pos = min(n_frames - 1, int(idx / max(1, len(turn_rows)) * n_frames))
        lo, hi = max(0, pos - window), min(n_frames, pos + window + 1)
        seen: List[int] = []
        for fi in sorted_frames[lo:hi]:
            for oid in frame_visible.get(fi, []):
                if oid in obj_to_snaps and oid not in seen:
                    seen.append(oid)
        if not seen:
            seen = list(obj_to_snaps.keys())
        return seen[:max_cands]

    sys_prompt = (
        "You are linking a spoken utterance to the object it refers to. "
        "You are given a short utterance and a numbered list of candidate objects "
        "that were seen around the time it was spoken. Reply with the single number "
        "of the object the utterance is about, or 0 if none of them fits. "
        "Reply with only the number."
    )
    top_k = int(_cfg_value(cfg, "snapshot_link_top_k", 2) or 2)
    links: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(turn_rows):
        cands = candidates_for_turn(idx)
        if not cands:
            continue
        listing = "\n".join(f"{i + 1}. {obj_name.get(oid, 'object')}" for i, oid in enumerate(cands))
        content = [(f"Utterance: {_turn_text(row)}\n\nCandidate objects:\n{listing}\n\nAnswer:",)]
        resp = call_openai_api(sys_prompt, content, cfg=cfg)
        pick = None
        if resp:
            m = re.search(r"\d+", resp)
            if m:
                k = int(m.group(0))
                if 1 <= k <= len(cands):
                    pick = cands[k - 1]
        if pick is None:
            continue
        for rid in obj_to_snaps.get(pick, [])[:top_k]:
            links[rid].append({**row, "linked_object_id": pick})
    return links


# --------------------------------------------------------------------------- #
# Oracle linker (upper bound): GT turn -> snapshot links
# --------------------------------------------------------------------------- #
def _load_gt_positions(ep_dir):
    import json as _json
    pos = {}
    for fn, key in (("qa.json", "qa"), ("navigation_instructions.json", "instructions")):
        p = ep_dir / fn
        if not p.is_file():
            continue
        try:
            for it in _json.loads(p.read_text())[key]:
                tm = it.get("target_metadata") or {}
                if tm.get("object_id") and tm.get("position_3d"):
                    pos[tm["object_id"]] = np.asarray(tm["position_3d"], dtype=float)
        except Exception:
            continue
    return pos


def _link_oracle(scene, turn_rows, bundle, cfg, top_k=2):
    """Upper bound: link each turn to the snapshot(s) whose cluster contains a
    detection matched (by 3D position) to the turn's GT referenced object."""
    from pathlib import Path
    match_dist = float(_cfg_value(cfg, "snapshot_link_match_dist", 1.5) or 1.5)
    ep_dir = Path(str(bundle.get("episode_dir") or ""))
    gt_pos = _load_gt_positions(ep_dir)
    if not gt_pos:
        return {}
    # GT object -> detected object ids (position match, xz)
    gt2det = defaultdict(set)
    for det_id, o in scene.objects.items():
        c = getattr(o.get("bbox"), "center", None)
        if c is None:
            continue
        c = np.asarray(c, dtype=float)
        for gid, gp in gt_pos.items():
            if np.hypot(c[0] - gp[0], c[2] - gp[2]) <= match_dist:
                gt2det[gid].add(int(det_id))
    # detected obj -> snapshots
    obj_to_snaps = defaultdict(list)
    for rid, s in scene.snapshots.items():
        for o in (getattr(s, "cluster", []) or []):
            obj_to_snaps[int(o)].append(rid)
    # per-turn GT referenced objects (from raw dialogue turns, aligned by turn_id)
    dd = bundle.get("dialogue_data") or {}
    raw_turns = dd.get("dialogue_turns") or dd.get("turns") or []
    links = defaultdict(list)
    for row in turn_rows:
        tid = row.get("turn_id")
        refs = (raw_turns[tid].get("content_object_ids") if tid < len(raw_turns) else []) or []
        snaps = []
        for gid in refs:
            for det in gt2det.get(gid, set()):
                for rid in obj_to_snaps.get(det, []):
                    if rid not in snaps:
                        snaps.append(rid)
        for rid in snaps[:top_k]:
            links[rid].append({**row})
    return links


def _link_synthetic(scene, turn_rows, bundle, cfg):
    """Controlled-precision linker for the link-quality sweep.

    Each GT-referring turn whose referent is detectable in memory ("linkable",
    same rule as the oracle linker) is linked to its correct snapshot(s) with
    probability `synthetic_link_precision`; otherwise it is linked to wrong
    snapshots (`synthetic_link_mode: wrong`) or left unlinked (`... : drop`).
    Turns that never had a detectable referent are never linked (as in oracle).

    The correct/incorrect decision is a deterministic hash of
    (synthetic_link_seed, episode, turn_id), so the correct-turn sets are
    nested across precisions and identical across the two modes -- curves are
    monotone and paired by construction.
    """
    import hashlib
    from pathlib import Path

    precision = float(_cfg_value(cfg, "synthetic_link_precision", 1.0) or 0.0)
    link_mode = str(_cfg_value(cfg, "synthetic_link_mode", "wrong")).strip().lower()
    seed = int(_cfg_value(cfg, "synthetic_link_seed", 77) or 77)
    top_k = int(_cfg_value(cfg, "snapshot_link_top_k", 2) or 2)
    match_dist = float(_cfg_value(cfg, "snapshot_link_match_dist", 1.5) or 1.5)
    ep_dir = Path(str(bundle.get("episode_dir") or ""))
    ep_key = ep_dir.name or str(bundle.get("episode") or "")
    gt_pos = _load_gt_positions(ep_dir)
    if not gt_pos:
        return {}
    gt2det = defaultdict(set)
    for det_id, o in scene.objects.items():
        c = getattr(o.get("bbox"), "center", None)
        if c is None:
            continue
        c = np.asarray(c, dtype=float)
        for gid, gp in gt_pos.items():
            if np.hypot(c[0] - gp[0], c[2] - gp[2]) <= match_dist:
                gt2det[gid].add(int(det_id))
    obj_to_snaps = defaultdict(list)
    for rid, s in scene.snapshots.items():
        for o in (getattr(s, "cluster", []) or []):
            obj_to_snaps[int(o)].append(rid)
    all_rids = sorted(scene.snapshots.keys(), key=str)
    dd = bundle.get("dialogue_data") or {}
    raw_turns = dd.get("dialogue_turns") or dd.get("turns") or []

    def _unit(tag: str) -> float:
        h = hashlib.md5(f"{seed}:{ep_key}:{tag}".encode()).hexdigest()
        return int(h[:12], 16) / float(16 ** 12)

    links = defaultdict(list)
    n_linkable = n_correct = 0
    for row in turn_rows:
        tid = row.get("turn_id")
        refs = (raw_turns[tid].get("content_object_ids") if tid < len(raw_turns) else []) or []
        correct_snaps = []
        for gid in refs:
            for det in gt2det.get(gid, set()):
                for rid in obj_to_snaps.get(det, []):
                    if rid not in correct_snaps:
                        correct_snaps.append(rid)
        if not correct_snaps:
            continue
        n_linkable += 1
        if _unit(f"t{tid}") < precision:
            n_correct += 1
            for rid in correct_snaps[:top_k]:
                links[rid].append({**row})
        elif link_mode == "wrong":
            wrong = [r for r in all_rids if r not in correct_snaps]
            if wrong:
                start = int(_unit(f"w{tid}") * len(wrong))
                for j in range(min(top_k, len(wrong))):
                    links[wrong[(start + j) % len(wrong)]].append({**row})
        # link_mode == "drop": incorrect turns are not attached anywhere.
    logging.info(
        "Synthetic linker: precision=%.2f mode=%s seed=%d -> %d/%d linkable turns correct",
        precision, link_mode, seed, n_correct, n_linkable,
    )
    return links


# --------------------------------------------------------------------------- #
# Oracle metadata on every snapshot (probe): attach each object's GT metadata
# to the snapshot(s) that contain it, so the model selects/answers over a
# perfectly metadata-linked memory.
# --------------------------------------------------------------------------- #
def build_snapshot_metadata(scene, bundle, cfg) -> Dict[str, str]:
    """Return {rgb_id: rendered metadata block} for the oracle-metadata probe."""
    from src.object_memory_oracle import build_object_memory_oracle
    from src.query_vlm_navchat import oracle_entry_metadata_text
    match_dist = float(_cfg_value(cfg, "snapshot_link_match_dist", 1.5) or 1.5)
    from pathlib import Path
    entries = build_object_memory_oracle(
        bundle=bundle, raw_frames=bundle.get("raw_frames") or [], cfg=cfg
    )
    if not entries:
        return {}
    ent_by_oid = {str(e.get("object_id")): e for e in entries if e.get("object_id")}
    # GT object positions (object_id -> 3D position), then match detections to
    # the nearest GT object; look up that object's oracle metadata entry.
    gt_pos = _load_gt_positions(Path(str(bundle.get("episode_dir") or "")))
    gt_pos = {oid: p for oid, p in gt_pos.items() if oid in ent_by_oid}
    det_entry = {}
    for det_id, o in scene.objects.items():
        c = getattr(o.get("bbox"), "center", None)
        if c is None:
            continue
        c = np.asarray(c, dtype=float)
        best_oid = None; bestd = match_dist
        for oid, gp in gt_pos.items():
            d = float(np.hypot(c[0] - gp[0], c[2] - gp[2]))
            if d <= bestd:
                bestd = d; best_oid = oid
        if best_oid is not None:
            det_entry[int(det_id)] = ent_by_oid[best_oid]
    # per snapshot: metadata of its matched objects (dedup by object_id)
    out = {}
    for rid, s in scene.snapshots.items():
        seen, blocks = set(), []
        for oid in (getattr(s, "cluster", []) or []):
            e = det_entry.get(int(oid))
            if e is None:
                continue
            key = e.get("object_id") or id(e)
            if key in seen:
                continue
            seen.add(key)
            blocks.append(oracle_entry_metadata_text(e, cfg).strip())
        if blocks:
            out[rid] = "Object memory (metadata) for this snapshot:\n" + "\n".join(blocks) + "\n"
    logging.info(
        "Snapshot oracle metadata: attached to %d/%d snapshots", len(out), len(scene.snapshots)
    )
    return out


def render_snapshot_metadata(rgb_id, meta_map) -> str:
    return (meta_map or {}).get(rgb_id, "") or ""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def build_snapshot_dialogue_links(scene, bundle, cfg) -> Dict[str, List[Dict[str, Any]]]:
    """Return {rgb_id: [turn rows]} linking dialogue turns to snapshots."""
    mode = str(_cfg_value(cfg, "three_d_mem_dialogue_link", "clip")).strip().lower()
    turn_rows = _dialogue_rows(bundle.get("dialogue_data") or {}, bundle.get("dialogue_turns") or [])
    if not turn_rows:
        return {}
    if mode == "vlm":
        links = _link_vlm(scene, turn_rows, bundle.get("raw_frames") or [], cfg)
    elif mode == "oracle":
        links = _link_oracle(scene, turn_rows, bundle, cfg)
    elif mode == "synthetic":
        links = _link_synthetic(scene, turn_rows, bundle, cfg)
    else:
        links = _link_clip(scene, turn_rows, cfg)
    logging.info(
        "Snapshot dialogue linker (%s): linked turns to %d/%d snapshots (%d total links)",
        mode, len(links), len(scene.snapshots), sum(len(v) for v in links.values()),
    )
    return dict(links)


def render_snapshot_dialogue(rgb_id, links, cfg) -> str:
    """Text block for one snapshot (empty if none). Handles both dialogue-turn
    links (list of turn rows) and the oracle-metadata probe (a single _block)."""
    rows = (links or {}).get(rgb_id) or []
    if not rows:
        return ""
    if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict) and "_block" in rows[0]:
        return rows[0]["_block"]
    max_turns = int(_cfg_value(cfg, "snapshot_link_max_turns_per_snapshot", 8) or 8)
    # de-dup by turn_id, keep highest score first if present
    seen = set()
    picked = []
    for r in sorted(rows, key=lambda x: -float(x.get("link_score", 0.0))):
        tid = r.get("turn_id")
        if tid in seen:
            continue
        seen.add(tid)
        picked.append(r)
        if len(picked) >= max_turns:
            break
    picked.sort(key=lambda x: x.get("turn_id", 0))
    lines = [f"- {_turn_text(r)}" for r in picked]
    return "Linked dialogue for this snapshot:\n" + "\n".join(lines) + "\n"
