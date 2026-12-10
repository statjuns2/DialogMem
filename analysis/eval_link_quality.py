"""Link-quality evaluation: linker predictions vs GT referenced objects.

For each dialogue turn with GT content_object_ids (from dialogue_metadata),
a predicted (turn -> snapshot) link is CORRECT if the snapshot's cluster
contains a detection matched to one of the turn's GT objects
(match = detection bbox center within --match_dist of the GT object position).

Reports (per linker):
  - link precision  : correct predicted links / all predicted links (on turns with GT refs)
  - turn recall     : turns with >=1 correct predicted link / turns whose GT object
                      is detectable at all (has a matched detection in some snapshot)
  - detectability   : fraction of GT-referenced objects with any matched detection
                      (upper bound imposed by the detector, independent of linker)

Linkers evaluated: clip (deterministic), temporal (proportional
anchor -> nearest-frame snapshot, top-2), random (2 snapshots, seed 0).
VLM linker is optional (--vlm) since it needs model calls.
"""
import argparse, glob, json, pickle, random, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import run_navchat_memory_evaluation as R  # noqa: E402  (for _BBoxProxy unpickling)
import __main__
__main__._BBoxProxy = R._BBoxProxy

from src.snapshot_dialogue_link import _dialogue_rows, _frame_index_from_name  # noqa: E402

BM = ROOT / "data/navchat_/path/to/benchmark_v1"
CACHE = ROOT / "results_cache/phase1_snapshots_lowlevel"


def load_gt_positions(ep):
    pos = {}
    for fn, key in (("qa.json", "qa"), ("navigation_instructions.json", "instructions")):
        try:
            data = json.loads((BM / ep / fn).read_text())[key]
        except Exception:
            continue
        for it in data:
            tm = it.get("target_metadata") or {}
            if tm.get("object_id") and tm.get("position_3d"):
                pos[tm["object_id"]] = np.asarray(tm["position_3d"], dtype=float)
    return pos


def load_cache(ep):
    pkls = glob.glob(str(CACHE / ep / "phase1_*.pkl"))
    if not pkls:
        return None
    return pickle.load(open(pkls[0], "rb"))


def match_gt_to_detections(objs, gt_pos, match_dist):
    """gt object_id -> set(detection ids) within match_dist (xz-plane)."""
    out = defaultdict(set)
    for det_id, o in objs.items():
        bb = o.get("bbox")
        c = getattr(bb, "center", None)
        if c is None:
            continue
        c = np.asarray(c, dtype=float)
        for gid, gp in gt_pos.items():
            if np.hypot(c[0] - gp[0], c[2] - gp[2]) <= match_dist:
                out[gid].add(int(det_id))
    return out


def snapshot_sets(snaps):
    """rgb_id -> set(det ids); plus sorted (frame_idx, rgb_id) list."""
    s2d, order = {}, []
    for rid, s in snaps.items():
        s2d[rid] = {int(o) for o in (getattr(s, "cluster", []) or [])}
        fi = _frame_index_from_name(rid)
        order.append((fi if fi is not None else 10**9, rid))
    order.sort()
    return s2d, order


def clip_links(turn_rows, snaps, obs, top_k=2):
    import torch, open_clip
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not hasattr(clip_links, "_m"):
        m, _, pre = open_clip.create_model_and_transforms("ViT-B-32", "laion2b_s34b_b79k")
        clip_links._m = (m.to(dev).eval(), pre, open_clip.get_tokenizer("ViT-B-32"), dev)
    model, pre, tok, dev = clip_links._m
    rids = [r for r in snaps if obs.get(r) is not None]
    if not rids or not turn_rows:
        return {}
    imgs = torch.stack([pre(Image.fromarray(np.asarray(obs[r])).convert("RGB")) for r in rids]).to(dev)
    txts = tok([f"{t.get('speaker','')}: {t.get('text','')}" if t.get('speaker') else t.get('text','') for t in turn_rows]).to(dev)
    with torch.no_grad():
        fi = model.encode_image(imgs).float(); ft = model.encode_text(txts).float()
    fi = fi / fi.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ft = ft / ft.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sim = (ft @ fi.t()).cpu().numpy()
    return {ti: [rids[j] for j in np.argsort(-sim[ti])[:top_k]] for ti in range(len(turn_rows))}


def temporal_links(turn_rows, order, n_frames_hint=None, top_k=2):
    """proportional anchor -> nearest snapshots by frame index."""
    if not order or not turn_rows:
        return {}
    fmax = max(f for f, _ in order if f < 10**9) or 1
    out = {}
    for ti in range(len(turn_rows)):
        anchor = ti / max(1, len(turn_rows)) * fmax
        ranked = sorted(order, key=lambda fr: abs(fr[0] - anchor))
        out[ti] = [r for _, r in ranked[:top_k]]
    return out


def random_links(turn_rows, snaps, top_k=2, seed=0):
    rng = random.Random(seed)
    rids = list(snaps.keys())
    return {ti: rng.sample(rids, min(top_k, len(rids))) for ti in range(len(turn_rows))}


VLM_SYS_PROMPT = (
    "You are linking a spoken utterance to the object it refers to. "
    "You are given a short utterance and a numbered list of candidate objects "
    "that were seen around the time it was spoken. Reply with the single number "
    "of the object the utterance is about, or 0 if none of them fits. "
    "Reply with only the number."
)


def vlm_links(turn_rows, snaps, objs, order, top_k=2, window=6, max_cands=12):
    """Greedy re-run of the VLM linker; candidate gating approximated from
    snapshot clusters (per-frame detections are not persisted in the cache)."""
    import re as _re
    from omegaconf import OmegaConf
    from src.eval_utils_gpt_goatbench import call_openai_api
    cfg = OmegaConf.create({
        "vlm_backend": "qwen3",
        "vlm_model": "Qwen/Qwen3-VL-4B-Instruct",
        "vlm_greedy": True,
        "vlm_max_new_tokens": 8,
    })
    obj_name = {int(k): (v.get("class_name") or "object") for k, v in objs.items()}
    obj_to_snaps = defaultdict(list)
    for rid, s in snaps.items():
        for o in (getattr(s, "cluster", []) or []):
            obj_to_snaps[int(o)].append(rid)
    frames = [(fi, rid) for fi, rid in order if fi < 10**9]
    if not frames or not turn_rows:
        return {}
    fmax = max(fi for fi, _ in frames) or 1
    out = {}
    for ti, row in enumerate(turn_rows):
        anchor = ti / max(1, len(turn_rows)) * fmax
        ranked = sorted(frames, key=lambda fr: abs(fr[0] - anchor))
        cands = []
        for _, rid in ranked[:window]:
            for o in (getattr(snaps[rid], "cluster", []) or []):
                o = int(o)
                if o in obj_to_snaps and o not in cands:
                    cands.append(o)
            if len(cands) >= max_cands:
                break
        cands = cands[:max_cands]
        if not cands:
            continue
        listing = "\n".join(f"{i+1}. {obj_name.get(o,'object')}" for i, o in enumerate(cands))
        spk = row.get("speaker") or ""
        utt = f"{spk}: {row.get('text','')}" if spk else row.get("text", "")
        resp = call_openai_api(
            VLM_SYS_PROMPT,
            [(f"Utterance: {utt}\n\nCandidate objects:\n{listing}\n\nAnswer:",)],
            cfg=cfg,
        )
        pick = None
        if resp:
            m = _re.search(r"\d+", resp)
            if m:
                k = int(m.group(0))
                if 1 <= k <= len(cands):
                    pick = cands[k - 1]
        if pick is None:
            out[ti] = []
        else:
            out[ti] = obj_to_snaps.get(pick, [])[:top_k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="", help="comma list; empty=all")
    ap.add_argument("--match_dist", type=float, default=1.5)
    ap.add_argument("--top_k", type=int, default=2)
    ap.add_argument("--linkers", default="clip,temporal,random")
    ap.add_argument("--output", default=str(ROOT / "results_analysis/link_quality/link_pr.md"))
    args = ap.parse_args()
    linker_names = [x.strip() for x in args.linkers.split(",") if x.strip()]

    eps = [e.strip() for e in args.episodes.split(",") if e.strip()] or \
          sorted(p.name for p in BM.iterdir() if (p / "dialogue_metadata.json").is_file())

    agg = {k: {"links": 0, "correct": 0, "turns": 0, "turns_hit": 0}
           for k in linker_names}
    det_total, det_found = 0, 0
    done_eps = 0
    for ep in eps:
        cache = load_cache(ep)
        if cache is None:
            continue
        objs, snaps, obs = cache["objects"], cache["snapshots"], cache["all_observations"]
        meta = json.loads((BM / ep / "dialogue_metadata.json").read_text())
        turns_meta = meta.get("dialogue_turns") or meta.get("turns") or []
        turn_rows = _dialogue_rows(meta, [])
        # align: _dialogue_rows drops empty-text turns; build turn_id -> GT refs by index
        gt_pos = load_gt_positions(ep)
        gt2det = match_gt_to_detections(objs, gt_pos, args.match_dist)
        s2d, order = snapshot_sets(snaps)

        refs_by_row = []
        for row in turn_rows:
            tm = turns_meta[row["turn_id"]] if row["turn_id"] < len(turns_meta) else {}
            refs = [o for o in (tm.get("content_object_ids") or []) if o in gt_pos]
            refs_by_row.append(refs)

        builders = {
            "clip": lambda: clip_links(turn_rows, snaps, obs, args.top_k),
            "temporal": lambda: temporal_links(turn_rows, order, top_k=args.top_k),
            "random": lambda: random_links(turn_rows, snaps, args.top_k),
            "vlm": lambda: vlm_links(turn_rows, snaps, objs, order, top_k=args.top_k),
        }
        preds = {name: builders[name]() for name in linker_names}
        for ti, refs in enumerate(refs_by_row):
            if not refs:
                continue
            det_sets = [gt2det.get(g, set()) for g in refs]
            for g, ds in zip(refs, det_sets):
                det_total += 1
                det_found += bool(ds)
            correct_snaps = {rid for rid, dets in s2d.items()
                             if any(dets & ds for ds in det_sets if ds)}
            if not correct_snaps:
                continue  # detector missed the object entirely -> not linker's fault
            for name, pred in preds.items():
                a = agg[name]
                a["turns"] += 1
                plinks = pred.get(ti, [])
                a["links"] += len(plinks)
                hits = sum(1 for r in plinks if r in correct_snaps)
                a["correct"] += hits
                a["turns_hit"] += bool(hits)
        done_eps += 1
        if done_eps % 20 == 0:
            print(f"...{done_eps}/{len(eps)} episodes", flush=True)

    lines = [f"# Linker quality vs GT referenced objects (match_dist={args.match_dist}m, top_k={args.top_k})",
             "", f"episodes={done_eps}; GT-referenced objects detectability: "
             f"{det_found}/{det_total} ({100*det_found/max(det_total,1):.1f}%) "
             f"(detector upper bound, linker-independent)", "",
             "| linker | link precision | turn recall | n_turns |", "| --- | --- | --- | --- |"]
    for name, a in agg.items():
        p = 100 * a["correct"] / max(a["links"], 1)
        r = 100 * a["turns_hit"] / max(a["turns"], 1)
        lines.append(f"| {name} | {p:.1f}% | {r:.1f}% | {a['turns']} |")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    Path(str(out) + ".counts.json").write_text(json.dumps(
        {"agg": agg, "det_total": det_total, "det_found": det_found, "episodes": done_eps}))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
