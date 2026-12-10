#!/usr/bin/env python3
"""
Generate multi-speaker dialogue from episode_object_social_metadata_with_perceptual.json.

Turns are structured first (speaker, waypoint, turn_kind, visible/commanded/mentioned
object ids, fact_refs, content_desc_hint; template_text is left empty), then realized as
natural text via optional LLM (or a desc-hint stub when LLM is off).

Design goals (aligned with memory benchmark + merged metadata):
- Grounding: social_facts (standing household knowledge, not live action), perceptual_facts, episodic_facts, dynamic_candidates (update: one turn; correction: wrong claim then fix when both strings exist)
- Speakers: household_persona members referenced by person_id / plausible_speakers; optional --max_speakers caps how many members may speak
- Temporal offset: some turns cite facts for objects not visible at utterance waypoint
  (recall / early mention using desc + social vs. visible_at(waypoint))
- visible_object_ids per turn: when episode_info.observed_list is present, sparse observed_path_pose_indices per row (else legacy first..last interval); merged object episodic is fallback only.
- Phase-1 navigation timing: the first nav command is at path index 0; each later nav
  command is at the previous goal’s arrival waypoint (after that stop). At every goal
  waypoint the robot asks whether this is the right place, then the human may give the
  next destination (when applicable).

Output: dialogue_metadata.json — same timeline envelope as generate_memory_dialogue.py
(path_pose indices, fps) for path_video / visualization alignment.

Usage:
  python generate_metadata_dialogue.py --episode_dir memory_benchmark/4ok3usBNeis_0_4g
  python generate_metadata_dialogue.py --benchmark_dir memory_benchmark --use_llm
  python generate_metadata_dialogue.py --benchmark_dir memory_benchmark --no-overwrite-dialogue  # skip if dialogue_metadata.json exists
  python generate_metadata_dialogue.py --episode_dir ... --use_llm --llm_whole_dialogue  # one-shot LLM for all lines
  python generate_metadata_dialogue.py --episode_dir ... --use_llm --surface_validate all  # rules + LLM auditor (hallucination check)
  python generate_metadata_dialogue.py --episode_dir ... --use_llm --surface_validate all --surface_validate_repair  # per-turn re-LLM when critical/major
  With --use_llm: stderr [llm_cost] reports API token usage and a rough USD estimate (env OPENAI_PRICE_INPUT_PER_1M_USD / OPENAI_PRICE_OUTPUT_PER_1M_USD to override).
  python generate_metadata_dialogue.py --episode_dir ... --no-include_dynamic  # skip dynamic_candidates
  python generate_metadata_dialogue.py --episode_dir ... --max_dynamic_turns 0   # no dynamic rows; default 6 rows
  python generate_metadata_dialogue.py --episode_dir ... --max_speakers 2       # at most 2 household members as human speakers
  python generate_metadata_dialogue.py --episode_dir ... --save_dialogue_json --save_dialogue_txt
  python generate_metadata_dialogue.py --episode_dir ... --max-turns 40  # keep first 40 structured turns only
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
NAVCHAT_ROOT = SCRIPT_DIR.parent.parent.parent


class OpenAIChatUsageTotals:
    """Accumulate prompt/completion tokens from chat.completions responses."""

    __slots__ = ("prompt_tokens", "completion_tokens", "total_tokens", "requests")

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.requests = 0

    def add_from_chat_response(self, resp: Any) -> None:
        u = getattr(resp, "usage", None)
        if u is None:
            return
        pt = int(getattr(u, "prompt_tokens", 0) or 0)
        ct = int(getattr(u, "completion_tokens", 0) or 0)
        tt = int(getattr(u, "total_tokens", 0) or 0)
        self.prompt_tokens += pt
        self.completion_tokens += ct
        if tt > 0:
            self.total_tokens += tt
        else:
            self.total_tokens += pt + ct
        self.requests += 1

    def merge_from(self, other: "OpenAIChatUsageTotals") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.requests += other.requests

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def _chat_completion_set_max_output(kwargs: Dict[str, Any], model: str, limit: int) -> None:
    """Match ``generate_memory_dialogue._openai_chat_complete``: gpt-5.x omits max output caps.

    The Chat Completions API / SDK for gpt-5 family does not use ``max_tokens`` here the same
    way as GPT-4; omit it entirely (same as passing max_tokens only when not gpt-5).
    """
    if str(model or "").startswith("gpt-5"):
        return
    kwargs["max_tokens"] = int(limit)


def _approx_openai_chat_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> Optional[float]:
    """Rough USD estimate. Override with OPENAI_PRICE_INPUT_PER_1M_USD and OPENAI_PRICE_OUTPUT_PER_1M_USD."""
    inp_s = os.environ.get("OPENAI_PRICE_INPUT_PER_1M_USD")
    out_s = os.environ.get("OPENAI_PRICE_OUTPUT_PER_1M_USD")
    if inp_s and out_s:
        try:
            pi, po = float(inp_s), float(out_s)
            return prompt_tokens * (pi / 1_000_000) + completion_tokens * (po / 1_000_000)
        except ValueError:
            pass
    m = str(model or "").lower()
    table: List[Tuple[str, float, float]] = [
        ("gpt-5.4-mini", 0.75, 4.5),
        ("gpt-5.4", 1.25, 10.0),  # same baseline as generate_memory_dialogue._estimate_llm_cost_usd
        # gpt-4.1-mini must precede gpt-4.1 so startswith matches the cheaper mini tier.
        ("gpt-4.1-mini", 0.40, 1.60),
        ("gpt-4.1", 2.0, 8.0),
        ("gpt-4o-mini", 0.15, 0.6),
        ("gpt-4o", 2.5, 10.0),
        ("gpt-4-turbo", 10.0, 30.0),
        ("gpt-3.5-turbo", 0.5, 1.5),
    ]
    pin = pout = None
    for prefix, inp, outp in table:
        if m.startswith(prefix):
            pin, pout = inp, outp
            break
    if pin is None:
        if "mini" in m:
            pin, pout = 0.15, 0.6
        elif "gpt-4" in m:
            pin, pout = 2.5, 10.0
        else:
            return None
    return prompt_tokens * (pin / 1_000_000) + completion_tokens * (pout / 1_000_000)


def _format_llm_usage_line(model: str, totals: OpenAIChatUsageTotals) -> str:
    est = _approx_openai_chat_cost_usd(model, totals.prompt_tokens, totals.completion_tokens)
    d = totals.to_dict()
    parts = [
        f"LLM usage model={model} requests={d['requests']}",
        f"prompt_tokens={d['prompt_tokens']}",
        f"completion_tokens={d['completion_tokens']}",
        f"total_tokens={d['total_tokens']}",
    ]
    if est is not None:
        parts.append(f"usd_approx={est:.4f}")
        parts.append(
            "(override: OPENAI_PRICE_INPUT_PER_1M_USD OPENAI_PRICE_OUTPUT_PER_1M_USD)"
        )
    else:
        parts.append("(set OPENAI_PRICE_*_PER_1M_USD for USD estimate)")
    return " ".join(parts)


for p in (str(NAVCHAT_ROOT), str(NAVCHAT_ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

OPENAI_KEY_FILE = SCRIPT_DIR / ".openai_key"

TURN_NAV_INSTRUCT = "nav_instruct"
TURN_ROBOT_INFO = "robot_info"
TURN_ROBOT_ACK = "robot_ack"
TURN_ROBOT_ARRIVAL = "robot_arrival"
TURN_USER_RECALL = "user_recall_info"
TURN_DYNAMIC_UPDATE = "dynamic_update"
TURN_DYNAMIC_CORRECTION = "dynamic_correction"
TURN_DYNAMIC_MISSTATEMENT = "dynamic_misstatement"
TURN_ROBOT_CONFIRM = "robot_confirm_target"
TURN_USER_CONFIRM = "user_confirm_short"
TURN_USER_PERCEPTUAL = "user_perceptual_detail"
TURN_POST_ARRIVAL = "post_arrival_comment"
TURN_EPISODIC_RELATIVE = "episodic_relative_order"
TURN_EPISODIC_ANCHOR = "episodic_anchor"
TURN_EPISODIC_ORDER = "episodic_order"
TURN_EPISODIC_FREQ = "episodic_frequency"
TURN_OBSERVED_ALONG_PATH = "observed_along_path"
TURN_ROBOT_GOAL_CLARIFY = "robot_goal_disambiguation_question"
TURN_USER_GOAL_CLARIFY = "user_goal_disambiguation_answer"
TURN_USER_ROBOT_ACK_REPLY = "user_robot_ack_reply"
TURN_USER_ROBOT_ARRIVAL_REPLY = "user_robot_arrival_reply"
TURN_USER_OBSERVED_ROBOT_REPLY = "user_observed_robot_reply"

FACT_POLICY_LEGACY = "legacy"
FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL = "nav_visual_observed_social"

# How many prior turns to pass into LLM surface realization (chronological order within generation).
LLM_PRIOR_DIALOGUE_MAX_TURNS = 14

# Social facts are standing household knowledge (typical use, roles, labels)—not live state.
_SOCIAL_UTTERANCE_FRAMING_DEFAULT = (
    "Standing household metadata: general role, habit, or label—not necessarily happening right now."
)
_SOCIAL_UTTERANCE_FRAMING_BY_TYPE: Dict[str, str] = {
    "routine_use": (
        "Typical or usual purpose in this home (not an action happening at this moment)."
    ),
    "personal_association": (
        "General personal meaning or habit of association—not a live event on this walk."
    ),
    "significance": (
        "Standing importance or meaning for the household—not something occurring right now unless obvious."
    ),
    "owner": "Who it belongs to is background fact, not current activity.",
    "primary_user": "Who mainly uses it is a general role, not proof they are using it now.",
    "alias": "Household nickname or label people use.",
    "shared_alias": "Shared nickname or label the household uses.",
}


def load_openai_key() -> Optional[str]:
    try:
        if OPENAI_KEY_FILE.is_file():
            lines = OPENAI_KEY_FILE.read_text(encoding="utf-8").strip().splitlines()
            if lines and lines[0].strip():
                return lines[0].strip()
    except Exception:
        pass
    return None


def resolve_openai_api_key(cli_key: Optional[str]) -> Optional[str]:
    """CLI > env > goals/.openai_key > openai_key_loader default paths."""
    k = (cli_key or "").strip()
    if k:
        return k
    k = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if k:
        return k
    k = load_openai_key()
    if k:
        return k
    try:
        from openai_key_loader import get_openai_api_key

        return get_openai_api_key()
    except ImportError:
        return None


_LLM_IMPORT_WARNED = False
_LLM_API_WARNED = False


def _llm_warn_import() -> None:
    global _LLM_IMPORT_WARNED
    if _LLM_IMPORT_WARNED:
        return
    _LLM_IMPORT_WARNED = True
    print(
        "generate_metadata_dialogue: 'openai' package not installed; "
        "pip install openai (output falls back to templates).",
        file=sys.stderr,
    )


def _llm_warn_api(exc: BaseException) -> None:
    global _LLM_API_WARNED
    if _LLM_API_WARNED:
        return
    _LLM_API_WARNED = True
    print(
        f"generate_metadata_dialogue: LLM request failed ({type(exc).__name__}: {exc}); "
        "using template text for turns.",
        file=sys.stderr,
    )


def _load_gmd_timeline():
    spec = importlib.util.spec_from_file_location(
        "_gmd_tl", SCRIPT_DIR / "generate_memory_dialogue.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_unified_timeline, mod.parse_start_datetime


build_unified_timeline, parse_start_datetime = _load_gmd_timeline()


def load_household_persona(profiles_dir: Path, scene_id: str) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """person_id -> display name; return (id_to_name, members list)."""
    path = profiles_dir / scene_id / "household_persona.json"
    if not path.is_file():
        return {}, []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}, []
    members = data.get("members") or []
    id_to_name: Dict[str, str] = {}
    for m in members:
        pid = m.get("person_id")
        name = m.get("name")
        if pid and name:
            id_to_name[str(pid)] = str(name)
    return id_to_name, members


def build_llm_person_context(
    id_to_name: Dict[str, str], members: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Stable person_id strings + display names (+ light profile fields) for LLM grounding."""
    household_members: List[Dict[str, Any]] = []
    for m in members:
        pid = m.get("person_id")
        if not pid:
            continue
        pid_s = str(pid)
        entry: Dict[str, Any] = {
            "person_id": pid_s,
            "display_name": id_to_name.get(pid_s) or m.get("name") or pid_s,
        }
        for k in ("role", "age_band", "relation_to_household", "speech_style"):
            if m.get(k) is not None and str(m.get(k)).strip():
                entry[k] = m[k]
        household_members.append(entry)
    return {
        "person_id_to_display_name": dict(id_to_name),
        "household_members": household_members,
    }


def load_episode_bundle(ep_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ep_info_path = ep_dir / "episode_info.json"
    meta_path = ep_dir / "episode_object_social_metadata_with_perceptual.json"
    if not ep_info_path.is_file():
        raise FileNotFoundError(f"Missing episode_info.json: {ep_info_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing episode_object_social_metadata_with_perceptual.json: {meta_path}"
        )
    ep_info = json.loads(ep_info_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return ep_info, meta


def index_objects(meta: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for o in meta.get("objects") or []:
        oid = o.get("object_id")
        if oid:
            out[str(oid)] = o
    return out


def _visible_object_ids_from_merged_episodic(
    waypoint: int, objects_by_id: Dict[str, Dict[str, Any]]
) -> List[str]:
    """Objects whose merged-metadata episodic interval contains waypoint.

    Intervals come from facts_table / augmentation and can span wider than raw
    episode_info.observed_list; prefer visible_object_ids_at(...) with ep_info set.
    """
    w = int(waypoint)
    vis: List[str] = []
    for oid, o in objects_by_id.items():
        ep = o.get("episodic") or {}
        lo = ep.get("first_waypoint_idx")
        hi = ep.get("last_waypoint_idx")
        if lo is None or hi is None:
            tw = ep.get("time_window")
            if isinstance(tw, list) and len(tw) >= 2:
                lo, hi = int(tw[0]), int(tw[1])
            else:
                continue
        if int(lo) <= w <= int(hi):
            vis.append(oid)
    return vis


def _visible_object_ids_from_observed_list(
    ep_info: Dict[str, Any], waypoint: int
) -> List[str]:
    """Objects whose episode_info.observed_list marks waypoint w as an actual observation pose.

    Uses observed_path_pose_indices when present (sparse). Legacy rows fall back to [first_waypoint_idx, last_waypoint_idx] inclusive interval.
    If the same object_id appears multiple times, visible if any row matches w.
    """
    w = int(waypoint)
    by_oid_sparse: Dict[str, List[Set[int]]] = {}
    by_oid_intervals: Dict[str, List[Tuple[int, int]]] = {}
    for ent in ep_info.get("observed_list") or []:
        if not isinstance(ent, dict):
            continue
        oid = ent.get("object_id")
        if oid is None:
            continue
        o = str(oid)
        raw = ent.get("observed_path_pose_indices")
        if isinstance(raw, list) and raw:
            s = {int(x) for x in raw}
            by_oid_sparse.setdefault(o, []).append(s)
            continue
        lo = ent.get("first_waypoint_idx")
        hi = ent.get("last_waypoint_idx")
        if lo is None or hi is None:
            continue
        by_oid_intervals.setdefault(o, []).append((int(lo), int(hi)))
    vis: List[str] = []
    for oid, seg_sets in by_oid_sparse.items():
        if any(w in s for s in seg_sets):
            vis.append(oid)
    for oid, segs in by_oid_intervals.items():
        if oid in vis:
            continue
        if any(lo <= w <= hi for lo, hi in segs):
            vis.append(oid)
    return sorted(set(vis))


def visible_object_ids_at(
    waypoint: int,
    objects_by_id: Dict[str, Dict[str, Any]],
    *,
    ep_info: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Objects visible at path index waypoint for dialogue / visualization alignment.

    When ``ep_info`` has a non-empty ``observed_list``, sparse ``observed_path_pose_indices``
    per row are the source of truth (legacy: first_waypoint_idx … last_waypoint_idx interval). Otherwise
    falls back to merged object ``episodic`` intervals (legacy).
    """
    if ep_info and isinstance(ep_info.get("observed_list"), list) and ep_info["observed_list"]:
        return _visible_object_ids_from_observed_list(ep_info, waypoint)
    return _visible_object_ids_from_merged_episodic(waypoint, objects_by_id)


def first_visible_waypoint_by_object_from_episode_info(ep_info: Dict[str, Any]) -> Dict[str, int]:
    """Earliest path pose index where each object_id was observed (sparse list or legacy first_waypoint_idx)."""
    best: Dict[str, int] = {}
    for ent in ep_info.get("observed_list") or []:
        if not isinstance(ent, dict):
            continue
        oid = ent.get("object_id")
        if oid is None:
            continue
        o = str(oid)
        raw = ent.get("observed_path_pose_indices")
        if isinstance(raw, list) and raw:
            fwi = min(int(x) for x in raw)
        else:
            fw = ent.get("first_waypoint_idx")
            if fw is None:
                continue
            fwi = int(fw)
        prev = best.get(o)
        if prev is None or fwi < prev:
            best[o] = fwi
    return best


def recently_observed_object_ids_from_episode_info(
    ep_info: Dict[str, Any], waypoint: int, *, window: int = 12
) -> Set[str]:
    """Object ids observed in the recent path window ending at ``waypoint``."""
    wp = int(waypoint)
    lo = max(0, wp - max(0, int(window)))
    out: Set[str] = set()
    for ent in ep_info.get("observed_list") or []:
        if not isinstance(ent, dict):
            continue
        oid = ent.get("object_id")
        if oid is None:
            continue
        raw = ent.get("observed_path_pose_indices")
        if isinstance(raw, list) and raw:
            idxs = []
            for x in raw:
                try:
                    idxs.append(int(x))
                except (TypeError, ValueError):
                    continue
        else:
            idxs = []
            for key in ("first_waypoint_idx", "last_waypoint_idx"):
                if ent.get(key) is not None:
                    try:
                        idxs.append(int(ent[key]))
                    except (TypeError, ValueError):
                        pass
        if any(lo <= idx <= wp for idx in idxs):
            out.add(str(oid))
    return out


def aside_relevant_object_ids(
    ep_info: Dict[str, Any],
    objects_by_id: Dict[str, Dict[str, Any]],
    *,
    waypoint: int,
    visible_ids: Sequence[str],
    current_goal_oid: Optional[str],
    recent_window: int = 12,
) -> Set[str]:
    """Objects that make a natural aside at this waypoint."""
    out: Set[str] = {str(x) for x in (visible_ids or []) if x}
    if current_goal_oid:
        out.add(str(current_goal_oid))
    recent = recently_observed_object_ids_from_episode_info(
        ep_info, waypoint, window=recent_window
    )
    out.update(recent)
    if not out and not ep_info.get("observed_list"):
        out.update(visible_object_ids_at(waypoint, objects_by_id, ep_info=ep_info))
    return out


def _object_ids_referenced_in_fact_refs(fact_refs: List[Dict[str, Any]]) -> Set[str]:
    out: Set[str] = set()
    for r in fact_refs or []:
        if not isinstance(r, dict):
            continue
        for k in ("object_id", "reference_object_id", "anchor_object_id"):
            v = r.get(k)
            if v:
                out.add(str(v))
    return out


def _merge_content_desc_with_future_visibility(
    base: Optional[str],
    utter_wp: int,
    content_oids: List[str],
    fact_refs: List[Dict[str, Any]],
    first_visible_by_oid: Dict[str, int],
) -> Tuple[str, List[str]]:
    """If utter_wp precedes episode_info first observation index, add discourse framing."""
    oids = set(content_oids) | _object_ids_referenced_in_fact_refs(fact_refs)
    if not oids:
        return ((base or "").strip(), [])
    w = int(utter_wp)
    early: List[Tuple[str, int]] = []
    for oid in oids:
        fw = first_visible_by_oid.get(oid)
        if fw is not None and w < int(fw):
            early.append((oid, int(fw)))
    if not early:
        return ((base or "").strip(), [])
    early.sort(key=lambda t: t[0])
    bits = [f"{oid} (first in view @ waypoint {fw})" for oid, fw in early[:8]]
    if len(early) > 8:
        bits.append(f"+{len(early) - 8} more")
    suffix = (
        "Visibility timing (episode_info observed_list): at path index "
        f"{w}, {'; '.join(bits)} — not yet in camera view at this index. "
        "Phrase as a destination ahead / further along the route / you will see it when "
        "you get there; do not imply it is currently visible in-frame."
    )
    b = (base or "").strip()
    merged = f"{b} | {suffix}" if b else suffix
    return (merged, [p[0] for p in early])


def _build_speaker_pool(
    member_ids: List[str], rng: random.Random, max_speakers: int
) -> List[str]:
    """Subset of household person_ids allowed to speak as humans (order shuffled by rng)."""
    base = list(member_ids) if member_ids else ["user_1"]
    if max_speakers <= 0 or max_speakers >= len(base):
        return base
    shuffled = list(base)
    rng.shuffle(shuffled)
    return shuffled[:max_speakers]


def pick_speaker_for_object(
    obj: Dict[str, Any],
    id_to_name: Dict[str, str],
    rng: random.Random,
    fallback_pool: List[str],
) -> Tuple[str, str]:
    """Returns (person_id or 'user_generic', display_name).

    fallback_pool is the allowed human speaker set (may be a --max_speakers subset).
    Social-fact person_id/speaker_id candidates are used only when they appear in that pool.
    """
    allowed = set(fallback_pool)
    social = obj.get("social_facts") or []
    candidates: List[str] = []
    for sf in social:
        pid = sf.get("person_id")
        if pid:
            candidates.append(str(pid))
        sid = sf.get("speaker_id")
        if sid:
            candidates.append(str(sid))
    candidates = list(dict.fromkeys(candidates))
    in_pool = [c for c in candidates if c in allowed]
    if in_pool:
        pid = rng.choice(in_pool)
        return pid, id_to_name.get(pid, pid.split("_")[-1] if "_" in pid else pid)
    if fallback_pool:
        pid = rng.choice(fallback_pool)
        return pid, id_to_name.get(pid, pid)
    return "user_1", "User"


def _social_fact_to_ref(sf: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fid = sf.get("fact_id")
    if not fid:
        return None
    st = str(sf.get("type") or "")
    framing = _SOCIAL_UTTERANCE_FRAMING_BY_TYPE.get(st, _SOCIAL_UTTERANCE_FRAMING_DEFAULT)
    return {
        "kind": "social",
        "id": fid,
        "type": sf.get("type"),
        "value": sf.get("value"),
        "person_id": sf.get("person_id"),
        "speaker_id": sf.get("speaker_id"),
        "utterance_framing": framing,
    }


def fact_refs_for_object(
    obj: Dict[str, Any], max_social: int = 3, max_percept: int = 2
) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    for sf in (obj.get("social_facts") or [])[:max_social]:
        r = _social_fact_to_ref(sf)
        if r:
            refs.append(r)
    for pf in (obj.get("perceptual_facts") or [])[:max_percept]:
        r = perceptual_fact_to_ref(pf, obj)
        if r:
            refs.append(r)
    return refs


def perceptual_fact_to_ref(
    pf: Dict[str, Any], owner_object: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    pid = pf.get("perceptual_fact_id")
    if not pid:
        return None
    out: Dict[str, Any] = {
        "kind": "perceptual",
        "id": pid,
        "type": pf.get("type"),
        "key": pf.get("key"),
        "value": pf.get("value"),
        "subject": pf.get("subject"),
        "relation": pf.get("relation"),
        "object": pf.get("object"),
        "evidence_quote": pf.get("evidence_quote"),
    }
    if pf.get("type") == "relation" and owner_object is not None:
        oid = owner_object.get("object_id")
        desc = (owner_object.get("desc") or "").strip()
        if oid:
            out["subject_object_id"] = oid
        if desc:
            out["subject_desc_excerpt"] = desc[:280] + ("…" if len(desc) > 280 else "")
        out["relation_roles"] = (
            "The focal object (subject of this spatial relation) is the one described in "
            "subject_desc_excerpt — the same object row this perceptual fact belongs to. "
            'The JSON field "object" names the other entity in the relation (landmark), '
            "often free text from the description, not necessarily another database id. "
            "Do not swap focal object and landmark when speaking."
        )
    return out


def _focal_head_phrase(owner_object: Dict[str, Any], max_len: int = 52) -> str:
    """Short referent for the object row (navigation target / focal)."""
    desc = (owner_object.get("desc") or "").strip()
    if desc:
        cut = desc.split(",")[0].strip()
        if len(cut) > max_len:
            cut = cut[: max_len - 1].rstrip() + "…"
        lc = cut.lower()
        if lc.startswith(("the ", "a ", "an ")):
            return cut
        return f"the {cut}"
    cat = str((owner_object.get("episodic") or {}).get("category") or "object").replace("_", " ")
    return f"the {cat}"


def safe_verbalize_perceptual_relation(
    ref: Dict[str, Any], owner_object: Dict[str, Any]
) -> str:
    """Focal object + relation + landmark; prefers evidence_quote for 'with X on it' style."""
    if ref.get("kind") != "perceptual" or ref.get("type") != "relation":
        return ""
    eq = str(ref.get("evidence_quote") or "").strip()
    rel = str(ref.get("relation") or "near").strip().lower().replace(" ", "_").replace("-", "_")
    lm = str(ref.get("object") or "").strip()
    head = _focal_head_phrase(owner_object)

    if eq and len(eq) <= 160:
        el = eq.lower()
        if " with " in el or " on it" in el or "attached" in el:
            return eq if el.startswith("the ") else f"the {eq}"
        if rel == "on" and lm and lm.lower() in el:
            return eq if el.startswith("the ") else f"the {eq}"

    lm_phrase = lm if lm else "something nearby"
    if rel in ("location_hint", "location", "hint"):
        return f"{head} — {lm_phrase}" if lm else head
    if rel in ("near", "beside", "nextto", "next_to"):
        return f"{head} near the {lm_phrase}"
    if rel == "below":
        return f"{head} below the {lm_phrase}"
    if rel == "above":
        return f"{head} above the {lm_phrase}"
    if rel in ("right_of", "right"):
        return f"{head} to the right of the {lm_phrase}"
    if rel in ("left_of", "left"):
        return f"{head} to the left of the {lm_phrase}"
    if rel == "on":
        if eq:
            return eq if eq.lower().startswith("the ") else f"the {eq}"
        return f"{head} next to the {lm_phrase}"
    if rel in ("in", "inside", "within"):
        return f"{head} in the {lm_phrase}" if lm else head
    return f"{head} ({rel.replace('_', ' ')} the {lm_phrase})"


def safe_verbalize_perceptual_relation_from_pf(
    pf: Dict[str, Any], owner_object: Dict[str, Any]
) -> str:
    r = perceptual_fact_to_ref(pf, owner_object)
    if not r:
        return ""
    return safe_verbalize_perceptual_relation(r, owner_object)


def perceptual_relation_dialogue_hint(
    ref: Dict[str, Any], owner_object: Dict[str, Any]
) -> str:
    """Templates + LLM: safe phrase plus swap warning (no field-name leakage)."""
    if ref.get("kind") != "perceptual" or ref.get("type") != "relation":
        return ""
    phrase = safe_verbalize_perceptual_relation(ref, owner_object)
    if not phrase:
        return ""
    parts = [
        f"One short phrase for the target object, e.g.: {phrase}",
        "Focal object = this metadata row; JSON 'object' = landmark (do not swap).",
    ]
    eq = str(ref.get("evidence_quote") or "").strip()
    if eq and eq.lower() not in phrase.lower():
        parts.append(f"Quote: {eq[:140]}" + ("…" if len(eq) > 140 else ""))
    return " ".join(parts)[:500]


def pick_one_fact_ref_for_phase1_nav_goal(
    gobj: Dict[str, Any],
    rng: random.Random,
    used: Set[str],
    *,
    allow_social_fallback: bool = True,
) -> Optional[Dict[str, Any]]:
    """One grounding fact for the navigation command (prefer attribute, then relation, then social)."""
    pfs = [p for p in (gobj.get("perceptual_facts") or []) if p.get("perceptual_fact_id")]
    attrs = [p for p in pfs if p.get("type") == "attribute"]
    rels = [p for p in pfs if p.get("type") == "relation"]
    if attrs and (not rels or rng.random() < 0.55):
        aa = list(attrs)
        rng.shuffle(aa)
        for p in aa:
            r = perceptual_fact_to_ref(p, gobj)
            if _ref_available(r, used):
                return r
    if rels:
        rr = list(rels)
        rng.shuffle(rr)
        for p in rr:
            r = perceptual_fact_to_ref(p, gobj)
            if _ref_available(r, used):
                return r
    if allow_social_fallback:
        sfs = [
            sf
            for sf in (gobj.get("social_facts") or [])
            if sf.get("fact_id") and str(sf.get("value") or "").strip()
        ]
        rng.shuffle(sfs)
        for sf in sfs:
            ref = _social_fact_to_ref(sf)
            if _ref_available(ref, used):
                return ref
    rng.shuffle(pfs)
    for p in pfs:
        r = perceptual_fact_to_ref(p, gobj)
        if _ref_available(r, used):
            return r
    return None


def pick_one_fact_ref_post_arrival_goal(
    gobj: Dict[str, Any], rng: random.Random, used: Set[str]
) -> Optional[Dict[str, Any]]:
    social = [sf for sf in (gobj.get("social_facts") or []) if sf.get("fact_id")]
    pref_t = ("significance", "routine_use", "personal_association", "alias")
    pref = [sf for sf in social if sf.get("type") in pref_t and str(sf.get("value") or "").strip()]
    pool = pref if pref else social
    if pool:
        pp = list(pool)
        rng.shuffle(pp)
        for sf in pp:
            ref = _social_fact_to_ref(sf)
            if _ref_available(ref, used):
                return ref
    return pick_one_fact_ref_for_phase1_nav_goal(gobj, rng, used)


def pick_one_social_fact_ref_for_object(
    obj: Dict[str, Any],
    rng: random.Random,
    used: Set[str],
    *,
    preferred_types: Sequence[str] = (),
) -> Optional[Dict[str, Any]]:
    """Pick one unused social fact only; no perceptual/episodic fallback."""
    social = [
        sf
        for sf in (obj.get("social_facts") or [])
        if sf.get("fact_id") and str(sf.get("value") or "").strip()
    ]
    if not social:
        return None

    pref_rank = {str(t): i for i, t in enumerate(preferred_types)}

    def _rank(sf: Dict[str, Any]) -> int:
        return pref_rank.get(str(sf.get("type") or ""), len(pref_rank))

    social.sort(key=_rank)
    ranked: List[Dict[str, Any]] = []
    for rank in sorted({_rank(sf) for sf in social}):
        tier = [sf for sf in social if _rank(sf) == rank]
        rng.shuffle(tier)
        ranked.extend(tier)
    for sf in ranked:
        ref = _social_fact_to_ref(sf)
        if _ref_available(ref, used):
            return ref
    return None


def pick_one_fact_ref_robot_confirm_goal(
    gobj: Dict[str, Any], rng: random.Random, used: Set[str]
) -> Optional[Dict[str, Any]]:
    pfs = [p for p in (gobj.get("perceptual_facts") or []) if p.get("perceptual_fact_id")]
    rng.shuffle(pfs)
    for p in pfs:
        r = perceptual_fact_to_ref(p, gobj)
        if _ref_available(r, used):
            return r
    sfs = [
        sf
        for sf in (gobj.get("social_facts") or [])
        if sf.get("fact_id") and str(sf.get("value") or "").strip()
    ]
    rng.shuffle(sfs)
    for sf in sfs:
        ref = _social_fact_to_ref(sf)
        if _ref_available(ref, used):
            return ref
    return None


def pick_one_fact_ref_for_recall_object(
    obj: Dict[str, Any], rng: random.Random, used: Set[str]
) -> Optional[Dict[str, Any]]:
    sfs = [
        sf
        for sf in (obj.get("social_facts") or [])
        if sf.get("fact_id") and str(sf.get("value") or "").strip()
    ]
    pref_t = ("alias", "shared_alias", "significance", "routine_use")
    pref = [sf for sf in sfs if sf.get("type") in pref_t]
    pool = pref if pref else sfs
    if pool:
        pp = list(pool)
        rng.shuffle(pp)
        for sf in pp:
            ref = _social_fact_to_ref(sf)
            if _ref_available(ref, used):
                return ref
    return pick_one_fact_ref_for_phase1_nav_goal(obj, rng, used)


def pick_perceptual_fact_for_goal_clarify(
    gobj: Dict[str, Any], rng: random.Random, used: Set[str]
) -> Optional[Dict[str, Any]]:
    """Prefer relation (beside/next to) or color attribute for robot→user Q&A."""
    pfs = [p for p in (gobj.get("perceptual_facts") or []) if p.get("perceptual_fact_id")]
    pfs = [p for p in pfs if _ref_available(perceptual_fact_to_ref(p, gobj), used)]
    rels = [p for p in pfs if p.get("type") == "relation"]
    if rels:
        return rng.choice(rels)
    colors = [
        p
        for p in pfs
        if p.get("type") == "attribute"
        and str(p.get("key") or "").lower() in ("color", "colour", "color_material")
    ]
    if colors:
        return rng.choice(colors)
    if pfs:
        return rng.choice(pfs)
    return None


def desc_hint_for_phase1_goal(
    single_ref: Optional[Dict[str, Any]], gobj: Dict[str, Any]
) -> str:
    if single_ref and single_ref.get("kind") == "perceptual":
        if single_ref.get("type") == "relation":
            rh = perceptual_relation_dialogue_hint(single_ref, gobj)
            if rh:
                return rh[:500]
        eq = str(single_ref.get("evidence_quote") or "").strip()
        if eq:
            return eq[:200]
        if single_ref.get("value"):
            return str(single_ref.get("value"))[:200]
    if single_ref and single_ref.get("kind") == "social" and single_ref.get("value"):
        v = str(single_ref["value"])[:140]
        uf = str(single_ref.get("utterance_framing") or "")[:80]
        if uf:
            return f"(general, not live) {uf} | {v}"[:200]
        return f"(general household) {v}"[:200]
    return ((gobj.get("desc") or "").strip())[:200]


def grounding_fact_dedup_key(ref: Optional[Dict[str, Any]]) -> Optional[str]:
    """One dialogue use per social/perceptual/episodic/dynamic fact id across the episode.

    Dynamic misbelief turns (wrong claim before a correction) share the same event_id but
    do not consume the dedup slot; only the following correction turn registers dynamic:id.
    """
    if not ref or not isinstance(ref, dict):
        return None
    k = ref.get("kind")
    rid = ref.get("id")
    if k in ("social", "perceptual", "episodic", "dynamic") and rid:
        if k == "dynamic" and ref.get("dynamic_utterance_role") == "misbelief":
            return None
        return f"{k}:{rid}"
    return None


def _fact_ref_global_use_key(ref: Dict[str, Any]) -> Optional[str]:
    """Stable key so each grounded ref appears in at most one turn after post-pass dedupe."""
    k0 = grounding_fact_dedup_key(ref)
    if k0 is not None:
        return k0
    k = ref.get("kind")
    if k == "observed_list":
        oid = ref.get("object_id")
        if oid:
            return (
                "observed_list:"
                f"{oid}:"
                f"{ref.get('segment_idx')}:"
                f"{ref.get('first_waypoint_idx')}:"
                f"{ref.get('last_waypoint_idx')}"
            )
    if k == "phase1_goal_anchor":
        return (
            "phase1_goal_anchor:"
            f"{ref.get('goal_id')}:"
            f"{ref.get('object_id')}:"
            f"{ref.get('clarify_about')}"
        )
    return None


def _dedupe_fact_refs_across_episode(turns: List[Dict[str, Any]]) -> None:
    """Drop duplicate fact_refs entries that already appeared on an earlier turn (final order)."""
    seen: Set[str] = set()
    for t in turns:
        refs = t.get("fact_refs")
        if not isinstance(refs, list) or not refs:
            continue
        kept: List[Dict[str, Any]] = []
        for r in refs:
            if not isinstance(r, dict):
                continue
            key = _fact_ref_global_use_key(r)
            if key is None:
                kept.append(r)
                continue
            if key in seen:
                continue
            seen.add(key)
            kept.append(r)
        t["fact_refs"] = kept


def _fact_ref_desc_hint(
    ref: Dict[str, Any],
    objects_by_id: Dict[str, Dict[str, Any]],
) -> str:
    """Short non-authoritative hint derived from one current fact_ref."""
    kind = str(ref.get("kind") or "")
    if kind == "social":
        v = str(ref.get("value") or "").strip()
        if not v:
            return ""
        framing = str(ref.get("utterance_framing") or "").strip()
        return f"{framing} | {v}"[:260] if framing else v[:220]
    if kind == "perceptual":
        if ref.get("type") == "relation":
            owner = objects_by_id.get(str(ref.get("subject_object_id") or ""))
            if owner:
                rh = perceptual_relation_dialogue_hint(ref, owner)
                if rh:
                    return rh[:500]
        eq = str(ref.get("evidence_quote") or "").strip()
        if eq:
            return eq[:220]
        v = str(ref.get("value") or "").strip()
        if v:
            return v[:220]
        rel = str(ref.get("relation") or "").strip()
        obj = str(ref.get("object") or "").strip()
        if rel or obj:
            return f"{rel} {obj}".strip()[:220]
    if kind == "dynamic":
        role = str(ref.get("dynamic_utterance_role") or "")
        if role == "misbelief":
            return str(ref.get("incorrect_summary") or "").strip()[:280]
        bits = [
            str(ref.get("prior_incorrect_summary") or "").strip(),
            str(ref.get("correct_summary") or "").strip(),
        ]
        return " | ".join(b for b in bits if b)[:360]
    if kind == "episodic":
        return f"Episodic fact: {ref.get('episodic_type') or ref.get('type') or 'path observation'}"[:160]
    if kind in ("observed_list", "phase1_goal_anchor"):
        oid = str(ref.get("object_id") or "")
        obj = objects_by_id.get(oid)
        if obj:
            desc = str(obj.get("desc") or "").strip()
            cat = str((obj.get("episodic") or {}).get("category") or "").strip()
            if desc:
                return desc[:220]
            if cat:
                return cat.replace("_", " ")[:120]
        if kind == "observed_list":
            return "Object observed along the path."
        return "Navigation goal anchor."
    return ""


def _refresh_content_desc_hints_from_fact_refs(
    turns: List[Dict[str, Any]],
    objects_by_id: Dict[str, Dict[str, Any]],
    first_visible_by_oid: Dict[str, int],
) -> None:
    """Recompute hints after fact-ref mutation so stale facts cannot leak through hints."""
    for t in turns:
        refs = [r for r in (t.get("fact_refs") or []) if isinstance(r, dict)]
        hints = [_fact_ref_desc_hint(r, objects_by_id) for r in refs]
        base = " | ".join(h for h in hints if h).strip()
        tk = t.get("turn_kind")
        tn = t.get("temporal_note")
        if tk == TURN_DYNAMIC_CORRECTION and tn == "dynamic_correction_after_misbelief":
            base = f"{base} | {_HINT_DYN_CORR_AFTER_WRONG}" if base else _HINT_DYN_CORR_AFTER_WRONG
        elif tk == TURN_DYNAMIC_CORRECTION:
            base = f"{base} | {_HINT_DYN_CORR_STANDALONE}" if base else _HINT_DYN_CORR_STANDALONE
        elif tk == TURN_DYNAMIC_UPDATE:
            base = f"{base} | {_HINT_DYN_UPDATE}" if base else _HINT_DYN_UPDATE
        hint, not_yet = _merge_content_desc_with_future_visibility(
            base,
            int(t.get("waypoint_start") or 0),
            list(t.get("content_object_ids") or []),
            refs,
            first_visible_by_oid,
        )
        if hint:
            t["content_desc_hint"] = hint
        else:
            t.pop("content_desc_hint", None)
        if not_yet:
            t["objects_not_yet_visible_at_waypoint"] = not_yet
        else:
            t.pop("objects_not_yet_visible_at_waypoint", None)


def register_grounding_refs(refs: List[Dict[str, Any]], used: Set[str]) -> None:
    for r in refs:
        key = grounding_fact_dedup_key(r)
        if key:
            used.add(key)


def _cap_substantive_fact_refs_at_one(turns: List[Dict[str, Any]]) -> None:
    """Keep at most one social/perceptual/episodic/dynamic ref per turn (plus optional structural rows)."""
    substantive_kinds = frozenset({"social", "perceptual", "episodic", "dynamic"})
    for t in turns:
        refs = [r for r in (t.get("fact_refs") or []) if isinstance(r, dict)]
        if len(refs) <= 1:
            continue
        substantive = [r for r in refs if r.get("kind") in substantive_kinds]
        if len(substantive) <= 1:
            continue
        structural = [r for r in refs if r.get("kind") not in substantive_kinds]
        t["fact_refs"] = structural + [substantive[0]]


def _ref_available(ref: Optional[Dict[str, Any]], used: Set[str]) -> bool:
    if not ref:
        return False
    k = grounding_fact_dedup_key(ref)
    return k is None or k not in used


def pick_first_unused_fact_ref_from_object(
    obj: Dict[str, Any], rng: random.Random, used: Set[str]
) -> Optional[Dict[str, Any]]:
    refs = fact_refs_for_object(obj, max_social=32, max_percept=32)
    rng.shuffle(refs)
    for r in refs:
        if _ref_available(r, used):
            return r
    return None


def ref_from_episodic_fact(ef: Dict[str, Any]) -> Dict[str, Any]:
    """Single episodic fact as fact_ref for dialogue / LLM grounding."""
    out: Dict[str, Any] = {
        "kind": "episodic",
        "id": ef.get("episodic_fact_id"),
        "episodic_type": ef.get("type"),
    }
    for key in (
        "relation",
        "anchor_goal_id",
        "anchor_object_id",
        "reference_object_id",
        "reference_first_seen_rank",
        "delta_first_seen_rank",
        "first_seen_rank",
        "time_window",
        "waypoint_start",
        "waypoint_end",
        "n_observation_entries",
        "segment_indices",
        "coverage_max",
        "valid_observation",
    ):
        if ef.get(key) is not None:
            out[key] = ef[key]
    return out


def object_category(objects_by_id: Dict[str, Dict[str, Any]], oid: Optional[str]) -> str:
    if not oid or oid not in objects_by_id:
        return "object"
    ep = objects_by_id[oid].get("episodic") or {}
    return str(ep.get("category") or objects_by_id[oid].get("object_id", "object")).split("_")[0]


def object_short_referent(objects_by_id: Dict[str, Dict[str, Any]], oid: Optional[str]) -> str:
    """Authoritative structural referent for a content object; not a factual dialogue hint."""
    if not oid or oid not in objects_by_id:
        return "object"
    obj = objects_by_id[oid]
    ep = obj.get("episodic") or {}
    cat = str(ep.get("category") or "").replace("_", " ").strip()
    if cat:
        if cat.lower().startswith(("the ", "a ", "an ")):
            return cat
        return f"the {cat}"
    desc = str(obj.get("desc") or "").strip()
    if desc:
        head = re.split(r"[,.;]", desc, maxsplit=1)[0].strip()
        if len(head) > 64:
            head = head[:64].rsplit(" ", 1)[0].strip()
        if head:
            if head.lower().startswith(("the ", "a ", "an ")):
                return head
            return f"the {head}"
    return "the object"


def _refresh_content_object_refs(
    turns: List[Dict[str, Any]],
    objects_by_id: Dict[str, Dict[str, Any]],
) -> None:
    for t in turns:
        refs: List[Dict[str, Any]] = []
        for oid in t.get("content_object_ids") or []:
            oid_s = str(oid)
            obj = objects_by_id.get(oid_s)
            if not obj:
                continue
            ep = obj.get("episodic") or {}
            refs.append(
                {
                    "object_id": oid_s,
                    "category": str(ep.get("category") or "").replace("_", " "),
                    "short_referent": object_short_referent(objects_by_id, oid_s),
                }
            )
        if refs:
            t["content_object_refs"] = refs
        else:
            t.pop("content_object_refs", None)


def waypoint_mid_for_object(o: Dict[str, Any], n_path: int) -> int:
    ep = o.get("episodic") or {}
    lo = ep.get("first_waypoint_idx")
    hi = ep.get("last_waypoint_idx")
    if lo is None or hi is None:
        tw = ep.get("time_window")
        if isinstance(tw, list) and len(tw) >= 2:
            lo, hi = int(tw[0]), int(tw[1])
        else:
            return max(0, min(n_path - 1, n_path // 2))
    lo, hi = max(0, int(lo)), min(n_path - 1, int(hi))
    if lo > hi:
        return lo
    return (lo + hi) // 2


def waypoint_mid_for_object_observed(
    oid: str,
    ep_info: Dict[str, Any],
    objects_by_id: Dict[str, Dict[str, Any]],
    n_path: int,
) -> int:
    """Pick a waypoint from raw observed_list poses for observed/visibility-aligned turns."""
    entries = [
        e
        for e in normalize_observed_list_entries(
            ep_info,
            require_valid=False,
            include_phase1=True,
            phase1_object_ids=set(),
        )
        if str(e.get("object_id") or "") == str(oid)
    ]
    if entries:
        all_sparse: List[int] = []
        for ent in entries:
            idxs = ent.get("observed_path_pose_indices")
            if isinstance(idxs, list):
                all_sparse.extend(int(x) for x in idxs if 0 <= int(x) < n_path)
        if all_sparse:
            vals = sorted(set(all_sparse))
            return vals[len(vals) // 2]
        entries.sort(key=lambda e: (int(e["first_waypoint_idx"]), int(e["last_waypoint_idx"])))
        return waypoint_mid_observed(entries[len(entries) // 2], n_path)
    obj = objects_by_id.get(str(oid))
    if obj:
        return waypoint_mid_for_object(obj, n_path)
    return max(0, min(n_path - 1, n_path // 2))


def extra_perceptual_facts(goal_obj: Dict[str, Any], skip_first: int = 2) -> List[Dict[str, Any]]:
    """Perceptual rows not already front-loaded in nav (for extra user detail turns)."""
    pfs = goal_obj.get("perceptual_facts") or []
    return list(pfs[skip_first:]) if len(pfs) > skip_first else []


def template_robot_confirm(cat: str, short_hint: str) -> str:
    """Single referent phrase — avoid 'the bed, like the king size bed…' redundancy."""
    cat = (cat or "").strip() or "target"
    hint = (short_hint or "").strip()
    if not hint:
        return f"Just to confirm — you want me to head to the {cat}?"
    max_len = 72
    phrase = hint[:max_len] + ("…" if len(hint) > max_len else "")
    return f"Just to confirm — you want me to head to the {phrase}?"


def template_user_confirm_yes() -> str:
    return "Yes, that's the one."


def template_user_robot_ack_reply() -> str:
    return "Yes — please head that way."


def template_user_robot_arrival_reply() -> str:
    return "Yes, that's the right spot."


def template_user_observed_robot_reply() -> str:
    return "Yes, that's right."


def _template_post_arrival_from_social(sf: Dict[str, Any], speaker_name: str) -> str:
    """Post-arrival line: social facts are general household background, not live action."""
    v = str(sf.get("value") or "").strip()
    t = str(sf.get("type") or "")
    if not v:
        cat = "it"
        return f"{speaker_name}: Good, that's the {cat} we needed."
    if t == "routine_use":
        return f"{speaker_name}: Good — that's the one. Typically in this household: {v}"
    if t == "personal_association":
        return f"{speaker_name}: Good — that's it. Generally for us it's associated with: {v}"
    if t == "significance":
        return f"{speaker_name}: Thanks — overall that one matters here because: {v}"
    return f"{speaker_name}: Good — in general: {v}"


def template_post_arrival_from_chosen_ref(
    gobj: Dict[str, Any], speaker_name: str, post_ref: Optional[Dict[str, Any]]
) -> str:
    """Align spoken line with the single post-arrival fact_ref (and global dedup)."""
    if not post_ref:
        cat = (gobj.get("episodic") or {}).get("category") or "it"
        return f"{speaker_name}: Good, that's the {cat} we needed."
    if post_ref.get("kind") == "social":
        return _template_post_arrival_from_social(
            {"type": post_ref.get("type"), "value": post_ref.get("value")}, speaker_name
        )
    cat = (gobj.get("episodic") or {}).get("category") or "it"
    return f"{speaker_name}: Good — that's the {cat} we needed."


def template_post_arrival(gobj: Dict[str, Any], speaker_name: str) -> str:
    social = gobj.get("social_facts") or []
    for sf in social:
        if sf.get("type") in ("significance", "routine_use", "personal_association") and sf.get("value"):
            return _template_post_arrival_from_social(sf, speaker_name)
    cat = (gobj.get("episodic") or {}).get("category") or "it"
    return f"{speaker_name}: Good, that's the {cat} we needed."


def template_user_perceptual(
    pf: Dict[str, Any],
    speaker_name: str,
    owner_object: Optional[Dict[str, Any]] = None,
) -> str:
    if pf.get("type") == "attribute" and pf.get("value"):
        return f"{speaker_name}: It's the {pf.get('value')} one — that should help you spot it."
    if pf.get("type") == "relation":
        if owner_object:
            phrase = safe_verbalize_perceptual_relation_from_pf(pf, owner_object)
            if phrase:
                return f"{speaker_name}: {phrase[0].upper()}{phrase[1:]}, if that helps you spot it."
        rel = pf.get("relation") or "near"
        ob = pf.get("object") or "something nearby"
        return f"{speaker_name}: It's {rel} the {ob}, if that helps."
    return f"{speaker_name}: You'll know it from the description I gave."


def template_episodic_relative(
    this_oid: str,
    ef: Dict[str, Any],
    this_cat: str,
    ref_cat: str,
    speaker_name: str,
) -> str:
    rel = ef.get("relation") or "before"
    ref_oid = ef.get("reference_object_id") or ""
    if rel == "after":
        return f"{speaker_name}: We passed the {this_cat} after we'd already seen the {ref_cat}."
    if rel == "same":
        return f"{speaker_name}: The {this_cat} showed up around the same time as the {ref_cat}."
    return f"{speaker_name}: The {this_cat} was earlier along the route than the {ref_cat}."


def natural_phrase_for_anchor_goal(
    anchor_gid: Optional[str],
    ep_info: Dict[str, Any],
    objects_by_id: Dict[str, Dict[str, Any]],
) -> str:
    """Spoken phrase for a phase1 goal anchor — never raw ids like phase1_3."""
    gid = (anchor_gid or "").strip()
    if not gid:
        return "that stop"
    goal_order = list(ep_info.get("phase1_goal_ids") or [])
    gid_to_oid = ep_info.get("goal_id_to_object_id") or {}
    idx = -1
    if goal_order:
        try:
            idx = goal_order.index(gid)
        except ValueError:
            idx = -1
    ordinals = (
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
    )
    if 0 <= idx < len(ordinals):
        return f"our {ordinals[idx]} stop"
    if idx >= len(ordinals):
        return f"stop {idx + 1}"

    oid = gid_to_oid.get(gid)
    if oid is not None:
        o = objects_by_id.get(str(oid))
        if o:
            cat = (o.get("episodic") or {}).get("category")
            if cat:
                catw = str(cat).replace("_", " ").strip()
                if catw:
                    return f"the {catw}"
            desc = (o.get("desc") or "").strip()
            if desc:
                short = desc.split(",")[0].strip()
                if len(short) > 52:
                    short = short[:51] + "…"
                return short
    if gid.startswith("phase1_"):
        return "that leg of the walk"
    return "that stop"


def template_episodic_anchor(
    ef: Dict[str, Any],
    this_cat: str,
    speaker_name: str,
    *,
    ep_info: Optional[Dict[str, Any]] = None,
    objects_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    phrase = natural_phrase_for_anchor_goal(
        ef.get("anchor_goal_id"),
        ep_info or {},
        objects_by_id or {},
    )
    return f"{speaker_name}: When we were headed for {phrase}, the {this_cat} was on that same stretch."


def template_episodic_order(ef: Dict[str, Any], this_cat: str, speaker_name: str) -> str:
    rank = ef.get("first_seen_rank")
    if rank is not None:
        return f"{speaker_name}: That {this_cat} was one of the first things we noticed — roughly number {rank}."
    return f"{speaker_name}: That {this_cat} showed up early in the walk."


def template_episodic_frequency(ef: Dict[str, Any], this_cat: str, speaker_name: str) -> str:
    n = ef.get("n_observation_entries")
    segs = ef.get("segment_indices") or []
    if n and int(n) > 1:
        return f"{speaker_name}: We got several glimpses of the {this_cat} — it popped up more than once."
    if len(segs) > 1:
        return f"{speaker_name}: The {this_cat} appeared in a few different parts of the path."
    cov = ef.get("coverage_max")
    if cov is not None and float(cov) < 0.05:
        return f"{speaker_name}: The {this_cat} was pretty small in frame — easy to miss."
    return f"{speaker_name}: We only caught the {this_cat} briefly."


def template_nav_instruct(
    goal_obj: Dict[str, Any], speaker_name: str, *, from_arrival: bool = False
) -> str:
    desc = (goal_obj.get("desc") or "").strip()
    cat = (goal_obj.get("episodic") or {}).get("category") or ""
    short = desc[:120] + ("…" if len(desc) > 120 else "") if desc else (cat or "that object")
    if from_arrival:
        return f"{speaker_name}: From here, head to the {short}."
    return f"{speaker_name}: Head to the {short}."


def template_robot_goal_clarify_question(pf: Dict[str, Any], rng: random.Random) -> str:
    if pf.get("type") == "relation":
        return rng.choice(
            [
                "What's next to it?",
                "What should I look for right beside it?",
                "Is there anything notable right next to it?",
            ]
        )
    if pf.get("type") == "attribute" and str(pf.get("key") or "").lower() in (
        "color",
        "colour",
        "color_material",
    ):
        return rng.choice(
            [
                "What color is it again?",
                "Remind me — what color was it?",
            ]
        )
    return rng.choice(
        [
            "Any landmark right next to it I should watch for?",
            "What should I notice right around it?",
        ]
    )


def template_user_goal_clarify_answer(
    pf: Dict[str, Any], owner_object: Optional[Dict[str, Any]] = None
) -> str:
    if pf.get("type") == "relation":
        if owner_object:
            phrase = safe_verbalize_perceptual_relation_from_pf(pf, owner_object)
            if phrase:
                return f"It's {phrase} — that's the one you're heading to."
        rel = pf.get("relation") or "next to"
        ob = pf.get("object") or "something"
        eq = str(pf.get("evidence_quote") or "").strip()
        if eq and len(eq) < 100:
            return f"It's {rel} the {ob} — {eq}."
        return f"It's {rel} the {ob}."
    if pf.get("type") == "attribute" and pf.get("value"):
        return f"It's the {pf['value']} one."
    eq = str(pf.get("evidence_quote") or "").strip()
    if eq:
        return eq[:160] + ("…" if len(eq) > 160 else "")
    return "You'll see it — same as I described."


def template_robot_ack() -> str:
    return "Should I head that way now?"


_ROBOT_ACK_FALLBACKS = (
    "Should I head that way now?",
    "Should I go that way now?",
    "Do you want me to head there now?",
    "Should I start moving that way?",
    "Ready for me to go there?",
)

_ROBOT_ARRIVAL_FALLBACKS = (
    "Does this look like the right spot to you?",
    "Is this the right place?",
    "Does this seem like the spot?",
    "Am I in the right place?",
    "Is this where you wanted me to stop?",
)


def template_robot_arrival() -> str:
    return "Does this look like the right spot to you?"


def template_recall_from_chosen_ref(
    obj: Dict[str, Any],
    speaker_name: str,
    *,
    visible_here: List[str],
    not_visible_subject: bool,
    r_one: Optional[Dict[str, Any]],
) -> str:
    cat = (obj.get("episodic") or {}).get("category") or "thing"
    if not r_one or r_one.get("kind") != "social":
        return f"{speaker_name}: Keep an eye out for the {cat} along the route."
    extra = str(r_one.get("value") or "").strip()
    extra_kind = str(r_one.get("type") or "")
    if not extra:
        return f"{speaker_name}: Keep an eye out for the {cat} along the route."
    if not_visible_subject and extra_kind in ("alias", "shared_alias"):
        return f"{speaker_name}: By the way — we sometimes call it “{extra}” — just so you know for later."
    if not_visible_subject and extra_kind == "significance":
        return f"{speaker_name}: By the way — that one generally matters here because: {extra}"
    if not_visible_subject and extra_kind == "routine_use":
        return f"{speaker_name}: By the way — we generally use that one for: {extra}"
    if extra_kind in ("alias", "shared_alias"):
        return f"{speaker_name}: That's the one we call “{extra}”."
    if extra_kind == "significance":
        return f"{speaker_name}: That one's usually important to us because: {extra}"
    if extra_kind == "routine_use":
        return f"{speaker_name}: That one's typically for: {extra} in our place."
    return f"{speaker_name}: Keep an eye out for the {cat} along the route."


def template_recall(
    obj: Dict[str, Any],
    speaker_name: str,
    *,
    visible_here: List[str],
    not_visible_subject: bool,
) -> str:
    """Template recall line; subject may be off-screen at this waypoint."""
    cat = (obj.get("episodic") or {}).get("category") or "thing"
    social = obj.get("social_facts") or []
    extra = ""
    extra_kind = ""
    for sf in social:
        if sf.get("type") in ("alias", "shared_alias") and sf.get("value"):
            extra = str(sf["value"])
            extra_kind = "alias"
            break
    if not extra:
        for sf in social:
            if sf.get("type") == "significance" and sf.get("value"):
                extra = str(sf["value"])
                extra_kind = "significance"
                break
    if not extra:
        for sf in social:
            if sf.get("type") == "routine_use" and sf.get("value"):
                extra = str(sf["value"])
                extra_kind = "routine_use"
                break
    if not_visible_subject and extra_kind == "alias":
        return f"{speaker_name}: By the way — we sometimes call it “{extra}” — just so you know for later."
    if not_visible_subject and extra_kind == "significance":
        return f"{speaker_name}: By the way — that one generally matters here because: {extra}"
    if not_visible_subject and extra_kind == "routine_use":
        return f"{speaker_name}: By the way — we generally use that one for: {extra}"
    if extra_kind == "alias":
        return f"{speaker_name}: That's the one we call “{extra}”."
    if extra_kind == "significance":
        return f"{speaker_name}: That one's usually important to us because: {extra}"
    if extra_kind == "routine_use":
        return f"{speaker_name}: That one's typically for: {extra} in our place."
    return f"{speaker_name}: Keep an eye out for the {cat} along the route."


def _verb_third_to_first_person(verb: str) -> str:
    """Map common third-person singular verbs to first-person (after leading I)."""
    low = verb.lower()
    special = {
        "is": "am",
        "are": "am",
        "was": "was",
        "were": "was",
        "has": "have",
        "does": "do",
        "goes": "go",
        "reads": "read",
        "says": "say",
        "calls": "call",
        "uses": "use",
        "thinks": "think",
        "wants": "want",
        "likes": "like",
        "needs": "need",
        "sees": "see",
        "knows": "know",
        "gets": "get",
        "makes": "make",
        "takes": "take",
        "comes": "come",
        "gives": "give",
        "finds": "find",
        "fills": "fill",
        "keeps": "keep",
        "lounges": "lounge",
        "lets": "let",
        "puts": "put",
        "sits": "sit",
        "sets": "set",
        "runs": "run",
        "owns": "own",
        "buys": "buy",
        "hosts": "host",
        "displays": "display",
        "decorates": "decorate",
        "dusts": "dust",
        "claims": "claim",
        "learns": "learn",
        "checks": "check",
        "starts": "start",
        "moves": "move",
        "passes": "pass",
        "shows": "show",
        "helps": "help",
        "asks": "ask",
        "tries": "try",
        "plays": "play",
        "works": "work",
        "sleeps": "sleep",
        "eats": "eat",
        "drinks": "drink",
        "walks": "walk",
        "found": "found",
        "picked": "picked",
        "displayed": "displayed",
        "decorated": "decorated",
        "dusted": "dusted",
        "cleaned": "cleaned",
        "vacuumed": "vacuumed",
    }
    if low in special:
        return special[low]
    if len(low) > 4 and low.endswith("ies"):
        return low[:-3] + "y"
    if low.endswith("es") and low not in ("goes", "does"):
        stem = low[:-2]
        if len(stem) >= 2:
            return stem
    if low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


def first_personize_if_leading_speaker_name(text: str, display_name: str) -> str:
    """If the line opens with the speaker's own name (or Name's), rewrite with I/my."""
    t = (text or "").strip()
    name = (display_name or "").strip()
    if not t or not name:
        return t
    pattern = re.compile(
        r"^" + re.escape(name) + r"(?:'s|\u2019s)?\s+",
        re.IGNORECASE,
    )
    m = pattern.match(t)
    if not m:
        return t
    matched = m.group(0)
    tail = t[m.end() :].lstrip()
    if re.search(r"['\u2019]s\s*$", matched.rstrip()):
        return f"My {tail}".strip() if tail else "Mine."
    parts = tail.split(None, 1)
    if not parts:
        return "I"
    verb, rest = parts[0], parts[1] if len(parts) > 1 else ""
    v1 = _verb_third_to_first_person(verb)
    return f"I {v1} {rest}".strip() if rest else f"I {v1}"


def first_personize_self_references(text: str, display_name: str) -> str:
    """Rewrite the current speaker's own name to first person in generated speech."""
    out = first_personize_if_leading_speaker_name(text, display_name)
    name = (display_name or "").strip()
    if not out or not name:
        return out

    # Possessive self-reference anywhere: "James's mail" -> "my mail".
    out = re.sub(
        r"\b" + re.escape(name) + r"(?:'s|\u2019s)\b",
        "my",
        out,
        flags=re.IGNORECASE,
    )
    changed = out != text

    # Common third-person clauses after a copula/preposition:
    # "where James sleeps" -> "where I sleep"; "when Amelia travels" -> "when I travel".
    verbs = (
        "calls|checks|claims|comes|does|drinks|eats|finds|gives|goes|has|hosts|"
        "keeps|knows|learns|likes|makes|moves|needs|owns|passes|plays|puts|"
        "reads|runs|says|sees|sets|shows|sits|sleeps|starts|takes|thinks|"
        "tries|uses|walks|wants|works|fills|found|picked|displays|displayed|"
        "decorates|decorated|dusts|dusted|cleans|cleaned|vacuumed|lounges|"
        "arranges|admires|is|are|was|were"
    )

    def _clause_repl(m: re.Match[str]) -> str:
        prefix = m.group(1)
        verb = m.group(2)
        return f"{prefix}I {_verb_third_to_first_person(verb)}"

    out = re.sub(
        r"\b(where|when|because|if|while|that|who)\s+"
        + re.escape(name)
        + r"\s+("
        + verbs
        + r")\b",
        _clause_repl,
        out,
        flags=re.IGNORECASE,
    )

    # Sentence-initial or post-punctuation subject mention:
    # "James usually keeps..." -> "I usually keep..."
    def _subject_repl(m: re.Match[str]) -> str:
        prefix = m.group(1)
        adv = m.group(2) or ""
        verb = m.group(3)
        adv_part = f"{adv} " if adv else ""
        return f"{prefix}I {adv_part}{_verb_third_to_first_person(verb)}"

    out = re.sub(
        r"(^|[.!?]\s+)"
        + re.escape(name)
        + r"\s+(?:(usually|generally|typically|often|always|now)\s+)?("
        + verbs
        + r")\b",
        _subject_repl,
        out,
        flags=re.IGNORECASE,
    )
    before_adv = out
    out = re.sub(
        r"(^|[.!?:]\s+)(?:(Now|These days|Usually|Generally|Typically|Often|Always)\s+)"
        + re.escape(name)
        + r"\s+("
        + verbs
        + r")\b",
        lambda m: f"{m.group(1)}{m.group(2)} I {_verb_third_to_first_person(m.group(3))}",
        out,
        flags=re.IGNORECASE,
    )
    changed = changed or out != before_adv

    before_mid = out
    out = re.sub(
        r"([:;]\s+)"
        + re.escape(name)
        + r"\s+(?:(usually|generally|typically|often|always|now)\s+)?("
        + verbs
        + r")\b",
        _subject_repl,
        out,
        flags=re.IGNORECASE,
    )
    changed = changed or out != before_mid
    if changed:
        out = re.sub(
            r"\bI\b([^.!?]{0,120})\b(?:himself|herself|themself)\b",
            lambda m: f"I{m.group(1)}myself",
            out,
            flags=re.IGNORECASE,
        )
    return out


def _drop_period_before_final_quote(s: str) -> str:
    """If s ends with .' or .\", drop the period so we can add one sentence-final dot after."""
    t = (s or "").rstrip()
    if len(t) >= 2 and t[-2] == "." and t[-1] in "'\"":
        return t[:-2] + t[-1]
    return t


def _strip_dynamic_discourse_leadin(text: str) -> str:
    """Remove common meta lead-ins from dynamic fact strings (metadata may embed them)."""
    t = (text or "").strip()
    low = t.lower()
    for prefix in (
        "actually, ",
        "actually ",
        "just a small correction—",
        "just a small correction - ",
        "small correction—",
        "small correction - ",
        "correction—",
        "correction - ",
    ):
        if low.startswith(prefix):
            t = t[len(prefix) :].lstrip()
            low = t.lower()
    return t


def template_dynamic_misstatement(speaker_name: str, incorrect_summary: str) -> str:
    """Wrong belief only; paired with a later dynamic_correction turn on the same event."""
    body = (incorrect_summary or "").strip()
    if body:
        body = first_personize_if_leading_speaker_name(body, speaker_name)
        return f"{speaker_name}: {body}"
    return f"{speaker_name}:"


def _paired_dynamic_correction_body(
    inc_spoken: str,
    cor_spoken: str,
    *,
    paired_event_id: Optional[str],
) -> str:
    """Deterministic variety for template fallback; LLM should still rephrase freely."""
    key = f"{paired_event_id or ''}|{inc_spoken}|{cor_spoken}"
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)
    patterns = (
        "I had that wrong — {inc}. {cor}.",
        "Let me fix that — {inc} isn't right; {cor}.",
        "Sorry, that was off — {inc}. {cor}.",
        "Not quite — {inc}. {cor}.",
        "Hang on — {inc} was a bad way to put it. {cor}.",
    )
    tpl = patterns[h % len(patterns)]
    try:
        body = tpl.format(inc=inc_spoken, cor=cor_spoken)
    except (KeyError, ValueError):
        body = f"I had that wrong — {inc_spoken}. {cor_spoken}."
    return body


def template_dynamic_correction(
    speaker_name: str,
    correct_summary: str,
    *,
    paired_incorrect_summary: Optional[str] = None,
    paired_event_id: Optional[str] = None,
) -> str:
    """After dynamic_misstatement, contrast wrong vs right when paired_incorrect_summary is set."""
    cor = _strip_dynamic_discourse_leadin(correct_summary or "")
    if not cor:
        return f"{speaker_name}:"
    inc_raw = (paired_incorrect_summary or "").strip()
    if inc_raw:
        inc_spoken = first_personize_if_leading_speaker_name(inc_raw, speaker_name).rstrip(
            "."
        )
        inc_spoken = _drop_period_before_final_quote(inc_spoken)
        cor_spoken = first_personize_if_leading_speaker_name(cor, speaker_name).rstrip(
            "."
        )
        cor_spoken = _drop_period_before_final_quote(cor_spoken)
        body = _paired_dynamic_correction_body(
            inc_spoken,
            cor_spoken,
            paired_event_id=paired_event_id,
        )
        return f"{speaker_name}: {body}"
    cor_solo = first_personize_if_leading_speaker_name(cor, speaker_name)
    return f"{speaker_name}: {cor_solo}"


def _dynamic_fact_ref_misbelief(d: Dict[str, Any]) -> Dict[str, Any]:
    """Grounding for the wrong-claim turn (does not consume dynamic:event dedup)."""
    return {
        "kind": "dynamic",
        "id": d.get("event_id"),
        "dynamic_utterance_role": "misbelief",
        "type": d.get("type"),
        "incorrect_summary": d.get("incorrect_summary"),
    }


def _dynamic_fact_ref_correction(
    d: Dict[str, Any], *, include_prior_incorrect: bool = False
) -> Dict[str, Any]:
    """Grounding for the correction turn (consumes dynamic:event_id dedup)."""
    out: Dict[str, Any] = {
        "kind": "dynamic",
        "id": d.get("event_id"),
        "dynamic_utterance_role": "correction",
        "type": d.get("type"),
        "correct_summary": d.get("correct_summary"),
    }
    if include_prior_incorrect and (d.get("incorrect_summary") or "").strip():
        out["prior_incorrect_summary"] = d.get("incorrect_summary")
    return out


def template_dynamic_update(speaker_name: str, new_summary: str) -> str:
    """No 'Actually,' lead-in — just the update."""
    body = _strip_dynamic_discourse_leadin(new_summary or "")
    if body:
        body = first_personize_if_leading_speaker_name(body, speaker_name)
        return f"{speaker_name}: {body}"
    return f"{speaker_name}:"


def _dynamic_structured_turn_count(d: Dict[str, Any]) -> int:
    """How many structured dialogue rows one dynamic candidate emits (for --max_dynamic_turns)."""
    dt = d.get("type")
    if dt != "correction_candidate":
        body = _strip_dynamic_discourse_leadin(str(d.get("new") or d.get("correct_summary") or ""))
        return 1 if body.strip() else 0
    inc = (d.get("incorrect_summary") or "").strip()
    cor = _strip_dynamic_discourse_leadin(d.get("correct_summary") or "")
    if inc and cor:
        return 2
    if cor or inc:
        return 1
    return 0


_HINT_DYN_CORR_STANDALONE = (
    "Neutral household fact only; do not sound like you are correcting something "
    "just said unless prior_dialogue clearly contained that mistake."
)
_HINT_DYN_CORR_AFTER_WRONG = (
    "Same speaker's prior line was deliberately wrong. 1–2 short sentences: naturally "
    "take that back (varied colloquial phrasing—do not reuse the same opener every time) "
    "and state the accurate fact so listeners know the NEW line is the truth. No labels "
    "like 'Correction:'; avoid bare 'Actually,' as a filler opener."
)
_HINT_DYN_UPDATE = (
    "State how things are now in simple words; do not assume listeners remember the old situation."
)


def normalize_observed_list_entries(
    ep_info: Dict[str, Any],
    *,
    require_valid: bool,
    include_phase1: bool,
    phase1_object_ids: Set[str],
) -> List[Dict[str, Any]]:
    """Rows from episode_info.observed_list, sorted by path order (first_waypoint, last_waypoint)."""
    out: List[Dict[str, Any]] = []
    for raw in ep_info.get("observed_list") or []:
        oid = raw.get("object_id")
        if not oid:
            continue
        oid = str(oid)
        if require_valid and not raw.get("valid_observation", True):
            continue
        if not include_phase1 and oid in phase1_object_ids:
            continue
        fw = raw.get("first_waypoint_idx")
        lw = raw.get("last_waypoint_idx")
        if fw is None or lw is None:
            continue
        label = (raw.get("label") or "").strip()
        row = {
            "object_id": oid,
            "label": label,
            "first_waypoint_idx": int(fw),
            "last_waypoint_idx": int(lw),
            "segment_idx": raw.get("segment_idx"),
            "room_id": raw.get("room_id"),
            "coverage_max": raw.get("coverage_max"),
            "coverage_mean": raw.get("coverage_mean"),
            "valid_observation": bool(raw.get("valid_observation", True)),
        }
        if raw.get("observed_path_pose_indices") is not None:
            row["observed_path_pose_indices"] = list(raw.get("observed_path_pose_indices") or [])
        if raw.get("observed_coverage_samples") is not None:
            row["observed_coverage_samples"] = raw.get("observed_coverage_samples")
        elif raw.get("coverage_along_interval") is not None:
            row["observed_coverage_samples"] = raw.get("coverage_along_interval")
        out.append(row)
    out.sort(
        key=lambda e: (e["first_waypoint_idx"], e["last_waypoint_idx"], e["object_id"])
    )
    return out


def ref_observed_list_anchor_minimal(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Grounding anchor without long visual label (speech uses one metadata fact only)."""
    return {
        "kind": "observed_list",
        "object_id": entry["object_id"],
        "segment_idx": entry.get("segment_idx"),
        "first_waypoint_idx": entry["first_waypoint_idx"],
        "last_waypoint_idx": entry["last_waypoint_idx"],
        "room_id": entry.get("room_id"),
    }


_OBSERVED_SOCIAL_PRIORITY = (
    "routine_use",
    "personal_association",
    "significance",
    "alias",
    "primary_user",
    "owner",
)


def pick_one_fact_ref_for_observed(
    obj: Dict[str, Any],
    rng: random.Random,
    used: Set[str],
    *,
    allow_perceptual_fallback: bool = True,
) -> Optional[Dict[str, Any]]:
    """Single social (prefer habit/significance), optionally falling back to perceptual."""
    social = list(obj.get("social_facts") or [])

    def _rank(t: Any) -> int:
        s = str(t or "")
        try:
            return _OBSERVED_SOCIAL_PRIORITY.index(s)
        except ValueError:
            return len(_OBSERVED_SOCIAL_PRIORITY)

    with_value = [sf for sf in social if str(sf.get("value") or "").strip()]
    if with_value:
        with_value.sort(key=lambda sf: _rank(sf.get("type")))
        best_r = _rank(with_value[0].get("type"))
        tier = [sf for sf in with_value if _rank(sf.get("type")) == best_r]
        rng.shuffle(tier)
        for sf in tier:
            ref = _social_fact_to_ref(sf)
            if _ref_available(ref, used):
                return ref

    if not allow_perceptual_fallback:
        return None

    perceptuals = [pf for pf in (obj.get("perceptual_facts") or []) if pf.get("perceptual_fact_id")]
    rng.shuffle(perceptuals)
    for pf in perceptuals:
        r = perceptual_fact_to_ref(pf, obj)
        if _ref_available(r, used):
            return r
    return None


def category_word_for_observed(
    objects_by_id: Dict[str, Dict[str, Any]], oid: str, mobj: Optional[Dict[str, Any]]
) -> str:
    if mobj:
        return object_category(objects_by_id, oid)
    if "_" in oid:
        return oid.split("_")[0]
    return "thing"


def observed_single_fact_desc_hint(
    single_ref: Optional[Dict[str, Any]],
    cat_word: str,
    anchor_obj: Optional[Dict[str, Any]] = None,
) -> str:
    if single_ref and single_ref.get("kind") == "social":
        v = str(single_ref.get("value") or "").strip()
        if v:
            scope = "general household pattern, not current action"
            return f"({scope}) {v}"[:220]
    if single_ref and single_ref.get("kind") == "perceptual":
        if single_ref.get("type") == "relation" and anchor_obj:
            rh = perceptual_relation_dialogue_hint(single_ref, anchor_obj)
            if rh:
                return rh[:500]
        eq = str(single_ref.get("evidence_quote") or "").strip()
        if eq:
            return eq[:220]
        if single_ref.get("type") == "attribute" and single_ref.get("value"):
            return str(single_ref.get("value"))[:220]
        if single_ref.get("type") == "relation":
            rel = single_ref.get("relation") or "near"
            ob = single_ref.get("object") or "something"
            return f"{rel} the {ob}"[:220]
    return f"noticed {cat_word}"


def waypoint_mid_observed(entry: Dict[str, Any], n_path: int) -> int:
    idxs = entry.get("observed_path_pose_indices")
    if isinstance(idxs, list) and idxs:
        valid = sorted(int(i) for i in idxs if 0 <= int(i) < n_path)
        if valid:
            return valid[len(valid) // 2]
    lo = max(0, int(entry["first_waypoint_idx"]))
    hi = max(lo, min(n_path - 1, int(entry["last_waypoint_idx"])))
    return (lo + hi) // 2


def _phrase_social_observed_user(cat_word: str, v: str, sf_type: Optional[str]) -> str:
    t = str(sf_type or "")
    if t == "routine_use":
        return f"That {cat_word} we passed — around here it's usually {v}."
    if t == "personal_association":
        return f"That {cat_word} — we generally tie it to {v}."
    if t == "significance":
        return f"That {cat_word} — it generally matters here because {v}."
    if t in ("owner", "primary_user"):
        return f"That {cat_word} — {v}"
    if t in ("alias", "shared_alias"):
        return f"That {cat_word} — we usually call it {v}."
    return f"That {cat_word} — typically in this home: {v}."


def _phrase_social_observed_robot_question(cat_word: str, v: str, sf_type: Optional[str]) -> str:
    """Robot lines must be questions only (no factual assertions)."""
    t = str(sf_type or "")
    if t == "routine_use":
        return f"Is that {cat_word} usually {v} in your home?"
    if t == "personal_association":
        return f"Would you say that {cat_word} is generally tied to {v} for you?"
    if t == "significance":
        return f"Does that {cat_word} generally matter here because {v}?"
    if t in ("owner", "primary_user"):
        return f"Should I treat that {cat_word} as: {v}?"
    if t in ("alias", "shared_alias"):
        return f"Do you usually call that {cat_word} “{v}”?"
    return f"Is it typical here that this {cat_word} is {v}?"


def template_observed_user_comment(
    cat_word: str,
    single_ref: Optional[Dict[str, Any]],
    anchor_obj: Optional[Dict[str, Any]] = None,
) -> str:
    """One metadata fact only — not the full observed_list visual description."""
    if single_ref and single_ref.get("kind") == "social":
        v = str(single_ref.get("value") or "").strip()
        if v:
            return _phrase_social_observed_user(cat_word, v, single_ref.get("type"))
    if single_ref and single_ref.get("kind") == "perceptual":
        if single_ref.get("type") == "attribute" and single_ref.get("value"):
            return f"That {cat_word} we glimpsed — it's the {single_ref['value']} one."
        if single_ref.get("type") == "relation":
            rel = single_ref.get("relation") or "near"
            ob = single_ref.get("object") or "something"
            if anchor_obj:
                desc = (anchor_obj.get("desc") or "").strip()
                short = desc[:85] + ("…" if len(desc) > 85 else "") if desc else ""
                if short:
                    return (
                        f"That {cat_word} — the one like: {short} — is {rel} the {ob}."
                    )
            return f"That {cat_word} back there — it's {rel} the {ob}."
        eq = str(single_ref.get("evidence_quote") or "").strip()
        if eq:
            if len(eq) > 100:
                eq = eq[:100] + "…"
            return f"I only caught a quick look — {eq}"
    return f"Something along here stood out — that {cat_word}."


def template_observed_robot_comment(
    cat_word: str,
    single_ref: Optional[Dict[str, Any]],
    anchor_obj: Optional[Dict[str, Any]] = None,
) -> str:
    if single_ref and single_ref.get("kind") == "social":
        v = str(single_ref.get("value") or "").strip()
        if v:
            return _phrase_social_observed_robot_question(cat_word, v, single_ref.get("type"))
    if single_ref and single_ref.get("kind") == "perceptual":
        if single_ref.get("type") == "attribute" and single_ref.get("value"):
            return f"Should I expect the {cat_word} to look like the {single_ref['value']} one?"
        if single_ref.get("type") == "relation":
            rel = single_ref.get("relation") or "near"
            ob = single_ref.get("object") or "something"
            if anchor_obj:
                desc = (anchor_obj.get("desc") or "").strip()
                short = desc[:75] + ("…" if len(desc) > 75 else "") if desc else ""
                if short:
                    return (
                        f"For the {cat_word} described like \"{short}\", should I treat it as {rel} the {ob}?"
                    )
            return f"Should I look for the {cat_word} {rel} the {ob}?"
        eq = str(single_ref.get("evidence_quote") or "").strip()
        if eq:
            if len(eq) > 80:
                eq = eq[:80] + "…"
            return f"Does what you see match this cue: {eq}?"
    return f"Can you confirm there's a clear view of the {cat_word} here?"


def _llm_max_tokens_for_turn(turn_kind: Optional[str]) -> int:
    if turn_kind in (
        TURN_EPISODIC_RELATIVE,
        TURN_EPISODIC_ANCHOR,
        TURN_EPISODIC_ORDER,
        TURN_EPISODIC_FREQ,
        TURN_USER_RECALL,
        TURN_POST_ARRIVAL,
        TURN_USER_PERCEPTUAL,
    ):
        return 200
    if turn_kind == TURN_OBSERVED_ALONG_PATH:
        return 140
    if turn_kind in (TURN_ROBOT_GOAL_CLARIFY,):
        return 100
    if turn_kind in (TURN_USER_GOAL_CLARIFY,):
        return 120
    if turn_kind in (
        TURN_USER_ROBOT_ACK_REPLY,
        TURN_USER_ROBOT_ARRIVAL_REPLY,
        TURN_USER_OBSERVED_ROBOT_REPLY,
    ):
        return 90
    if turn_kind in (
        TURN_NAV_INSTRUCT,
        TURN_ROBOT_INFO,
        TURN_DYNAMIC_CORRECTION,
        TURN_DYNAMIC_UPDATE,
        TURN_DYNAMIC_MISSTATEMENT,
    ):
        return 160
    if turn_kind in (TURN_ROBOT_CONFIRM, TURN_USER_CONFIRM, TURN_ROBOT_ACK, TURN_ROBOT_ARRIVAL):
        return 100
    return 140


def _build_prior_dialogue_for_llm(
    completed_rows: List[Dict[str, Any]], max_turns: int
) -> List[Dict[str, str]]:
    """Recent prior lines (speaker + text) for conversational continuity."""
    if max_turns <= 0 or not completed_rows:
        return []
    out: List[Dict[str, str]] = []
    for r in completed_rows[-max_turns:]:
        tx = (r.get("text") or "").strip()
        if not tx:
            continue
        out.append({"speaker": str(r.get("speaker") or "?"), "text": tx})
    return out


def llm_surface_utterance(
    *,
    turn: Dict[str, Any],
    persona_line: str,
    api_key: str,
    model: str,
    person_context: Optional[Dict[str, Any]] = None,
    prior_dialogue: Optional[List[Dict[str, str]]] = None,
    usage_totals: Optional[OpenAIChatUsageTotals] = None,
    surface_validation_feedback: Optional[List[Dict[str, str]]] = None,
) -> Optional[str]:
    """Single utterance from structured turn + fact_refs; grounded only.

    prior_dialogue: ordered list of {speaker, text} for immediately preceding lines
    (same episode), so the model can align tone, anaphora, and flow.

    surface_validation_feedback: when regenerating after validation, automated findings
    for this line (code, message, reason) plus spoken_line_before_repair in the JSON user payload.
    """
    try:
        from openai import OpenAI
    except ImportError:
        _llm_warn_import()
        return None
    client = OpenAI(api_key=api_key)
    tk = turn.get("turn_kind")
    system = """You write dialogue for a home robot navigation episode.
Rules:
- The JSON "fact_refs" has at most one substantive grounded entry (kind social, perceptual, episodic, or dynamic). A lone phase1_goal_anchor or observed_list row may appear as the only ref when there is no social/perceptual/episodic/dynamic row; do not invent a second unrelated fact on that line.
- Use ONLY facts in the JSON "fact_refs" plus explicit structural fields such as turn_kind, temporal_note, commanded_object_ids, content_object_ids, content_object_refs, and answers_robot_question. "template_hint" and "desc_hint" are not provided to the model in this pipeline. Do not invent objects, rooms, or events.
- If JSON includes "prior_dialogue" (ordered {speaker, text} lines): treat it as the conversation so far. Continue naturally—appropriate tone, pronouns, and flow; you may briefly echo or refer to what was just said when it helps coherence. Do not contradict prior lines unless this turn is dynamic_correction or dynamic_update (replacing or updating belief). dynamic_misstatement may state a mistaken belief on purpose—do not sneak in the correct answer. Do not copy a prior line verbatim. prior_dialogue is for discourse context only: any NEW substantive claim in YOUR line must still be supported by this turn's fact_refs (do not import extra facts just because they appeared earlier unless they are repeated there).
- Rephrase freely into natural, idiomatic, human-like speech. All substantive claims must trace to fact_refs only.
- Social facts (fact_refs entries with kind "social"): they describe standing household knowledge—typical use (routine_use), roles (owner/primary_user), nicknames (alias), general significance—not live activity. Follow any "utterance_framing" field. Use hedging ("usually", "generally", "typically", "in this household") for routine_use and similar; never imply someone is doing that action right now unless the value text itself is explicitly present-tense about this moment.
- Match the speaker: robot = brief; human = natural household speech.
- When the human describes their own habits, actions, belongings, aliases, or identity (the same person as JSON speaker / their display name, or fact_refs person_id/speaker_id equals speaker_person_id), use I, me, my, mine — never their own name in third person (e.g. not "James usually keeps…" when the speaker is James; say "I usually keep…").
- Human lines: up to 2 short sentences when turn_kind is episodic_* , user_recall_info, post_arrival_comment, user_perceptual_detail, observed_along_path, or user_goal_disambiguation_answer; otherwise 1–2 short sentences.
- When turn_kind is user_robot_arrival_reply: output one short natural confirmation that the robot is at the right place. Do not name, describe, or paraphrase the object. Vary generic wording, e.g. "Yes, this is right.", "Looks right to me.", "You're in the right place.", "This is the spot."
- When turn_kind is user_robot_ack_reply or user_observed_robot_reply: output exactly one short sentence that directly answers the robot question (affirm / confirm / correct as appropriate). Do not ask a new question. Use fact_refs only if they help the answer stay grounded.
- Robot lines: one short sentence unless confirming (then one or two short clauses).
- When turn_kind is robot_ack: output one short generic question asking whether to proceed. Do not restate, nickname, summarize, or paraphrase the target/facts. Vary generic wording.
- When turn_kind is robot_arrival: output a generic question only. Do not restate, nickname, summarize, or paraphrase the target/facts.
- When turn_kind is observed_along_path: fact_refs hold at most one substantive fact (social or perceptual) plus a minimal observed_list anchor (object_id / segment / waypoints only — no long visual label). Ground the line in that single substantive fact; do not recite a full description or merge multiple unrelated facts. One or two short sentences.
- In the default fact policy, observed_along_path, user_recall_info, post_arrival_comment, and non-phase1 robot_info carry social facts only. Do not add visual attributes, spatial relations, order, first-seen timing, or repeated-sighting claims to those turns.
- When turn_kind is nav_instruct: give a direct navigation command (imperative). Use content_object_refs.short_referent or a perceptual fact_ref as the destination phrase (e.g. \"Head to the bathroom cabinet.\" / \"Go to the white fridge.\"). Do NOT say vague phrases like "the target"; do NOT phrase as a polite request or favor to the robot (avoid \"Could you\", \"would you mind\", \"please\" as begging); do NOT ask the robot a question—state where to go. One sentence.
- For nav_instruct, prefer perceptual target descriptors when fact_refs provide them. Do not turn social facts such as routines, ownership, favorite activities, or nicknames into the main physical destination phrase.
- When turn_kind is post_arrival_comment, user_recall_info, robot_confirm_target, user_goal_disambiguation_answer: at most one substantive fact_ref (plus optional anchors like phase1_goal_anchor). Do not stack multiple unrelated facts in one line.
- When turn_kind is user_recall_info with temporal_note "supplemental_goal_social_aside": phrase it as a brief background note about the current destination. With "supplemental_social_aside_visible", ground it as something visible nearby. With "supplemental_social_aside_not_visible" or "recall_may_desync_from_visible", make it a short callback to something recently seen; avoid sounding like a random topic change.
- When turn_kind is robot_goal_disambiguation_question: ask one short question only; do not state the answer (the user turn supplies the grounded fact).
- When turn_kind is dynamic_misstatement: voice ONLY the mistaken belief from fact_refs (incorrect_summary) as natural household speech. Do not mention or hint at the correct answer; that comes in a later line.
- When turn_kind is dynamic_correction: if JSON "temporal_note" is "dynamic_correction_after_misbelief", your prior line (same speaker) was deliberately wrong. Write 1–2 short sentences in natural, idiomatic speech: clearly retract or qualify that mistaken idea, then state the accurate fact from fact_refs (use correct_summary and prior_incorrect_summary). Listeners must understand the NEW wording is the truth. Vary phrasing—do not reuse the same stock opener every time. Avoid sterile labels ("Correction:", "FYI") and bare discourse-marker "Actually," at the start. Otherwise (standalone correction): state only the accurate belief in plain household speech; do not imply you misspoke unless prior_dialogue shows a mistake.
- When turn_kind is dynamic_update: say the update in plain household speech only; no "actually" / "FYI" meta lead-ins — start with substantive content per fact_refs.
- Use turn_kind and temporal_note for discourse framing (e.g. neutral fact vs. fixing a scripted mistake).
- If "person_id_to_display_name" / "household_members" are present: use them to interpret person_id and speaker_id inside fact_refs (who owns a routine, who is primary user, etc.). The spoken line must use natural display names for people, not raw person_id tokens.
- Perceptual fact_refs with type "relation": follow "relation_roles" and "subject_desc_excerpt". The focal object is the one matching subject_desc_excerpt (the object row that owns this fact). The JSON field "object" is the other entity in the spatial relation (landmark phrase). Never swap focal object and landmark; do not speak as if the landmark were the navigation target.
- If JSON "speaker" is "robot": output exactly one question that ends with ?. Do not state observations, confirmations, or metadata as declarative facts—only ask (e.g. seek confirmation or clarification).
- No raw object_id strings. No markdown.
- Never say internal navigation goal ids (e.g. phase1_0, phase1_3) aloud; use ordinals ("our second stop"), the goal object's category, or a short plain description instead.
- Navigation timing (phase 1): use temporal_note, waypoint_start/waypoint_end, commanded_object_ids, and fact_refs—first goal is commanded at the start of the path; each later goal is commanded only after reaching the previous goal. Keep wording consistent: do not imply the robot should head to the next stop before the current stop is reached. When turn_kind is robot_arrival, the robot is at the commanded destination asking if this is the right place; keep it a question, not a statement of success.
- When JSON includes "surface_validation_feedback": this line is being regenerated because automated checks flagged problems with the previous wording (see code, message, reason). Address those findings with minimal change while still obeying all rules above—especially fact_refs as the factual source; do not invent new entities to “fix” a complaint.
- When "spoken_line_before_repair" is present: it is the prior attempt (for context only). Your output replaces it; do not quote it meta-style (“as I said…”).
Output only the spoken line (no "Name:" speaker prefix)."""
    payload: Dict[str, Any] = {
        "speaker": turn.get("speaker"),
        "speaker_person_id": turn.get("speaker_person_id"),
        "turn_kind": tk,
        "fact_refs": turn.get("fact_refs", []),
        "visible_object_ids": turn.get("visible_object_ids", []),
        "commanded_object_ids": turn.get("commanded_object_ids", []),
        "content_object_ids": turn.get("content_object_ids", []),
        "content_object_refs": turn.get("content_object_refs", []),
        "temporal_note": turn.get("temporal_note"),
        "persona": persona_line,
    }
    if person_context:
        payload["person_id_to_display_name"] = person_context.get("person_id_to_display_name", {})
        payload["household_members"] = person_context.get("household_members", [])
    arq = turn.get("answers_robot_question")
    if arq:
        payload["answers_robot_question"] = arq
    if prior_dialogue:
        payload["prior_dialogue"] = prior_dialogue
    if surface_validation_feedback:
        payload["surface_validation_feedback"] = surface_validation_feedback
        payload["spoken_line_before_repair"] = str(turn.get("text") or "")[:1500]
    user = json.dumps(payload, ensure_ascii=False)
    try:
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        _chat_completion_set_max_output(
            kwargs, model, _llm_max_tokens_for_turn(str(tk) if tk else None)
        )
        kwargs["temperature"] = 0.35
        if (
            tk == TURN_DYNAMIC_CORRECTION
            and turn.get("temporal_note") == "dynamic_correction_after_misbelief"
        ):
            kwargs["temperature"] = 0.55
        resp = client.chat.completions.create(**kwargs)
        if usage_totals is not None:
            usage_totals.add_from_chat_response(resp)
        text = (resp.choices[0].message.content or "").strip()
        return text or None
    except Exception as e:
        _llm_warn_api(e)
        return None


def _compact_turn_for_whole_llm(
    t: Dict[str, Any], idx: int, member_style: Dict[str, str]
) -> Dict[str, Any]:
    """One structured turn as JSON for batch LLM (minimal but grounding-complete)."""
    pid = t.get("speaker_person_id")
    item: Dict[str, Any] = {
        "i": idx,
        "speaker": t.get("speaker"),
        "turn_kind": t.get("turn_kind"),
        "fact_refs": t.get("fact_refs") or [],
        "commanded_object_ids": list(t.get("commanded_object_ids") or [])[:8],
        "content_object_ids": list(t.get("content_object_ids") or [])[:8],
        "content_object_refs": list(t.get("content_object_refs") or [])[:8],
    }
    if pid and str(pid) in member_style:
        item["speech_style_hint"] = member_style[str(pid)]
    if t.get("answers_robot_question"):
        item["answers_robot_question"] = t["answers_robot_question"]
    if t.get("temporal_note"):
        item["temporal_note"] = t["temporal_note"]
    tk = t.get("turn_kind")
    return item


def _parse_whole_dialogue_response(text: str, n: int) -> Optional[List[str]]:
    """Expect JSON {"lines": ["...", ...]} with len(lines)==n."""
    raw = (text or "").strip()
    if not raw:
        return None
    data = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        s, e = raw.find("{"), raw.rfind("}")
        if 0 <= s < e:
            try:
                data = json.loads(raw[s : e + 1])
            except json.JSONDecodeError:
                return None
    if not isinstance(data, dict):
        return None
    lines = data.get("lines")
    if not isinstance(lines, list) or len(lines) != n:
        return None
    out: List[str] = []
    for x in lines:
        if not isinstance(x, str):
            return None
        out.append(x.strip())
    return out


def _whole_dialogue_batch_failure_message(
    resp: Any, raw_text: str, n: int, parsed: Optional[List[str]]
) -> str:
    """Human-readable reason for stderr when whole-dialogue batch fails."""
    if parsed is not None:
        return ""
    fr: Any = None
    try:
        fr = resp.choices[0].finish_reason
    except (IndexError, AttributeError):
        pass
    parts: List[str] = []
    if fr == "length":
        parts.append("model output was truncated (finish_reason=length); raise max_tokens or shorten episode")
    elif fr is not None:
        parts.append(f"finish_reason={fr}")
    if not (raw_text or "").strip():
        parts.append("empty_message_content")
    else:
        parts.append(f"content_chars={len(raw_text)}")
    s, e = (raw_text or "").find("{"), (raw_text or "").rfind("}")
    data = None
    if 0 <= s < e:
        try:
            data = json.loads(raw_text[s : e + 1])
        except json.JSONDecodeError:
            parts.append("json_parse_error")
    if isinstance(data, dict):
        lines = data.get("lines")
        if isinstance(lines, list):
            parts.append(f"got_lines_len={len(lines)}_need_{n}")
        else:
            parts.append("missing_or_invalid_lines_key")
    elif data is None and (raw_text or "").strip():
        parts.append("could_not_extract_json_object")
    return "; ".join(parts) if parts else "unknown"


WHOLE_DIALOGUE_LLM_SYSTEM = """You write the FULL multi-speaker dialogue for one home robot navigation episode in a single pass.

The user message is JSON with:
- "turns": ordered array; each item has i (index), speaker, turn_kind, fact_refs, structural object id lists, content_object_refs, optional temporal_note, optional speech_style_hint, optional answers_robot_question, optional fixed_surface.
- Optionally person_id_to_display_name and household_members for resolving people.

Each turn has at most one substantive grounded fact_ref (kind social, perceptual, episodic, or dynamic). If fact_refs has a single row with kind phase1_goal_anchor or observed_list only, treat that as the sole grounding for that turn.

For each index k, lines[k] must use ONLY that turn's fact_refs for NEW substantive claims. Earlier turns are for global coherence (tone, pronouns, natural callbacks)—do not contradict them unless this turn's facts are a dynamic_correction or dynamic_update. dynamic_misstatement turns intentionally state a wrong belief; the next dynamic_correction supplies the accurate one. Do not copy earlier lines verbatim.

Rules (every line):
- If a turn has fixed_surface, output that exact string for that turn.
- No invented objects, rooms, or events. Rephrase from fact_refs and structural turn fields into natural speech.
- Social fact_refs: standing household knowledge; hedge ("usually", "typically"); not live action unless the quote is present-tense about now.
- speaker is "robot": exactly one short question ending with ?; do not assert grounded facts as declarative statements.
- robot_ack must be one short generic question asking whether to proceed. Do not restate, nickname, summarize, or paraphrase the target/facts. Vary generic wording.
- robot_arrival must be a generic arrival-check question only. Do not restate, nickname, summarize, or paraphrase the target/facts. Vary generic wording.
- user_robot_arrival_reply: one short natural confirmation that the robot is at the right place. Do not name, describe, or paraphrase the object. Vary generic wording, e.g. "Yes, this is right.", "Looks right to me.", "You're in the right place.", "This is the spot."
- user_robot_ack_reply and user_observed_robot_reply: one short sentence answering answers_robot_question.
- robot_goal_disambiguation_question: one question only; do not give the answer.
- observed_along_path: at most one substantive fact from fact_refs. Under the default fact policy this is social/household knowledge only; do not add visual attributes, spatial relations, order, first-seen timing, or repeated-sighting claims.
- user_recall_info with temporal_note "supplemental_goal_social_aside": brief background about the current destination. With "supplemental_social_aside_visible", phrase it as a nearby visible-object aside. With "supplemental_social_aside_not_visible" or "recall_may_desync_from_visible", make it a callback to something recently seen, not a random topic jump.
- dynamic_misstatement: only the wrong claim; never the fix in the same line.
- dynamic_correction: if temporal_note is "dynamic_correction_after_misbelief", same speaker's previous line was wrong on purpose—one or two natural sentences that take it back and state the accurate fact (fact_refs: prior_incorrect_summary + correct_summary); vary wording, no stock "Correction:" openers. Otherwise only the accurate claim; no filler meta lead-ins.
- dynamic_update: plain household speech for the new info; no meta filler lead-ins.
- Use turn_kind and temporal_note for discourse framing (e.g. neutral wording when no prior mistake is in play).
- Perceptual type relation: follow relation_roles and subject_desc_excerpt; never swap focal object and landmark.
- Use display names from person_id_to_display_name / household_members, not raw person_id strings.
- Human lines: when the speaker describes their own habits, actions, belongings, aliases, or identity, use I/me/my — not their own display name in third person (e.g. not "James usually keeps…" for speaker James; say "I usually keep…"). This applies when fact_refs person_id/speaker_id equals speaker_person_id.
- Never output internal goal ids like phase1_0 / phase1_3; use "first/second stop", category, or a short description.
- Phase-1 navigation flow encoded in turns: the first nav_instruct is at the route start; later nav_instruct turns occur at the same waypoint as the prior goal’s arrival—after the robot asks if this is the right place and the human confirms, not before. Do not reverse that order in the transcript.
- turn_kind nav_instruct (human): imperative destination command only (e.g. \"Head to the bathroom cabinet.\", \"Go to the white fridge.\"). Use content_object_refs.short_referent or a perceptual fact_ref; never say vague phrases like "the target". Not a polite \"Could you please\" request to the robot.
- For nav_instruct, use perceptual target descriptors when present. Do not turn social facts such as routines, ownership, favorite activities, or nicknames into the main physical destination phrase.
- No raw object_id tokens. No markdown.

Output ONLY valid JSON: {"lines":["...","...",...]}. The array length MUST exactly equal len(turns), same order (lines[k] for turns[k] where turns[k].i == k). Each string is spoken words only—no "Name:" speaker prefix."""


def _llm_surface_whole_dialogue_once(
    client: Any,
    turns_chunk: List[Dict[str, Any]],
    *,
    model: str,
    member_style: Dict[str, str],
    person_context: Optional[Dict[str, Any]],
    usage_totals: Optional[OpenAIChatUsageTotals],
) -> Tuple[Optional[List[str]], Optional[str], Optional[str]]:
    """Single whole-dialogue call for one chunk.

    Returns: (parsed_lines_or_none, parse_detail_or_none, api_error_or_none)
    """
    n = len(turns_chunk)
    user_obj: Dict[str, Any] = {
        "turns": [_compact_turn_for_whole_llm(t, i, member_style) for i, t in enumerate(turns_chunk)],
    }
    if person_context:
        user_obj["person_id_to_display_name"] = person_context.get("person_id_to_display_name", {})
        user_obj["household_members"] = person_context.get("household_members", [])
    user_msg = json.dumps(user_obj, ensure_ascii=False)
    # Long episodes need a generous completion budget or JSON truncates mid-stream and parsing fails.
    est_out = max(4096, 96 * n + 800)
    max_out = min(16384, est_out)
    try:
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": WHOLE_DIALOGUE_LLM_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.38,
        }
        _chat_completion_set_max_output(kwargs, model, max_out)
        resp = client.chat.completions.create(**kwargs)
        if usage_totals is not None:
            usage_totals.add_from_chat_response(resp)
        text = (resp.choices[0].message.content or "").strip()
        parsed = _parse_whole_dialogue_response(text, n)
        if parsed is None:
            detail = _whole_dialogue_batch_failure_message(resp, text, n, parsed)
            return None, detail, None
        return parsed, None, None
    except Exception as e:
        _llm_warn_api(e)
        err = str(e).strip().replace("\n", " ")
        if len(err) > 400:
            err = err[:400] + "…"
        return None, None, f"{type(e).__name__}: {err}"


def _llm_surface_whole_dialogue_try_tiled_chunks(
    client: Any,
    structured: List[Dict[str, Any]],
    *,
    model: str,
    ms: Dict[str, str],
    person_context: Optional[Dict[str, Any]],
    usage_totals: Optional[OpenAIChatUsageTotals],
    chunk_sizes: List[int],
) -> Tuple[Optional[List[str]], Optional[str]]:
    """Try fixed tiling chunk sizes; return (lines, last_parse_detail_on_failure)."""
    n = len(structured)
    last_detail: Optional[str] = None
    for chunk_size in chunk_sizes:
        if chunk_size < 1 or chunk_size > n:
            continue
        lines_all: List[str] = []
        ok = True
        for start in range(0, n, chunk_size):
            sub = structured[start : start + chunk_size]
            sub_parsed, sub_detail, sub_err = _llm_surface_whole_dialogue_once(
                client,
                sub,
                model=model,
                member_style=ms,
                person_context=person_context,
                usage_totals=usage_totals,
            )
            if sub_detail:
                last_detail = sub_detail
            if sub_parsed is None:
                ok = False
                break
            lines_all.extend(sub_parsed)
        if ok and len(lines_all) == n:
            return lines_all, None
    return None, last_detail


def llm_surface_whole_dialogue(
    structured: List[Dict[str, Any]],
    *,
    api_key: str,
    model: str,
    person_context: Optional[Dict[str, Any]] = None,
    member_style: Optional[Dict[str, str]] = None,
    usage_totals: Optional[OpenAIChatUsageTotals] = None,
) -> Optional[List[str]]:
    """Whole-dialogue generation with chunked retry before per-turn fallback."""
    if not structured:
        return []
    try:
        from openai import OpenAI
    except ImportError:
        _llm_warn_import()
        return None
    n = len(structured)
    ms = member_style or {}
    client = OpenAI(api_key=api_key)
    is_g5 = str(model or "").startswith("gpt-5")
    # Long gpt-5 JSON batches often end finish_reason=stop with a short lines[]; skip one huge call.
    g5_direct_cap = 28

    detail: Optional[str] = None
    if not is_g5 or n <= g5_direct_cap:
        parsed, detail, api_err = _llm_surface_whole_dialogue_once(
            client,
            structured,
            model=model,
            member_style=ms,
            person_context=person_context,
            usage_totals=usage_totals,
        )
        if parsed is not None:
            return parsed
        if api_err is not None:
            print(
                f"Warning: --llm_whole_dialogue API error (n_turns={n}): {api_err}; "
                "falling back to per-turn LLM.",
                file=sys.stderr,
            )
            return None

    # Tiled chunks: smaller steps first for gpt-5 (fewer stop-short JSON failures).
    if is_g5:
        chunk_sizes = [16, 20, 24, 28, 32, 36, 40, 48, 56, 64]
    else:
        chunk_sizes = [min(64, max(24, n // 2)), 32, 24, 20, 16, 12, 10, 8]
    tiled, tiled_detail = _llm_surface_whole_dialogue_try_tiled_chunks(
        client,
        structured,
        model=model,
        ms=ms,
        person_context=person_context,
        usage_totals=usage_totals,
        chunk_sizes=chunk_sizes,
    )
    if tiled is not None:
        tag = "gpt-5 tiled sizes" if is_g5 else "tiled sizes"
        print(
            f"[llm_whole_dialogue] recovered via chunking: n_turns={n} ({tag})",
            file=sys.stderr,
        )
        return tiled

    # Last resort: halve largest chunk size from first tiling attempt.
    chunk_size = min(64, max(24, n // 2)) if not is_g5 else 32
    while chunk_size > 1:
        lines_all: List[str] = []
        chunk_ok = True
        for start in range(0, n, chunk_size):
            sub = structured[start : start + chunk_size]
            sub_parsed, sub_detail, sub_err = _llm_surface_whole_dialogue_once(
                client,
                sub,
                model=model,
                member_style=ms,
                person_context=person_context,
                usage_totals=usage_totals,
            )
            if sub_detail:
                detail = sub_detail
            if sub_parsed is None:
                chunk_ok = False
                break
            lines_all.extend(sub_parsed)
        if chunk_ok and len(lines_all) == n:
            print(
                f"[llm_whole_dialogue] recovered via chunking: n_turns={n}, chunk_size={chunk_size}",
                file=sys.stderr,
            )
            return lines_all
        if chunk_size <= 8:
            break
        chunk_size = max(8, chunk_size // 2)

    fail_detail = detail or tiled_detail or "unknown"
    print(
        f"Warning: --llm_whole_dialogue batch failed ({fail_detail}); "
        f"n_turns={n}; falling back to per-turn LLM.",
        file=sys.stderr,
    )
    return None


def _append_turn(
    turns: List[Dict[str, Any]],
    *,
    speaker: str,
    speaker_person_id: Optional[str],
    turn_kind: str,
    goal_id: Optional[str],
    wp: int,
    vis: List[str],
    commanded: List[str],
    content_oids: List[str],
    mentioned: Set[str],
    fact_refs: List[Dict[str, Any]],
    template_text: str,
    temporal_note: Optional[str] = None,
    content_desc_hint: Optional[str] = None,
    additional_fields: Optional[Dict[str, Any]] = None,
    first_visible_by_oid: Optional[Dict[str, int]] = None,
) -> None:
    _ = template_text  # Call sites still pass drafts; rows store empty template_text (hints only).
    wp = int(wp)
    hint_out: Optional[str] = content_desc_hint
    not_yet: List[str] = []
    if first_visible_by_oid:
        hint_out, not_yet = _merge_content_desc_with_future_visibility(
            content_desc_hint, wp, content_oids, fact_refs, first_visible_by_oid
        )
        if not hint_out:
            hint_out = None
    row: Dict[str, Any] = {
        "speaker": speaker,
        "speaker_person_id": speaker_person_id,
        "turn_kind": turn_kind,
        "goal_id": goal_id,
        "waypoint_start": wp,
        "waypoint_end": wp,
        "visible_object_ids": vis,
        "commanded_object_ids": commanded,
        "content_object_ids": content_oids,
        "mentioned_object_ids": sorted(mentioned | set(content_oids)),
        "fact_refs": fact_refs,
        # Stored turns omit template_text. content_desc_hint is retained for debug/export only;
        # LLM surface generation and grounding audit use fact_refs + structural fields.
        "template_text": "",
        "temporal_note": temporal_note,
        "content_desc_hint": hint_out,
    }
    if not_yet:
        row["objects_not_yet_visible_at_waypoint"] = not_yet
    if additional_fields:
        row.update(additional_fields)
    turns.append(row)


def _sort_turns_by_path_waypoint(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order turns by path waypoint; preserve generation order within the same waypoint.

    Generation order already interleaves phase-1 goals correctly when the next nav_instruct
    shares a waypoint with the previous goal’s arrival: arrival Q&A is emitted before the
    next goal’s nav bundle. Sorting by (waypoint, original_index) keeps that invariant; a
    nav-bundle tier would incorrectly place the next nav before the previous arrival.
    """
    indexed = list(enumerate(turns))

    def _sort_key(it: Tuple[int, Dict[str, Any]]) -> Tuple[int, int]:
        orig_i, row = it
        ws = int(row.get("waypoint_start", 0))
        return (ws, orig_i)

    indexed.sort(key=_sort_key)
    return [row for _, row in indexed]


def _refresh_mentioned_object_ids(turns: List[Dict[str, Any]]) -> None:
    """Recompute cumulative mentioned ids after reordering turns."""
    acc: Set[str] = set()
    for t in turns:
        acc |= set(t.get("content_object_ids") or [])
        t["mentioned_object_ids"] = sorted(acc)


def _limit_asides_between_nav_and_arrival(
    turns: List[Dict[str, Any]],
    rng: random.Random,
    min_asides_per_leg: int,
    max_asides_per_leg: int,
) -> List[Dict[str, Any]]:
    """Keep each navigation leg focused using a sampled aside budget per leg."""
    if max_asides_per_leg < 0:
        return turns
    min_asides_per_leg = max(0, min(int(min_asides_per_leg), int(max_asides_per_leg)))
    max_asides_per_leg = max(0, int(max_asides_per_leg))

    def _sample_budget() -> int:
        if min_asides_per_leg >= max_asides_per_leg:
            return max_asides_per_leg
        choices = list(range(min_asides_per_leg, max_asides_per_leg + 1))
        weights: List[float] = []
        for k in choices:
            if k <= 2:
                weights.append(3.0)
            elif k <= 4:
                weights.append(2.2)
            elif k <= 6:
                weights.append(1.4)
            else:
                weights.append(0.9)
        return int(rng.choices(choices, weights=weights, k=1)[0])

    out: List[Dict[str, Any]] = []
    i = 0
    active_goal: Optional[str] = None
    aside_count = 0
    aside_budget = max_asides_per_leg
    n = len(turns)
    essential = {
        TURN_NAV_INSTRUCT,
        TURN_ROBOT_ACK,
        TURN_USER_ROBOT_ACK_REPLY,
        TURN_ROBOT_CONFIRM,
        TURN_USER_CONFIRM,
        TURN_ROBOT_GOAL_CLARIFY,
        TURN_USER_GOAL_CLARIFY,
        TURN_ROBOT_ARRIVAL,
        TURN_USER_ROBOT_ARRIVAL_REPLY,
    }

    while i < n:
        t = turns[i]
        tk = str(t.get("turn_kind") or "")
        gid = str(t.get("goal_id") or "")

        if tk == TURN_NAV_INSTRUCT:
            active_goal = gid or None
            aside_count = 0
            aside_budget = _sample_budget()
            out.append(t)
            i += 1
            continue

        if tk == TURN_ROBOT_ARRIVAL and active_goal and gid == active_goal:
            out.append(t)
            i += 1
            continue

        if tk == TURN_USER_ROBOT_ARRIVAL_REPLY:
            out.append(t)
            if active_goal and gid == active_goal:
                active_goal = None
                aside_count = 0
            i += 1
            continue

        if tk in essential:
            out.append(t)
            i += 1
            continue

        # Atomic aside bundles that should not be split.
        bundle = [t]
        if (
            tk == TURN_DYNAMIC_MISSTATEMENT
            and i + 1 < n
            and str(turns[i + 1].get("turn_kind") or "") == TURN_DYNAMIC_CORRECTION
        ):
            bundle.append(turns[i + 1])
        elif (
            tk == TURN_OBSERVED_ALONG_PATH
            and t.get("speaker") == "robot"
            and i + 1 < n
            and str(turns[i + 1].get("turn_kind") or "") == TURN_USER_OBSERVED_ROBOT_REPLY
        ):
            bundle.append(turns[i + 1])

        if active_goal:
            cost = len(bundle)
            if aside_count + cost > aside_budget:
                i += len(bundle)
                continue
            aside_count += cost

        out.extend(bundle)
        i += len(bundle)
    return out


def _recall_object_seen_by_waypoint(
    obj: Dict[str, Any],
    *,
    first_visible_by_oid: Optional[Dict[str, int]],
    waypoint: Optional[int],
) -> bool:
    """True iff an object has already been observed by the recall turn waypoint."""
    if waypoint is None:
        return True
    oid = str(obj.get("object_id") or "")
    if first_visible_by_oid:
        fw = first_visible_by_oid.get(oid)
        return fw is not None and int(fw) <= int(waypoint)
    ep = obj.get("episodic") or {}
    for key in ("waypoint_start", "first_waypoint_idx"):
        if ep.get(key) is not None:
            try:
                return int(ep[key]) <= int(waypoint)
            except (TypeError, ValueError):
                return False
    return False


def _pick_recall_other(
    objects_by_id: Dict[str, Dict[str, Any]],
    exclude: Set[str],
    rng: random.Random,
    *,
    first_visible_by_oid: Optional[Dict[str, int]] = None,
    waypoint: Optional[int] = None,
    allowed_object_ids: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Pick a non-phase1 object that has already been observed by ``waypoint``."""

    others = [
        o
        for o in objects_by_id.values()
        if o.get("object_id")
        if (o.get("episodic") or {}).get("is_phase1_goal") is not True
        and str(o.get("object_id")) not in exclude
        and (allowed_object_ids is None or str(o.get("object_id")) in allowed_object_ids)
        and _recall_object_seen_by_waypoint(
            o,
            first_visible_by_oid=first_visible_by_oid,
            waypoint=waypoint,
        )
    ]
    if not others:
        return None
    return rng.choice(others)


def _phase1_goals_in_path_order(
    ep_info: Dict[str, Any],
    objects_by_id: Dict[str, Dict[str, Any]],
    n_path: int,
) -> List[Tuple[str, str, int, int]]:
    """Return (goal_id, object_id, first_wp, arrival_wp) sorted by actual path arrival."""
    gid_to_oid = ep_info.get("goal_id_to_object_id") or {}
    out: List[Tuple[int, int, str, str, int, int]] = []
    for original_i, gid in enumerate(list(ep_info.get("phase1_goal_ids") or [])):
        oid = gid_to_oid.get(gid)
        if not oid or str(oid) not in objects_by_id:
            continue
        obj = objects_by_id[str(oid)]
        ep = obj.get("episodic") or {}
        lo = ep.get("first_waypoint_idx")
        hi = ep.get("last_waypoint_idx")
        if hi is None:
            tw = ep.get("time_window")
            if isinstance(tw, list) and len(tw) >= 2:
                lo, hi = int(tw[0]), int(tw[1])
            else:
                continue
        hi_i = max(0, min(n_path - 1, int(hi)))
        lo_i = max(0, min(n_path - 1, int(lo) if lo is not None else hi_i))
        out.append((hi_i, original_i, str(gid), str(oid), lo_i, hi_i))
    out.sort(key=lambda x: (x[0], x[1]))
    return [(gid, oid, lo, hi) for hi, _orig, gid, oid, lo, hi in out]


def build_structured_turns(
    ep_info: Dict[str, Any],
    _meta: Dict[str, Any],
    objects_by_id: Dict[str, Dict[str, Any]],
    id_to_name: Dict[str, str],
    member_ids: List[str],
    rng: random.Random,
    *,
    max_info_turns: int,
    min_info_turns: int,
    include_dynamic: bool,
    max_dynamic_turns: int,
    recall_probability: float,
    min_recalls_per_goal: int,
    max_recalls_per_goal: int,
    robot_confirm_probability: float,
    post_arrival_comment_probability: float,
    user_perceptual_detail_probability: float,
    episodic_turns_budget: int,
    observed_list_max_turns: int,
    observed_list_require_valid: bool,
    observed_include_phase1: bool,
    observed_robot_comment_probability: float,
    goal_robot_clarify_probability: float,
    robot_arrival_probability: float,
    max_speakers: int = 0,
    fact_policy: str = FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL,
    min_asides_per_leg: int = 4,
    max_asides_per_leg: int = 8,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    path = ep_info.get("path_waypoints_3d") or []
    n_path = max(1, len(path))

    original_goal_order = list(ep_info.get("phase1_goal_ids") or [])
    gid_to_oid = ep_info.get("goal_id_to_object_id") or {}
    goal_records = _phase1_goals_in_path_order(ep_info, objects_by_id, n_path)

    mentioned: Set[str] = set()
    turns: List[Dict[str, Any]] = []
    prev_end = 0

    fallback_pool = _build_speaker_pool(member_ids or ["user_1"], rng, max_speakers)
    recall_used: Set[str] = set()
    used_fact_keys: Set[str] = set()
    first_vis_wp = first_visible_waypoint_by_object_from_episode_info(ep_info)
    social_only_observed = fact_policy == FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL

    def append_turn(**kwargs: Any) -> None:
        _append_turn(turns, first_visible_by_oid=first_vis_wp, **kwargs)

    for goal_idx, (gid, oid, wp_start_seg, wp_end) in enumerate(goal_records):
        gobj = objects_by_id[oid]
        ep = gobj.get("episodic") or {}
        # First goal: command at path start (index 0). Later goals: command only after the
        # previous goal is actually reached—use that prior goal's arrival index (prev_end).
        if goal_idx == 0:
            nav_wp = 0
        else:
            nav_wp = max(0, min(int(prev_end), n_path - 1))
        # Monotonic within this goal (nav → robot replies → user follow-ups → extra perceptual).
        nav_bundle_i = 0
        leg_aside_count = 0

        pid, pname = pick_speaker_for_object(gobj, id_to_name, rng, fallback_pool)
        vis_nav = visible_object_ids_at(nav_wp, objects_by_id, ep_info=ep_info)
        nav_ref = pick_one_fact_ref_for_phase1_nav_goal(
            gobj,
            rng,
            used_fact_keys,
            allow_social_fallback=not social_only_observed,
        )
        nav_refs = [nav_ref] if nav_ref else []
        desc_hint = desc_hint_for_phase1_goal(nav_ref, gobj)

        tpl = template_nav_instruct(
            gobj, pname, from_arrival=(goal_idx > 0)
        ).replace(f"{pname}: ", "")
        nav_note = "nav_at_route_start" if goal_idx == 0 else "nav_after_prior_goal_arrival"
        _append_turn(
            turns,
            speaker=pname,
            speaker_person_id=pid,
            turn_kind=TURN_NAV_INSTRUCT,
            goal_id=gid,
            wp=nav_wp,
            vis=vis_nav,
            commanded=[oid],
            content_oids=[oid],
            mentioned=mentioned,
            fact_refs=nav_refs,
            template_text=tpl,
            temporal_note=nav_note,
            content_desc_hint=desc_hint,
            additional_fields={"phase1_nav_bundle_order": nav_bundle_i},
        )
        nav_bundle_i += 1
        register_grounding_refs(nav_refs, used_fact_keys)
        mentioned.add(oid)

        # After user nav_instruct, ensure at least one robot line unless clarify/confirm already spoke.
        robot_replied_after_nav = False

        # Robot asks for one grounded detail; user answers from a single perceptual fact
        if goal_robot_clarify_probability > 0 and rng.random() < goal_robot_clarify_probability:
            pf_clarify = pick_perceptual_fact_for_goal_clarify(gobj, rng, used_fact_keys)
            if pf_clarify:
                clarify_ref = perceptual_fact_to_ref(pf_clarify, gobj)
                clar_refs = [clarify_ref] if clarify_ref else []
                hint_c = str(pf_clarify.get("evidence_quote") or pf_clarify.get("value") or "")[
                    :200
                ]
                clarify_hint = (
                    desc_hint_for_phase1_goal(clarify_ref, gobj)
                    if clarify_ref
                    else (hint_c or desc_hint)
                )
                rob_q = template_robot_goal_clarify_question(pf_clarify, rng)
                user_a = template_user_goal_clarify_answer(pf_clarify, gobj)
                robot_replied_after_nav = True
                _append_turn(
                    turns,
                    speaker="robot",
                    speaker_person_id=None,
                    turn_kind=TURN_ROBOT_GOAL_CLARIFY,
                    goal_id=gid,
                    wp=nav_wp,
                    vis=vis_nav,
                    commanded=[oid],
                    content_oids=[oid],
                    mentioned=mentioned,
                    fact_refs=[
                        {
                            "kind": "phase1_goal_anchor",
                            "object_id": oid,
                            "clarify_about": pf_clarify.get("type"),
                        }
                    ],
                    template_text=rob_q,
                    temporal_note="robot_asks_one_grounded_detail",
                    content_desc_hint=clarify_hint,
                    additional_fields={"phase1_nav_bundle_order": nav_bundle_i},
                )
                nav_bundle_i += 1
                _append_turn(
                    turns,
                    speaker=pname,
                    speaker_person_id=pid,
                    turn_kind=TURN_USER_GOAL_CLARIFY,
                    goal_id=gid,
                    wp=nav_wp,
                    vis=vis_nav,
                    commanded=[oid],
                    content_oids=[oid],
                    mentioned=mentioned,
                    fact_refs=clar_refs,
                    template_text=user_a,
                    temporal_note="user_one_fact_answer",
                    content_desc_hint=clarify_hint,
                    additional_fields={"phase1_nav_bundle_order": nav_bundle_i},
                )
                nav_bundle_i += 1
                register_grounding_refs(clar_refs, used_fact_keys)

        # Robot confirmation + user yes (disabled when robot_confirm_probability == 0)
        if robot_confirm_probability > 0 and rng.random() < robot_confirm_probability:
            cat = ep.get("category") or object_category(objects_by_id, oid)
            short = (gobj.get("desc") or "")[:100]
            rob_t = template_robot_confirm(cat, short)
            c_ref = pick_one_fact_ref_robot_confirm_goal(gobj, rng, used_fact_keys)
            confirm_refs = [c_ref] if c_ref else []
            confirm_hint = desc_hint_for_phase1_goal(c_ref, gobj) if c_ref else desc_hint
            robot_replied_after_nav = True
            _append_turn(
                turns,
                speaker="robot",
                speaker_person_id=None,
                turn_kind=TURN_ROBOT_CONFIRM,
                goal_id=gid,
                wp=nav_wp,
                vis=vis_nav,
                commanded=[],
                content_oids=[oid],
                mentioned=mentioned,
                fact_refs=confirm_refs,
                template_text=rob_t,
                temporal_note="confirm_target",
                content_desc_hint=confirm_hint,
                additional_fields={"phase1_nav_bundle_order": nav_bundle_i},
            )
            nav_bundle_i += 1
            register_grounding_refs(confirm_refs, used_fact_keys)
            _append_turn(
                turns,
                speaker=pname,
                speaker_person_id=pid,
                turn_kind=TURN_USER_CONFIRM,
                goal_id=gid,
                wp=nav_wp,
                vis=vis_nav,
                commanded=[],
                content_oids=[oid],
                mentioned=mentioned,
                fact_refs=[],
                template_text=template_user_confirm_yes(),
                temporal_note="confirm_yes",
                additional_fields={"phase1_nav_bundle_order": nav_bundle_i},
            )
            nav_bundle_i += 1

        if not robot_replied_after_nav:
            rob_ack_q = template_robot_ack()
            _append_turn(
                turns,
                speaker="robot",
                speaker_person_id=None,
                turn_kind=TURN_ROBOT_ACK,
                goal_id=gid,
                wp=nav_wp,
                vis=vis_nav,
                commanded=[],
                content_oids=[],
                mentioned=mentioned,
                fact_refs=[],
                template_text=rob_ack_q,
                temporal_note="reply_to_nav_instruct",
                additional_fields={"phase1_nav_bundle_order": nav_bundle_i},
            )
            nav_bundle_i += 1
            _append_turn(
                turns,
                speaker=pname,
                speaker_person_id=pid,
                turn_kind=TURN_USER_ROBOT_ACK_REPLY,
                goal_id=gid,
                wp=nav_wp,
                vis=vis_nav,
                commanded=[],
                content_oids=[oid],
                mentioned=mentioned,
                fact_refs=[],
                template_text=template_user_robot_ack_reply(),
                temporal_note="answer_robot_ack",
                content_desc_hint=desc_hint,
                additional_fields={
                    "answers_robot_question": rob_ack_q,
                    "phase1_nav_bundle_order": nav_bundle_i,
                },
            )
            nav_bundle_i += 1

        # Extra perceptual detail after robot has responded (same waypoint; QA cues)
        extras_all = extra_perceptual_facts(gobj, skip_first=1)
        extras = [
            p
            for p in extras_all
            if _ref_available(perceptual_fact_to_ref(p, gobj), used_fact_keys)
        ]
        if extras and rng.random() < user_perceptual_detail_probability:
            pf = rng.choice(extras)
            pf_ref = perceptual_fact_to_ref(pf, gobj)
            if pf_ref:
                tpd = template_user_perceptual(pf, pname, gobj).replace(f"{pname}: ", "")
                _append_turn(
                    turns,
                    speaker=pname,
                    speaker_person_id=pid,
                    turn_kind=TURN_USER_PERCEPTUAL,
                    goal_id=gid,
                    wp=nav_wp,
                    vis=vis_nav,
                    commanded=[],
                    content_oids=[oid],
                    mentioned=mentioned,
                    fact_refs=[pf_ref],
                    template_text=tpd,
                    temporal_note="perceptual_detail_same_wp_as_nav",
                    content_desc_hint=desc_hint_for_phase1_goal(pf_ref, gobj),
                    additional_fields={"phase1_nav_bundle_order": nav_bundle_i},
                )
                nav_bundle_i += 1
                register_grounding_refs([pf_ref], used_fact_keys)
                leg_aside_count += 1

        # Recalls: min..max, extras gated by probability
        n_extra = max(0, max_recalls_per_goal - min_recalls_per_goal)
        n_recalls = min_recalls_per_goal
        for _ in range(n_extra):
            if rng.random() < recall_probability:
                n_recalls += 1
        n_recalls = min(n_recalls, max_recalls_per_goal)

        goal_exclude = {oid} | recall_used
        for _ in range(n_recalls):
            recall_wp = max(
                0, min(nav_wp + rng.randint(0, max(1, (wp_end - nav_wp) // 2)), n_path - 1)
            )
            vis_r = visible_object_ids_at(recall_wp, objects_by_id, ep_info=ep_info)
            allowed_recall_oids = aside_relevant_object_ids(
                ep_info,
                objects_by_id,
                waypoint=recall_wp,
                visible_ids=vis_r,
                current_goal_oid=oid,
            )
            other = _pick_recall_other(
                objects_by_id,
                goal_exclude,
                rng,
                first_visible_by_oid=first_vis_wp,
                waypoint=recall_wp,
                allowed_object_ids=allowed_recall_oids,
            )
            if not other:
                break
            ooid = other["object_id"]
            not_vis = ooid not in vis_r
            pid2, pname2 = pick_speaker_for_object(other, id_to_name, rng, fallback_pool)
            if social_only_observed:
                r_one = pick_one_social_fact_ref_for_object(
                    other,
                    rng,
                    used_fact_keys,
                    preferred_types=("alias", "shared_alias", "significance", "routine_use"),
                )
            else:
                r_one = pick_one_fact_ref_for_recall_object(other, rng, used_fact_keys)
            if social_only_observed and not r_one:
                goal_exclude.add(ooid)
                recall_used.add(ooid)
                continue
            rrefs = [r_one] if r_one else []
            tpl_r = template_recall_from_chosen_ref(
                other,
                pname2,
                visible_here=vis_r,
                not_visible_subject=not_vis,
                r_one=r_one,
            )
            recall_hint = desc_hint_for_phase1_goal(r_one, other) if r_one else (other.get("desc") or "")[:200]
            _append_turn(
                turns,
                speaker=pname2,
                speaker_person_id=pid2,
                turn_kind=TURN_USER_RECALL,
                goal_id=gid,
                wp=recall_wp,
                vis=vis_r,
                commanded=[],
                content_oids=[ooid],
                mentioned=mentioned,
                fact_refs=rrefs,
                template_text=tpl_r.replace(f"{pname2}: ", ""),
                temporal_note="recall_may_desync_from_visible" if not_vis else "recall_while_visible",
                content_desc_hint=recall_hint,
            )
            register_grounding_refs(rrefs, used_fact_keys)
            mentioned.add(ooid)
            recall_used.add(ooid)
            goal_exclude.add(ooid)
            leg_aside_count += 1

        # If a leg is too sparse, add social-memory asides before arrival when possible.
        min_leg_asides = (
            max(0, min(int(min_asides_per_leg), int(max_asides_per_leg)))
            if max_asides_per_leg >= 0
            else max(0, int(min_asides_per_leg))
        )
        supplemental_seen = set(recall_used)
        while social_only_observed and leg_aside_count < min_leg_asides:
            swp_hi = max(nav_wp, wp_end)
            swp = max(0, min(nav_wp + rng.randint(0, max(1, (swp_hi - nav_wp) // 2)), n_path - 1))
            vis_s = visible_object_ids_at(swp, objects_by_id, ep_info=ep_info)
            allowed_supplemental_oids = aside_relevant_object_ids(
                ep_info,
                objects_by_id,
                waypoint=swp,
                visible_ids=vis_s,
                current_goal_oid=oid,
            )
            pool = [
                o
                for o in objects_by_id.values()
                if o.get("object_id")
                and str(o.get("object_id")) not in supplemental_seen
                and str(o.get("object_id")) in allowed_supplemental_oids
                and (
                    (o.get("episodic") or {}).get("is_phase1_goal") is not True
                    or str(o.get("object_id")) == str(oid)
                )
                and (
                    str(o.get("object_id")) == str(oid)
                    or _recall_object_seen_by_waypoint(
                        o,
                        first_visible_by_oid=first_vis_wp,
                        waypoint=swp,
                    )
                )
            ]
            rng.shuffle(pool)
            chosen_obj: Optional[Dict[str, Any]] = None
            chosen_ref: Optional[Dict[str, Any]] = None
            for cand in pool:
                cand_ref = pick_one_social_fact_ref_for_object(
                    cand,
                    rng,
                    used_fact_keys,
                    preferred_types=("alias", "shared_alias", "significance", "routine_use", "personal_association"),
                )
                if cand_ref:
                    chosen_obj = cand
                    chosen_ref = cand_ref
                    break
                supplemental_seen.add(str(cand.get("object_id")))
            if not chosen_obj or not chosen_ref:
                break
            soid = str(chosen_obj["object_id"])
            supplemental_seen.add(soid)
            not_vis_s = soid not in vis_s
            pid_s, pname_s = pick_speaker_for_object(chosen_obj, id_to_name, rng, fallback_pool)
            tpl_s = template_recall_from_chosen_ref(
                chosen_obj,
                pname_s,
                visible_here=vis_s,
                not_visible_subject=not_vis_s,
                r_one=chosen_ref,
            )
            _append_turn(
                turns,
                speaker=pname_s,
                speaker_person_id=pid_s,
                turn_kind=TURN_USER_RECALL,
                goal_id=gid,
                wp=swp,
                vis=vis_s,
                commanded=[],
                content_oids=[soid],
                mentioned=mentioned,
                fact_refs=[chosen_ref],
                template_text=tpl_s.replace(f"{pname_s}: ", ""),
                temporal_note=(
                    "supplemental_goal_social_aside"
                    if soid == str(oid)
                    else "supplemental_social_aside_not_visible"
                    if not_vis_s
                    else "supplemental_social_aside_visible"
                ),
                content_desc_hint=desc_hint_for_phase1_goal(chosen_ref, chosen_obj),
            )
            register_grounding_refs([chosen_ref], used_fact_keys)
            mentioned.add(soid)
            recall_used.add(soid)
            leg_aside_count += 1

        vis_arr = visible_object_ids_at(wp_end, objects_by_id, ep_info=ep_info)
        if robot_arrival_probability > 0 and rng.random() < robot_arrival_probability:
            rob_arr_q = template_robot_arrival()
            _append_turn(
                turns,
                speaker="robot",
                speaker_person_id=None,
                turn_kind=TURN_ROBOT_ARRIVAL,
                goal_id=gid,
                wp=wp_end,
                vis=vis_arr,
                commanded=[],
                content_oids=[oid],
                mentioned=mentioned,
                fact_refs=[],
                template_text=rob_arr_q,
                temporal_note=None,
            )
            _append_turn(
                turns,
                speaker=pname,
                speaker_person_id=pid,
                turn_kind=TURN_USER_ROBOT_ARRIVAL_REPLY,
                goal_id=gid,
                wp=wp_end,
                vis=vis_arr,
                commanded=[],
                content_oids=[oid],
                mentioned=mentioned,
                fact_refs=[],
                template_text=template_user_robot_arrival_reply(),
                temporal_note="answer_robot_arrival",
                content_desc_hint=desc_hint,
                additional_fields={"answers_robot_question": rob_arr_q},
            )

        if rng.random() < post_arrival_comment_probability:
            if social_only_observed:
                post_one = pick_one_social_fact_ref_for_object(
                    gobj,
                    rng,
                    used_fact_keys,
                    preferred_types=("significance", "routine_use", "personal_association", "alias"),
                )
            else:
                post_one = pick_one_fact_ref_post_arrival_goal(gobj, rng, used_fact_keys)
            if social_only_observed and not post_one:
                prev_end = wp_end
                continue
            par = template_post_arrival_from_chosen_ref(gobj, pname, post_one).replace(
                f"{pname}: ", ""
            )
            post_fact_refs = [post_one] if post_one else []
            post_hint = desc_hint_for_phase1_goal(post_one, gobj) if post_one else desc_hint
            _append_turn(
                turns,
                speaker=pname,
                speaker_person_id=pid,
                turn_kind=TURN_POST_ARRIVAL,
                goal_id=gid,
                wp=wp_end,
                vis=vis_arr,
                commanded=[],
                content_oids=[oid],
                mentioned=mentioned,
                fact_refs=post_fact_refs,
                template_text=par,
                temporal_note="post_arrival_at_goal_wp",
                content_desc_hint=post_hint,
            )
            register_grounding_refs(post_fact_refs, used_fact_keys)

        prev_end = wp_end

    # Explicit episode_info.observed_list commentary (objects seen while moving)
    phase1_oids_set: Set[str] = {
        str(gid_to_oid[g]) for g in original_goal_order if gid_to_oid.get(g)
    }
    obs_entries = normalize_observed_list_entries(
        ep_info,
        require_valid=observed_list_require_valid,
        include_phase1=observed_include_phase1,
        phase1_object_ids=phase1_oids_set,
    )
    if observed_list_max_turns > 0 and obs_entries:
        for idx, ent in enumerate(obs_entries[:observed_list_max_turns]):
            wp = waypoint_mid_observed(ent, n_path)
            oid = ent["object_id"]
            vis = visible_object_ids_at(wp, objects_by_id, ep_info=ep_info)
            if oid not in vis:
                vis = list(dict.fromkeys(list(vis) + [oid]))
            mobj = objects_by_id.get(oid)
            cat_w = category_word_for_observed(objects_by_id, oid, mobj)
            single_ref = (
                pick_one_fact_ref_for_observed(
                    mobj,
                    rng,
                    used_fact_keys,
                    allow_perceptual_fallback=not social_only_observed,
                )
                if mobj
                else None
            )
            if social_only_observed and not single_ref:
                continue
            # One fact_refs entry per turn: substantive fact if available; legacy may use
            # a minimal observed_list anchor when there is no substantive metadata fact.
            refs = [single_ref] if single_ref else [ref_observed_list_anchor_minimal(ent)]
            desc_hint = observed_single_fact_desc_hint(single_ref, cat_w, mobj)
            if mobj:
                pid_u, pname_u = pick_speaker_for_object(mobj, id_to_name, rng, fallback_pool)
            else:
                pid_u = (
                    fallback_pool[idx % len(fallback_pool)]
                    if fallback_pool
                    else "user_1"
                )
                pname_u = id_to_name.get(pid_u, str(pid_u))

            use_robot = rng.random() < observed_robot_comment_probability
            if use_robot:
                tpl_o = template_observed_robot_comment(cat_w, single_ref, mobj)
                _append_turn(
                    turns,
                    speaker="robot",
                    speaker_person_id=None,
                    turn_kind=TURN_OBSERVED_ALONG_PATH,
                    goal_id=None,
                    wp=wp,
                    vis=vis,
                    commanded=[],
                    content_oids=[oid],
                    mentioned=mentioned,
                    fact_refs=refs,
                    template_text=tpl_o,
                    temporal_note="episode_info.observed_list",
                    content_desc_hint=desc_hint,
                )
                register_grounding_refs([single_ref] if single_ref else [], used_fact_keys)
                _append_turn(
                    turns,
                    speaker=pname_u,
                    speaker_person_id=pid_u,
                    turn_kind=TURN_USER_OBSERVED_ROBOT_REPLY,
                    goal_id=None,
                    wp=wp,
                    vis=vis,
                    commanded=[],
                    content_oids=[oid],
                    mentioned=mentioned,
                    fact_refs=[],
                    template_text=template_user_observed_robot_reply(),
                    temporal_note="answer_observed_robot_question",
                    content_desc_hint=desc_hint,
                    additional_fields={"answers_robot_question": tpl_o},
                )
            else:
                tpl_o = template_observed_user_comment(cat_w, single_ref, mobj)
                _append_turn(
                    turns,
                    speaker=pname_u,
                    speaker_person_id=pid_u,
                    turn_kind=TURN_OBSERVED_ALONG_PATH,
                    goal_id=None,
                    wp=wp,
                    vis=vis,
                    commanded=[],
                    content_oids=[oid],
                    mentioned=mentioned,
                    fact_refs=refs,
                    template_text=tpl_o,
                    temporal_note="episode_info.observed_list",
                    content_desc_hint=desc_hint,
                )
                register_grounding_refs([single_ref] if single_ref else [], used_fact_keys)
            mentioned.add(oid)

    # Episodic-fact commentary turns (cross-object, path order / anchors / frequency).
    # Under the default benchmark policy, these are not verbalized: the robot should infer
    # order/frequency/anchors from embodied observation rather than hearing them in dialogue.
    effective_episodic_turns_budget = 0 if social_only_observed else episodic_turns_budget
    episodic_pool: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for oid_key, o in objects_by_id.items():
        for ef in o.get("episodic_facts") or []:
            et = ef.get("type")
            if et in ("relative_order", "episodic_anchor", "order", "frequency"):
                episodic_pool.append((oid_key, o, ef))
    rng.shuffle(episodic_pool)
    emitted_epi = 0
    for oid_key, o, ef in episodic_pool:
        if emitted_epi >= effective_episodic_turns_budget:
            break
        epi_ref = ref_from_episodic_fact(ef)
        if not _ref_available(epi_ref, used_fact_keys):
            continue
        this_cat = object_category(objects_by_id, oid_key)
        ewp = waypoint_mid_for_object_observed(oid_key, ep_info, objects_by_id, n_path)
        vis_e = visible_object_ids_at(ewp, objects_by_id, ep_info=ep_info)
        pid_e, pname_e = pick_speaker_for_object(o, id_to_name, rng, fallback_pool)
        ref_list = [epi_ref]
        ref_oid = ef.get("reference_object_id") or ef.get("anchor_object_id")
        content_oids = [oid_key]
        if ref_oid and ref_oid not in content_oids:
            content_oids.append(ref_oid)

        et = ef.get("type")
        if et == "relative_order":
            ref_cat = object_category(objects_by_id, str(ref_oid) if ref_oid else None)
            tpl_e = template_episodic_relative(oid_key, ef, this_cat, ref_cat, pname_e).replace(
                f"{pname_e}: ", ""
            )
            tk = TURN_EPISODIC_RELATIVE
            tn = "episodic_relative_order"
        elif et == "episodic_anchor":
            tpl_e = template_episodic_anchor(
                ef,
                this_cat,
                pname_e,
                ep_info=ep_info,
                objects_by_id=objects_by_id,
            ).replace(f"{pname_e}: ", "")
            tk = TURN_EPISODIC_ANCHOR
            tn = "episodic_anchor_goal_segment"
        elif et == "order":
            tpl_e = template_episodic_order(ef, this_cat, pname_e).replace(f"{pname_e}: ", "")
            tk = TURN_EPISODIC_ORDER
            tn = "episodic_first_seen_order"
        else:
            tpl_e = template_episodic_frequency(ef, this_cat, pname_e).replace(f"{pname_e}: ", "")
            tk = TURN_EPISODIC_FREQ
            tn = "episodic_frequency_visibility"

        _append_turn(
            turns,
            speaker=pname_e,
            speaker_person_id=pid_e,
            turn_kind=tk,
            goal_id=None,
            wp=ewp,
            vis=vis_e,
            commanded=[],
            content_oids=content_oids,
            mentioned=mentioned,
            fact_refs=ref_list,
            template_text=tpl_e,
            temporal_note=tn,
            content_desc_hint=(o.get("desc") or "")[:180],
        )
        register_grounding_refs(ref_list, used_fact_keys)
        mentioned.update(content_oids)
        emitted_epi += 1

    # Landmark info turns (non-phase1): at least min_info_turns when possible
    non_phase1 = [
        o
        for o in objects_by_id.values()
        if not (o.get("episodic") or {}).get("is_phase1_goal")
    ]
    rng.shuffle(non_phase1)
    if max_info_turns <= min_info_turns:
        target_info = min(len(non_phase1), max(0, min_info_turns))
    else:
        target_info = min(len(non_phase1), rng.randint(max(0, min_info_turns), max_info_turns))
    for o in non_phase1[: max(0, target_info)]:
        ep = o.get("episodic") or {}
        mid = waypoint_mid_for_object_observed(str(o["object_id"]), ep_info, objects_by_id, n_path)
        pid, pname = pick_speaker_for_object(o, id_to_name, rng, fallback_pool)
        vis_m = visible_object_ids_at(mid, objects_by_id, ep_info=ep_info)
        if social_only_observed:
            one_r = pick_one_social_fact_ref_for_object(
                o,
                rng,
                used_fact_keys,
                preferred_types=("routine_use", "personal_association", "significance", "alias", "owner", "primary_user"),
            )
        else:
            one_r = pick_first_unused_fact_ref_from_object(o, rng, used_fact_keys)
        if social_only_observed and not one_r:
            continue
        refs = [one_r] if one_r else []
        cat = ep.get("category") or "object"
        extra = ""
        if refs:
            r0 = refs[0]
            extra = str(r0.get("value") or r0.get("evidence_quote") or "").strip()
        if extra and len(extra) < 120:
            tpl = f"{pname}: While we're moving — about the {cat}: {extra}"
        else:
            tpl = f"{pname}: While we're moving — the {cat} here is a good landmark for remembering this part of the path."
        tpl = tpl.replace(f"{pname}: ", "")
        _append_turn(
            turns,
            speaker=pname,
            speaker_person_id=pid,
            turn_kind=TURN_ROBOT_INFO,
            goal_id=None,
            wp=mid,
            vis=vis_m,
            commanded=[],
            content_oids=[o["object_id"]],
            mentioned=mentioned,
            fact_refs=refs,
            template_text=tpl,
            temporal_note="info_at_visible_window",
            content_desc_hint=(o.get("desc") or "")[:200],
        )
        register_grounding_refs(refs, used_fact_keys)
        mentioned.add(o["object_id"])

    if include_dynamic and max_dynamic_turns != 0:
        dyn_candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for obj in objects_by_id.values():
            for d in obj.get("dynamic_candidates") or []:
                dyn_candidates.append((obj, d))
        rng.shuffle(dyn_candidates)
        unlimited_dynamic = max_dynamic_turns < 0
        remaining_dynamic: Optional[int] = None if unlimited_dynamic else max_dynamic_turns
        dynamic_object_used: Set[str] = set()
        for obj, d in dyn_candidates:
            need_rows = _dynamic_structured_turn_count(d)
            if need_rows == 0:
                continue
            oid_dyn = str(obj["object_id"])
            if social_only_observed and oid_dyn in dynamic_object_used:
                continue
            if remaining_dynamic is not None and need_rows > remaining_dynamic:
                continue
            pool_set = set(fallback_pool)
            speakers = [str(s) for s in (d.get("plausible_speakers") or []) if str(s) in pool_set]
            pid = (
                rng.choice(speakers)
                if speakers
                else pick_speaker_for_object(obj, id_to_name, rng, fallback_pool)[0]
            )
            pname = id_to_name.get(pid, pid)
            dwp = waypoint_mid_for_object_observed(str(obj["object_id"]), ep_info, objects_by_id, n_path)
            vis_d = visible_object_ids_at(dwp, objects_by_id, ep_info=ep_info)
            dt = d.get("type")
            desc_dyn = (obj.get("desc") or "")[:200]
            emitted_this_dynamic = False
            if dt == "correction_candidate":
                inc = (d.get("incorrect_summary") or "").strip()
                cor = _strip_dynamic_discourse_leadin(d.get("correct_summary") or "")
                if inc and cor:
                    tpl_m = template_dynamic_misstatement(pname, inc).replace(
                        f"{pname}: ", ""
                    )
                    _append_turn(
                        turns,
                        speaker=pname,
                        speaker_person_id=pid,
                        turn_kind=TURN_DYNAMIC_MISSTATEMENT,
                        goal_id=None,
                        wp=dwp,
                        vis=vis_d,
                        commanded=[],
                        content_oids=[oid_dyn],
                        mentioned=mentioned,
                        fact_refs=[_dynamic_fact_ref_misbelief(d)],
                        template_text=tpl_m,
                        temporal_note="dynamic_misbelief_before_correction",
                        content_desc_hint=desc_dyn,
                    )
                    tpl_c = template_dynamic_correction(
                        pname,
                        cor,
                        paired_incorrect_summary=inc,
                        paired_event_id=d.get("event_id"),
                    ).replace(f"{pname}: ", "")
                    _append_turn(
                        turns,
                        speaker=pname,
                        speaker_person_id=pid,
                        turn_kind=TURN_DYNAMIC_CORRECTION,
                        goal_id=None,
                        wp=dwp,
                        vis=vis_d,
                        commanded=[],
                        content_oids=[oid_dyn],
                        mentioned=mentioned,
                        fact_refs=[
                            _dynamic_fact_ref_correction(d, include_prior_incorrect=True)
                        ],
                        template_text=tpl_c,
                        temporal_note="dynamic_correction_after_misbelief",
                        content_desc_hint=f"{desc_dyn} | {_HINT_DYN_CORR_AFTER_WRONG}"[:280],
                    )
                    register_grounding_refs(
                        [
                            _dynamic_fact_ref_correction(
                                d, include_prior_incorrect=True
                            )
                        ],
                        used_fact_keys,
                    )
                    emitted_this_dynamic = True
                elif cor:
                    dyn_refs = [{"kind": "dynamic", "id": d.get("event_id"), "payload": d}]
                    tpl = template_dynamic_correction(pname, cor).replace(
                        f"{pname}: ", ""
                    )
                    _append_turn(
                        turns,
                        speaker=pname,
                        speaker_person_id=pid,
                        turn_kind=TURN_DYNAMIC_CORRECTION,
                        goal_id=None,
                        wp=dwp,
                        vis=vis_d,
                        commanded=[],
                        content_oids=[oid_dyn],
                        mentioned=mentioned,
                        fact_refs=dyn_refs,
                        template_text=tpl,
                        temporal_note="dynamic_candidate",
                        content_desc_hint=f"{desc_dyn} | {_HINT_DYN_CORR_STANDALONE}"[:280],
                    )
                    register_grounding_refs(dyn_refs, used_fact_keys)
                    emitted_this_dynamic = True
                elif inc:
                    tpl_m = template_dynamic_misstatement(pname, inc).replace(
                        f"{pname}: ", ""
                    )
                    _append_turn(
                        turns,
                        speaker=pname,
                        speaker_person_id=pid,
                        turn_kind=TURN_DYNAMIC_MISSTATEMENT,
                        goal_id=None,
                        wp=dwp,
                        vis=vis_d,
                        commanded=[],
                        content_oids=[oid_dyn],
                        mentioned=mentioned,
                        fact_refs=[_dynamic_fact_ref_misbelief(d)],
                        template_text=tpl_m,
                        temporal_note="dynamic_misbelief_only",
                        content_desc_hint=desc_dyn,
                    )
                    emitted_this_dynamic = True
                mentioned.add(oid_dyn)
            else:
                tpl = template_dynamic_update(
                    pname, d.get("new") or d.get("correct_summary") or ""
                )
                dyn_refs = [{"kind": "dynamic", "id": d.get("event_id"), "payload": d}]
                _append_turn(
                    turns,
                    speaker=pname,
                    speaker_person_id=pid,
                    turn_kind=TURN_DYNAMIC_UPDATE,
                    goal_id=None,
                    wp=dwp,
                    vis=vis_d,
                    commanded=[],
                    content_oids=[oid_dyn],
                    mentioned=mentioned,
                    fact_refs=dyn_refs,
                    template_text=tpl.replace(f"{pname}: ", ""),
                    temporal_note="dynamic_candidate",
                    content_desc_hint=f"{desc_dyn} | {_HINT_DYN_UPDATE}"[:280],
                )
                register_grounding_refs(dyn_refs, used_fact_keys)
                mentioned.add(oid_dyn)
                emitted_this_dynamic = True

            if remaining_dynamic is not None:
                remaining_dynamic -= need_rows
            if emitted_this_dynamic:
                dynamic_object_used.add(oid_dyn)

    _cap_substantive_fact_refs_at_one(turns)
    turns = _sort_turns_by_path_waypoint(turns)
    turns = _limit_asides_between_nav_and_arrival(
        turns,
        rng,
        min_asides_per_leg,
        max_asides_per_leg,
    )
    _dedupe_fact_refs_across_episode(turns)
    _refresh_content_desc_hints_from_fact_refs(turns, objects_by_id, first_vis_wp)
    _refresh_mentioned_object_ids(turns)
    _refresh_content_object_refs(turns, objects_by_id)
    return turns, fallback_pool


def _fallback_surface_from_hints(t: Dict[str, Any]) -> str:
    """Deterministic non-LLM fallback from turn_kind + fact_refs, never from content_desc_hint."""
    tk = str(t.get("turn_kind") or t.get("turn_type") or "")
    refs = [r for r in (t.get("fact_refs") or []) if isinstance(r, dict)]
    ref = refs[0] if refs else {}
    speaker = str(t.get("speaker") or "")

    def _primary_referent() -> str:
        obj_refs = [r for r in (t.get("content_object_refs") or []) if isinstance(r, dict)]
        short = str(obj_refs[0].get("short_referent") or "").strip() if obj_refs else ""
        return short or "that"

    def _social_fallback_sentence(r: Dict[str, Any]) -> str:
        v = str(r.get("value") or "").strip()
        typ = str(r.get("type") or "")
        subj = _primary_referent()
        if not v:
            return f"{subj.capitalize()} matters to the household."
        if typ in ("alias", "shared_alias"):
            return f"We usually call {subj} {v}."
        if typ == "owner":
            return f"{subj.capitalize()} belongs to {v}."
        if typ == "primary_user":
            return f"{v} usually uses {subj}."
        if typ == "routine_use":
            return f"One usual use for {subj} is: {v}."
        if typ == "personal_association":
            return f"A household association for {subj}: {v}."
        if typ == "significance":
            return f"A household note about {subj}: {v}."
        return f"A household note about {subj}: {v}."

    def _fact_based_target_phrase(r: Dict[str, Any]) -> str:
        def _trim_words(s: str, limit: int = 80) -> str:
            s = re.split(r"[.;]\s+", s.strip(), maxsplit=1)[0].strip()
            if len(s) <= limit:
                return s
            cut = s[:limit].rsplit(" ", 1)[0].strip()
            return cut or s[:limit].strip()

        if r.get("kind") == "perceptual":
            subj = str(r.get("subject_desc_excerpt") or "").strip()
            if subj:
                phrase = _trim_words(subj)
                if phrase.lower().startswith(("the ", "a ", "an ")):
                    return phrase
                return f"the {phrase}"
            val = str(r.get("value") or "").strip()
            if val:
                return f"the {val} target"
            rel = str(r.get("relation") or "").strip()
            obj = str(r.get("object") or "").strip()
            if rel or obj:
                return f"the target {rel} {obj}".strip()
        if r.get("kind") == "social":
            val = str(r.get("value") or "").strip()
            if val:
                return f"the target associated with {val}"[:120]
        return "the target"

    if speaker == "robot":
        if tk == TURN_ROBOT_ACK:
            key = f"{t.get('goal_id') or ''}|{t.get('waypoint_start') or ''}|{t.get('speaker') or ''}"
            h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)
            return _ROBOT_ACK_FALLBACKS[h % len(_ROBOT_ACK_FALLBACKS)]
        if tk == TURN_ROBOT_ARRIVAL:
            key = f"{t.get('goal_id') or ''}|{t.get('waypoint_start') or ''}|arrival"
            h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)
            return _ROBOT_ARRIVAL_FALLBACKS[h % len(_ROBOT_ARRIVAL_FALLBACKS)]
        if tk == TURN_ROBOT_GOAL_CLARIFY:
            return "What detail should I use to identify it?"
        if tk == TURN_ROBOT_CONFIRM:
            return "Just to confirm, should I head to that target?"
        if tk == TURN_OBSERVED_ALONG_PATH:
            return "Is that the object you meant?"
        return "Should I continue?"

    if tk == TURN_NAV_INSTRUCT:
        return f"Head to {_primary_referent() or _fact_based_target_phrase(ref)}."
    if tk == TURN_USER_ROBOT_ARRIVAL_REPLY:
        return "Yes, that's the right spot."
    if tk in (TURN_USER_ROBOT_ACK_REPLY, TURN_USER_OBSERVED_ROBOT_REPLY):
        return "Yes, that's right."
    if tk == TURN_USER_CONFIRM:
        return "Yes, that's the one."
    if tk == TURN_DYNAMIC_MISSTATEMENT:
        return str(ref.get("incorrect_summary") or "I may have that wrong.").strip()[:500]
    if tk == TURN_DYNAMIC_CORRECTION:
        wrong = str(ref.get("prior_incorrect_summary") or "").strip()
        right = str(ref.get("correct_summary") or "").strip()
        if wrong and right:
            return f"I had that wrong. {right}"[:500]
        return right[:500] if right else "Let me correct that."
    if tk == TURN_DYNAMIC_UPDATE:
        payload = ref.get("payload") if isinstance(ref.get("payload"), dict) else {}
        return str(payload.get("new") or payload.get("correct_summary") or "That information has changed.").strip()[:500]
    if ref.get("kind") == "social":
        return _social_fallback_sentence(ref)[:500]
    if ref.get("kind") == "perceptual":
        eq = str(ref.get("evidence_quote") or "").strip()
        if eq:
            return eq[:500]
        v = str(ref.get("value") or "").strip()
        if v:
            return f"It's the {v} one."[:500]
        rel = str(ref.get("relation") or "").strip()
        obj = str(ref.get("object") or "").strip()
        if rel or obj:
            return f"It's {rel} {obj}.".strip()[:500]
    if tk.startswith("episodic_"):
        return "We saw that along this route."
    if tk == TURN_OBSERVED_ALONG_PATH:
        return "We just passed that object."
    if tk == TURN_POST_ARRIVAL:
        return "Good, that's the right spot."
    return "Okay."


def _apply_speaker_self_reference_rewrite(row: Dict[str, Any]) -> None:
    if row.get("speaker") == "robot":
        return
    tx = str(row.get("text") or "")
    if not tx.strip():
        return
    speaker_name = str(row.get("speaker") or "").strip()
    if speaker_name:
        row["text"] = first_personize_self_references(tx, speaker_name)


def turns_to_dialogue_rows(
    structured: List[Dict[str, Any]],
    use_llm: bool,
    api_key: Optional[str],
    model: str,
    id_to_name: Dict[str, str],
    members: List[Dict[str, Any]],
    *,
    llm_whole_dialogue: bool = False,
    usage_totals: Optional[OpenAIChatUsageTotals] = None,
) -> List[Dict[str, Any]]:
    member_style = {}
    for m in members:
        pid = m.get("person_id")
        if pid:
            st = m.get("speech_style") or ""
            member_style[str(pid)] = st

    person_context = build_llm_person_context(id_to_name, members)

    whole_lines: Optional[List[str]] = None
    if use_llm and api_key and llm_whole_dialogue and structured:
        whole_lines = llm_surface_whole_dialogue(
            structured,
            api_key=api_key,
            model=model,
            person_context=person_context,
            member_style=member_style,
            usage_totals=usage_totals,
        )
        # On failure, llm_surface_whole_dialogue already prints a detailed stderr warning.

    rows: List[Dict[str, Any]] = []
    for i, t in enumerate(structured):
        row = dict(t)
        if whole_lines is not None and i < len(whole_lines):
            tx = (whole_lines[i] or "").strip()
            if not tx:
                tx = _fallback_surface_from_hints(t)
            row["text"] = tx
            row["turn_type"] = t.get("turn_kind", "generic")
            row["phase"] = 1
            _apply_speaker_self_reference_rewrite(row)
            rows.append(row)
            continue

        persona_line = ""
        pid = t.get("speaker_person_id")
        if pid and pid in member_style:
            persona_line = f"Speech style hint: {member_style[pid]}"

        prior = _build_prior_dialogue_for_llm(rows, LLM_PRIOR_DIALOGUE_MAX_TURNS)

        tk = t.get("turn_kind")
        robot_llm_kinds = {
            TURN_ROBOT_ACK,
            TURN_ROBOT_ARRIVAL,
            TURN_ROBOT_CONFIRM,
            TURN_OBSERVED_ALONG_PATH,
            TURN_ROBOT_GOAL_CLARIFY,
        }
        if t.get("speaker") == "robot":
            if use_llm and api_key and tk in robot_llm_kinds:
                rob_persona = (
                    "Robot: exactly one short question ending with ?. "
                    "Use fact_refs only to know what to ask about; do not assert those facts as true—ask."
                )
                if tk == TURN_ROBOT_GOAL_CLARIFY:
                    rob_persona += " Ask for one missing detail about the navigation target."
                elif tk == TURN_ROBOT_CONFIRM:
                    rob_persona += " Confirm intent in question form."
                elif tk == TURN_ROBOT_ACK:
                    rob_persona += (
                        " Ask whether to proceed using generic wording. "
                        "Do not name, describe, or paraphrase the navigation target."
                    )
                elif tk == TURN_ROBOT_ARRIVAL:
                    rob_persona += (
                        " Ask whether the robot is at the right place using generic wording. "
                        "Do not name, describe, or paraphrase the destination."
                    )
                if prior:
                    rob_persona += (
                        " If prior_dialogue is present, phrase your question so it follows naturally "
                        "(e.g. refer to what they just asked or described) without breaking the question-only rule."
                    )
                llm_text = llm_surface_utterance(
                    turn=t,
                    persona_line=rob_persona,
                    api_key=api_key,
                    model=model,
                    person_context=person_context,
                    prior_dialogue=prior or None,
                    usage_totals=usage_totals,
                )
                row["text"] = llm_text or _fallback_surface_from_hints(t)
            else:
                row["text"] = _fallback_surface_from_hints(t)
        elif use_llm and api_key:
            pl = persona_line or "Natural household user."
            if tk == TURN_NAV_INSTRUCT:
                pl += (
                    " This line must be a direct navigation command (imperative: Head to … / Go to …); "
                    "not a polite question or \"Could you please\" request to the robot."
                )
            if prior:
                pl += " Continue naturally from prior_dialogue when helpful."
            llm_text = llm_surface_utterance(
                turn=t,
                persona_line=pl,
                api_key=api_key,
                model=model,
                person_context=person_context,
                prior_dialogue=prior or None,
                usage_totals=usage_totals,
            )
            row["text"] = llm_text or _fallback_surface_from_hints(t)
        else:
            row["text"] = _fallback_surface_from_hints(t)

        row["turn_type"] = t.get("turn_kind", "generic")
        row["phase"] = 1
        _apply_speaker_self_reference_rewrite(row)
        rows.append(row)
    return rows


_PHASE1_TOKEN_RE = re.compile(r"\bphase1_\d+\b", re.IGNORECASE)
_MARKDOWNISH_RE = re.compile(r"(```|\*\*[^*]+\*\*|#{1,6}\s)")


def _all_object_ids_from_meta(meta: Dict[str, Any]) -> List[str]:
    oids = [str(o.get("object_id")) for o in (meta.get("objects") or []) if o.get("object_id")]
    oids.sort(key=len, reverse=True)
    return oids


def _all_person_ids_from_members(members: List[Dict[str, Any]]) -> List[str]:
    pids = [str(m.get("person_id")) for m in members if m.get("person_id")]
    pids.sort(key=len, reverse=True)
    return pids


def _surface_validation_rule_issues_for_turn(
    turn_idx: int,
    row: Dict[str, Any],
    object_ids: Sequence[str],
    person_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    tx = str(row.get("text") or "")
    tk = str(row.get("turn_kind") or row.get("turn_type") or "")
    speaker = str(row.get("speaker") or "")
    stripped = tx.strip()
    if not stripped:
        issues.append(
            {
                "code": "H_EMPTY_SURFACE",
                "severity": "critical",
                "turn_idx": turn_idx,
                "message": "Spoken line is empty",
            }
        )
    if _PHASE1_TOKEN_RE.search(tx):
        issues.append(
            {
                "code": "H_PHASE1_LEAK",
                "severity": "critical",
                "turn_idx": turn_idx,
                "message": "Spoken line contains internal phase1_* token",
                "span": _PHASE1_TOKEN_RE.search(tx).group(0),
            }
        )
    if _MARKDOWNISH_RE.search(tx):
        issues.append(
            {
                "code": "H_MARKDOWN_LEAK",
                "severity": "warning",
                "turn_idx": turn_idx,
                "message": "Possible markdown or code-fence in spoken line",
            }
        )
    for oid in object_ids:
        if not oid:
            continue
        if re.search(r"(?<!\w)" + re.escape(oid) + r"(?!\w)", tx):
            issues.append(
                {
                    "code": "H_OBJECT_ID_LEAK",
                    "severity": "critical",
                    "turn_idx": turn_idx,
                    "message": f"Raw object_id appears in spoken line: {oid[:48]}",
                    "object_id": oid,
                }
            )
            break
    for pid in person_ids:
        if not pid or len(pid) < 4:
            continue
        if re.search(r"(?<!\w)" + re.escape(pid) + r"(?!\w)", tx):
            issues.append(
                {
                    "code": "H_PERSON_ID_LEAK",
                    "severity": "critical",
                    "turn_idx": turn_idx,
                    "message": f"Raw person_id token appears in spoken line",
                    "person_id": pid,
                }
            )
            break
    robot_question_kinds = {
        TURN_ROBOT_ACK,
        TURN_ROBOT_ARRIVAL,
        TURN_ROBOT_CONFIRM,
        TURN_ROBOT_GOAL_CLARIFY,
        TURN_OBSERVED_ALONG_PATH,
    }
    if speaker == "robot" and tk in robot_question_kinds and stripped and not stripped.endswith("?"):
        issues.append(
            {
                "code": "H_ROBOT_NOT_QUESTION",
                "severity": "critical",
                "turn_idx": turn_idx,
                "message": "Robot question turn must end with ?",
                "turn_kind": tk,
            }
        )
    if speaker == "robot" and tk == TURN_ROBOT_ARRIVAL and stripped:
        low = stripped.lower()
        object_terms: Set[str] = set()
        for ref in row.get("content_object_refs") or []:
            if not isinstance(ref, dict):
                continue
            cat = str(ref.get("category") or "").strip().lower()
            if cat:
                object_terms.add(cat)
            short = str(ref.get("short_referent") or "").strip().lower()
            for prefix in ("the ", "a ", "an "):
                if short.startswith(prefix):
                    short = short[len(prefix) :]
                    break
            if short:
                object_terms.add(short)
        named = sorted(
            term
            for term in object_terms
            if term and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", low)
        )
        if named:
            issues.append(
                {
                    "code": "H_ROBOT_ARRIVAL_NAMES_OBJECT",
                    "severity": "major",
                    "turn_idx": turn_idx,
                    "message": "robot_arrival should ask a generic arrival-check question without naming the object",
                    "object_terms": named[:5],
                }
            )
    if speaker == "robot" and tk == TURN_ROBOT_ACK and stripped:
        low = stripped.lower()
        object_terms: Set[str] = set()
        for ref in row.get("content_object_refs") or []:
            if not isinstance(ref, dict):
                continue
            cat = str(ref.get("category") or "").strip().lower()
            if cat:
                object_terms.add(cat)
            short = str(ref.get("short_referent") or "").strip().lower()
            for prefix in ("the ", "a ", "an "):
                if short.startswith(prefix):
                    short = short[len(prefix) :]
                    break
            if short:
                object_terms.add(short)
        named = sorted(
            term
            for term in object_terms
            if term and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", low)
        )
        if named:
            issues.append(
                {
                    "code": "H_ROBOT_ACK_NAMES_OBJECT",
                    "severity": "major",
                    "turn_idx": turn_idx,
                    "message": "robot_ack should ask whether to proceed without naming the object",
                    "object_terms": named[:5],
                }
            )
    if tk == TURN_USER_ROBOT_ARRIVAL_REPLY and stripped:
        low = stripped.lower()
        object_terms: Set[str] = set()
        for ref in row.get("content_object_refs") or []:
            if not isinstance(ref, dict):
                continue
            cat = str(ref.get("category") or "").strip().lower()
            if cat:
                object_terms.add(cat)
            short = str(ref.get("short_referent") or "").strip().lower()
            for prefix in ("the ", "a ", "an "):
                if short.startswith(prefix):
                    short = short[len(prefix) :]
                    break
            if short:
                object_terms.add(short)
        named = sorted(
            term
            for term in object_terms
            if term and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", low)
        )
        if named:
            issues.append(
                {
                    "code": "H_ARRIVAL_REPLY_NAMES_OBJECT",
                    "severity": "major",
                    "turn_idx": turn_idx,
                    "message": "user_robot_arrival_reply should confirm the spot without naming the object",
                    "object_terms": named[:5],
                }
            )
    if tk == TURN_NAV_INSTRUCT and stripped:
        low = stripped.lower()
        if stripped.endswith("?") or low.startswith(("could you", "would you", "can you", "please ")):
            issues.append(
                {
                    "code": "H_NAV_NOT_IMPERATIVE",
                    "severity": "major",
                    "turn_idx": turn_idx,
                    "message": "nav_instruct should be a direct imperative, not a question/request",
                }
            )
        if re.search(r"\b(the\s+)?target\b", low):
            issues.append(
                {
                    "code": "H_NAV_VAGUE_TARGET",
                    "severity": "major",
                    "turn_idx": turn_idx,
                    "message": "nav_instruct should use a concrete referent, not 'the target'",
                }
            )
    if tk in (
        TURN_USER_ROBOT_ACK_REPLY,
        TURN_USER_ROBOT_ARRIVAL_REPLY,
        TURN_USER_OBSERVED_ROBOT_REPLY,
    ):
        word_count = len(re.findall(r"\b\w+\b", stripped))
        if stripped.endswith("?") or word_count > 18:
            issues.append(
                {
                    "code": "H_USER_ROBOT_REPLY_SHAPE",
                    "severity": "warning",
                    "turn_idx": turn_idx,
                    "message": "User reply to robot should be one short non-question answer",
                    "word_count": word_count,
                }
            )
    return issues


def validate_structured_turn_invariants(
    rows: List[Dict[str, Any]],
    *,
    speaker_pool: List[str],
    objects_by_id: Dict[str, Dict[str, Any]],
    fact_policy: str = FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL,
) -> Dict[str, Any]:
    """Rule checks that structured rows match generation invariants (speaker pool, oids, dynamic pairs)."""
    issues: List[Dict[str, Any]] = []
    pool_set = set(speaker_pool or [])
    robot_question_kinds = {
        TURN_ROBOT_CONFIRM,
        TURN_ROBOT_GOAL_CLARIFY,
        TURN_ROBOT_ACK,
        TURN_ROBOT_ARRIVAL,
        TURN_OBSERVED_ALONG_PATH,
    }

    def _dynamic_event_ids(t: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        """Returns (event_id, role) for first dynamic ref."""
        for fr in t.get("fact_refs") or []:
            if not isinstance(fr, dict) or fr.get("kind") != "dynamic":
                continue
            return str(fr.get("id") or ""), str(fr.get("dynamic_utterance_role") or "")
        return None, None

    misbelief_first_idx: Dict[str, int] = {}
    active_nav_goal: Optional[str] = None
    last_arrival_goal: Optional[str] = None
    for i, t in enumerate(rows):
        tk = str(t.get("turn_kind") or "")
        sp = str(t.get("speaker") or "")
        pid = t.get("speaker_person_id")
        gid = str(t.get("goal_id") or "")
        if tk == TURN_NAV_INSTRUCT and gid:
            active_nav_goal = gid
            last_arrival_goal = None
        elif tk == TURN_ROBOT_ARRIVAL and gid:
            if not active_nav_goal:
                issues.append(
                    {
                        "code": "STRUCT_ARRIVAL_WITHOUT_ACTIVE_NAV",
                        "severity": "critical",
                        "turn_idx": i,
                        "message": "robot_arrival appears before any active nav_instruct for that leg",
                        "arrival_goal_id": gid,
                    }
                )
            elif gid != active_nav_goal:
                issues.append(
                    {
                        "code": "STRUCT_ARRIVAL_GOAL_MISMATCH",
                        "severity": "critical",
                        "turn_idx": i,
                        "message": "robot_arrival goal_id does not match the most recent nav_instruct goal_id",
                        "arrival_goal_id": gid,
                        "active_nav_goal_id": active_nav_goal,
                    }
                )
            last_arrival_goal = gid
            active_nav_goal = None
        elif tk == TURN_USER_ROBOT_ARRIVAL_REPLY and gid:
            if last_arrival_goal and gid != last_arrival_goal:
                issues.append(
                    {
                        "code": "STRUCT_ARRIVAL_REPLY_GOAL_MISMATCH",
                        "severity": "critical",
                        "turn_idx": i,
                        "message": "user_robot_arrival_reply goal_id does not match the preceding robot_arrival goal_id",
                        "reply_goal_id": gid,
                        "arrival_goal_id": last_arrival_goal,
                    }
                )
        for oid in t.get("content_object_ids") or []:
            oids = str(oid)
            if oids and oids not in objects_by_id:
                issues.append(
                    {
                        "code": "STRUCT_UNKNOWN_CONTENT_OID",
                        "severity": "critical",
                        "turn_idx": i,
                        "message": "content_object_ids references unknown object_id",
                        "object_id": oids,
                    }
                )
        if tk in (TURN_ROBOT_INFO, TURN_OBSERVED_ALONG_PATH):
            vis_set = {str(x) for x in (t.get("visible_object_ids") or [])}
            missing_visible = [
                str(oid)
                for oid in (t.get("content_object_ids") or [])
                if str(oid) and str(oid) not in vis_set
            ]
            if missing_visible:
                issues.append(
                    {
                        "code": "STRUCT_OBSERVED_TURN_NOT_VISIBLE",
                        "severity": "major",
                        "turn_idx": i,
                        "message": "Observed/info turn content object is not visible at its waypoint",
                        "object_ids": missing_visible[:8],
                    }
                )
        if sp == "robot":
            if pid is not None:
                issues.append(
                    {
                        "code": "STRUCT_ROBOT_PERSON_ID",
                        "severity": "warning",
                        "turn_idx": i,
                        "message": "robot speaker should have speaker_person_id None",
                    }
                )
            if tk in robot_question_kinds:
                tx = (t.get("text") or "").strip()
                if tx and not tx.endswith("?"):
                    issues.append(
                        {
                            "code": "STRUCT_ROBOT_NOT_QUESTION",
                            "severity": "warning",
                            "turn_idx": i,
                            "message": "robot turn_kind expects final text ending with ?",
                            "turn_kind": tk,
                        }
                    )
        else:
            if (
                pid is not None
                and pool_set
                and str(pid) not in pool_set
            ):
                issues.append(
                    {
                        "code": "STRUCT_SPEAKER_NOT_IN_POOL",
                        "severity": "critical",
                        "turn_idx": i,
                        "message": "speaker_person_id not in sampled speaker pool",
                        "person_id": str(pid),
                    }
                )

        if fact_policy == FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL:
            nav_visual_kinds = {
                TURN_NAV_INSTRUCT,
                TURN_ROBOT_CONFIRM,
                TURN_ROBOT_GOAL_CLARIFY,
                TURN_USER_GOAL_CLARIFY,
                TURN_USER_PERCEPTUAL,
            }
            for fr in t.get("fact_refs") or []:
                if not isinstance(fr, dict):
                    continue
                kind = str(fr.get("kind") or "")
                if kind in ("social", "dynamic", "phase1_goal_anchor"):
                    continue
                if kind == "perceptual" and tk in nav_visual_kinds:
                    continue
                issues.append(
                    {
                        "code": "STRUCT_FACT_POLICY_VIOLATION",
                        "severity": "critical",
                        "turn_idx": i,
                        "message": (
                            "fact_policy nav_visual_observed_social allows perceptual facts only "
                            "for navigation/clarification turns; observed/recall/info/episodic turns must not use "
                            "perceptual or episodic fact_refs"
                        ),
                        "turn_kind": tk,
                        "fact_kind": kind,
                    }
                )

        eid, role = _dynamic_event_ids(t)
        if eid and role == "misbelief":
            misbelief_first_idx.setdefault(eid, i)

    for i, t in enumerate(rows):
        if t.get("temporal_note") != "dynamic_correction_after_misbelief":
            continue
        eid, role = _dynamic_event_ids(t)
        if not eid or role != "correction":
            issues.append(
                {
                    "code": "STRUCT_DYNAMIC_PAIR_REF",
                    "severity": "critical",
                    "turn_idx": i,
                    "message": "dynamic_correction_after_misbelief turn missing dynamic correction ref",
                }
            )
            continue
        if eid not in misbelief_first_idx:
            issues.append(
                {
                    "code": "STRUCT_DYNAMIC_NO_MISBELIEF",
                    "severity": "critical",
                    "turn_idx": i,
                    "message": "paired dynamic correction has no misbelief turn for same event id",
                    "event_id": eid,
                }
            )
            continue
        if misbelief_first_idx[eid] >= i:
            issues.append(
                {
                    "code": "STRUCT_DYNAMIC_ORDER",
                    "severity": "critical",
                    "turn_idx": i,
                    "message": "misbelief turn must appear before paired correction in dialogue order",
                    "event_id": eid,
                }
            )

    sev = {"critical": 0, "warning": 0, "info": 0}
    for it in issues:
        s = str(it.get("severity") or "info")
        if s in sev:
            sev[s] += 1
    return {"kind": "structured", "issues": issues, "summary": sev}


def validate_surface_rows_rules(
    rows: List[Dict[str, Any]],
    meta: Dict[str, Any],
    members: List[Dict[str, Any]],
    *,
    only_turn_indices: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Cheap checks for internal-id leakage and empty LLM surface (no API)."""
    oids = _all_object_ids_from_meta(meta)
    pids = _all_person_ids_from_members(members)
    issues: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        if only_turn_indices is not None and i not in only_turn_indices:
            continue
        issues.extend(
            _surface_validation_rule_issues_for_turn(
                i,
                row,
                oids,
                pids,
            )
        )
    sev = {"critical": 0, "warning": 0, "info": 0}
    for it in issues:
        s = str(it.get("severity") or "info")
        if s in sev:
            sev[s] += 1
    return {
        "kind": "rules",
        "issues": issues,
        "summary": sev,
    }


_SURFACE_AUDITOR_SYSTEM = """You audit spoken dialogue lines for grounding against the structured-turn JSON.

Each batch item includes: fact_refs, content_object_ids, visible_object_ids,
waypoint_start, temporal_note, optional prior_spoken (immediately preceding line in the episode, for
discourse only — do NOT treat prior_spoken as a fact source), and person_id_to_display_name / household_members.

For EACH turn in "batch", decide if "spoken" states or implies any CONCRETE fact
(people, objects, places, events, habits, spatial layout, ownership, nicknames, routines) that
is NOT reasonably entailed by fact_refs + content_object_ids (read together).

Visibility / temporal_note:
- If temporal_note is recall_may_desync_from_visible or recall_while_visible: the subject object may be
  off-screen; do not flag memory-style wording as unsupported solely because visible_object_ids omits it.
- If temporal_note is episode_info.observed_list or similar "along path" commentary: spoken should stay
  consistent with content_object_ids (focal object) and fact_refs; do not invent a different focal object.
- For other turns: if spoken strongly asserts direct perception of a specific object instance at THIS
  moment, prefer consistency with visible_object_ids and content_object_ids when those lists are non-empty.

Rules:
- Questions alone (no asserted facts): unsupported=false.
- Paraphrases, tone, hedging, or natural phrasing of the SAME grounded content: unsupported=false.
- Robot lines that only ask (?) without asserting new facts: unsupported=false.
- dynamic_misstatement: wrong claims matching incorrect_summary intent are OK (scripted mistake).
- dynamic_correction_after_misbelief: retracting the prior wrong line and stating correct_summary is OK.
- prior_spoken is for coherence only; new factual claims must still be supported by THIS turn's fields.

If "spoken" adds a new specific entity, detail, or claim vs grounding: unsupported=true with a short reason (English).

Output ONLY valid JSON: {"verdicts":[{"i":<int>,"unsupported":<bool>,"reason":<string>},...]}.
The verdicts array MUST have exactly one entry per turn in "batch", same order, i = 0..len(batch)-1.
reason must be "" when unsupported is false."""


def _parse_surface_auditor_response(raw: str, n: int) -> Optional[List[Dict[str, Any]]]:
    text = (raw or "").strip()
    if not text:
        return None
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if 0 <= s < e:
            try:
                data = json.loads(text[s : e + 1])
            except json.JSONDecodeError:
                return None
    if not isinstance(data, dict):
        return None
    verdicts = data.get("verdicts")
    if not isinstance(verdicts, list) or len(verdicts) != n:
        return None
    out: List[Dict[str, Any]] = []
    for j, v in enumerate(verdicts):
        if not isinstance(v, dict):
            return None
        if int(v.get("i", -1)) != j:
            return None
        out.append(
            {
                "i": j,
                "unsupported": bool(v.get("unsupported")),
                "reason": str(v.get("reason") or ""),
            }
        )
    return out


def llm_validate_surface_grounding(
    rows: List[Dict[str, Any]],
    *,
    api_key: str,
    model: str,
    person_context: Dict[str, Any],
    chunk_size: int = 5,
    usage_totals: Optional[OpenAIChatUsageTotals] = None,
    only_turn_indices: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Second-pass LLM: flag lines that assert facts beyond structured-turn grounding."""
    try:
        from openai import OpenAI
    except ImportError:
        return {
            "kind": "llm",
            "error": "openai package not installed",
            "issues": [],
            "summary": {"critical": 0, "warning": 0, "major": 0},
        }
    client = OpenAI(api_key=api_key)
    all_issues: List[Dict[str, Any]] = []
    n = len(rows)
    if only_turn_indices is not None:
        ordered = sorted(
            {int(i) for i in only_turn_indices if i is not None and 0 <= int(i) < n}
        )
        if not ordered:
            return {
                "kind": "llm",
                "issues": [],
                "summary": {"critical": 0, "warning": 0, "major": 0, "info": 0},
            }
        batch_starts: List[List[int]] = []
        k = 0
        while k < len(ordered):
            batch_starts.append(ordered[k : k + chunk_size])
            k += chunk_size
    else:
        batch_starts = [list(range(b, min(b + chunk_size, n))) for b in range(0, n, chunk_size)]

    for chunk_idx in batch_starts:
        batch = [rows[i] for i in chunk_idx]
        payload_turns: List[Dict[str, Any]] = []
        for j, idx in enumerate(chunk_idx):
            row = rows[idx]
            fr = row.get("fact_refs")
            if fr is None:
                fr_list: List[Any] = []
            elif isinstance(fr, list):
                fr_list = fr
            else:
                fr_list = [fr]
            prior_spoken = ""
            if idx > 0:
                prior_spoken = (rows[idx - 1].get("text") or "")[:]
            payload_turns.append(
                {
                    "i": j,
                    "global_turn_idx": idx,
                    "turn_kind": row.get("turn_type") or row.get("turn_kind"),
                    "speaker": row.get("speaker"),
                    "spoken": (row.get("text") or "")[:],
                    "fact_refs": fr_list,
                    "content_object_ids": list(row.get("content_object_ids") or [])[:],
                    "content_object_refs": list(row.get("content_object_refs") or [])[:],
                    "visible_object_ids": list(row.get("visible_object_ids") or [])[:],
                    "commanded_object_ids": list(row.get("commanded_object_ids") or [])[:],
                    "waypoint_start": row.get("waypoint_start"),
                    "waypoint_end": row.get("waypoint_end"),
                    "temporal_note": row.get("temporal_note"),
                    "prior_spoken": prior_spoken,
                }
            )
        user_obj: Dict[str, Any] = {"batch": payload_turns}
        user_obj["person_id_to_display_name"] = person_context.get("person_id_to_display_name", {})
        user_obj["household_members"] = person_context.get("household_members", [])
        user_msg = json.dumps(user_obj, ensure_ascii=False)
        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": _SURFACE_AUDITOR_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0,
            }
            _chat_completion_set_max_output(
                kwargs, model, min(4096, 200 * len(batch) + 200)
            )
            resp = client.chat.completions.create(**kwargs)
            if usage_totals is not None:
                usage_totals.add_from_chat_response(resp)
            content = (resp.choices[0].message.content or "").strip()
            parsed = _parse_surface_auditor_response(content, len(batch))
            if parsed is None:
                all_issues.append(
                    {
                        "code": "H_AUDITOR_PARSE",
                        "severity": "warning",
                        "turn_idx": chunk_idx[0],
                        "message": "LLM auditor returned invalid JSON for a batch",
                    }
                )
            else:
                for v in parsed:
                    if v.get("unsupported"):
                        gidx = chunk_idx[int(v["i"])]
                        all_issues.append(
                            {
                                "code": "H_LLM_UNGROUNDED",
                                "severity": "major",
                                "turn_idx": gidx,
                                "message": "Auditor: spoken line may assert facts beyond grounding",
                                "reason": (v.get("reason") or "")[:],
                            }
                        )
        except Exception as e:
            all_issues.append(
                {
                    "code": "H_AUDITOR_API",
                    "severity": "warning",
                    "turn_idx": chunk_idx[0],
                    "message": f"LLM auditor API error: {e}",
                }
            )
    sev = {"critical": 0, "warning": 0, "major": 0, "info": 0}
    for it in all_issues:
        s = str(it.get("severity") or "info")
        if s in sev:
            sev[s] += 1
    return {"kind": "llm", "issues": all_issues, "summary": sev}


def merge_surface_validation_after_repair(
    previous: Dict[str, Any],
    partial: Optional[Dict[str, Any]],
    repaired_turn_indices: Set[int],
) -> Dict[str, Any]:
    """
    Replace validation issues for repaired turn indices with ``partial`` results; keep other
    turns' issues from ``previous``. Assumes ``partial`` was produced with only those rows
    re-checked (rules + llm); structured payload is carried over from ``previous`` when absent.
    """
    if partial is None:
        return previous
    rep = {int(x) for x in repaired_turn_indices}

    def _turn_idx(it: Any) -> Optional[int]:
        if not isinstance(it, dict):
            return None
        try:
            return int(it["turn_idx"])
        except (KeyError, TypeError, ValueError):
            return None

    prev_issues = list(previous.get("combined_issues") or [])
    kept = [it for it in prev_issues if _turn_idx(it) is None or _turn_idx(it) not in rep]
    new_issues = list(partial.get("combined_issues") or [])
    merged = kept + new_issues
    sev = {"critical": 0, "warning": 0, "major": 0, "info": 0}
    for it in merged:
        s = str(it.get("severity") or "info")
        if s in sev:
            sev[s] += 1
    out: Dict[str, Any] = dict(previous)
    out["combined_issues"] = merged
    out["combined_summary"] = sev
    out["rules"] = partial.get("rules", out.get("rules"))
    out["llm"] = partial.get("llm", out.get("llm"))
    if partial.get("structured") is not None:
        out["structured"] = partial["structured"]
    return out


def run_surface_hallucination_validation(
    rows: List[Dict[str, Any]],
    meta: Dict[str, Any],
    members: List[Dict[str, Any]],
    id_to_name: Dict[str, str],
    *,
    mode: str,
    api_key: Optional[str],
    model: str,
    speaker_pool: Optional[List[str]] = None,
    objects_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    fact_policy: str = FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL,
    usage_totals: Optional[OpenAIChatUsageTotals] = None,
    only_turn_indices: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    mode: off | rules | llm | all
    Requires api_key for llm/all (llm part skipped with warning if missing).
    When speaker_pool and objects_by_id are set, also runs structured-turn invariant checks.

    only_turn_indices: when set, run rules + LLM auditor only on these row indices (repair
    follow-up); structured invariants are skipped (repair does not change structured fields).
    """
    mode = (mode or "off").strip().lower()
    if mode in ("", "off", "none", "false"):
        return None
    restrict: Optional[Set[int]] = None
    if only_turn_indices is not None:
        n = len(rows)
        restrict = {int(x) for x in only_turn_indices if x is not None and 0 <= int(x) < n}
    out: Dict[str, Any] = {"mode": mode, "rules": None, "llm": None, "structured": None}
    if mode in ("rules", "all"):
        out["rules"] = validate_surface_rows_rules(
            rows, meta, members, only_turn_indices=restrict
        )
    if mode in ("llm", "all"):
        if api_key:
            pc = build_llm_person_context(id_to_name, members)
            out["llm"] = llm_validate_surface_grounding(
                rows,
                api_key=api_key,
                model=model,
                person_context=pc,
                usage_totals=usage_totals,
                only_turn_indices=restrict,
            )
        else:
            out["llm"] = {
                "kind": "llm",
                "skipped": True,
                "reason": "no API key",
                "issues": [],
                "summary": {"critical": 0, "warning": 0, "major": 0},
            }
    if (
        restrict is None
        and speaker_pool is not None
        and objects_by_id is not None
        and mode in ("rules", "llm", "all")
    ):
        out["structured"] = validate_structured_turn_invariants(
            rows,
            speaker_pool=speaker_pool,
            objects_by_id=objects_by_id,
            fact_policy=fact_policy,
        )
    issues: List[Dict[str, Any]] = []
    if out.get("rules") and isinstance(out["rules"], dict):
        issues.extend(out["rules"].get("issues") or [])
    if out.get("llm") and isinstance(out["llm"], dict):
        issues.extend(out["llm"].get("issues") or [])
    if out.get("structured") and isinstance(out["structured"], dict):
        issues.extend(out["structured"].get("issues") or [])
    sev = {"critical": 0, "warning": 0, "major": 0, "info": 0}
    for it in issues:
        s = str(it.get("severity") or "info")
        if s in sev:
            sev[s] += 1
    out["combined_issues"] = issues
    out["combined_summary"] = sev
    return out


def surface_validation_has_blocking_issues(sv: Optional[Dict[str, Any]]) -> bool:
    """True if combined_summary has any critical or major issue."""
    if not sv:
        return False
    cs = sv.get("combined_summary") or {}
    return bool(cs.get("critical", 0) or cs.get("major", 0))


def blocking_indices_from_surface_validation(sv: Dict[str, Any]) -> Set[int]:
    """Indices (turn_idx) from combined_issues with severity major or critical."""
    out: Set[int] = set()
    for it in sv.get("combined_issues") or []:
        if not isinstance(it, dict):
            continue
        if str(it.get("severity") or "") not in ("major", "critical"):
            continue
        try:
            out.add(int(it["turn_idx"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def surface_validation_blocking_feedback_for_turn(
    sv: Dict[str, Any], turn_idx: int
) -> List[Dict[str, str]]:
    """
    Major/critical combined_issues for one turn_idx, compact dicts for the repair LLM
    (code, severity, message, reason).
    """
    out: List[Dict[str, str]] = []
    want = int(turn_idx)
    for it in sv.get("combined_issues") or []:
        if not isinstance(it, dict):
            continue
        if str(it.get("severity") or "") not in ("major", "critical"):
            continue
        try:
            if int(it["turn_idx"]) != want:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        out.append(
            {
                "code": str(it.get("code") or "")[:160],
                "severity": str(it.get("severity") or ""),
                "message": str(it.get("message") or "")[:900],
                "reason": str(it.get("reason") or "")[:900],
            }
        )
    return out


def surface_repair_llm_feedback_for_turn(
    sv: Dict[str, Any],
    turn_idx: int,
    *,
    raw_flagged_indices: Set[int],
) -> List[Dict[str, str]]:
    """
    Feedback list for per-turn repair LLM: real major/critical issues for this idx, else if this
    idx was only pulled in as a dynamic pair neighbor, a short synthetic explanation.
    """
    fb = surface_validation_blocking_feedback_for_turn(sv, turn_idx)
    if fb:
        return fb
    ti = int(turn_idx)
    if ti not in raw_flagged_indices:
        return [
            {
                "code": "REPAIR_DYNAMIC_PAIR",
                "severity": "major",
                "message": (
                    "This line was regenerated together with a neighboring turn that had a "
                    "major/critical validation issue (dynamic misstatement / correction pairing)."
                ),
                "reason": (
                    "Keep the wrong-then-correct scripted flow coherent with the repaired neighbor; "
                    "stay within this turn's fact_refs."
                ),
            }
        ]
    return []


_SURFACE_REPAIR_SYSTEM = """You revise spoken dialogue lines for a home robot navigation episode.

The user JSON has:
- "validation_feedback": surface-validation issues with severity critical or major (code, turn_idx,
  message, reason) — address each by fixing the corresponding line(s).
- "turns": one entry per line index with grounding for that turn only.

TASK: output a FULL replacement transcript for ALL turns, same count and order as "turns".
Rewrite lines so validation issues are resolved while every line stays entailed by that turn's
fact_refs + content_object_ids + visible_object_ids + temporal_note
(same grounding contract as generation; content_desc_hint/template_hint are not model inputs).

Rules:
- Spoken words only per array entry (no "Name:" prefix).
- Robot speakers: follow turn_kind (usually one short question ending with ? when the template is a question).
- Humans: natural I/me for self; never output raw object_id or person_id tokens or phase1_*.
- Do not invent new concrete entities or events beyond the grounding fields.
- If feedback seems overly strict, minimally rephrase to satisfy grounding while keeping intent.

Output ONLY valid JSON: {"lines":["...","...",...]} — lines.length MUST equal the turns array length."""


def llm_repair_surface_from_validation(
    rows: List[Dict[str, Any]],
    surface_validation: Dict[str, Any],
    *,
    api_key: str,
    model: str,
    person_context: Dict[str, Any],
    usage_totals: Optional[OpenAIChatUsageTotals] = None,
) -> Optional[List[str]]:
    """One API call: rewrite all lines using validation feedback. None on failure or empty feedback.

    CLI --surface_validate_repair uses per-turn regeneration instead; this remains for callers
    that want a single batch rewrite.
    """
    try:
        from openai import OpenAI
    except ImportError:
        return None
    n = len(rows)
    if n == 0:
        return []
    issues_in = [
        x
        for x in (surface_validation.get("combined_issues") or [])
        if str(x.get("severity")) in ("critical", "major")
    ]
    if not issues_in:
        return None
    turn_payload: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        fr = row.get("fact_refs")
        if fr is None:
            fr_list: List[Any] = []
        elif isinstance(fr, list):
            fr_list = fr
        else:
            fr_list = [fr]
        turn_payload.append(
            {
                "i": i,
                "speaker": row.get("speaker"),
                "turn_kind": row.get("turn_type") or row.get("turn_kind"),
                "current_spoken": (row.get("text") or "")[:1500],
                "fact_refs": fr_list,
                "content_object_ids": list(row.get("content_object_ids") or [])[:24],
                "content_object_refs": list(row.get("content_object_refs") or [])[:24],
                "visible_object_ids": list(row.get("visible_object_ids") or [])[:48],
                "commanded_object_ids": list(row.get("commanded_object_ids") or [])[:16],
                "temporal_note": row.get("temporal_note"),
                "waypoint_start": row.get("waypoint_start"),
            }
        )
    user_obj: Dict[str, Any] = {
        "turns": turn_payload,
        "validation_feedback": issues_in,
    }
    user_obj["person_id_to_display_name"] = person_context.get("person_id_to_display_name", {})
    user_obj["household_members"] = person_context.get("household_members", [])
    user_msg = json.dumps(user_obj, ensure_ascii=False)
    client = OpenAI(api_key=api_key)
    est_out = 32 * n + 800
    max_out = min(16384, max(2048, est_out))
    try:
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": _SURFACE_REPAIR_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.25,
        }
        _chat_completion_set_max_output(kwargs, model, max_out)
        resp = client.chat.completions.create(**kwargs)
        if usage_totals is not None:
            usage_totals.add_from_chat_response(resp)
        text = (resp.choices[0].message.content or "").strip()
        return _parse_whole_dialogue_response(text, n)
    except Exception as e:
        _llm_warn_api(e)
        return None


def apply_repaired_surface_lines(rows: List[Dict[str, Any]], new_lines: List[str]) -> None:
    """In-place: set text from new_lines; skip empty strings to avoid wiping a turn."""
    for i, row in enumerate(rows):
        if i >= len(new_lines):
            break
        tx = (new_lines[i] or "").strip()
        if tx:
            row["text"] = tx
            _apply_speaker_self_reference_rewrite(row)


def merge_structured_with_enriched_turns(
    structured_turns: List[Dict[str, Any]],
    turns_enriched: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Build rows compatible with run_surface_hallucination_validation / strip_internal_fields:
    structured fields (turn_kind, fact_refs, content_desc_hint, …) plus enriched timing/text.
    """
    if len(structured_turns) != len(turns_enriched):
        raise ValueError(
            f"structured_turns ({len(structured_turns)}) and turns ({len(turns_enriched)}) length mismatch"
        )
    rows: List[Dict[str, Any]] = []
    for st, tu in zip(structured_turns, turns_enriched):
        row = dict(st)
        for k, v in tu.items():
            row[k] = v
        tk = st.get("turn_kind")
        if tk:
            row["turn_kind"] = tk
            row["turn_type"] = tk
        rows.append(row)
    return rows


def expand_surface_repair_indices(
    rows: List[Dict[str, Any]],
    indices: Set[int],
) -> List[int]:
    """
    If a dynamic_correction is (re)generated, include its paired dynamic_misstatement (prior line),
    and vice versa, so prior_dialogue still contains the intentional wrong line for corrections.
    """
    s = set(indices)
    n = len(rows)

    def _kind(i: int) -> str:
        if i < 0 or i >= n:
            return ""
        r = rows[i]
        return str(r.get("turn_kind") or r.get("turn_type") or "")

    for i in list(s):
        tk = _kind(i)
        if tk == TURN_DYNAMIC_CORRECTION and i > 0 and _kind(i - 1) == TURN_DYNAMIC_MISSTATEMENT:
            s.add(i - 1)
        if tk == TURN_DYNAMIC_MISSTATEMENT and i + 1 < n and _kind(i + 1) == TURN_DYNAMIC_CORRECTION:
            s.add(i + 1)
    return sorted(s)


def surface_regenerate_one_turn_text(
    rows: List[Dict[str, Any]],
    idx: int,
    *,
    api_key: str,
    model: str,
    person_context: Dict[str, Any],
    member_style: Dict[str, str],
    usage_totals: Optional[OpenAIChatUsageTotals] = None,
    force_llm_for_robot_template_kinds: bool = True,
    surface_validation_feedback: Optional[List[Dict[str, str]]] = None,
) -> Optional[str]:
    """
    Regenerate spoken text for one turn using the same routing as turns_to_dialogue_rows
    (per-turn LLM). rows[:idx] must reflect the latest text for prior_dialogue.

    When force_llm_for_robot_template_kinds is True, robot turns that would otherwise skip the LLM
    still go through the LLM so repair can fix grounding issues on e.g. robot_info.

    surface_validation_feedback: optional compact issues for this turn_idx (major/critical);
    passed into the LLM as why this line is being rewritten.
    """
    if idx < 0 or idx >= len(rows):
        return None
    t = rows[idx]
    ms = member_style or {}
    persona_line = ""
    pid = t.get("speaker_person_id")
    if pid and str(pid) in ms:
        persona_line = f"Speech style hint: {ms[str(pid)]}"
    prior = _build_prior_dialogue_for_llm(rows[:idx], LLM_PRIOR_DIALOGUE_MAX_TURNS)
    tk = t.get("turn_kind") or t.get("turn_type")
    turn_in = dict(t)
    turn_in["turn_kind"] = tk
    robot_llm_kinds = {
        TURN_ROBOT_ACK,
        TURN_ROBOT_ARRIVAL,
        TURN_ROBOT_CONFIRM,
        TURN_OBSERVED_ALONG_PATH,
        TURN_ROBOT_GOAL_CLARIFY,
    }
    if t.get("speaker") == "robot":
        use_llm_robot = tk in robot_llm_kinds or bool(force_llm_for_robot_template_kinds)
        if use_llm_robot:
            if tk not in robot_llm_kinds:
                rob_persona = (
                    "Robot: one or two very short lines matching turn_kind; stay within fact_refs and structural fields. "
                    "When the turn should be a question (e.g. robot_arrival, robot_ack), output exactly one question ending with ?."
                )
            else:
                rob_persona = (
                    "Robot: exactly one short question ending with ?. "
                    "Use fact_refs only to know what to ask about; do not assert those facts as true—ask."
                )
                if tk == TURN_ROBOT_GOAL_CLARIFY:
                    rob_persona += " Ask for one missing detail about the navigation target."
                elif tk == TURN_ROBOT_CONFIRM:
                    rob_persona += " Confirm intent in question form."
                elif tk == TURN_ROBOT_ACK:
                    rob_persona += (
                        " Ask whether to proceed using generic wording. "
                        "Do not name, describe, or paraphrase the navigation target."
                    )
                elif tk == TURN_ROBOT_ARRIVAL:
                    rob_persona += (
                        " Ask whether the robot is at the right place using generic wording. "
                        "Do not name, describe, or paraphrase the destination."
                    )
            if prior:
                rob_persona += (
                    " If prior_dialogue is present, phrase naturally without breaking robot constraints."
                )
            out = llm_surface_utterance(
                turn=turn_in,
                persona_line=rob_persona,
                api_key=api_key,
                model=model,
                person_context=person_context,
                prior_dialogue=prior or None,
                usage_totals=usage_totals,
                surface_validation_feedback=surface_validation_feedback or None,
            )
            return (out or "").strip() or None
        fb = _fallback_surface_from_hints(t)
        return fb or None
    pl = persona_line or "Natural household user."
    if tk == TURN_NAV_INSTRUCT:
        pl += (
            " This line must be a direct navigation command (imperative: Head to … / Go to …); "
            "not a polite question or \"Could you please\" request to the robot."
        )
    if prior:
        pl += " Continue naturally from prior_dialogue when helpful."
    out = llm_surface_utterance(
        turn=turn_in,
        persona_line=pl,
        api_key=api_key,
        model=model,
        person_context=person_context,
        prior_dialogue=prior or None,
        usage_totals=usage_totals,
        surface_validation_feedback=surface_validation_feedback or None,
    )
    return (out or "").strip() or None


def strip_internal_fields_for_timeline(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep fields compatible with build_unified_timeline + downstream."""
    out = []
    for r in rows:
        o = {
            "speaker": r["speaker"],
            "text": r["text"],
            "turn_type": r.get("turn_type"),
            "phase": r.get("phase", 1),
            "goal_id": r.get("goal_id"),
            "waypoint_start": r["waypoint_start"],
            "waypoint_end": r["waypoint_end"],
            "path_pose_index_start": r["waypoint_start"],
            "path_pose_index_end": r["waypoint_end"],
        }
        # Optional debug payload for researchers
        if r.get("fact_refs") is not None:
            o["fact_refs"] = r["fact_refs"]
        if r.get("visible_object_ids") is not None:
            o["visible_object_ids"] = r["visible_object_ids"]
        if r.get("commanded_object_ids") is not None:
            o["commanded_object_ids"] = r["commanded_object_ids"]
        if r.get("content_object_ids") is not None:
            o["content_object_ids"] = r["content_object_ids"]
        if r.get("content_object_refs") is not None:
            o["content_object_refs"] = r["content_object_refs"]
        if r.get("speaker_person_id") is not None:
            o["speaker_person_id"] = r["speaker_person_id"]
        if r.get("temporal_note"):
            o["temporal_note"] = r["temporal_note"]
        if r.get("content_desc_hint"):
            o["content_desc_hint"] = r["content_desc_hint"]
        out.append(o)
    return out


def build_dialogue_only_payload(
    *,
    episode_name: str,
    scene_id: Any,
    episode_id: Any,
    turns_enriched: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Slim export: spoken lines + light timing (no path poses, fact_refs, or structured_turns)."""
    slim: List[Dict[str, Any]] = []
    for t in turns_enriched:
        entry: Dict[str, Any] = {
            "speaker": t.get("speaker"),
            "text": (t.get("text") or "").strip(),
            "turn_type": t.get("turn_type"),
            "phase": t.get("phase", 1),
        }
        if t.get("goal_id") is not None:
            entry["goal_id"] = t.get("goal_id")
        if t.get("speaker_person_id") is not None:
            entry["speaker_person_id"] = t.get("speaker_person_id")
        for k in (
            "frame_start",
            "frame_end",
            "time_start_s",
            "time_end_s",
            "path_pose_index_start",
            "path_pose_index_end",
        ):
            if k in t:
                entry[k] = t[k]
        slim.append(entry)
    return {
        "schema_version": 1,
        "kind": "dialogue_only",
        "episode": episode_name,
        "scene_id": scene_id,
        "episode_id": episode_id,
        "num_turns": len(slim),
        "turns": slim,
    }


def turns_enriched_to_transcript_txt(turns_enriched: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for t in turns_enriched:
        sp = t.get("speaker")
        tx = (t.get("text") or "").strip()
        if sp is None and not tx:
            continue
        name = sp if sp is not None else "?"
        lines.append(f"{name}: {tx}")
    return "\n".join(lines) + ("\n" if lines else "")


def dialogue_export_paths(episode_stem: str, out_dir: Path) -> Tuple[Path, Path]:
    return out_dir / f"{episode_stem}_dialogue.json", out_dir / f"{episode_stem}_dialogue.txt"


def dialogue_metadata_output_path(ep_dir: Path, out_dir_arg: Optional[str]) -> Path:
    """Path for dialogue_metadata.json (mirrors main() write logic)."""
    if out_dir_arg is None:
        return ep_dir / "dialogue_metadata.json"
    out_dir = Path(out_dir_arg).resolve()
    return out_dir / f"{ep_dir.name}_dialogue_metadata.json"


def truncate_structured_turns_preserving_bundles(
    structured: List[Dict[str, Any]],
    cap: int,
) -> List[Dict[str, Any]]:
    """Cap by prefix, then remove trailing rows that require a following paired response."""
    if cap <= 0 or len(structured) <= cap:
        return structured
    out = list(structured[:cap])
    needs_following = {
        TURN_ROBOT_ACK,
        TURN_ROBOT_ARRIVAL,
        TURN_ROBOT_CONFIRM,
        TURN_ROBOT_GOAL_CLARIFY,
        TURN_OBSERVED_ALONG_PATH,
        TURN_DYNAMIC_MISSTATEMENT,
    }
    while out:
        tk = str(out[-1].get("turn_kind") or out[-1].get("turn_type") or "")
        if tk not in needs_following:
            break
        if tk == TURN_OBSERVED_ALONG_PATH and out[-1].get("speaker") != "robot":
            break
        out.pop()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate dialogue from episode_object_social_metadata_with_perceptual.json"
    )
    parser.add_argument("--episode_dir", type=str, default=None)
    parser.add_argument("--benchmark_dir", type=str, default=None)
    parser.add_argument(
        "--profiles_dir",
        type=str,
        default=None,
        help="Scene profiles root (default: SCRIPT_DIR/scene_memory_profiles)",
    )
    parser.add_argument("--out_dir", type=str, default=None)
    # Python <3.9: no BooleanOptionalAction; use paired flags + set_defaults.
    parser.set_defaults(overwrite_dialogue=True)
    parser.add_argument(
        "--overwrite-dialogue",
        dest="overwrite_dialogue",
        action="store_true",
        help="Regenerate dialogue even when the output file already exists (default).",
    )
    parser.add_argument(
        "--no-overwrite-dialogue",
        dest="overwrite_dialogue",
        action="store_false",
        help=(
            "Skip an episode when its dialogue_metadata.json (or --out_dir output) already exists; "
            "saves time/API on large --benchmark_dir runs."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        metavar="N",
        dest="max_turns",
        help=(
            "After structured_turns are built, keep at most the first N turns in order. "
            "Omit or use N<=0 for no cap. Truncates mid-episode if needed; mentioned_object_ids are recomputed."
        ),
    )
    parser.add_argument(
        "--max_speakers",
        type=int,
        default=0,
        help=(
            "Max household members (from scene household_persona) who may speak as humans. "
            "0 = no cap, all members eligible. N>=1 = pick N members at random (--seed). "
            "Default: 3."
        ),
    )
    parser.add_argument(
        "--max_info_turns",
        type=int,
        default=6,
        help="Cap on landmark (non-phase1) info turns; combined with --min_info_turns",
    )
    parser.add_argument(
        "--min_info_turns",
        type=int,
        default=2,
        help="Minimum landmark info turns (if enough non-phase1 objects exist)",
    )
    parser.set_defaults(include_dynamic=True)
    parser.add_argument(
        "--no-include_dynamic",
        dest="include_dynamic",
        action="store_false",
        help="Do not emit turns from dynamic_candidates (default: include every candidate)",
    )
    parser.add_argument(
        "--include_dynamic",
        dest="include_dynamic",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--max_dynamic_turns",
        type=int,
        default=8,
        help=(
            "Cap structured rows from dynamic_candidates (misstatement+correction counts as 2). "
            "0 = emit none; -1 = no cap; N>0 = at most N rows total (default: 4)."
        ),
    )
    parser.add_argument(
        "--min_asides_per_leg",
        type=int,
        default=4,
        help=(
            "Minimum sampled non-navigation aside rows to keep between a nav_instruct and its "
            "robot_arrival when enough candidate aside rows exist (default: 4)."
        ),
    )
    parser.add_argument(
        "--max_asides_per_leg",
        type=int,
        default=8,
        help=(
            "Maximum sampled non-navigation aside rows allowed between a nav_instruct and its "
            "robot_arrival (dynamic correction pairs count as 2; -1 disables; default: 8)."
        ),
    )
    parser.add_argument(
        "--fact_policy",
        type=str,
        default=FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL,
        choices=(FACT_POLICY_NAV_VISUAL_OBSERVED_SOCIAL, FACT_POLICY_LEGACY),
        help=(
            "Structured fact selection policy. "
            "nav_visual_observed_social (default): use perceptual facts only for navigation/"
            "clarification/phase1 target-identification turns; observed, recall, post-arrival, "
            "and non-phase1 info turns use social facts only; episodic dialogue is suppressed. "
            "legacy: previous mixed social/perceptual/episodic behavior."
        ),
    )
    parser.add_argument("--recall_probability", type=float, default=0.6)
    parser.add_argument(
        "--min_recalls_per_goal",
        type=int,
        default=0,
        help="Minimum recall/info turns about other objects per phase1 goal",
    )
    parser.add_argument(
        "--max_recalls_per_goal",
        type=int,
        default=2,
        help="Maximum recall turns per goal (extras beyond min gated by --recall_probability)",
    )
    parser.add_argument(
        "--robot_confirm_probability",
        type=float,
        default=0.0,
        help="Chance of robot confirm + user yes after each nav instruct (default: 0 = disabled; set >0 to enable)",
    )
    parser.add_argument(
        "--goal_robot_clarify_probability",
        type=float,
        default=0.18,
        help="Chance per phase1 goal: robot asks one clarifying question + user answer (default: 0.18)",
    )
    parser.add_argument(
        "--robot_arrival_probability",
        type=float,
        default=1.0,
        help="Chance per phase1 goal of robot_arrival + user reply at the goal waypoint (default: 1.0 = always; robot asks if this is the right place; 0 disables)",
    )
    parser.add_argument(
        "--post_arrival_comment_probability",
        type=float,
        default=0.5,
        help="Chance of user post-arrival comment at goal waypoint",
    )
    parser.add_argument(
        "--user_perceptual_detail_probability",
        type=float,
        default=0.45,
        help="Chance of extra perceptual-detail user line right after nav instruct",
    )
    parser.add_argument(
        "--episodic_turns_budget",
        type=int,
        default=8,
        help="Max turns sourced from episodic_facts (order/anchor/relative/frequency)",
    )
    parser.add_argument(
        "--observed_list_max_turns",
        type=int,
        default=8,
        help="Max dialogue turns from episode_info.observed_list (0 disables; default: 8)",
    )
    # Python <3.9: no BooleanOptionalAction; use paired flags + set_defaults.
    parser.set_defaults(observed_list_require_valid=True)
    parser.add_argument(
        "--observed_list_require_valid",
        dest="observed_list_require_valid",
        action="store_true",
        help="Only use observed_list rows with valid_observation true (default: true)",
    )
    parser.add_argument(
        "--no-observed_list_require_valid",
        dest="observed_list_require_valid",
        action="store_false",
        help="Include observed_list rows even when valid_observation is false",
    )
    parser.add_argument(
        "--observed_include_phase1",
        action="store_true",
        help="Also emit turns for phase1 goal objects if they appear in observed_list",
    )
    parser.add_argument(
        "--observed_robot_comment_probability",
        type=float,
        default=0.04,
        help="Fraction of observed_list turns spoken by the robot (default: 0.04)",
    )
    parser.add_argument("--use_llm", action="store_true")
    parser.add_argument(
        "--llm_whole_dialogue",
        action="store_true",
        help="With --use_llm: one API call for all lines (JSON lines[]); falls back to per-turn LLM on failure",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-5.4-mini",
        help=(
            "OpenAI chat model id (e.g. gpt-5.4-mini, gpt-5.4, gpt-4.1-mini, gpt-4.1, gpt-4o-mini). "
            "gpt-5.* omits max_tokens on completions (see _chat_completion_set_max_output); other models use max_tokens."
        ),
    )
    parser.add_argument("--openai_api_key", type=str, default=None)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--start_datetime", type=str, default=None)
    parser.add_argument(
        "--save_dialogue_json",
        action="store_true",
        help="Also write {episode}_dialogue.json (speaker, text, turn_type, timing only)",
    )
    parser.add_argument(
        "--save_dialogue_txt",
        action="store_true",
        help="Also write {episode}_dialogue.txt (one line per turn: Speaker: text)",
    )
    parser.add_argument(
        "--surface_validate",
        type=str,
        default="off",
        choices=("off", "rules", "llm", "all"),
        help=(
            "After dialogue text is finalized: off | rules (internal id / markdown / empty LLM + "
            "structured-turn invariants) | llm (auditor + structured invariants) | all. "
            "Results go into dialogue_metadata.json and a sidecar *_surface_validation.json."
        ),
    )
    parser.add_argument(
        "--surface_validate_fail_on_issue",
        action="store_true",
        help="Exit with code 1 if any critical or major surface_validation issue is reported.",
    )
    parser.add_argument(
        "--no_surface_validation_sidecar",
        action="store_true",
        help="With --surface_validate: do not write {episode}_surface_validation.json (metadata still includes it).",
    )
    parser.add_argument(
        "--surface_validate_repair",
        action="store_true",
        help=(
            "When --surface_validate is on and --use_llm: if critical/major issues remain, "
            "re-LLM only those turns (plus dynamic_misstatement/correction pairs when needed), "
            "then re-validate (up to --surface_validate_repair_max times)."
        ),
    )
    parser.add_argument(
        "--surface_validate_repair_max",
        type=int,
        default=3,
        help="Max repair rounds after blocking surface validation (default: 3).",
    )
    args = parser.parse_args()
    if args.max_recalls_per_goal < args.min_recalls_per_goal:
        args.max_recalls_per_goal = args.min_recalls_per_goal
    if args.max_info_turns < args.min_info_turns:
        args.max_info_turns = args.min_info_turns
    if args.max_asides_per_leg >= 0 and args.max_asides_per_leg < args.min_asides_per_leg:
        args.max_asides_per_leg = args.min_asides_per_leg
    args.observed_robot_comment_probability = min(
        1.0, max(0.0, float(args.observed_robot_comment_probability))
    )
    args.goal_robot_clarify_probability = min(
        1.0, max(0.0, float(args.goal_robot_clarify_probability))
    )
    args.robot_arrival_probability = min(1.0, max(0.0, float(args.robot_arrival_probability)))

    if args.episode_dir:
        ep_dirs = [Path(args.episode_dir).resolve()]
    elif args.benchmark_dir:
        bench = Path(args.benchmark_dir).resolve()
        ep_dirs = sorted(
            d
            for d in bench.iterdir()
            if d.is_dir()
            and (d / "episode_info.json").is_file()
            and (d / "episode_object_social_metadata_with_perceptual.json").is_file()
        )
    else:
        parser.error("Provide --episode_dir or --benchmark_dir")

    profiles_dir = Path(args.profiles_dir or (SCRIPT_DIR / "scene_memory_profiles")).resolve()
    api_key = resolve_openai_api_key(args.openai_api_key)
    if args.llm_whole_dialogue and not args.use_llm:
        print(
            "Warning: --llm_whole_dialogue requires --use_llm; whole-batch mode disabled.",
            file=sys.stderr,
        )

    if args.use_llm:
        if not api_key:
            print(
                "Warning: --use_llm but no OpenAI API key found. Set OPENAI_API_KEY, "
                "use --openai_api_key KEY, or place the key in "
                f"{OPENAI_KEY_FILE} (see openai_key_loader.py for ~/.openai_api_key and cwd .openai_key). "
                "Continuing with template-only dialogue.",
                file=sys.stderr,
            )
        else:
            try:
                import openai  # noqa: F401
            except ImportError:
                print(
                    "Warning: --use_llm but the 'openai' package is not installed; "
                    "pip install openai. Continuing with template-only dialogue.",
                    file=sys.stderr,
                )

    exit_due_surface = False
    benchmark_llm_usage = OpenAIChatUsageTotals()
    for ep_dir in ep_dirs:
        out_json = dialogue_metadata_output_path(ep_dir, args.out_dir)
        if not args.overwrite_dialogue and out_json.is_file():
            print(
                f"Skip (dialogue exists, use --overwrite-dialogue to regenerate): "
                f"{ep_dir.name} -> {out_json}",
                file=sys.stderr,
            )
            continue
        surface_validation: Optional[Dict[str, Any]] = None
        llm_usage: Optional[OpenAIChatUsageTotals] = (
            OpenAIChatUsageTotals() if (args.use_llm and api_key) else None
        )
        h = int(hashlib.md5(ep_dir.name.encode("utf-8")).hexdigest()[:8], 16) % 10000
        rng = random.Random(args.seed + h)
        try:
            ep_info, meta = load_episode_bundle(ep_dir)
        except FileNotFoundError as e:
            print(f"Skip: {e}", file=sys.stderr)
            continue

        scene_id = meta.get("scene_id") or ep_info.get("scene_id") or ep_dir.name.split("_")[0]
        id_to_name, members = load_household_persona(profiles_dir, str(scene_id))
        member_ids = [m.get("person_id") for m in members if m.get("person_id")]

        objects_by_id = index_objects(meta)
        structured, speaker_pool = build_structured_turns(
            ep_info,
            meta,
            objects_by_id,
            id_to_name,
            member_ids,
            rng,
            max_info_turns=args.max_info_turns,
            min_info_turns=args.min_info_turns,
            include_dynamic=args.include_dynamic,
            max_dynamic_turns=int(args.max_dynamic_turns),
            recall_probability=args.recall_probability,
            min_recalls_per_goal=max(0, args.min_recalls_per_goal),
            max_recalls_per_goal=max(0, args.max_recalls_per_goal),
            robot_confirm_probability=args.robot_confirm_probability,
            post_arrival_comment_probability=args.post_arrival_comment_probability,
            user_perceptual_detail_probability=args.user_perceptual_detail_probability,
            episodic_turns_budget=max(0, args.episodic_turns_budget),
            observed_list_max_turns=max(0, args.observed_list_max_turns),
            observed_list_require_valid=bool(args.observed_list_require_valid),
            observed_include_phase1=bool(args.observed_include_phase1),
            observed_robot_comment_probability=args.observed_robot_comment_probability,
            goal_robot_clarify_probability=args.goal_robot_clarify_probability,
            robot_arrival_probability=args.robot_arrival_probability,
            max_speakers=max(0, args.max_speakers),
            fact_policy=str(args.fact_policy),
            min_asides_per_leg=int(args.min_asides_per_leg),
            max_asides_per_leg=int(args.max_asides_per_leg),
        )
        if not structured:
            print(f"Skip (no turns): {ep_dir.name}", file=sys.stderr)
            continue

        cap_turns = getattr(args, "max_turns", None)
        if cap_turns is not None and int(cap_turns) > 0:
            cap = int(cap_turns)
            n_struct = len(structured)
            if n_struct > cap:
                structured = truncate_structured_turns_preserving_bundles(structured, cap)
                _refresh_mentioned_object_ids(structured)
                print(
                    f"[max_turns] {ep_dir.name}: truncated structured_turns {n_struct} -> {len(structured)} (cap={cap}, bundle-safe)",
                    file=sys.stderr,
                )

        rows = turns_to_dialogue_rows(
            structured,
            args.use_llm,
            api_key if args.use_llm else None,
            args.llm_model,
            id_to_name,
            members,
            llm_whole_dialogue=bool(args.use_llm and api_key and args.llm_whole_dialogue),
            usage_totals=llm_usage,
        )
        surface_validation = run_surface_hallucination_validation(
            rows,
            meta,
            members,
            id_to_name,
            mode=str(args.surface_validate),
            api_key=api_key,
            model=args.llm_model,
            speaker_pool=speaker_pool,
            objects_by_id=objects_by_id,
            fact_policy=str(args.fact_policy),
            usage_totals=llm_usage,
        )
        surface_validation_repair_log: List[Dict[str, Any]] = []
        if (
            args.surface_validate_repair
            and args.use_llm
            and api_key
            and surface_validation
            and str(args.surface_validate) != "off"
            and surface_validation_has_blocking_issues(surface_validation)
        ):
            person_ctx = build_llm_person_context(id_to_name, members)
            member_style: Dict[str, str] = {}
            for m in members:
                pid = m.get("person_id")
                if pid:
                    member_style[str(pid)] = str(m.get("speech_style") or "")
            repair_max = max(0, int(args.surface_validate_repair_max))
            for attempt in range(repair_max):
                if not surface_validation_has_blocking_issues(surface_validation):
                    break
                pre_cs = dict(surface_validation.get("combined_summary") or {})
                raw_idx = blocking_indices_from_surface_validation(surface_validation)
                if not raw_idx:
                    surface_validation_repair_log.append(
                        {
                            "attempt": attempt + 1,
                            "status": "no_turn_indices",
                            "before_summary": pre_cs,
                        }
                    )
                    print(
                        f"[surface_validate_repair] {ep_dir.name}: attempt {attempt + 1} "
                        "blocking summary but no turn_idx on issues; stopping repair.",
                        file=sys.stderr,
                    )
                    break
                expanded = expand_surface_repair_indices(rows, raw_idx)
                sv_before_regen = surface_validation
                n_ok = 0
                for idx in expanded:
                    fb = surface_repair_llm_feedback_for_turn(
                        surface_validation,
                        idx,
                        raw_flagged_indices=raw_idx,
                    )
                    new_text = surface_regenerate_one_turn_text(
                        rows,
                        idx,
                        api_key=api_key,
                        model=args.llm_model,
                        person_context=person_ctx,
                        member_style=member_style,
                        usage_totals=llm_usage,
                        force_llm_for_robot_template_kinds=True,
                        surface_validation_feedback=fb or None,
                    )
                    if new_text:
                        rows[idx]["text"] = new_text
                        _apply_speaker_self_reference_rewrite(rows[idx])
                        n_ok += 1
                if n_ok == 0:
                    surface_validation_repair_log.append(
                        {
                            "attempt": attempt + 1,
                            "status": "repair_failed_or_empty",
                            "before_summary": pre_cs,
                            "raw_indices": sorted(raw_idx),
                            "expanded_indices": expanded,
                        }
                    )
                    print(
                        f"[surface_validate_repair] {ep_dir.name}: attempt {attempt + 1} "
                        "failed (no non-empty per-turn LLM outputs).",
                        file=sys.stderr,
                    )
                    break
                sv_partial = run_surface_hallucination_validation(
                    rows,
                    meta,
                    members,
                    id_to_name,
                    mode=str(args.surface_validate),
                    api_key=api_key,
                    model=args.llm_model,
                    speaker_pool=speaker_pool,
                    objects_by_id=objects_by_id,
                    fact_policy=str(args.fact_policy),
                    usage_totals=llm_usage,
                    only_turn_indices=set(expanded),
                )
                surface_validation = merge_surface_validation_after_repair(
                    sv_before_regen,
                    sv_partial,
                    set(expanded),
                )
                post_cs = (
                    dict(surface_validation.get("combined_summary") or {})
                    if surface_validation
                    else {}
                )
                surface_validation_repair_log.append(
                    {
                        "attempt": attempt + 1,
                        "status": "ok",
                        "before_summary": pre_cs,
                        "after_summary": post_cs,
                        "raw_indices": sorted(raw_idx),
                        "expanded_indices": expanded,
                        "regenerated_turns": n_ok,
                    }
                )
                print(
                    f"[surface_validate_repair] {ep_dir.name}: attempt {attempt + 1} "
                    f"regenerated={n_ok}/{len(expanded)} turn(s) "
                    f"critical={post_cs.get('critical', 0)} major={post_cs.get('major', 0)} "
                    f"warning={post_cs.get('warning', 0)}",
                    file=sys.stderr,
                )
                if surface_validation and not surface_validation_has_blocking_issues(
                    surface_validation
                ):
                    break

        if surface_validation is not None:
            cs = surface_validation.get("combined_summary") or {}
            print(
                f"[surface_validate] {ep_dir.name}: "
                f"critical={cs.get('critical', 0)} major={cs.get('major', 0)} "
                f"warning={cs.get('warning', 0)} mode={surface_validation.get('mode')}",
                file=sys.stderr,
            )
            if args.surface_validate_fail_on_issue and (
                cs.get("critical", 0) or cs.get("major", 0)
            ):
                exit_due_surface = True

        if llm_usage is not None and llm_usage.requests > 0:
            print(
                f"[llm_cost] {ep_dir.name} {_format_llm_usage_line(args.llm_model, llm_usage)}",
                file=sys.stderr,
            )
            benchmark_llm_usage.merge_from(llm_usage)

        timeline_turns = strip_internal_fields_for_timeline(rows)

        path_waypoints_3d = ep_info.get("path_waypoints_3d") or []
        total_frames = args.max_frames if args.max_frames is not None else max(1, len(path_waypoints_3d))
        start_dt = parse_start_datetime(args.start_datetime)
        timeline, turns_enriched = build_unified_timeline(
            path_waypoints_3d,
            timeline_turns,
            total_frames=total_frames,
            fps=args.fps,
            start_datetime=start_dt,
            path_poses_full=ep_info.get("path_poses"),
        )

        out_dir = Path(args.out_dir).resolve() if args.out_dir else ep_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = dialogue_metadata_output_path(ep_dir, args.out_dir)

        payload = {
            "schema_version": 1,
            "generator": "generate_metadata_dialogue.py",
            "episode": ep_dir.name,
            "scene_id": ep_info.get("scene_id"),
            "episode_id": ep_info.get("episode_id"),
            "episode_dir": str(ep_dir),
            "metadata_source": str(ep_dir / "episode_object_social_metadata_with_perceptual.json"),
            "household_person_context": build_llm_person_context(id_to_name, members),
            "options": {
                "use_llm": args.use_llm,
                "llm_whole_dialogue": bool(args.llm_whole_dialogue),
                "llm_model": args.llm_model,
                "max_turns": getattr(args, "max_turns", None),
                "max_info_turns": args.max_info_turns,
                "min_info_turns": args.min_info_turns,
                "include_dynamic": args.include_dynamic,
                "max_dynamic_turns": args.max_dynamic_turns,
                "min_asides_per_leg": args.min_asides_per_leg,
                "max_asides_per_leg": args.max_asides_per_leg,
                "fact_policy": args.fact_policy,
                "recall_probability": args.recall_probability,
                "min_recalls_per_goal": args.min_recalls_per_goal,
                "max_recalls_per_goal": args.max_recalls_per_goal,
                "robot_confirm_probability": args.robot_confirm_probability,
                "goal_robot_clarify_probability": args.goal_robot_clarify_probability,
                "robot_arrival_probability": args.robot_arrival_probability,
                "post_arrival_comment_probability": args.post_arrival_comment_probability,
                "user_perceptual_detail_probability": args.user_perceptual_detail_probability,
                "episodic_turns_budget": args.episodic_turns_budget,
                "observed_list_max_turns": args.observed_list_max_turns,
                "observed_list_require_valid": args.observed_list_require_valid,
                "observed_include_phase1": args.observed_include_phase1,
                "observed_robot_comment_probability": args.observed_robot_comment_probability,
                "seed": args.seed,
                "max_speakers": args.max_speakers,
                "speaker_pool": speaker_pool,
                "save_dialogue_json": args.save_dialogue_json,
                "save_dialogue_txt": args.save_dialogue_txt,
                "overwrite_dialogue": bool(args.overwrite_dialogue),
                "surface_validate": args.surface_validate,
                "surface_validate_repair": bool(args.surface_validate_repair),
                "surface_validate_repair_max": int(args.surface_validate_repair_max),
            },
            "structured_turns": structured,
            "timeline": timeline,
            "turns": turns_enriched,
        }
        if surface_validation is not None:
            payload["surface_validation"] = surface_validation
        if surface_validation_repair_log:
            payload["surface_validation_repair"] = surface_validation_repair_log
        if llm_usage is not None and llm_usage.requests > 0:
            payload["options"]["llm_usage"] = llm_usage.to_dict()
            est_u = _approx_openai_chat_cost_usd(
                args.llm_model,
                llm_usage.prompt_tokens,
                llm_usage.completion_tokens,
            )
            if est_u is not None:
                payload["options"]["llm_usage_estimated_usd"] = round(est_u, 6)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out_json}")
        if surface_validation is not None and not args.no_surface_validation_sidecar:
            val_path = out_dir / f"{ep_dir.name}_surface_validation.json"
            val_path.write_text(
                json.dumps(surface_validation, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"Wrote {val_path}")

        if args.save_dialogue_json or args.save_dialogue_txt:
            d_json, d_txt = dialogue_export_paths(ep_dir.name, out_dir)
            if args.save_dialogue_json:
                d_only = build_dialogue_only_payload(
                    episode_name=ep_dir.name,
                    scene_id=ep_info.get("scene_id"),
                    episode_id=ep_info.get("episode_id"),
                    turns_enriched=turns_enriched,
                )
                d_json.write_text(json.dumps(d_only, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"Wrote {d_json}")
            if args.save_dialogue_txt:
                d_txt.write_text(
                    turns_enriched_to_transcript_txt(turns_enriched), encoding="utf-8"
                )
                print(f"Wrote {d_txt}")

    if len(ep_dirs) > 1 and benchmark_llm_usage.requests > 0:
        print(
            f"[llm_cost] ALL_EPISODES {_format_llm_usage_line(args.llm_model, benchmark_llm_usage)}",
            file=sys.stderr,
        )

    if exit_due_surface:
        sys.exit(1)


if __name__ == "__main__":
    main()
