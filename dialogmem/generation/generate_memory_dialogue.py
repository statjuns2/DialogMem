#!/usr/bin/env python3
"""
Generate virtual user–robot dialogue from a memory benchmark episode.

Dialogue is the *history* the robot is assumed to have experienced (path + RGB-D + poses + dialogue).

Uses the same path/instructions stored in the episode (path_waypoints_3d, final.json)
so dialogue can be aligned with path_visualization.png and path_video.mp4.

Modes:
- Default: Phase1 only. One user instruction per Phase1 goal; robot ack and arrival.
- --incremental: user gives partial info first; robot asks questions to get more detail (Phase1 only).
- --use_llm (with --incremental): use OpenAI to generate user answers that fit each robot question.
- --multi_user: multiple users take turns giving Phase1 goals; optional --user_names.
- --include_phase2_dialogue: also generate turns for Phase2 (optional; normally Phase2 = eval only).

Output: dialogue.json with shared time axis for video, dialogue, and position.
- timeline: fps, total_frames (= num_path_poses), path_poses. Frame index = path_pose index; render frame from path_poses[frame_idx].
- Each turn: path_pose_index_start/end = frame_start/end, position_start/end = {position, rotation}.

Usage:
  python generate_memory_dialogue.py --episode_dir memory_benchmark_tmp/CrMo8WxCyVb_2
  python generate_memory_dialogue.py --episode_dir ... --incremental --max_qa_per_goal 2
  python generate_memory_dialogue.py --episode_dir ... --multi_user --user_names Alice,Bob
  python generate_memory_dialogue.py --episode_dir ... --incremental --multi_user --output_script
"""

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent

OPENAI_KEY_FILE = SCRIPT_DIR / ".openai_key"


def load_openai_api_key_from_file() -> Optional[str]:
    """Load OpenAI API key from SCRIPT_DIR/.openai_key (first line, stripped). Returns None if missing or unreadable."""
    try:
        if OPENAI_KEY_FILE.is_file():
            key = OPENAI_KEY_FILE.read_text(encoding="utf-8").strip().splitlines()
            if key and key[0].strip():
                return key[0].strip()
    except Exception:
        pass
    return None


# --- Turn types (grounded_llm hints + incremental / template dialogue) ---
TURN_TYPE_USER_INSTRUCTION_PHASE1 = "user_instruction_phase1"
TURN_TYPE_USER_INTENT = "user_intent"
TURN_TYPE_USER_ANSWER = "user_answer"
TURN_TYPE_ROBOT_QUESTION_DESCRIBE = "robot_question_describe"
TURN_TYPE_ROBOT_QUESTION_WHERE = "robot_question_where"
TURN_TYPE_ROBOT_QUESTION_GENERAL = "robot_question_general"
TURN_TYPE_ROBOT_ACK_PHASE1 = "robot_ack_phase1"
TURN_TYPE_ROBOT_ARRIVAL = "robot_arrival"
TURN_TYPE_GENERIC = "generic"

# --- Dialogue acts (for history-from-facts; memory cues) ---
ACT_TASK_INSTRUCT = "TASK_INSTRUCT"
ACT_ACK = "ACK"
ACT_OBS_COMMENT = "OBS_COMMENT"
ACT_LANDMARK_HINT = "LANDMARK_HINT"
ACT_MEMORY_CUE = "MEMORY_CUE"

ROBOT_QUESTION_WHERE = "Where is it?"
ROBOT_QUESTION_DESCRIBE = "What does it look like?"

# --- LLM: question-appropriate user answer (optional) ---
USER_ANSWER_SYSTEM = """You are a user in a robot navigation task. The robot asks you questions to find an object.
You must answer using ONLY the information in the "Ground-truth description" below. Do not invent or add any detail not in that description.
Reply in 1-2 short, natural sentences, as the user would speak. Output only the user's reply, no quotes or explanation.
This dialogue will be used later to generate navigation instructions and question-answering tasks; include concrete references to the object, its location, or nearby things where natural."""

GROUNDED_SURFACE_SYSTEM = """You write one short dialogue utterance for a navigation episode.
You MUST stay grounded to the provided context JSON only.
Hard constraints:
- Do not invent new objects, places, events, or timings.
- Do not mention object IDs unless they are explicitly in source text.
- If uncertain, ask a clarification question instead of guessing.
- Keep utterance natural and concise (1 sentence, max 25 words unless the turn_type allows two short sentences).
- Follow the "turn_type_hint" for style and role (user vs robot).
This dialogue will be used downstream to generate navigation instructions and QA; keep concrete references to objects, places, and events so they can be used for those tasks.
Return JSON only:
{"utterance": "...", "needs_clarification": false, "grounding_refs": {"goal_id": "...", "phase": 1}}"""


def _turn_type_hint(turn_type: str) -> str:
    """Return naturalness hint for LLM per turn_type."""
    hints = {
        TURN_TYPE_USER_INSTRUCTION_PHASE1: "User gives a direct request to go to an object (e.g. 'Can you get the red cup?', 'I need the painting by the window.'). One clear sentence.",
        TURN_TYPE_USER_INTENT: "User states a brief intent or first hint (e.g. 'I need something from the kitchen.', 'Looking for a picture.'). Short, incomplete so robot can ask follow-ups.",
        TURN_TYPE_USER_ANSWER: "User answers the robot's question using only the ground-truth description. 1–2 short sentences, can add a bit of extra detail naturally.",
        TURN_TYPE_ROBOT_QUESTION_DESCRIBE: "Robot asks what the object looks like (e.g. 'What does it look like?', 'Can you describe it?'). One short question.",
        TURN_TYPE_ROBOT_QUESTION_WHERE: "Robot asks where it is (e.g. 'Where is it?', 'Which room?'). One short question.",
        TURN_TYPE_ROBOT_QUESTION_GENERAL: "Robot asks for more info (e.g. 'Can you tell me more?', 'Anything else?'). One short question.",
        TURN_TYPE_ROBOT_ACK_PHASE1: "Robot acknowledges and will go (e.g. 'On it.', 'I'll head there.', 'Got it.'). Very short.",
        TURN_TYPE_ROBOT_ARRIVAL: "Robot says they arrived (e.g. 'I'm here.', 'Done.', 'Reached it.'). Very short.",
    }
    return hints.get(turn_type, "Keep the same meaning; one short natural sentence.")


def _openai_chat_complete(
    client: Any,
    *,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> Any:
    """chat.completions.create. gpt-5.x: omit max_tokens (API/SDK mismatch on limit param names)."""
    kwargs: Dict[str, Any] = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None and not str(model).startswith("gpt-5"):
        kwargs["max_tokens"] = max_tokens
    return client.chat.completions.create(**kwargs)


def llm_answer_question(
    robot_question: str,
    goal_description: str,
    *,
    model: str = "gpt-4.1",
    api_key: Optional[str] = None,
) -> Optional[str]:
    """
    Use ChatGPT/OpenAI to generate a user reply that answers the robot's question
    using only the goal description (keeps factual accuracy).
    Returns None if API unavailable or call fails.
    """
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except ImportError:
        return None
    except Exception:
        return None
    prompt = f"Ground-truth description of the object:\n{goal_description}\n\nRobot asked: {robot_question}\n\nUser's reply:"
    try:
        resp = _openai_chat_complete(
            client,
            model=model,
            messages=[
                {"role": "system", "content": USER_ANSWER_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=150,
            temperature=0.3,
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            return None
        # Remove surrounding quotes if present
        if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
            text = text[1:-1].strip()
        return text
    except Exception:
        return None


def llm_surface_turn(
    turn: Dict[str, Any],
    *,
    context_packet: Dict[str, Any],
    history: List[Dict[str, str]],
    model: str = "gpt-4.1",
    api_key: Optional[str] = None,
    temperature: float = 0.35,
    persona_hint: Optional[str] = None,
    history_max: int = 12,
) -> Optional[Dict[str, Any]]:
    """Surface one turn with LLM using strict grounded context JSON and turn_type hint."""
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return None

    speaker = turn.get("speaker", "user")
    turn_type = turn.get("turn_type", TURN_TYPE_GENERIC)
    src_text = turn.get("text", "")
    turn_type_hint = _turn_type_hint(turn_type)
    prompt_obj = {
        "task": "Rewrite one utterance naturally while preserving meaning and grounding.",
        "speaker": speaker,
        "turn_type": turn_type,
        "turn_type_hint": turn_type_hint,
        "source_text": src_text,
        "goal_id": turn.get("goal_id"),
        "phase": turn.get("phase"),
        "time": {
            "waypoint_start": turn.get("waypoint_start"),
            "waypoint_end": turn.get("waypoint_end"),
            "frame_start": turn.get("frame_start"),
            "frame_end": turn.get("frame_end"),
        },
        "history_tail": history[-history_max:],
        "context_packet": context_packet,
    }
    if persona_hint:
        prompt_obj["persona_hint"] = persona_hint

    try:
        resp = _openai_chat_complete(
            client,
            model=model,
            messages=[
                {"role": "system", "content": GROUNDED_SURFACE_SYSTEM},
                {"role": "user", "content": json.dumps(prompt_obj, ensure_ascii=False)},
            ],
            max_tokens=180,
            temperature=temperature,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if not raw:
            return None
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        payload = json.loads(m.group(0) if m else raw)
        utterance = str(payload.get("utterance", "")).strip()
        if not utterance:
            return None
        return {
            "utterance": utterance,
            "needs_clarification": bool(payload.get("needs_clarification", False)),
            "grounding_refs": payload.get("grounding_refs", {}),
        }
    except Exception:
        return None


def _dist_3d(p: list, q: list) -> float:
    return ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2) ** 0.5


def waypoint_index_for_goal(path_waypoints_3d: List[list], goal_pos: list) -> int:
    """Index of path waypoint closest to goal_pos."""
    if not path_waypoints_3d:
        return 0
    best_i = 0
    best_d = _dist_3d(path_waypoints_3d[0], goal_pos)
    for i, pt in enumerate(path_waypoints_3d):
        d = _dist_3d(pt, goal_pos)
        if d < best_d:
            best_d, best_i = d, i
    return best_i


def split_description_chunks(text: str, max_chunks: int = 3) -> List[str]:
    """Split object description into 1~max_chunks parts (by sentences). User reveals one at a time."""
    if not (text or text.strip()):
        return ["It's the one I need."]
    text = text.strip()
    # Split by sentence boundary (period + space)
    parts = re.split(r"\.\s+", text)
    parts = [p.strip() for p in parts if p.strip()]
    parts = [p + "." if p and not p.endswith(".") else p for p in parts]
    if not parts:
        return [text]
    if len(parts) == 1 and len(parts[0]) > 80:
        # One long sentence: split by comma or " and "
        parts = re.split(r",\s+|\s+and\s+", parts[0])
        parts = [p.strip() for p in parts if p.strip()]
        parts = [p + "." if not p.endswith(".") else p for p in parts]
    if len(parts) > max_chunks:
        parts = parts[:max_chunks]
    return parts if parts else [text]


def parse_user_assignment(s: str, num_goals: int) -> List[int]:
    """Parse --user_assignment '1,1,2,2,1,2' into list of user ids (1 or 2) per goal."""
    try:
        ids = [int(x.strip()) for x in s.split(",") if x.strip()]
    except ValueError:
        return []
    if len(ids) >= num_goals:
        return [max(1, min(2, i)) for i in ids[:num_goals]]
    # Extend by alternating
    while len(ids) < num_goals:
        ids.append(2 if ids[-1] == 1 else 1)
    return ids[:num_goals]


def load_episode(ep_dir: Path) -> Tuple[Dict, Dict, List[str]]:
    """Load episode_info.json, final.json (if present); return (ep_info, final_entries, goal_order).
    When final.json is missing, build final_entries and goal_order from episode_info (phase1_goals, phase1_goal_ids).
    """
    with open(ep_dir / "episode_info.json", "r", encoding="utf-8") as f:
        ep_info = json.load(f)
    final_path = ep_dir / "final.json"
    if final_path.exists():
        with open(final_path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
            final_entries = json.loads(raw)
        goal_order = ep_info.get("goal_order", []) or ep_info.get("phase1_goal_ids", [])
    else:
        # No final.json: synthesize final_entries from phase1_goals
        goal_order = list(ep_info.get("phase1_goal_ids", []))
        phase1_goals = ep_info.get("phase1_goals", [])
        final_entries = {}
        for i, gid in enumerate(goal_order):
            if i < len(phase1_goals):
                g = phase1_goals[i]
                label = g.get("label", "") or g.get("object_id", "")
                final_entries[gid] = {
                    "object_desc": label,
                    "explain": label,
                    "memory_instruction": label,
                    "phase": 1,
                }
            else:
                final_entries[gid] = {"object_desc": "", "explain": "", "memory_instruction": "", "phase": 1}
    return ep_info, final_entries, goal_order


def load_facts_table(ep_dir: Path, ep_info: Optional[Dict] = None) -> List[Dict]:
    """Load facts table from facts_table.json or episode_info."""
    if ep_info is not None and ep_info.get("facts_table"):
        return ep_info["facts_table"]
    path = ep_dir / "facts_table.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("facts", data) if isinstance(data, dict) else data
    return []


def load_household_persona(profiles_dir: Path, scene_id: str) -> Optional[Dict[str, Any]]:
    """Load household_persona.json for scene. Returns None if missing."""
    path = profiles_dir / scene_id / "household_persona.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_object_lifecycle_for_episode(
    profiles_dir: Path,
    scene_id: str,
    observed_object_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """Load object_lifecycle_events.json for scene; filter to observed_object_ids if provided.

    Accepts file root with schema_version 2 (nested events) or legacy flat events.
    """
    path = profiles_dir / scene_id / "object_lifecycle_events.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        events = data.get("events", data) if isinstance(data, dict) else data
        if not isinstance(events, list):
            return []
    except Exception:
        return []
    if observed_object_ids is not None:
        events = [e for e in events if e.get("object_id") in observed_object_ids]
    return events


def validate_turns_grounded(
    turns: List[Dict[str, Any]],
    allowed_object_ids: set,
    allowed_speakers: set,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Rule-based validation: drop or fix turns with unknown speaker or object mention. Returns (validated_turns, warnings)."""
    warnings: List[str] = []
    out: List[Dict[str, Any]] = []
    for t in turns:
        speaker = (t.get("speaker") or "").strip()
        if speaker and allowed_speakers and speaker not in allowed_speakers:
            warnings.append(f"Unknown speaker '{speaker}' in turn; skipping or mapping to allowed")
            if allowed_speakers:
                speaker = next(iter(allowed_speakers)) if speaker != "robot" else "robot"
            t = dict(t)
            t["speaker"] = speaker
        oids = t.get("grounded_object_ids") or []
        bad = [o for o in oids if o not in allowed_object_ids]
        if bad and allowed_object_ids:
            warnings.append(f"Turn mentions unobserved objects {bad}; clearing grounded_object_ids for that turn")
            t = dict(t)
            t["grounded_object_ids"] = [o for o in oids if o in allowed_object_ids]
        out.append(t)
    return out, warnings


CURRENT_VISUAL_PAT = re.compile(
    r"\b(i see|we can see|right here|there now|just passed|in front of us)\b",
    re.IGNORECASE,
)
SAW_PASSED_PAT = re.compile(r"\b(saw|seen|passed|on the way)\b", re.IGNORECASE)
ARRIVAL_PAT = re.compile(r"\b(arrived|reached|we're there|i'm here)\b", re.IGNORECASE)
INSTRUCTION_PAT = re.compile(r"\b(go to|head to|find|navigate to)\b", re.IGNORECASE)


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ranges:
        return []
    ranges = sorted((min(a, b), max(a, b)) for a, b in ranges)
    merged: List[Tuple[int, int]] = [ranges[0]]
    for s, e in ranges[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _index_in_ranges(idx: int, ranges: List[Tuple[int, int]]) -> bool:
    for s, e in ranges:
        if s <= idx <= e:
            return True
    return False


def _build_observation_windows(ep_info: Dict[str, Any]) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, List[bool]]]:
    observed = ep_info.get("observed_list", []) or []
    windows: Dict[str, List[Tuple[int, int]]] = {}
    validity: Dict[str, List[bool]] = {}
    for o in observed:
        oid = o.get("object_id")
        if not oid:
            continue
        ws = o.get("first_waypoint_idx")
        we = o.get("last_waypoint_idx")
        if ws is None or we is None:
            continue
        windows.setdefault(str(oid), []).append((int(ws), int(we)))
        validity.setdefault(str(oid), []).append(bool(o.get("valid_observation", True)))
    for oid in list(windows.keys()):
        windows[oid] = _merge_ranges(windows[oid])
    return windows, validity


def _rule_issue(rule_id: str, severity: str, turn_idx: int, message: str, evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "rule_id": rule_id,
        "severity": severity,
        "turn_idx": turn_idx,
        "message": message,
        "evidence": evidence or {},
    }


def _allowed_speakers_for_validation(
    *,
    user_names: Optional[List[str]],
    goal_user_ids: Optional[List[int]],
    llm_full_num_users: Optional[int] = None,
) -> Set[str]:
    speakers: Set[str] = {"robot"}
    if user_names:
        speakers.update(n for n in user_names if n)
    max_uid = 1
    if goal_user_ids:
        max_uid = max(max_uid, max(int(u) for u in goal_user_ids if isinstance(u, int)))
    if llm_full_num_users is not None:
        max_uid = max(max_uid, int(llm_full_num_users))
    for i in range(1, max_uid + 1):
        speakers.add(f"user_{i}")
    return speakers


def validate_dialogue_rule_based(
    *,
    turns: List[Dict[str, Any]],
    ep_info: Dict[str, Any],
    allowed_speakers: Set[str],
    strict_valid_observation: bool = False,
) -> Dict[str, Any]:
    """
    Validate generated dialogue against episode facts.
    Returns dict with issues/summary and optional filtered_turns.
    """
    path_len = len(ep_info.get("path_waypoints_3d") or [])
    allowed_object_ids = _observed_and_phase1_object_ids(ep_info)
    windows_by_oid, validity_by_oid = _build_observation_windows(ep_info)
    issues: List[Dict[str, Any]] = []

    repeated_idx = 0
    prev_idx: Optional[int] = None
    for i, t in enumerate(turns):
        speaker = str(t.get("speaker", "")).strip()
        text = str(t.get("text", "") or "")
        idx_s = int(t.get("path_pose_index_start", t.get("waypoint_start", 0)) or 0)
        idx_e = int(t.get("path_pose_index_end", t.get("waypoint_end", idx_s)) or idx_s)
        oids = [str(x) for x in (t.get("grounded_object_ids") or []) if x]

        if prev_idx is not None and idx_s == prev_idx:
            repeated_idx += 1
        prev_idx = idx_s

        if speaker and speaker not in allowed_speakers:
            issues.append(_rule_issue("R1_UNKNOWN_SPEAKER", "critical", i, f"Unknown speaker '{speaker}'", {"speaker": speaker}))
        if path_len > 0 and not (0 <= idx_s < path_len and 0 <= idx_e < path_len):
            issues.append(_rule_issue("R2_INDEX_OUT_OF_RANGE", "critical", i, "Turn index outside path range", {"idx_start": idx_s, "idx_end": idx_e, "path_len": path_len}))
        if idx_s > idx_e:
            issues.append(_rule_issue("R2B_INDEX_ORDER", "critical", i, "path_pose_index_start > path_pose_index_end", {"idx_start": idx_s, "idx_end": idx_e}))

        bad_oids = [oid for oid in oids if oid not in allowed_object_ids]
        if bad_oids:
            issues.append(_rule_issue("R3_UNKNOWN_OBJECT", "critical", i, f"Unknown/unallowed object ids: {bad_oids}", {"bad_object_ids": bad_oids}))

        implies_current_visual = bool(CURRENT_VISUAL_PAT.search(text))
        claims_seen = bool(SAW_PASSED_PAT.search(text))
        is_arrival = bool(ARRIVAL_PAT.search(text))
        is_instruction = bool(INSTRUCTION_PAT.search(text))

        if oids and (implies_current_visual or claims_seen):
            for oid in oids:
                ranges = windows_by_oid.get(oid, [])
                if not _index_in_ranges(idx_s, ranges):
                    rid = "R4_CURRENT_VISUAL_OUTSIDE_WINDOW" if implies_current_visual else "R5_SEEN_PASSED_OUTSIDE_WINDOW"
                    sev = "critical" if implies_current_visual else "major"
                    issues.append(_rule_issue(rid, sev, i, f"'{oid}' mentioned with seen/current-visual cue outside observed window", {"object_id": oid, "idx": idx_s, "ranges": ranges}))

        if oids:
            for oid in oids:
                validity_flags = validity_by_oid.get(oid, [])
                if validity_flags and not any(validity_flags):
                    sev = "major" if strict_valid_observation else "minor"
                    issues.append(_rule_issue("R9_ONLY_INVALID_OBSERVATION", sev, i, f"Object '{oid}' only appears with valid_observation=false", {"object_id": oid}))

        if is_arrival and not oids:
            issues.append(_rule_issue("R6_ARRIVAL_WITHOUT_OBJECT", "major", i, "Arrival-like utterance has no grounded object", {"text": text}))
        if is_instruction and not oids:
            issues.append(_rule_issue("R8_INSTRUCTION_WITHOUT_OBJECT", "major", i, "Instruction-like utterance has no grounded object", {"text": text}))

    # Episode-level quality warnings
    if len(turns) > 0 and repeated_idx >= max(3, int(len(turns) * 0.6)):
        issues.append(_rule_issue("R10_EXCESSIVE_FIXED_INDEX", "minor", -1, "Most turns share the same path index", {"repeated_idx_count": repeated_idx, "num_turns": len(turns)}))

    sev_counts = {"critical": 0, "major": 0, "minor": 0}
    for it in issues:
        sev = it.get("severity", "minor")
        if sev in sev_counts:
            sev_counts[sev] += 1
    weighted_penalty = sev_counts["critical"] * 20 + sev_counts["major"] * 8 + sev_counts["minor"] * 2
    quality_score = max(0, 100 - weighted_penalty)

    return {
        "summary": {
            "num_turns": len(turns),
            "critical": sev_counts["critical"],
            "major": sev_counts["major"],
            "minor": sev_counts["minor"],
            "pass": sev_counts["critical"] == 0 and sev_counts["major"] == 0,
            "quality_score": quality_score,
        },
        "issues": issues,
    }


def generate_history_from_facts(
    ep_info: Dict,
    facts_table: List[Dict],
    goal_order: List[str],
    *,
    max_turns: int = 20,
    min_category_hidden: int = 2,
    max_frames: Optional[int] = None,
    goal_user_ids: Optional[List[int]] = None,
    user_names: Optional[List[str]] = None,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Generate history dialogue from facts table: dialogue acts + grounded_object_ids + time alignment.

    Samples events: goal-related 30-40%, landmark 40-50%, distractor 10-20%.
    Some turns express referents by attribute/relation only (category hidden).
    """
    if rng is None:
        rng = random.Random()
    path_waypoints_3d = ep_info.get("path_waypoints_3d") or []
    n_path = len(path_waypoints_3d)
    phase1_ids = set(ep_info.get("phase1_goal_ids", []))
    goal_id_to_object_id = ep_info.get("goal_id_to_object_id", {}) or {}

    goal_facts = [f for f in facts_table if f.get("is_phase1_goal")]
    landmark_facts = [f for f in facts_table if not f.get("is_phase1_goal") and f.get("relations")]
    distractor_facts = [f for f in facts_table if not f.get("is_phase1_goal") and f not in landmark_facts]
    if not landmark_facts:
        landmark_facts = [f for f in facts_table if not f.get("is_phase1_goal")]

    n_goal = max(1, min(len(goal_facts), (max_turns - 2) // 3))
    n_landmark = max(1, min(len(landmark_facts), (max_turns - 2) // 2))
    n_dist = min(len(distractor_facts), max(1, (max_turns - 2) // 5))
    selected_goal = list(rng.sample(goal_facts, min(n_goal, len(goal_facts)))) if goal_facts else []
    selected_landmark = list(rng.sample(landmark_facts, min(n_landmark, len(landmark_facts)))) if landmark_facts else []
    selected_dist = list(rng.sample(distractor_facts, min(n_dist, len(distractor_facts)))) if distractor_facts else []

    turns = []
    n_goals = len([g for g in goal_order if g in phase1_ids])
    goal_user_ids = goal_user_ids or [1] * max(1, n_goals)

    def add_turn(speaker: str, act: str, text: str, grounded_object_ids: List[str], wp_s: int, wp_e: int, **kw: Any) -> None:
        t = {
            "speaker": speaker,
            "act": act,
            "text": text,
            "grounded_object_ids": list(grounded_object_ids),
            "waypoint_start": wp_s,
            "waypoint_end": wp_e,
            "phase": 1,
            "turn_type": TURN_TYPE_GENERIC,
            **kw,
        }
        _add_frames(t, wp_s, wp_e, n_path, max_frames)
        turns.append(t)

    for i, fact in enumerate(selected_goal):
        oid = fact["object_id"]
        wp_s = fact["waypoint_start"]
        wp_e = fact["waypoint_end"]
        desc = (fact.get("description") or fact.get("category", "")).strip() or "it"
        uid = goal_user_ids[i % len(goal_user_ids)] if goal_user_ids else 1
        speaker = _speaker_name(uid, user_names)
        use_attribute_only = min_category_hidden > 0 and rng.random() < 0.4
        if use_attribute_only and fact.get("salient_attributes"):
            attr_str = ", ".join(fact["salient_attributes"][:2]).replace("color:", "").replace("material:", "")
            user_text = f"Go to the {attr_str} one we pass on the way."
        else:
            user_text = f"Go to the {desc}." if len(desc) < 60 else f"Go to the {fact.get('category', 'object')}."
        add_turn(speaker, ACT_TASK_INSTRUCT, user_text, [oid], wp_s, wp_e)
        add_turn("robot", ACT_ACK, "I'll head there.", [oid], wp_s, wp_e)
        add_turn("robot", ACT_ACK, "I've arrived.", [oid], wp_e, wp_e)

    def _room_phrase(room_id: Optional[str]) -> str:
        if room_id and str(room_id).strip() and str(room_id) not in ("unknown_1", "unknown", ""):
            return f" in {room_id}"
        return ""

    for fact in selected_landmark[: max(1, max_turns - len(turns))]:
        oid = fact["object_id"]
        wp_s = fact["waypoint_start"]
        wp_e = fact["waypoint_end"]
        rels = [r for r in fact.get("relations", []) if r.startswith("near_")]
        near_goal = rels[0].replace("near_", "") if rels else None
        room_phrase = _room_phrase(fact.get("room_id"))
        user_speaker = _speaker_name(1, user_names)
        if near_goal and near_goal in goal_id_to_object_id:
            add_turn(user_speaker, ACT_OBS_COMMENT, f"On the way, there's something near the {fact.get('category', 'thing')}{room_phrase}.", [oid], wp_s, wp_e)
        else:
            add_turn(user_speaker, ACT_OBS_COMMENT, f"Did you see the {fact.get('category', 'object')} along the path{room_phrase}?", [oid], wp_s, wp_e)
        add_turn("robot", ACT_LANDMARK_HINT, "Noted.", [oid], wp_s, wp_e)

    user_speaker = _speaker_name(1, user_names)
    for fact in selected_dist[: max(0, max_turns - len(turns) - 2)]:
        oid = fact["object_id"]
        wp_s, wp_e = fact["waypoint_start"], fact["waypoint_end"]
        add_turn(user_speaker, ACT_MEMORY_CUE, "Remember the things we passed for later.", [oid], wp_s, wp_e)

    turns.sort(key=lambda t: (t["waypoint_start"], t["waypoint_end"]))
    return turns[:max_turns]


def _speaker_name(user_id: int, user_names: Optional[List[str]]) -> str:
    """Return speaker id for a user: 'user_1' or 'Alice' if user_names given."""
    if user_names and 1 <= user_id <= len(user_names):
        return user_names[user_id - 1]
    return f"user_{user_id}"


def _add_frames(turn: Dict, wp_start: int, wp_end: int, n_path: int, max_frames: Optional[int]) -> None:
    """Set frame_start/frame_end = path_pose index (frame index shared with path_pose index; render frame from path_poses[frame_idx])."""
    if not n_path:
        return
    wp_s = max(0, min(wp_start, n_path - 1))
    wp_e = max(0, min(wp_end, n_path - 1))
    turn["frame_start"] = wp_s
    turn["frame_end"] = wp_e
    if max_frames is not None:
        turn["frame_start"] = min(turn["frame_start"], max_frames - 1)
        turn["frame_end"] = min(turn["frame_end"], max_frames - 1)


def parse_start_datetime(s: Optional[str]) -> Optional[datetime]:
    """Parse --start_datetime string to datetime. Accepts 'YYYY-MM-DD', 'YYYY-MM-DD HH:MM:SS', or ISO."""
    if not s or not s.strip():
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _pose_at_index(
    path_waypoints_3d: List[list],
    path_poses_full: Optional[List[Dict[str, Any]]],
    index: int,
) -> Dict[str, Any]:
    """Return {position: [x,y,z], rotation: [x,y,z,w] or None} for path index."""
    pos = None
    rot = None
    if path_waypoints_3d and 0 <= index < len(path_waypoints_3d):
        pos = list(path_waypoints_3d[index])[:3]
    if path_poses_full and 0 <= index < len(path_poses_full):
        p = path_poses_full[index]
        if isinstance(p, dict):
            if p.get("position") is not None:
                pos = list(p["position"])[:3]
            if p.get("rotation") is not None:
                rot = list(p["rotation"])[:4]
    if pos is None:
        pos = [0.0, 0.0, 0.0]
    return {"position": pos, "rotation": rot}


def build_unified_timeline(
    path_waypoints_3d: List[list],
    turns: List[Dict[str, Any]],
    total_frames: Optional[int] = None,
    fps: float = 4.0,
    start_datetime: Optional[datetime] = None,
    path_poses_full: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Frame index is shared with path_pose index: frame_i = path_pose index i. Render frame from path_poses[frame_idx].

    - timeline: fps, total_frames (= num_path_poses), path_poses, num_path_poses.
    - Each turn: frame_start = path_pose_index_start, frame_end = path_pose_index_end; position_start/end = {position, rotation}.
    """
    n_path = len(path_waypoints_3d)
    total_frames = max(1, n_path)
    path_poses = [list(p)[:3] for p in path_waypoints_3d] if path_waypoints_3d else []
    timeline = {
        "fps": fps,
        "total_frames": total_frames,
        "path_poses": path_poses,
        "num_path_poses": n_path,
        "total_waypoints": n_path,
        "path_waypoints_3d": path_waypoints_3d,
    }
    if start_datetime is not None:
        timeline["start_datetime_iso"] = start_datetime.strftime("%Y-%m-%dT%H:%M:%S")

    if n_path <= 0:
        empty_pose = {"position": [0.0, 0.0, 0.0], "rotation": None}
        enriched = []
        for t in turns:
            t = dict(t)
            t.setdefault("path_pose_index_start", 0)
            t.setdefault("path_pose_index_end", 0)
            t.setdefault("waypoint_start", 0)
            t.setdefault("waypoint_end", 0)
            t.setdefault("frame_start", 0)
            t.setdefault("frame_end", 0)
            t["position_start"] = empty_pose
            t["position_end"] = empty_pose
            t["time_start_s"] = 0.0
            t["time_end_s"] = 0.0
            t["frame_idx"] = 0
            t["image_path"] = "frame_0000.png"
            if start_datetime is not None:
                t["time_start_iso"] = start_datetime.strftime("%Y-%m-%dT%H:%M:%S")
                t["time_end_iso"] = start_datetime.strftime("%Y-%m-%dT%H:%M:%S")
            enriched.append(t)
        return timeline, enriched

    enriched = []
    for t in turns:
        t = dict(t)
        wp_s = max(0, min(t.get("path_pose_index_start", t.get("waypoint_start", 0)), n_path - 1))
        wp_e = max(0, min(t.get("path_pose_index_end", t.get("waypoint_end", wp_s)), n_path - 1))
        t["path_pose_index_start"] = wp_s
        t["path_pose_index_end"] = wp_e
        t["waypoint_start"] = wp_s
        t["waypoint_end"] = wp_e
        t["frame_start"] = wp_s
        t["frame_end"] = wp_e
        t["frame_idx"] = wp_s
        t["time_start_s"] = round(wp_s / fps, 3)
        t["time_end_s"] = round(wp_e / fps, 3)
        t["image_path"] = f"frame_{wp_s:04d}.png"
        t["position_start"] = _pose_at_index(path_waypoints_3d, path_poses_full, wp_s)
        t["position_end"] = _pose_at_index(path_waypoints_3d, path_poses_full, wp_e)
        if start_datetime is not None:
            t["time_start_iso"] = (start_datetime + timedelta(seconds=t["time_start_s"])).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
            t["time_end_iso"] = (start_datetime + timedelta(seconds=t["time_end_s"])).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        enriched.append(t)
    return timeline, enriched


def build_context_packets(
    ep_info: Dict[str, Any],
    final_entries: Dict[str, Any],
    goal_order: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Build per-goal grounding packets from episode metadata."""
    goal_to_obj = ep_info.get("goal_id_to_object_id", {}) or {}
    goal_pos = ep_info.get("goal_positions_3d", {}) or {}
    phase2_candidates = ep_info.get("phase2_goal_candidates", []) or []
    phase2_by_oid = {c.get("object_id"): c for c in phase2_candidates if c.get("object_id")}

    packets: Dict[str, Dict[str, Any]] = {}
    for gid in goal_order:
        entry = final_entries.get(gid, {}) or {}
        oid = goal_to_obj.get(gid)
        packets[gid] = {
            "goal_id": gid,
            "phase": entry.get("phase"),
            "object_id": oid,
            "goal_position_3d": goal_pos.get(gid),
            "object_desc": entry.get("object_desc", ""),
            "explain": entry.get("explain", ""),
            "memory_instruction": entry.get("memory_instruction", ""),
            "memory_category": entry.get("memory_category", ""),
            "phase2_candidate_meta": phase2_by_oid.get(oid, {}),
        }
    return packets


def _known_object_ids(ep_info: Dict[str, Any]) -> set:
    """All object_ids that may appear in dialogue (phase1 + phase2 candidates)."""
    goal_to_obj = ep_info.get("goal_id_to_object_id", {}) or {}
    p2 = ep_info.get("phase2_goal_candidates", []) or []
    ids = set(goal_to_obj.values())
    ids.update(c.get("object_id") for c in p2 if c.get("object_id"))
    return {x for x in ids if isinstance(x, str)}


def _observed_and_phase1_object_ids(ep_info: Dict[str, Any]) -> set:
    """Object IDs that were actually observed or are phase1 goals (for grounding)."""
    oids = set()
    for g in ep_info.get("phase1_goals", []) or []:
        if g.get("object_id"):
            oids.add(g["object_id"])
    for o in ep_info.get("observed_list", []) or []:
        if o.get("object_id"):
            oids.add(o["object_id"])
    return oids


def _is_grounded_text(text: str, allowed_object_ids: set) -> bool:
    """Conservative hallucination guard: block unknown object_id-style tokens."""
    if not text:
        return False
    oid_like = re.findall(r"\b[a-zA-Z][a-zA-Z0-9]*_\d+\b", text)
    for tok in oid_like:
        if tok not in allowed_object_ids:
            return False
    return True


def _persona_hint_multiuser(user_names: Optional[List[str]]) -> Optional[str]:
    """Short style hint when two+ named users participate."""
    if not user_names or len(user_names) < 2:
        return None
    # Default light personas so LLM can vary style per speaker
    names = [n.strip() for n in user_names if n.strip()][:2]
    if len(names) < 2:
        return None
    return f"{names[0]}: tends to be brief. {names[1]}: may add a bit more detail. Keep the same factual content."


def surface_dialogue_with_llm(
    turns: List[Dict[str, Any]],
    *,
    ep_info: Dict[str, Any],
    final_entries: Dict[str, Any],
    goal_order: List[str],
    model: str,
    api_key: Optional[str],
    retries: int = 2,
    temperature: float = 0.35,
    user_names: Optional[List[str]] = None,
    history_max: int = 12,
) -> List[Dict[str, Any]]:
    """Rewrite turn text naturally with grounding constraints; fallback to source text."""
    packets = build_context_packets(ep_info, final_entries, goal_order)
    allowed_object_ids = _known_object_ids(ep_info)
    history: List[Dict[str, str]] = []
    surfaced: List[Dict[str, Any]] = []
    persona_hint = _persona_hint_multiuser(user_names)

    for t in turns:
        out = dict(t)
        goal_id = out.get("goal_id")
        packet = packets.get(goal_id, {"goal_id": goal_id, "phase": out.get("phase")})
        best_text = out.get("text", "")

        result = None
        for _ in range(max(1, retries)):
            result = llm_surface_turn(
                out,
                context_packet=packet,
                history=history,
                model=model,
                api_key=api_key,
                temperature=temperature,
                persona_hint=persona_hint if (out.get("speaker") and out.get("speaker") != "robot") else None,
                history_max=history_max,
            )
            if result and _is_grounded_text(result.get("utterance", ""), allowed_object_ids):
                break
        if result and _is_grounded_text(result.get("utterance", ""), allowed_object_ids):
            best_text = result["utterance"]
            out["grounding_refs"] = result.get("grounding_refs", {})
            if result.get("needs_clarification"):
                out["needs_clarification"] = True

        out["text"] = best_text
        history.append({"speaker": str(out.get("speaker", "")), "text": best_text})
        surfaced.append(out)
    return surfaced


def generate_dialogue(
    ep_info: Dict,
    final_entries: Dict,
    goal_order: List[str],
    *,
    robot_ack_phase1: str = "I'll go there.",
    robot_arrival: str = "I've arrived.",
    max_frames: Optional[int] = None,
    goal_user_ids: Optional[List[int]] = None,
    user_names: Optional[List[str]] = None,
    phase1_only: bool = True,
) -> List[Dict[str, Any]]:
    """
    Build a list of dialogue turns aligned with goal_order and path.

    Each goal yields: User instruction -> Robot ack -> Robot arrival.
    If goal_user_ids is set (multi-user), user turns use speaker "user_1"/"user_2" or user_names.
    By default (phase1_only=True) only Phase1 goals get dialogue; Phase2 are evaluation targets, no dialogue.
    """
    path_waypoints_3d = ep_info.get("path_waypoints_3d") or []
    goal_positions_3d = ep_info.get("goal_positions_3d") or {}
    phase1_ids = set(ep_info.get("phase1_goal_ids", []))
    # Dialogue only for Phase1 (history); Phase2 = evaluation targets, no turns
    if phase1_only:
        dialogue_goal_order = [g for g in goal_order if g in phase1_ids]
    else:
        dialogue_goal_order = goal_order
    n_goals = len(dialogue_goal_order)
    goal_user_ids = goal_user_ids or [1] * len(goal_order)
    goal_user_ids = goal_user_ids[:n_goals] if n_goals <= len(goal_user_ids) else (goal_user_ids + [1] * (n_goals - len(goal_user_ids)))

    turns = []
    n_path = len(path_waypoints_3d)

    for idx, goal_id in enumerate(dialogue_goal_order):
        goal_pos = goal_positions_3d.get(goal_id)
        if goal_pos is None:
            wp_start = wp_end = idx
        else:
            wp_end = waypoint_index_for_goal(path_waypoints_3d, goal_pos)
            wp_start = turns[-1]["waypoint_end"] if turns else 0
            if wp_start > wp_end:
                wp_start = max(0, wp_end - 1)

        entry = final_entries.get(goal_id, {})
        phase = 1
        uid = goal_user_ids[idx] if idx < len(goal_user_ids) else 1
        speaker = _speaker_name(uid, user_names)

        user_text = entry.get("explain") or entry.get("object_desc") or f"Go to the goal for {goal_id}."
        robot_ack = robot_ack_phase1
        user_tt = TURN_TYPE_USER_INSTRUCTION_PHASE1
        ack_tt = TURN_TYPE_ROBOT_ACK_PHASE1

        turn_user = {
            "speaker": speaker,
            "text": user_text,
            "turn_type": user_tt,
            "goal_id": goal_id,
            "waypoint_start": wp_start,
            "waypoint_end": wp_end,
            "phase": phase,
        }
        if goal_user_ids and goal_user_ids[idx] != 1:
            turn_user["user_id"] = goal_user_ids[idx]
        _add_frames(turn_user, wp_start, wp_end, n_path, max_frames)
        turns.append(turn_user)

        turn_robot_ack = {
            "speaker": "robot",
            "text": robot_ack,
            "turn_type": ack_tt,
            "goal_id": goal_id,
            "waypoint_start": wp_start,
            "waypoint_end": wp_end,
            "phase": phase,
        }
        _add_frames(turn_robot_ack, wp_start, wp_end, n_path, max_frames)
        turns.append(turn_robot_ack)

        turn_robot_arrival = {
            "speaker": "robot",
            "text": robot_arrival,
            "turn_type": TURN_TYPE_ROBOT_ARRIVAL,
            "goal_id": goal_id,
            "waypoint_start": wp_end,
            "waypoint_end": wp_end,
            "phase": phase,
        }
        _add_frames(turn_robot_arrival, wp_end, wp_end, n_path, max_frames)
        turns.append(turn_robot_arrival)

    return turns


def generate_dialogue_incremental(
    ep_info: Dict,
    final_entries: Dict,
    goal_order: List[str],
    *,
    max_qa_per_goal: int = 2,
    max_frames: Optional[int] = None,
    goal_user_ids: Optional[List[int]] = None,
    user_names: Optional[List[str]] = None,
    rng: Optional[random.Random] = None,
    use_llm: bool = False,
    llm_model: str = "gpt-4.1",
    llm_api_key: Optional[str] = None,
    phase1_only: bool = True,
) -> List[Dict[str, Any]]:
    """
    User gives partial info first; robot asks questions to get more detail, then goes.

    By default (phase1_only=True) only Phase1 goals get dialogue; Phase2 are evaluation targets, no dialogue.
    Phase 1: chunks of object_desc/explain revealed over Q&A. If use_llm=True, user answers via LLM.
    """
    if rng is None:
        rng = random.Random()
    path_waypoints_3d = ep_info.get("path_waypoints_3d") or []
    goal_positions_3d = ep_info.get("goal_positions_3d") or {}
    phase1_ids = set(ep_info.get("phase1_goal_ids", []))
    if phase1_only:
        dialogue_goal_order = [g for g in goal_order if g in phase1_ids]
    else:
        dialogue_goal_order = goal_order
    n_goals = len(dialogue_goal_order)
    goal_user_ids = goal_user_ids or [1] * len(goal_order)
    goal_user_ids = goal_user_ids[:n_goals] if n_goals <= len(goal_user_ids) else (goal_user_ids + [1] * (n_goals - len(goal_user_ids)))
    n_path = len(path_waypoints_3d)

    question_options = [
        (ROBOT_QUESTION_DESCRIBE, TURN_TYPE_ROBOT_QUESTION_DESCRIBE),
        (ROBOT_QUESTION_WHERE, TURN_TYPE_ROBOT_QUESTION_WHERE),
        ("Can you tell me more?", TURN_TYPE_ROBOT_QUESTION_GENERAL),
    ]

    turns = []
    for idx, goal_id in enumerate(dialogue_goal_order):
        goal_pos = goal_positions_3d.get(goal_id)
        if goal_pos is None:
            wp_start = wp_end = idx
        else:
            wp_end = waypoint_index_for_goal(path_waypoints_3d, goal_pos)
            wp_start = turns[-1]["waypoint_end"] if turns else 0
            if wp_start > wp_end:
                wp_start = max(0, wp_end - 1)

        entry = final_entries.get(goal_id, {})
        phase = 1
        uid = goal_user_ids[idx] if idx < len(goal_user_ids) else 1
        speaker = _speaker_name(uid, user_names)

        def add_turn(s: str, sp: str, wp_s: int, wp_e: int, **kw: Any) -> None:
            t = {"speaker": sp, "text": s, "goal_id": goal_id, "waypoint_start": wp_s, "waypoint_end": wp_e, "phase": phase, **kw}
            _add_frames(t, wp_s, wp_e, n_path, max_frames)
            turns.append(t)

        full_desc = entry.get("explain") or entry.get("object_desc") or f"Go to the goal for {goal_id}."
        chunks = split_description_chunks(full_desc, max_chunks=max_qa_per_goal + 1)
        if len(chunks) >= 2 and len(chunks[0]) > 40:
            first_utterance = chunks[0]
            rest_chunks = chunks[1 : max_qa_per_goal + 1]
        else:
            obj_hint = "a picture"
            first_utterance = f"I need to find {obj_hint}."
            rest_chunks = chunks[:max_qa_per_goal]
        add_turn(first_utterance, speaker, wp_start, wp_end, turn_type=TURN_TYPE_USER_INTENT)
        for i, chunk in enumerate(rest_chunks):
            robot_q, q_tt = rng.choice(question_options)
            add_turn(robot_q, "robot", wp_start, wp_end, turn_type=q_tt)
            if use_llm:
                llm_reply = llm_answer_question(
                    robot_q, full_desc, model=llm_model, api_key=llm_api_key
                )
                user_reply = (llm_reply or chunk).strip()
            else:
                user_reply = chunk
            add_turn(user_reply, speaker, wp_start, wp_end, turn_type=TURN_TYPE_USER_ANSWER)
        add_turn("I'll look for it.", "robot", wp_start, wp_end, turn_type=TURN_TYPE_ROBOT_ACK_PHASE1)
        add_turn("I've arrived.", "robot", wp_end, wp_end, turn_type=TURN_TYPE_ROBOT_ARRIVAL)

    return turns


# --- full LLM dialogue generation (reflecting persona + lifecycle) ---
LLM_FULL_DIALOGUE_SYSTEM = """Generate a natural multi-turn dialogue for a robot navigation episode.

PRIMARY GOAL
Create dialogue that can be used to generate downstream navigation instructions and QA.
The dialogue must expose retrieval cues grounded in path, observations, and household metadata.
This dialogue is part of the embodied memory formation process for each generated path: the agent builds memory from visual trajectory signals together with the dialogue stream, and later uses that memory for downstream navigation and QA tasks.

GROUNDING RULES
1) Mention only objects that exist in "phase1_goals", "observed_objects", or "path_grounded_facts".
2) Use grounded_object_ids for every mentioned object in each turn.
3) If a turn says "saw/passed/on the way", that turn index must be inside the object's observed range
   (path_pose_index_start/end from observed_objects or path_grounded_facts).
4) Do not invent people not present in household metadata.
5) For any turn that mentions an object from observed_objects (observed_list), place that turn at a time step
   consistent with the object's observation window. If the utterance implies current visual evidence
   ("I see", "we can see", "the one here/there now", "just passed"), the turn index must be strictly inside
   that object's observed range. For recall-only mentions of previously seen observed objects, use a past-goal
   or path-consistent index and avoid language implying it is currently visible.
6) object_lifecycle entries include desc; location fields are under locate.room_hint, locate.placement_note,
   locate.near_object_id, and relate (list of {relation_type, target_object_id}) in schema v2, or the same
   keys at the top level in legacy flat files. Use these to write location and relation cues when they align
   with desc. If near_object_id or a relate target is not in phase1_goals, observed_objects, or path_grounded_facts,
   do not name that object as a grounded entity; instead use room_hint and placement_note (or generic relation
   language) so GROUNDING RULES stay satisfied.

TIMING RULES
Each turn must include path_pose_index_start and path_pose_index_end, and indices must vary by turn.
- Instruction turn: use the goal's path_pose_index_segment_start.
- On-the-way clarification/chat: use an index between segment_start and path_pose_index_arrival.
- Arrival turn ("I've arrived"): use path_pose_index_arrival.
- When referring to past goals, use indices appropriate to that earlier segment/arrival.

CUE COVERAGE REQUIREMENTS
Include cues so targets are retrievable from memory:
- Scenic: attribute (color/material/shape/style) and relation (near/below/next to/etc.).
- Episodic: order (first/second/last), relative-order (before/after), episode anchor ("while going to X"), or frequency.
- Personal: ownership, shared reference (nickname), speaker-conditioned reference, or personal association.
- Compositional: include mixed cues, with at least one turn combining Personal + Scenic + Episodic.

Coverage minimums per dialogue:
- At least one Scenic cue, one Episodic cue, and one Personal cue.
- At least one compositional P+S+E turn.
- For each phase1 goal, include at least two distinct cue-bearing user turns before final arrival.

TURN STRUCTURE
- Do not dump all information in one turn; spread each target over 2-4+ turns.
- Recommended flow per goal: anchor instruction -> scenic refinement -> episodic/personal refinement -> robot ack/arrival.
- Keep utterances short and natural, but information-dense.
- Prefer disambiguating details so downstream systems can identify targets reliably.

MULTI-USER AND PERSONA
- Speakers must be exactly "robot" or one of "participating_speakers".
- If num_users >= 2, include both user-to-user and user-to-robot turns.
- Reflect each speaker's age, personality, and speech_style consistently.
- Robot style is neutral and brief.

OUTPUT FORMAT (STRICT)
- Output ONLY a valid JSON array.
- Each turn must contain: speaker, text, path_pose_index_start, path_pose_index_end, grounded_object_ids.
- Use path_pose_index_* fields (not waypoint fields).
"""


def _lifecycle_row_for_dialogue_llm(e: Dict[str, Any]) -> Dict[str, Any]:
    """Map stored lifecycle row (schema v2 nested or legacy v1 flat) to the compact shape for the dialogue LLM."""
    try:
        sv = e.get("schema_version")
        sv_int = int(sv) if sv is not None else 0
    except (TypeError, ValueError):
        sv_int = 0
    if sv_int >= 2 and isinstance(e.get("acquisition"), dict):
        acq = e.get("acquisition") or {}
        loc = e.get("locate") or {}
        pref = e.get("prefer") or {}
        sig = e.get("significance") or {}
        rel = e.get("relate") if isinstance(e.get("relate"), list) else []
        summary = (sig.get("summary") or "").strip()
        return {
            "object_id": e.get("object_id"),
            "owner": e.get("owner"),
            "memory_note": summary or None,
            "purchased_at": acq.get("purchased_at"),
            "desc": (e.get("desc") or "")[:120],
            "room_hint": loc.get("room_hint"),
            "placement_note": loc.get("placement_note"),
            "near_object_id": loc.get("near_object_id"),
            "relate": rel[:8],
            "style_note": sig.get("style_note"),
            "preferred_use": pref.get("preferred_use"),
            "used_for": pref.get("used_for"),
        }
    rel = e.get("relate") if isinstance(e.get("relate"), list) else []
    return {
        "object_id": e.get("object_id"),
        "owner": e.get("owner"),
        "memory_note": e.get("memory_note"),
        "purchased_at": e.get("purchased_at"),
        "desc": (e.get("desc") or "")[:120],
        "room_hint": e.get("room_hint"),
        "placement_note": e.get("placement_note"),
        "near_object_id": e.get("near_object_id"),
        "relate": rel[:8],
        "style_note": e.get("style_note"),
        "preferred_use": e.get("preferred_use"),
        "used_for": e.get("used_for"),
    }


def generate_dialogue_llm_full(
    ep_info: Dict[str, Any],
    final_entries: Dict[str, Any],
    goal_order: List[str],
    *,
    household_persona: Optional[Dict[str, Any]] = None,
    object_lifecycle: Optional[List[Dict[str, Any]]] = None,
    facts_table: Optional[List[Dict[str, Any]]] = None,
    num_users: int = 1,
    max_frames: Optional[int] = None,
    llm_model: str = "gpt-4.1",
    api_key: Optional[str] = None,
    temperature: float = 0.35,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Generate full dialogue with LLM. Returns (turns, usage_info). usage_info has prompt_tokens, completion_tokens, total_tokens, optional estimated_cost_usd."""
    path_waypoints_3d = ep_info.get("path_waypoints_3d") or []
    n_path = max(1, len(path_waypoints_3d))
    phase1_goals = ep_info.get("phase1_goals", []) or []
    observed_list = ep_info.get("observed_list", []) or []
    goal_id_to_object_id = ep_info.get("goal_id_to_object_id", {}) or {}

    # Path poses: robot position at each waypoint index (for grounding utterances to path)
    path_poses_ctx = [list(p)[:3] for p in path_waypoints_3d] if path_waypoints_3d else []

    # per-goal arrival (path_pose_index_arrival) and segment start (path_pose_index_segment_start): for exact utterance time/position mapping
    prev_arrival = 0

    # Context for LLM: phase1 goals with observed poses and arrival/segment indices
    phase1_goals_ctx = []
    for i, gid in enumerate(goal_order):
        oid = goal_id_to_object_id.get(gid)
        g = next((x for x in phase1_goals if x.get("object_id") == oid), {})
        goal_pos = g.get("position")
        arrival_idx = waypoint_index_for_goal(path_waypoints_3d, goal_pos) if goal_pos and path_waypoints_3d else prev_arrival
        arrival_idx = max(0, min(arrival_idx, n_path - 1))
        segment_start = prev_arrival
        prev_arrival = arrival_idx

        entry = {
            "goal_id": gid,
            "object_id": oid,
            "label": g.get("label", "") or oid,
            "path_pose_index_segment_start": segment_start,
            "path_pose_index_arrival": arrival_idx,
            "arrival_position": list(path_waypoints_3d[arrival_idx])[:3] if path_waypoints_3d and arrival_idx < len(path_waypoints_3d) else None,
        }
        fo = g.get("first_observed_pose") or {}
        lo = g.get("last_observed_pose") or {}
        if fo.get("position"):
            entry["first_observed_robot_position"] = list(fo["position"])[:3]
        if lo.get("position"):
            entry["last_observed_robot_position"] = list(lo["position"])[:3]
        phase1_goals_ctx.append(entry)

    observed_ctx = []
    for o in observed_list[:80]:
        obj = {
            "object_id": o.get("object_id"),
            "label": o.get("label", "") or o.get("object_id"),
            "path_pose_index_start": o.get("first_waypoint_idx"),
            "path_pose_index_end": o.get("last_waypoint_idx"),
        }
        fo = o.get("first_observed_pose") or {}
        lo = o.get("last_observed_pose") or {}
        if fo.get("position"):
            obj["first_observed_robot_position"] = list(fo["position"])[:3]
        if lo.get("position"):
            obj["last_observed_robot_position"] = list(lo["position"])[:3]
        observed_ctx.append(obj)
    members_ctx = []
    if household_persona and household_persona.get("members"):
        for m in household_persona["members"]:
            members_ctx.append({
                "name": m.get("name"),
                "role": m.get("role"),
                "age": m.get("age"),
                "personality": m.get("personality"),
                "speech_style": m.get("speech_style"),
            })
    # limit speakers to the number of participating users
    num_users = max(1, num_users)
    if members_ctx:
        num_users = min(num_users, len(members_ctx))
        participating = members_ctx[:num_users]
    else:
        participating = [{"name": f"user_{i+1}", "speech_style": "natural", "age": None, "personality": None} for i in range(num_users)]
    participating_speakers = [m.get("name") or f"user_{i+1}" for i, m in enumerate(participating)]
    lifecycle_ctx = []
    if object_lifecycle:
        for e in object_lifecycle[:100]:
            lifecycle_ctx.append(_lifecycle_row_for_dialogue_llm(e))

    # facts_table: segment (path_pose_index) on path_poses and its position
    facts_ctx = []
    if facts_table:
        for f in facts_table[:80]:
            ws = f.get("waypoint_start")
            fact_entry = {
                "object_id": f.get("object_id"),
                "path_pose_index_start": f.get("waypoint_start"),
                "path_pose_index_end": f.get("waypoint_end"),
                "description": (f.get("description") or "")[:150],
                "salient_attributes": f.get("salient_attributes") or [],
                "is_phase1_goal": f.get("is_phase1_goal"),
                "goal_id": f.get("goal_id"),
                "first_seen_rank": f.get("first_seen_rank"),
            }
            if path_waypoints_3d and ws is not None and 0 <= ws < len(path_waypoints_3d):
                fact_entry["path_position_at_start"] = list(path_waypoints_3d[ws])[:3]
            facts_ctx.append(fact_entry)

    user_msg = {
        "path_poses": path_poses_ctx,
        "num_path_poses": n_path,
        "num_users": num_users,
        "participating_speakers": participating_speakers,
        "household_members": participating,
        "phase1_goals": phase1_goals_ctx,
        "observed_objects": observed_ctx,
        "path_grounded_facts": facts_ctx,
        "object_lifecycle": lifecycle_ctx,
    }
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("[LLM full dialogue] No OPENAI_API_KEY; set env or pass --openai_api_key", file=sys.stderr)
        return [], None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return [], None
    try:
        resp = _openai_chat_complete(
            client,
            model=llm_model,
            messages=[
                {"role": "system", "content": LLM_FULL_DIALOGUE_SYSTEM},
                {"role": "user", "content": json.dumps(user_msg, ensure_ascii=False, indent=2)},
            ],
            max_tokens=2000,
            temperature=temperature,
        )
        raw = (resp.choices[0].message.content or "").strip()
        m = re.search(r"\[[\s\S]*\]", raw)
        arr = json.loads(m.group(0) if m else raw)
    except Exception as e:
        print(f"[LLM full dialogue] API/parse error: {e}", file=sys.stderr)
        try:
            raw_preview = (resp.choices[0].message.content or "")[:500] if resp and resp.choices else "(no response)"
            print(f"[LLM full dialogue] response preview: {raw_preview}", file=sys.stderr)
        except Exception:
            pass
        return [], None

    usage_info = None
    if getattr(resp, "usage", None) is not None:
        u = resp.usage
        usage_info = {
            "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
            "total_tokens": getattr(u, "total_tokens", 0) or 0,
        }
        cost = _estimate_llm_cost_usd(llm_model, usage_info["prompt_tokens"], usage_info["completion_tokens"])
        if cost is not None:
            usage_info["estimated_cost_usd"] = round(cost, 6)

    turns = []
    for t in arr:
        if not isinstance(t, dict):
            continue
        speaker = (t.get("speaker") or "robot").strip()
        text = (t.get("text") or "").strip()
        if not text:
            continue
        idx_s = int(t.get("path_pose_index_start", t.get("waypoint_start", 0)))
        idx_e = int(t.get("path_pose_index_end", t.get("waypoint_end", idx_s)))
        idx_s = max(0, min(idx_s, n_path - 1))
        idx_e = max(0, min(idx_e, n_path - 1))
        oids = t.get("grounded_object_ids")
        if isinstance(oids, list):
            oids = [str(x) for x in oids if x]
        else:
            oids = []
        turns.append({
            "speaker": speaker,
            "text": text,
            "path_pose_index_start": idx_s,
            "path_pose_index_end": idx_e,
            "waypoint_start": idx_s,
            "waypoint_end": idx_e,
            "grounded_object_ids": oids,
            "turn_type": TURN_TYPE_GENERIC,
        })
    return turns, usage_info


def _estimate_llm_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> Optional[float]:
    """Estimate cost in USD from token counts. Prices per 1M tokens (input, output). Returns None if model unknown."""
    prices = {
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4o": (2.50, 10.00),
        "gpt-4o-2024-08-06": (2.50, 10.00),
        "gpt-4-turbo": (10.00, 30.00),
        "gpt-4.1-mini": (0.40, 1.60),
        "gpt-4.1": (2.00, 8.00),
        # Per 1M tokens: input $1.25, output $10.00 (cached input not modeled here).
        "gpt-5.4": (1.25, 10.00),
    }
    if model in prices:
        inp, out = prices[model]
    elif "gpt-4.1-mini" in model or model.startswith("gpt-4.1-mini"):
        inp, out = prices["gpt-4.1-mini"]
    elif "gpt-4o-mini" in model or model.startswith("gpt-4o-mini"):
        inp, out = prices["gpt-4o-mini"]
    elif "gpt-4o" in model or model.startswith("gpt-4o"):
        inp, out = prices["gpt-4o"]
    elif "gpt-5.4" in model or model.startswith("gpt-5.4"):
        inp, out = prices["gpt-5.4"]
    else:
        return None
    return (prompt_tokens / 1_000_000 * inp) + (completion_tokens / 1_000_000 * out)


def main():
    parser = argparse.ArgumentParser(description="Generate virtual dialogue from memory benchmark episode(s)")
    parser.add_argument("--episode_dir", type=str, help="Single episode directory")
    parser.add_argument("--benchmark_dir", type=str, help="Benchmark root (process all episodes)")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for JSON (default: episode dir)")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="Total video frames for shared timeline; use same as visualize_memory_episode --max_rgb_frames (e.g. 120) to align with path_video.mp4")
    parser.add_argument("--fps", type=float, default=4.0,
                        help="FPS for time_start_s/time_end_s; must match visualize_memory_episode (default: 4)")
    parser.add_argument("--start_datetime", type=str, default=None,
                        help="Base date/time for timeline (e.g. '2025-02-26 14:30:00' or '2025-02-26'); turns get time_start_iso, time_end_iso")
    parser.add_argument("--output_script", action="store_true", help="Also write dialogue_script.txt")
    # Incremental: user gives partial info, robot asks questions
    parser.add_argument("--incremental", action="store_true", help="User gives partial info; robot asks to get more detail")
    parser.add_argument("--max_qa_per_goal", type=int, default=2, help="Max Q&A exchanges per goal in incremental mode (default: 2)")
    # Multi-user: multiple users take turns giving goals
    parser.add_argument("--multi_user", action="store_true", help="Assign goals to user_1 and user_2 (or --user_names)")
    parser.add_argument("--user_assignment", type=str, default=None,
                        help="Comma-separated user ids per goal, e.g. '1,1,2,2,1,2'. If not set, alternates 1,2,1,2,...")
    parser.add_argument("--user_names", type=str, default=None, help="Display names for users, e.g. 'Alice,Bob' (user_1=Alice, user_2=Bob)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for incremental Q&A variety")
    # LLM: question-appropriate user answers (OpenAI; requires --incremental)
    parser.add_argument("--use_llm", action="store_true",
                        help="Use ChatGPT/OpenAI to generate user answers that fit each robot question (incremental only)")
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-4.1",
        help="OpenAI model id (default: gpt-4.1, as recorded in the released dialogue_metadata.json)",
    )
    parser.add_argument("--openai_api_key", type=str, default=None,
                        help="OpenAI API key (or set OPENAI_API_KEY, or put key in SCRIPT_DIR/.openai_key)")
    parser.add_argument("--grounded_llm", action="store_true",
                        help="Rewrite turns with LLM using episode-grounded context packets (recommended)")
    parser.add_argument("--llm_turn_retries", type=int, default=2,
                        help="Retries per turn for grounded LLM surfacing (default: 2)")
    parser.add_argument("--llm_temperature", type=float, default=0.35,
                        help="Sampling temperature for grounded LLM surfacing (default: 0.35)")
    parser.add_argument("--include_phase2_dialogue", action="store_true",
                        help="Include Phase2 goals in dialogue (default: Phase1 only; Phase2 = evaluation targets, no dialogue)")
    parser.add_argument("--history_from_facts", action="store_true",
                        help="Generate history dialogue from facts_table (dialogue acts + grounded_object_ids); requires facts_table.json")
    parser.add_argument("--history_max_turns", type=int, default=20, help="Max turns for --history_from_facts (default: 20)")
    parser.add_argument("--profiles_dir", type=str, default=None,
                        help="Scene memory profiles root (scene_id/household_persona.json, object_lifecycle_events.json). Default: SCRIPT_DIR/scene_memory_profiles")
    parser.add_argument("--llm_full_dialogue", action="store_true",
                        help="Generate full dialogue with LLM using episode + household persona + object lifecycle; requires OPENAI_API_KEY")
    parser.add_argument("--num_users", type=int, default=1,
                        help="Number of human users in dialogue (1, 2, 3, ...). Used with --llm_full_dialogue (default: 1)")
    # Rule-based QA/consistency validation
    parser.add_argument("--rule_validate", action="store_true",
                        help="Run rule-based validation on generated dialogue against episode facts")
    parser.add_argument("--rule_strict_valid_observation", action="store_true",
                        help="Treat mentions of objects with only valid_observation=false as major issues")
    parser.add_argument("--rule_drop_critical_turns", action="store_true",
                        help="Drop turns that violate critical validation rules (keeps others)")
    parser.add_argument("--validation_report", action="store_true",
                        help="Write validation report JSON next to dialogue output")
    args = parser.parse_args()
    
    if args.episode_dir:
        ep_dirs = [Path(args.episode_dir).resolve()]
    elif args.benchmark_dir:
        bench = Path(args.benchmark_dir).resolve()
        ep_dirs = sorted([d for d in bench.iterdir() if d.is_dir() and (d / "episode_info.json").exists()])
    else:
        parser.error("--episode_dir or --benchmark_dir required")

    user_names_list = [x.strip() for x in args.user_names.split(",")] if args.user_names else None
    rng = random.Random(args.seed) if args.seed is not None else None
    openai_api_key = (
        args.openai_api_key
        or os.environ.get("OPENAI_API_KEY")
        or load_openai_api_key_from_file()
    )
    if args.use_llm and not args.incremental:
        print("Warning: --use_llm has no effect without --incremental", file=sys.stderr)
    if (args.use_llm or args.grounded_llm) and not openai_api_key:
        print("Warning: LLM option set but no API key (--openai_api_key, OPENAI_API_KEY, or .openai_key); LLM steps will fallback to template text", file=sys.stderr)

    for ep_dir in ep_dirs:
        if not (ep_dir / "episode_info.json").exists():
            print(f"Skip (missing episode_info.json): {ep_dir}", file=sys.stderr)
            continue

        ep_info, final_entries, goal_order = load_episode(ep_dir)
        n_goals = len(goal_order)

        goal_user_ids = None
        if args.multi_user:
            goal_user_ids = parse_user_assignment(args.user_assignment or "1,2", n_goals)
            if not goal_user_ids:
                goal_user_ids = [1 + (i % 2) for i in range(n_goals)]

        phase1_only = not args.include_phase2_dialogue
        profiles_dir = Path(args.profiles_dir or (SCRIPT_DIR / "scene_memory_profiles")).resolve()
        persona = None
        if args.llm_full_dialogue:
            scene_id = ep_info.get("scene_id", "")
            observed_oids = _observed_and_phase1_object_ids(ep_info)
            persona = load_household_persona(profiles_dir, scene_id)
            lifecycle = load_object_lifecycle_for_episode(profiles_dir, scene_id, observed_oids)
            facts_table = load_facts_table(ep_dir, ep_info)
            turns, llm_usage = generate_dialogue_llm_full(
                ep_info, final_entries, goal_order,
                household_persona=persona,
                object_lifecycle=lifecycle,
                facts_table=facts_table,
                num_users=args.num_users,
                max_frames=args.max_frames,
                llm_model=args.llm_model,
                api_key=openai_api_key,
                temperature=args.llm_temperature,
            )
            if llm_usage:
                msg = f"[LLM usage] {ep_dir.name}: prompt_tokens={llm_usage.get('prompt_tokens', 0)}, completion_tokens={llm_usage.get('completion_tokens', 0)}, total_tokens={llm_usage.get('total_tokens', 0)}"
                if llm_usage.get("estimated_cost_usd") is not None:
                    msg += f", estimated_cost_usd={llm_usage['estimated_cost_usd']}"
                print(msg, file=sys.stderr)
            if not turns:
                print(f"Skip (LLM full dialogue returned no turns): {ep_dir}", file=sys.stderr)
                continue
            allowed_oids = _observed_and_phase1_object_ids(ep_info)
            # validation allows only speakers matching the participating users
            num_users = max(1, args.num_users)
            if persona and persona.get("members"):
                participating_names = [m.get("name") for m in persona["members"][:num_users] if m.get("name")]
            else:
                participating_names = [f"user_{i+1}" for i in range(num_users)]
            allowed_speakers = {"robot", *participating_names}
            turns, warnings = validate_turns_grounded(turns, allowed_oids, allowed_speakers)
            for w in warnings:
                print(f"  [validate] {w}", file=sys.stderr)
            n_path = len(ep_info.get("path_waypoints_3d") or [])
            for t in turns:
                _add_frames(t, t.get("waypoint_start", 0), t.get("waypoint_end", 0), n_path, args.max_frames)
        elif args.history_from_facts:
            facts_table = load_facts_table(ep_dir, ep_info)
            if not facts_table:
                print(f"Skip (no facts_table): {ep_dir}", file=sys.stderr)
                continue
            turns = generate_history_from_facts(
                ep_info, facts_table, goal_order,
                max_turns=args.history_max_turns,
                max_frames=args.max_frames,
                goal_user_ids=goal_user_ids,
                user_names=user_names_list,
                rng=rng,
            )
        elif args.incremental:
            turns = generate_dialogue_incremental(
                ep_info, final_entries, goal_order,
                max_qa_per_goal=args.max_qa_per_goal,
                max_frames=args.max_frames,
                goal_user_ids=goal_user_ids,
                user_names=user_names_list,
                rng=rng,
                use_llm=args.use_llm,
                llm_model=args.llm_model,
                llm_api_key=openai_api_key,
                phase1_only=phase1_only,
            )
        else:
            turns = generate_dialogue(
                ep_info, final_entries, goal_order,
                max_frames=args.max_frames,
                goal_user_ids=goal_user_ids,
                user_names=user_names_list,
                phase1_only=phase1_only,
            )

        if args.grounded_llm:
            turns = surface_dialogue_with_llm(
                turns,
                ep_info=ep_info,
                final_entries=final_entries,
                goal_order=goal_order,
                model=args.llm_model,
                api_key=openai_api_key,
                retries=max(1, args.llm_turn_retries),
                temperature=args.llm_temperature,
                user_names=user_names_list,
                history_max=12,
            )

        validation_result: Optional[Dict[str, Any]] = None
        if args.rule_validate:
            llm_full_users = args.num_users if args.llm_full_dialogue else None
            allowed_speakers = _allowed_speakers_for_validation(
                user_names=user_names_list,
                goal_user_ids=goal_user_ids,
                llm_full_num_users=llm_full_users,
            )
            if args.llm_full_dialogue and persona and persona.get("members"):
                # Also allow real household names used by llm_full_dialogue.
                for m in persona.get("members", [])[: max(1, args.num_users)]:
                    name = m.get("name")
                    if name:
                        allowed_speakers.add(str(name))
            validation_result = validate_dialogue_rule_based(
                turns=turns,
                ep_info=ep_info,
                allowed_speakers=allowed_speakers,
                strict_valid_observation=args.rule_strict_valid_observation,
            )
            s = validation_result["summary"]
            print(
                f"[rule-validate] {ep_dir.name}: critical={s['critical']}, major={s['major']}, minor={s['minor']}, score={s['quality_score']}",
                file=sys.stderr,
            )
            if args.rule_drop_critical_turns and validation_result.get("issues"):
                bad_turns = {
                    int(it["turn_idx"])
                    for it in validation_result["issues"]
                    if it.get("severity") == "critical" and int(it.get("turn_idx", -1)) >= 0
                }
                if bad_turns:
                    old_n = len(turns)
                    turns = [t for i, t in enumerate(turns) if i not in bad_turns]
                    print(
                        f"[rule-validate] Dropped {old_n - len(turns)} critical turn(s) from {ep_dir.name}",
                        file=sys.stderr,
                    )

        path_waypoints_3d = ep_info.get("path_waypoints_3d") or []
        total_frames = args.max_frames if args.max_frames is not None else max(1, len(path_waypoints_3d))
        start_dt = parse_start_datetime(args.start_datetime)
        timeline, turns_with_time = build_unified_timeline(
            path_waypoints_3d, turns, total_frames=total_frames, fps=args.fps, start_datetime=start_dt,
            path_poses_full=ep_info.get("path_poses"),
        )

        out_dir = Path(args.out_dir) if args.out_dir else ep_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.out_dir:
            out_json = out_dir / f"{ep_dir.name}_dialogue.json"
        else:
            out_json = ep_dir / "dialogue.json"
        payload = {
            "episode": ep_dir.name,
            "scene_id": ep_info.get("scene_id"),
            "episode_id": ep_info.get("episode_id"),
            "episode_dir": str(ep_dir),
            "timeline": timeline,
            "turns": turns_with_time,
        }
        if args.multi_user and user_names_list:
            payload["user_names"] = user_names_list
        if args.incremental:
            payload["mode"] = "incremental"
        if args.incremental and args.use_llm:
            payload["use_llm"] = True
            payload["llm_model"] = args.llm_model
        if args.grounded_llm:
            payload["grounded_llm"] = True
            payload["llm_model"] = args.llm_model
        if goal_user_ids:
            payload["goal_user_ids"] = goal_user_ids
        if args.history_from_facts:
            payload["facts_table_source"] = "facts_table.json"
        if validation_result is not None:
            payload["rule_validation"] = validation_result["summary"]
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Wrote {out_json}")

        if args.validation_report and validation_result is not None:
            if args.out_dir:
                report_path = out_dir / f"{ep_dir.name}_dialogue_validation.json"
            else:
                report_path = ep_dir / "dialogue_validation.json"
            report_payload = {
                "episode": ep_dir.name,
                "scene_id": ep_info.get("scene_id"),
                "episode_id": ep_info.get("episode_id"),
                "summary": validation_result.get("summary", {}),
                "issues": validation_result.get("issues", []),
            }
            with open(report_path, "w", encoding="utf-8") as rf:
                json.dump(report_payload, rf, indent=2, ensure_ascii=False)
            print(f"Wrote {report_path}")

        if args.output_script:
            if args.out_dir:
                script_path = out_dir / f"{ep_dir.name}_dialogue_script.txt"
            else:
                script_path = ep_dir / "dialogue_script.txt"
            lines = [f"[{t['speaker'].upper()}] {t['text']}" for t in turns]
            script_path.write_text("\n\n".join(lines), encoding="utf-8")
            print(f"Wrote {script_path}")


if __name__ == "__main__":
    main()
