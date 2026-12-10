import json
import logging
import os
import re
import time
from typing import Any, Dict, Optional

import openai
from openai import OpenAI

from src.const import resolve_openai_api_key, resolve_openai_base_url


def _cfg_value(cfg: Any, name: str, default: Any = None) -> Any:
    return getattr(cfg, name, default) if cfg is not None else default


def _bool_cfg(cfg: Any, name: str, default: bool = False) -> bool:
    value = _cfg_value(cfg, name, default)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "none", ""}
    return bool(value)


def _parse_score(text: Any) -> Optional[float]:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for key in ("score", "rating", "llm_match_score"):
                if key in data:
                    return float(data[key])
        if isinstance(data, (int, float)):
            return float(data)
    except Exception:
        pass
    match = re.search(r"(?<!\d)([1-5](?:\.\d+)?)(?!\d)", raw)
    if not match:
        return None
    return float(match.group(1))


def _score_to_0_100(score: Optional[float]) -> Optional[float]:
    if score is None:
        return None
    clipped = min(5.0, max(1.0, float(score)))
    return 100.0 * (clipped - 1.0) / 4.0


def _judge_prompt(question: str, answer: str, prediction: str) -> str:
    return (
        "You are evaluating an embodied question-answering prediction.\n"
        "Rate whether the prediction answers the question with the same meaning as the reference answer.\n\n"
        "Scoring rubric:\n"
        "5: fully correct; the prediction is semantically equivalent to the reference.\n"
        "4: mostly correct; minor missing detail but no contradiction.\n"
        "3: partially correct; contains some correct information but incomplete or vague.\n"
        "2: mostly incorrect; only weakly related to the reference.\n"
        "1: incorrect, unknown, empty, or contradictory.\n\n"
        "Be tolerant of paraphrases, articles, punctuation, capitalization, and first/third-person wording "
        "when the referent is clear. Do not require exact wording.\n\n"
        f"Question: {question}\n"
        f"Reference answer: {answer}\n"
        f"Prediction: {prediction}\n\n"
        'Return only JSON in this exact format: {"score": <1-5>, "reason": "<short reason>"}'
    )


def _openai_judge(prompt: str, cfg: Any) -> Optional[str]:
    api_key = resolve_openai_api_key(cfg)
    base_url = resolve_openai_base_url(cfg)
    if not api_key:
        raise RuntimeError(
            "OpenAI API key is not set. Provide openai_api_key, openai_api_key_file, OPENAI_API_KEY, or OPENAI_API_KEY_FILE."
        )
    client = OpenAI(
        base_url=base_url or None,
        api_key=api_key,
        max_retries=0,
    )
    model = _cfg_value(cfg, "qa_llm_match_model", None) or _cfg_value(
        cfg, "openai_judge_model", "gpt-4o-mini"
    )
    max_tries = int(_cfg_value(cfg, "qa_llm_match_max_tries", 3))
    for attempt in range(max_tries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a strict but fair QA evaluator."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=256,
            )
            return completion.choices[0].message.content
        except openai.RateLimitError as e:
            response = getattr(e, "response", None)
            headers = getattr(response, "headers", None) or {}
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            wait_seconds = 10.0
            if retry_after:
                try:
                    wait_seconds = min(60.0, max(1.0, float(retry_after)))
                except ValueError:
                    pass
            time.sleep(wait_seconds)
        except openai.APIConnectionError:
            time.sleep(min(30.0, 3.0 * (2 ** attempt)))
        except Exception as e:
            logging.exception("OpenAI QA judge failed on attempt %d: %s", attempt + 1, e)
            time.sleep(min(30.0, 3.0 * (2 ** attempt)))
    return None


def _qwen_judge(prompt: str, cfg: Any) -> Optional[str]:
    from src.vlm_qwen3 import generate_from_prompt

    model_id = _cfg_value(cfg, "qa_llm_match_model", None) or _cfg_value(
        cfg, "vlm_model", "Qwen/Qwen3-VL-4B-Instruct"
    )
    attn_impl = _cfg_value(cfg, "qa_llm_match_attn_impl", None)
    if attn_impl is None:
        attn_impl = _cfg_value(cfg, "vlm_attn_impl", None)
    dtype = _cfg_value(cfg, "qa_llm_match_dtype", None)
    if dtype is None:
        dtype = _cfg_value(cfg, "vlm_dtype", None)
    device_map = _cfg_value(cfg, "qa_llm_match_device_map", None)
    if device_map is None:
        device_map = _cfg_value(cfg, "vlm_device_map", None)
    max_new_tokens = int(_cfg_value(cfg, "qa_llm_match_max_new_tokens", 256))
    greedy = _bool_cfg(cfg, "qa_llm_match_greedy", True)

    return generate_from_prompt(
        "You are a strict but fair QA evaluator.",
        [(prompt,)],
        model_id=model_id,
        attn_impl=attn_impl,
        dtype=dtype,
        device_map=device_map,
        max_new_tokens=max_new_tokens,
        greedy=greedy,
        temperature=float(_cfg_value(cfg, "qa_llm_match_temperature", 0.0)),
        top_p=float(_cfg_value(cfg, "qa_llm_match_top_p", 1.0)),
        top_k=int(_cfg_value(cfg, "qa_llm_match_top_k", 0)),
        repetition_penalty=float(_cfg_value(cfg, "qa_llm_match_repetition_penalty", 1.0)),
        presence_penalty=float(_cfg_value(cfg, "qa_llm_match_presence_penalty", 0.0)),
    )


def get_qa_llm_match_score(
    *,
    question: str,
    answer: str,
    prediction: str,
    cfg: Any,
) -> Dict[str, Any]:
    if prediction is None or not str(prediction).strip():
        # empty predictions get the minimum score without judging (prevents the LLM judge from mis-scoring empty inputs)
        return {"backend": "rule", "score": 1.0, "score_0_100": 0.0,
                "raw_response": "empty prediction -> score 1"}
    backend = str(_cfg_value(cfg, "qa_llm_match_backend", "same") or "same").lower()
    if backend == "same":
        backend = str(_cfg_value(cfg, "vlm_backend", "openai") or "openai").lower()
    prompt = _judge_prompt(question, answer, prediction)

    raw_response = None
    if backend in {"qwen", "qwen3", "qwen3-vl", "qwen3vl"}:
        raw_response = _qwen_judge(prompt, cfg)
    elif backend in {"openai", "gpt", "gpt-4o"}:
        raw_response = _openai_judge(prompt, cfg)
    else:
        raise ValueError(f"Unsupported qa_llm_match_backend: {backend}")

    score = _parse_score(raw_response)
    return {
        "backend": backend,
        "score": score,
        "score_0_100": _score_to_0_100(score),
        "raw_response": raw_response,
    }
