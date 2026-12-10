from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from io import BytesIO
from typing import List, Optional, Sequence, Tuple

import torch
from PIL import Image


# contents format used by this repo:
# - Sequence of tuples:
#   - (text,)
#   - (text, base64_png)
ContentItem = Tuple[str, ...]


@dataclass
class _QwenState:
    model: object
    processor: object
    model_id: str
    attn_impl: Optional[str]
    dtype: Optional[str]
    device_map: Optional[str]


_STATE: Optional[_QwenState] = None


class PresencePenaltyLogitsProcessor:
    """Apply an OpenAI-style presence penalty to tokens already generated."""

    def __init__(self, penalty: float):
        self.penalty = float(penalty)

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self.penalty == 0.0:
            return scores
        for batch_idx, token_ids in enumerate(input_ids):
            scores[batch_idx, torch.unique(token_ids)] -= self.penalty
        return scores


def _b64png_to_pil(b64: str) -> Image.Image:
    data = base64.b64decode(b64)
    img = Image.open(BytesIO(data))
    # Qwen processors generally expect RGB for images.
    return img.convert("RGB")


def _infer_input_device(model: object) -> torch.device:
    """
    Choose a safe device to place input tensors on.

    Notes:
    - With `device_map="auto"`, model weights can be sharded; `model.device` may be
      missing or even be a meta device. In that case, fall back to the first real
      parameter device, then to the first CUDA device if available.
    """
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type != "meta":
        return dev
    try:
        for p in model.parameters():
            if p.device.type != "meta":
                return p.device
    except Exception:
        pass
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def _load_state(
    *,
    model_id: str,
    attn_impl: Optional[str],
    dtype: Optional[str],
    device_map: Optional[str],
) -> _QwenState:
    global _STATE
    if (
        _STATE is not None
        and _STATE.model_id == model_id
        and _STATE.attn_impl == attn_impl
        and _STATE.dtype == dtype
        and _STATE.device_map == device_map
    ):
        return _STATE

    # Lazy import so OpenAI path doesn't require transformers.
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    kwargs = {
        "device_map": device_map or "auto",
    }
    # Follow current transformers API: prefer `dtype` (torch_dtype is deprecated in some paths).
    # Allow: "auto", "bfloat16", "float16", "float32".
    if dtype:
        if dtype == "auto":
            kwargs["dtype"] = "auto"
        else:
            kwargs["dtype"] = getattr(torch, dtype)
    else:
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl  # e.g. "flash_attention_2"

    # Qwen3-VL MoE checkpoints (e.g. 30B-A3B) use a separate model class.
    _mid = str(model_id).lower()
    if "a3b" in _mid or "moe" in _mid:
        from transformers import Qwen3VLMoeForConditionalGeneration as _ModelCls
    else:
        _ModelCls = Qwen3VLForConditionalGeneration
    model = _ModelCls.from_pretrained(model_id, **kwargs)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)

    _STATE = _QwenState(
        model=model,
        processor=processor,
        model_id=model_id,
        attn_impl=attn_impl,
        dtype=dtype,
        device_map=device_map,
    )
    return _STATE


def generate_from_prompt(
    sys_prompt: str,
    contents: Sequence[ContentItem],
    *,
    model_id: str,
    attn_impl: Optional[str] = None,
    dtype: Optional[str] = None,
    device_map: Optional[str] = None,
    max_new_tokens: int = 256,
    greedy: bool = True,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
) -> str:
    """
    Returns assistant text for (sys_prompt + user multi-part contents).
    """
    state = _load_state(
        model_id=model_id,
        attn_impl=attn_impl,
        dtype=dtype,
        device_map=device_map,
    )

    user_parts: List[dict] = []
    images: List[Image.Image] = []
    for item in contents:
        text = item[0]
        if text:
            user_parts.append({"type": "text", "text": text})
        if len(item) == 2:
            img = _b64png_to_pil(item[1])
            images.append(img)
            # keep an image placeholder in the chat content
            # (actual pixels are passed via `images=...` below)
            user_parts.append({"type": "image"})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": user_parts},
    ]

    # More robust than tokenize=True for Qwen-VL processors:
    # build prompt text first, then feed images separately.
    prompt_text = state.processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    input_device = _infer_input_device(state.model)
    inputs = state.processor(
        text=prompt_text,
        images=images if images else None,
        return_tensors="pt",
    ).to(input_device)

    # Generation config:
    # - greedy=True: do_sample=False (stable)
    # - greedy=False: sampling with (temperature, top_p, top_k)
    logits_processor = None
    if presence_penalty:
        from transformers import LogitsProcessorList

        logits_processor = LogitsProcessorList(
            [PresencePenaltyLogitsProcessor(presence_penalty)]
        )
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": not greedy,
        "repetition_penalty": repetition_penalty,
        "logits_processor": logits_processor,
        # extra stability guards
        "remove_invalid_values": True,
        "renormalize_logits": True,
    }
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
    if not greedy:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
        if top_k and top_k > 0:
            gen_kwargs["top_k"] = int(top_k)
    with torch.inference_mode():
        generated_ids = state.model.generate(**inputs, **gen_kwargs)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    out = state.processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return out[0] if out else ""
