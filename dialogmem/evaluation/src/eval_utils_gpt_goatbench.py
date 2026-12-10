import openai
from openai import OpenAI
from PIL import Image
import base64
from io import BytesIO
import os
import time
from typing import Optional
import logging
import re
import numpy as np
from src.const import *


def _get_cfg_value(cfg, name, default=None):
    if cfg is None:
        return default
    return getattr(cfg, name, default)


def _get_bool(value, default):
    if value is None or value == "":
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no"}
    return bool(value)


def _get_qwen_param(cfg, cfg_name, env_name, default, cast):
    value = _get_cfg_value(cfg, cfg_name, None)
    if value is None or value == "":
        value = os.environ.get(env_name, default)
    return cast(value)


def _get_openai_client(cfg=None):
    api_key = resolve_openai_api_key(cfg)
    base_url = resolve_openai_base_url(cfg)
    if not api_key:
        raise RuntimeError(
            "OpenAI API key is not set. Provide openai_api_key, openai_api_key_file, OPENAI_API_KEY, or OPENAI_API_KEY_FILE."
        )
    return OpenAI(
        base_url=base_url or None,
        api_key=api_key,
        max_retries=0,
    )


def _retry_wait_seconds(retry_count: int, default_wait: float = 5.0) -> float:
    return min(60.0, default_wait * (2 ** retry_count))


def _rate_limit_wait_seconds(err, retry_count: int) -> float:
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None) or {}
    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after:
        try:
            return min(60.0, max(1.0, float(retry_after)))
        except ValueError:
            pass
    return _retry_wait_seconds(retry_count, default_wait=5.0)


def _get_openai_generation_kwargs(cfg=None):
    greedy = _get_bool(_get_cfg_value(cfg, "vlm_greedy", False), False)
    temperature = float(_get_cfg_value(cfg, "vlm_temperature", 0.7))
    top_p = float(_get_cfg_value(cfg, "vlm_top_p", 0.95))
    presence_penalty = float(_get_cfg_value(cfg, "vlm_presence_penalty", 0.0))
    max_tokens = int(_get_cfg_value(cfg, "vlm_max_new_tokens", 4096))
    if greedy:
        temperature = 0.0
        top_p = 1.0
    return {
        "model": _get_cfg_value(cfg, "vlm_model", "gpt-4o"),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "presence_penalty": presence_penalty,
    }


def format_content(contents):
    formated_content = []
    for c in contents:
        formated_content.append({"type": "text", "text": c[0]})
        if len(c) == 2:
            formated_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{c[1]}",
                        "detail": os.environ.get("OPENAI_IMAGE_DETAIL", "high"),
                    },
                }
            )
    return formated_content


# send information to openai
def call_openai_api(sys_prompt, contents, cfg=None) -> Optional[str]:
    backend = getattr(cfg, "vlm_backend", None) if cfg is not None else None
    backend = (backend or os.environ.get("VLM_BACKEND", "openai")).strip().lower()
    if backend in {"qwen", "qwen3", "qwen3-vl", "qwen3vl"}:
        try:
            from src.vlm_qwen3 import generate_from_prompt

            model_id = getattr(cfg, "vlm_model", None) if cfg is not None else None
            model_id = model_id or os.environ.get(
                "QWEN_VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct"
            )
            attn_impl = getattr(cfg, "vlm_attn_impl", None) if cfg is not None else None
            attn_impl = (attn_impl or os.environ.get("QWEN_VLM_ATTN_IMPL", "")).strip() or None
            dtype = getattr(cfg, "vlm_dtype", None) if cfg is not None else None
            dtype = (dtype or os.environ.get("QWEN_VLM_DTYPE", "")).strip() or None
            if not dtype:
                torch_dtype = getattr(cfg, "vlm_torch_dtype", None) if cfg is not None else None
                torch_dtype = (torch_dtype or os.environ.get("QWEN_VLM_TORCH_DTYPE", "")).strip() or None
                dtype = torch_dtype
            device_map = getattr(cfg, "vlm_device_map", None) if cfg is not None else None
            device_map = (device_map or os.environ.get("QWEN_VLM_DEVICE_MAP", "")).strip() or None
            max_new_tokens = _get_cfg_value(cfg, "vlm_max_new_tokens", None)
            if max_new_tokens is None or max_new_tokens == "":
                max_new_tokens = os.environ.get(
                    "QWEN_VLM_MAX_NEW_TOKENS",
                    os.environ.get("out_seq_length", "16384"),
                )
            max_new_tokens = int(max_new_tokens)

            # decoding controls (env names aligned with your exports)
            greedy = _get_bool(
                _get_cfg_value(cfg, "vlm_greedy", os.environ.get("greedy", "false")),
                False,
            )
            temperature = _get_qwen_param(
                cfg, "vlm_temperature", "temperature", "0.7", float
            )
            top_p = _get_qwen_param(cfg, "vlm_top_p", "top_p", "0.8", float)
            top_k = _get_qwen_param(cfg, "vlm_top_k", "top_k", "20", int)
            repetition_penalty = _get_qwen_param(
                cfg, "vlm_repetition_penalty", "repetition_penalty", "1.0", float
            )
            presence_penalty = _get_qwen_param(
                cfg, "vlm_presence_penalty", "presence_penalty", "1.5", float
            )
            _qwen_out = generate_from_prompt(
                sys_prompt,
                contents,
                model_id=model_id,
                attn_impl=attn_impl,
                dtype=dtype,
                device_map=device_map,
                max_new_tokens=max_new_tokens,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
            )
            # Thinking variants emit a reasoning block before the answer; drop it.
            if isinstance(_qwen_out, str) and "</think>" in _qwen_out:
                _qwen_out = _qwen_out.rsplit("</think>", 1)[1].strip()
            return _qwen_out
        except Exception as e:
            logging.exception(f"Qwen3-VL backend failed, falling back to OpenAI: {e}")

    max_tries = 5
    retry_count = 0
    formated_content = format_content(contents)
    message_text = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": formated_content},
    ]
    client = _get_openai_client(cfg)
    generation_kwargs = _get_openai_generation_kwargs(cfg)
    while retry_count < max_tries:
        try:
            completion = client.chat.completions.create(
                messages=message_text,
                **generation_kwargs,
            )
            usage_log = os.environ.get("OPENAI_USAGE_LOG")
            if usage_log and getattr(completion, "usage", None) is not None:
                try:
                    import json as _json
                    with open(usage_log, "a") as _f:
                        _f.write(_json.dumps({
                            "prompt_tokens": completion.usage.prompt_tokens,
                            "completion_tokens": completion.usage.completion_tokens,
                        }) + "\n")
                except Exception:
                    pass
            return completion.choices[0].message.content
        except openai.RateLimitError as e:
            wait_seconds = _rate_limit_wait_seconds(e, retry_count)
            print(f"Rate limit error, waiting for {wait_seconds:.1f}s :: {str(e)[:300]}")
            time.sleep(wait_seconds)
            retry_count += 1
            continue
        except openai.APIConnectionError as e:
            wait_seconds = _retry_wait_seconds(retry_count, default_wait=3.0)
            print(f"API connection error, waiting for {wait_seconds:.1f}s")
            time.sleep(wait_seconds)
            retry_count += 1
            continue
        except Exception as e:
            wait_seconds = _retry_wait_seconds(retry_count, default_wait=3.0)
            print("Error: ", e)
            time.sleep(wait_seconds)
            retry_count += 1
            continue

    return None


# encode tensor images to base64 format
def _to_qwen_safe_pil_image(img):
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim < 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        arr = np.zeros((1, 1, 3), dtype=np.uint8)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(arr)
    width, height = pil_img.size
    if width <= 0 or height <= 0:
        pil_img = Image.new("RGB", (1, 1), 0)
        width, height = pil_img.size

    # Qwen-VL rejects images with extreme aspect ratios. Thin object crops can
    # occur after detector bbox scaling, so pad them instead of failing over.
    if max(width, height) / max(1, min(width, height)) >= 200:
        side = max(width, height)
        canvas = Image.new(pil_img.mode, (side, side), 0)
        canvas.paste(pil_img, ((side - width) // 2, (side - height) // 2))
        pil_img = canvas
    return pil_img


def encode_tensor2base64(img):
    img = _to_qwen_safe_pil_image(img)
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode("utf-8")
    return img_base64


def format_question(step):
    question = step["question"]
    image_goal = None
    if "task_type" in step and step["task_type"] == "image":
        with open(step["image"], "rb") as image_file:
            image_goal = base64.b64encode(image_file.read()).decode("utf-8")
    elif step.get("image_goal_b64"):
        image_goal = step["image_goal_b64"]

    return question, image_goal


def get_step_info(step, cfg=None, verbose=False):
    # 1 get question data
    question, image_goal = format_question(step)

    # 2 get step information(egocentric, frontier, snapshot)
    # 2.1 get egocentric views
    egocentric_imgs = []
    if step.get("use_egocentric_views", False):
        for egocentric_view in step["egocentric_views"]:
            egocentric_imgs.append(encode_tensor2base64(egocentric_view))

    # 2.2 get frontiers
    frontier_imgs = []
    for frontier in step["frontier_imgs"]:
        frontier_imgs.append(encode_tensor2base64(frontier))

    # 2.3 get snapshots
    snapshot_classes = {}  # rgb_id -> list of classes
    snapshot_full_imgs = {}  # rgb_id -> full img
    snapshot_crops = {}  # rgb_id -> list of crops
    snapshot_clusters = {}  # rgb_id -> list of clusters
    obj_map = step["obj_map"]
    seen_classes = set()
    for i, rgb_id in enumerate(step["snapshot_imgs"].keys()):
        snapshot_img = step["snapshot_imgs"][rgb_id]["full_img"]
        snapshot_full_imgs[rgb_id] = encode_tensor2base64(snapshot_img)
        snapshot_crops[rgb_id] = [
            encode_tensor2base64(crop_data["crop"])
            for crop_data in step["snapshot_imgs"][rgb_id]["object_crop"]
        ]
        snapshot_class = [
            crop_data["obj_class"]
            for crop_data in step["snapshot_imgs"][rgb_id]["object_crop"]
        ]
        cluster_class = [
            obj_map[int(obj_id)] for obj_id in step["snapshot_objects"][rgb_id]
        ]
        # remove duplicates
        seen_classes.update(sorted(list(set(snapshot_class))))
        snapshot_classes[rgb_id] = snapshot_class
        snapshot_clusters[rgb_id] = cluster_class

    # 3 prefiltering, note that we need the obj_id_mapping
    keep_index = list(range(len(snapshot_full_imgs)))
    keep_index_snapshot = {
        rgb_id: list(range(len(snapshot_crops[rgb_id]))) for rgb_id in snapshot_crops
    }
    if step.get("use_prefiltering") is True:
        use_full_obj_list = step["use_full_obj_list"]
        n_prev_snapshot = len(snapshot_full_imgs)
        snapshot_classes, keep_index, keep_index_snapshot = prefiltering(
            question,
            snapshot_classes,
            snapshot_clusters,
            seen_classes,
            step["top_k_categories"],
            image_goal,
            use_full_obj_list,
            verbose=verbose,
            cfg=cfg,
        )
        snapshot_full_imgs = {
            rgb_id: snapshot_full_imgs[rgb_id] for rgb_id in keep_index_snapshot.keys()
        }
        for rgb_id in snapshot_classes.keys():
            snapshot_crops[rgb_id] = [
                snapshot_crops[rgb_id][i] for i in keep_index_snapshot[rgb_id]
            ]
        if verbose:
            logging.info(
                f"Prefiltering snapshot: {n_prev_snapshot} -> {len(snapshot_full_imgs)}"
            )

    return (
        question,
        image_goal,
        egocentric_imgs,
        frontier_imgs,
        snapshot_full_imgs,
        snapshot_classes,
        snapshot_crops,
        keep_index,
        keep_index_snapshot,
    )


def format_explore_prompt(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_imgs,
    snapshot_classes,
    snapshot_crops,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
    snapshot_dialogue=None,
    dialogue_cfg=None,
):
    sys_prompt = "Task: You are an agent in an indoor scene that is able to observe the surroundings and explore the environment. You are tasked with indoor navigation, and you are required to choose either a Snapshot or a Frontier image to explore and find the target object required in the question.\n"

    content = []
    # 1 here is some basic info
    text = "Definitions:\n"
    text += (
        "Snapshot: A focused observation of several objects. It contains a full image of the cluster of objects, and separate image crops of each object. "
        + "Choosing a snapshot means that the object asked in the question is within the cluster of objects that the snapshot represents, and you will choose that object as the final answer of the question. "
        + "Therefore, if you choose a snapshot, you should also choose the object in the snapshot that you think is the answer to the question.\n"
    )
    text += "Frontier: An unexplored region that could potentially lead to new information for answering the question. Selecting a frontier means that you will further explore that direction.\n"

    # 2 here is the question
    text += f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
        content.append(("\n",))
    else:
        content.append((text + "\n",))

    text = "Select the Frontier/Snapshot that would help find the answer of the question.\n"
    content.append((text,))

    # 3 here is the egocentric views
    if egocentric_view:
        text = (
            "The following is the egocentric view of the agent in forward direction: "
        )
        content.append((text, egocentric_imgs[-1]))
        content.append(("\n",))

    # 4 here is the snapshot images
    text = "The followings are all the snapshots that you can choose. Following each snapshot image are the class name and image crop of each object contained in the snapshot.\n"
    text += "Please note that the class name may not be accurate due to the limitation of the object detection model. "
    text += "So you still need to utilize the images to make the decision.\n"
    content.append((text,))
    if len(snapshot_imgs) == 0:
        content.append(("No Snapshot is available\n",))
    else:
        for i, rgb_id in enumerate(snapshot_imgs.keys()):
            content.append((f"Snapshot {i} ", snapshot_imgs[rgb_id]))
            for j in range(len(snapshot_crops[rgb_id])):
                content.append(
                    (
                        f"Object {j}: {snapshot_classes[rgb_id][j]}",
                        snapshot_crops[rgb_id][j],
                    )
                )
            if snapshot_dialogue:
                from src.snapshot_dialogue_link import render_snapshot_dialogue
                linked_text = render_snapshot_dialogue(rgb_id, snapshot_dialogue, dialogue_cfg)
                if linked_text:
                    content.append((linked_text,))
            content.append(("\n",))

    # 5 here is the frontier images
    text = "The followings are all the Frontiers that you can explore: \n"
    content.append((text,))
    if len(frontier_imgs) == 0:
        content.append(("No Frontier is available\n",))
    else:
        for i in range(len(frontier_imgs)):
            content.append((f"Frontier {i} ", frontier_imgs[i]))
            content.append(("\n",))

    # 6 here is the format of the answer
    text = "Please provide your answer in the following format: 'Snapshot i, Object j' or 'Frontier i', where i, j are the index of the snapshot or frontier you choose. "
    text += "For example, if you choose the fridge in the first snapshot, please return 'Snapshot 0, Object 2', where 2 is the index of the fridge in that snapshot.\n"
    text += "You can explain the reason for your choice, but put it in a new line after the choice.\n"
    content.append((text,))

    return sys_prompt, content


def format_snapshot_only_prompt(
    question,
    egocentric_imgs,
    snapshot_imgs,
    snapshot_classes,
    snapshot_crops,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
):
    sys_prompt = "Task: You are an agent in an indoor scene that is able to observe the surroundings. You are tasked with indoor navigation, and you are required to choose a Snapshot image and an object within it that best matches the target object required in the question.\n"

    content = []
    text = "Definitions:\n"
    text += (
        "Snapshot: A focused observation of several objects. It contains a full image of the cluster of objects, and separate image crops of each object. "
        + "Choosing a snapshot means that the object asked in the question is within the cluster of objects that the snapshot represents, and you will choose that object as the final answer of the question. "
        + "Therefore, if you choose a snapshot, you should also choose the object in the snapshot that you think is the answer to the question.\n"
    )

    text += f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
        content.append(("\n",))
    else:
        content.append((text + "\n",))

    content.append(("Select the Snapshot that would help find the answer of the question.\n",))

    if egocentric_view:
        text = "The following is the egocentric view of the agent in forward direction: "
        content.append((text, egocentric_imgs[-1]))
        content.append(("\n",))

    text = "The followings are all the snapshots that you can choose. Following each snapshot image are the class name and image crop of each object contained in the snapshot.\n"
    text += "Please note that the class name may not be accurate due to the limitation of the object detection model. "
    text += "So you still need to utilize the images to make the decision.\n"
    content.append((text,))
    if len(snapshot_imgs) == 0:
        content.append(("No Snapshot is available\n",))
    else:
        for i, rgb_id in enumerate(snapshot_imgs.keys()):
            content.append((f"Snapshot {i} ", snapshot_imgs[rgb_id]))
            for j in range(len(snapshot_crops[rgb_id])):
                content.append(
                    (
                        f"Object {j}: {snapshot_classes[rgb_id][j]}",
                        snapshot_crops[rgb_id][j],
                    )
                )
            content.append(("\n",))

    text = "Please provide your answer in the following format: 'Snapshot i, Object j', where i, j are the index of the snapshot and the object you choose. "
    text += "For example, if you choose the fridge in the first snapshot, please return 'Snapshot 0, Object 2', where 2 is the index of the fridge in that snapshot.\n"
    text += "You can explain the reason for your choice, but put it in a new line after the choice.\n"
    content.append((text,))

    return sys_prompt, content


def format_prefiltering_prompt(question, class_list, top_k=10, image_goal=None):
    content = []
    sys_prompt = "You are an AI agent in a 3D indoor scene.\n"
    prompt = "Your goal is to answer questions about the scene through exploration.\n"
    prompt += "To efficiently solve the problem, you should first rank objects in the scene based on their importance.\n"
    prompt += "These are the rules for the task.\n"
    prompt += "1. Read through the whole object list.\n"
    prompt += "2. Rank objects in the list based on how well they can help your exploration given the question.\n"
    prompt += f"3. Reprint the name of all objects that may help your exploration given the question. "
    prompt += "4. Do not print any object not included in the list or include any additional information in your response.\n"
    content.append((prompt,))
    # ------------------format an example-------------------------
    prompt = "Here is an example of selecting helpful objects:\n"
    prompt += "Question: What can I use to watch my favorite shows and movies?\n"
    prompt += (
        "Following is a list of objects that you can choose, each object one line\n"
    )
    prompt += "painting\nspeaker\nbox\ncabinet\nlamp\ntv\nbook rack\nsofa\noven\nbed\ncurtain\n"
    prompt += "Answer: tv\nspeaker\nsofa\nbed\n"
    content.append((prompt,))
    # ------------------Task to solve----------------------------
    prompt = f"Following is the concrete content of the task and you should retrieve helpful objects in order:\n"
    prompt += f"Question: {question}"
    if image_goal is not None:
        content.append((prompt, image_goal))
        content.append(("\n",))
    else:
        content.append((prompt + "\n",))
    prompt = (
        "Following is a list of objects that you can choose, each object one line\n"
    )
    for i, cls in enumerate(class_list):
        prompt += f"{cls}\n"
    prompt += "Answer: "
    content.append((prompt,))
    return sys_prompt, content


def get_prefiltering_classes(question, seen_classes, top_k=10, image_goal=None, cfg=None):
    prefiltering_sys, prefiltering_content = format_prefiltering_prompt(
        question, sorted(list(seen_classes)), top_k=top_k, image_goal=image_goal
    )

    message = ""
    for c in prefiltering_content:
        message += c[0]
        if len(c) == 2:
            message += f": image {c[1][:10]}..."
    # Optional: run the category prefilter with a different VLM / decoding
    # settings than the final reasoner (cfg.prefilter_vlm_overrides: dict of
    # cfg keys -> values, e.g. {vlm_model: Qwen/Qwen3-VL-4B-Instruct}).
    prefilter_cfg = cfg
    overrides = getattr(cfg, "prefilter_vlm_overrides", None) if cfg is not None else None
    if overrides:
        import copy
        prefilter_cfg = copy.deepcopy(cfg)
        for k, v in dict(overrides).items():
            setattr(prefilter_cfg, k, v)
    response = call_openai_api(prefiltering_sys, prefiltering_content, cfg=prefilter_cfg)
    if response is None:
        return []

    # parse the response and return the top_k objects
    selected_classes = response.strip().split("\n")
    selected_classes = [cls.strip() for cls in selected_classes]
    selected_classes = [cls for cls in selected_classes if cls in seen_classes]
    selected_classes = selected_classes[:top_k]

    return selected_classes


def prefiltering(
    question,
    snapshot_classes,
    snapshot_clusters,
    seen_classes,
    top_k=10,
    image_goal=None,
    use_full_obj_list=False,
    verbose=False,
    cfg=None,
):
    selected_classes = get_prefiltering_classes(
        question, seen_classes, top_k, image_goal, cfg=cfg
    )
    if verbose:
        logging.info(f"Prefiltering selected classes: {selected_classes}")

    keep_index = [
        i
        for i, k in enumerate(snapshot_clusters.keys())
        if len(set(snapshot_clusters[k]) & set(selected_classes)) > 0
    ]
    keep_snapshot_id = [list(snapshot_classes.keys())[i] for i in keep_index]
    snapshot_classes = {rgb_id: snapshot_classes[rgb_id] for rgb_id in keep_snapshot_id}

    keep_index_snapshot = {}
    for rgb_id in keep_snapshot_id:
        keep_index_snapshot[rgb_id] = [
            i
            for i in range(len(snapshot_classes[rgb_id]))
            if snapshot_classes[rgb_id][i] in selected_classes
        ]
        snapshot_classes[rgb_id] = [
            snapshot_classes[rgb_id][i] for i in keep_index_snapshot[rgb_id]
        ]

    return snapshot_classes, keep_index, keep_index_snapshot


def explore_step(step, cfg, verbose=False, frontier_enabled=True):
    step["use_prefiltering"] = cfg.prefiltering
    step["top_k_categories"] = cfg.top_k_categories
    (
        question,
        image_goal,
        egocentric_imgs,
        frontier_imgs,
        snapshot_full_imgs,
        snapshot_classes,
        snapshot_crops,
        snapshot_id_mapping,
        snapshot_crop_mapping,
    ) = get_step_info(step, cfg=cfg, verbose=verbose)
    if frontier_enabled:
        sys_prompt, content = format_explore_prompt(
            question,
            egocentric_imgs,
            frontier_imgs,
            snapshot_full_imgs,
            snapshot_classes,
            snapshot_crops,
            egocentric_view=step.get("use_egocentric_views", False),
            use_snapshot_class=True,
            image_goal=image_goal,
            snapshot_dialogue=step.get("snapshot_dialogue_links"),
            dialogue_cfg=cfg,
        )
    else:
        sys_prompt, content = format_snapshot_only_prompt(
            question,
            egocentric_imgs,
            snapshot_full_imgs,
            snapshot_classes,
            snapshot_crops,
            egocentric_view=step.get("use_egocentric_views", False),
            use_snapshot_class=True,
            image_goal=image_goal,
        )

    if verbose:
        logging.info(f"Input prompt:")
        message = sys_prompt
        for c in content:
            message += c[0]
            if len(c) == 2:
                message += f"[{c[1][:10]}...]"
        logging.info(message)

    retry_bound = 3
    final_response = None
    final_reason = None
    for _ in range(retry_bound):
        response = call_openai_api(sys_prompt, content, cfg=cfg)

        if response is None:
            print("call_openai_api returns None, retrying")
            continue

        response = response.strip()
        # Robust extraction: thinking/chat models may wrap the choice in markdown
        # or prose. Prefer the first non-empty line, then the whole response, and
        # take the earliest "Snapshot i, Object j" / "Frontier i" mention.
        _norm = re.sub(r"[*`#_]", "", response)
        _snap_re = re.compile(r"snapshot\s*(\d+)\s*[,;:]?\s*object\s*(\d+)", re.I)
        _front_re = re.compile(r"frontier\s*(\d+)", re.I)
        _lines = [l for l in _norm.splitlines() if l.strip()]
        _parsed = None
        for _seg in ([_lines[0]] if _lines else []) + [_norm]:
            _ms = [(m.start(), "s", m) for m in _snap_re.finditer(_seg)] + [
                (m.start(), "f", m) for m in _front_re.finditer(_seg)
            ]
            if _ms:
                _ms.sort(key=lambda t: t[0])
                _, _kind, _m = _ms[0]
                _parsed = (
                    f"snapshot {_m.group(1)}, object {_m.group(2)}" if _kind == "s" else f"frontier {_m.group(1)}"
                )
                reason = _seg[_m.end():].strip()
                break
        logging.info(f"NAV raw response (head): {response[:240]!r}")
        if _parsed is None:
            logging.info("NAV response did not contain a Snapshot/Frontier choice; retrying")
            continue
        response = _parsed
        logging.info(f"NAV parsed choice: {response}")
        try:
            choice_type, choice_id = response.split(",")[0].strip().split(" ")
        except Exception as e:
            print(f"Error in splitting response: {response}")
            print(e)
            continue

        response_valid = False
        if (
            choice_type == "snapshot"
            and choice_id.isdigit()
            and 0 <= int(choice_id) < len(snapshot_full_imgs)
        ):
            try:
                object_choice_type, object_choice_id = (
                    response.split(",")[1].strip().split(" ")
                )
            except Exception as e:
                print(f"Error in splitting response: {response}")
                print(e)
                continue
            if (
                object_choice_type == "object"
                and object_choice_id.isdigit()
                and 0
                <= int(object_choice_id)
                < len(list(snapshot_crop_mapping.values())[int(choice_id)])
            ):
                response_valid = True
        elif frontier_enabled and (
            choice_type == "frontier"
            and choice_id.isdigit()
            and 0 <= int(choice_id) < len(frontier_imgs)
        ):
            response_valid = True

        if response_valid:
            final_response = response
            final_reason = reason
            break

    return (
        final_response,
        snapshot_id_mapping,
        snapshot_crop_mapping,
        final_reason,
        len(snapshot_full_imgs),
    )
