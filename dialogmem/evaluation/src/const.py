import os

# about habitat scene
INVALID_SCENE_ID = []

# about chatgpt api
END_POINT = os.environ.get("OPENAI_BASE_URL", "")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")


def _read_secret_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def resolve_openai_api_key(cfg=None) -> str:
    cfg_key = getattr(cfg, "openai_api_key", None) if cfg is not None else None
    if cfg_key:
        return str(cfg_key).strip()

    cfg_key_file = getattr(cfg, "openai_api_key_file", None) if cfg is not None else None
    if cfg_key_file:
        return _read_secret_file(str(cfg_key_file))

    env_key = os.environ.get("OPENAI_API_KEY", "")
    if env_key:
        return env_key

    env_key_file = os.environ.get("OPENAI_API_KEY_FILE", "")
    if env_key_file:
        return _read_secret_file(env_key_file)

    return OPENAI_KEY


def resolve_openai_base_url(cfg=None) -> str:
    cfg_base = getattr(cfg, "openai_base_url", None) if cfg is not None else None
    if cfg_base:
        return str(cfg_base).strip()

    env_base = os.environ.get("OPENAI_BASE_URL", "")
    if env_base:
        return env_base

    return END_POINT
