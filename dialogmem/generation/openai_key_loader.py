#!/usr/bin/env python3
"""
Load OpenAI API key from environment or a local file.

Usage:
  export OPENAI_API_KEY="sk-..."
  # or put key in a file (one line, no quotes):
  echo "sk-..." > .openai_key

  from openai_key_loader import get_openai_api_key
  api_key = get_openai_api_key()
  if not api_key:
      print("Set OPENAI_API_KEY or create .openai_key")
"""

import os
from pathlib import Path
from typing import Optional

# Default search paths for key file (first existing wins).
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_KEY_PATHS = [
    SCRIPT_DIR / ".openai_key",
    Path.home() / ".openai_api_key",
    Path(".openai_key"),
]


def get_openai_api_key(key_file: Optional[Path] = None) -> Optional[str]:
    """
    Return OpenAI API key from environment or file.

    - If key_file is given and exists, read the first non-empty line.
    - Else use OPENAI_API_KEY env var.
    - Else try DEFAULT_KEY_PATHS in order.
    """
    # 1. Explicit file
    if key_file is not None:
        p = Path(key_file)
        if p.exists():
            try:
                line = p.read_text(encoding="utf-8").strip().splitlines()
                if line:
                    return line[0].strip()
            except Exception:
                pass
        return None

    # 2. Environment
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key

    # 3. Default paths
    for p in DEFAULT_KEY_PATHS:
        if p.exists():
            try:
                line = p.read_text(encoding="utf-8").strip().splitlines()
                if line:
                    return line[0].strip()
            except Exception:
                continue
    return None


if __name__ == "__main__":
    key = get_openai_api_key()
    if key:
        print("Key loaded (length=%d, prefix=%s...)" % (len(key), key[:8] if len(key) >= 8 else key))
    else:
        print("No key found. Set OPENAI_API_KEY or create one of: %s" % [str(p) for p in DEFAULT_KEY_PATHS])
