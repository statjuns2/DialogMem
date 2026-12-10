#!/usr/bin/env python3
"""Minimal OpenAI chat completion smoke test."""

from __future__ import annotations

import argparse
import os
import sys

from openai import OpenAI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="OpenAI model name to call.",
    )
    parser.add_argument(
        "--prompt",
        default="Reply with exactly: OK",
        help="User prompt to send.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=32,
        help="Maximum output tokens.",
    )
    parser.add_argument(
        "--api_key_file",
        default="",
        help="Optional file containing the OpenAI API key.",
    )
    return parser.parse_args()


def load_api_key(args: argparse.Namespace) -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        return api_key
    if args.api_key_file:
        return open(args.api_key_file, "r", encoding="utf-8").read().strip()
    raise SystemExit(
        "OPENAI_API_KEY is not set. Pass --api_key_file or export OPENAI_API_KEY."
    )


def main() -> None:
    args = parse_args()
    api_key = load_api_key(args)
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None

    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=0.0,
    )
    content = response.choices[0].message.content
    print(content if content is not None else "")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
