#!/usr/bin/env python3
"""OpenAI chat completion test with repeated calls and detailed logging."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import openai
from openai import OpenAI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model name.")
    parser.add_argument(
        "--prompt",
        default="Reply with exactly: OK",
        help="Prompt sent on every request.",
    )
    parser.add_argument(
        "--api_key_file",
        default="",
        help="File containing the OpenAI API key.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5,
        help="Number of sequential requests to make.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep between successful requests.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=32,
        help="Maximum output tokens.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Client timeout in seconds.",
    )
    parser.add_argument(
        "--stop_on_error",
        action="store_true",
        help="Stop immediately on first error.",
    )
    return parser.parse_args()


def load_api_key(api_key_file: str) -> str:
    import os

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        return api_key
    if api_key_file:
        return Path(api_key_file).read_text(encoding="utf-8").strip()
    raise SystemExit(
        "OPENAI_API_KEY is not set. Pass --api_key_file or export OPENAI_API_KEY."
    )


def load_base_url() -> Optional[str]:
    import os

    value = os.environ.get("OPENAI_BASE_URL", "").strip()
    return value or None


def build_client(args: argparse.Namespace) -> OpenAI:
    return OpenAI(
        api_key=load_api_key(args.api_key_file),
        base_url=load_base_url(),
        max_retries=0,
        timeout=args.timeout,
    )


def format_rate_limit_headers(err: openai.RateLimitError) -> str:
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None) or {}
    keys = [
        "retry-after",
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
    ]
    parts = []
    for key in keys:
        value = headers.get(key)
        if value is not None:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def main() -> None:
    args = parse_args()
    client = build_client(args)

    successes = 0
    failures = 0
    started_all = time.perf_counter()

    for idx in range(args.count):
        started = time.perf_counter()
        print(f"[{idx + 1}/{args.count}] request start")
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": args.prompt}],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            elapsed = time.perf_counter() - started
            text = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            total_tokens = getattr(usage, "total_tokens", None)
            print(
                f"[{idx + 1}/{args.count}] success "
                f"elapsed={elapsed:.2f}s "
                f"prompt_tokens={prompt_tokens} "
                f"completion_tokens={completion_tokens} "
                f"total_tokens={total_tokens} "
                f"response={text!r}"
            )
            successes += 1
        except openai.RateLimitError as err:
            elapsed = time.perf_counter() - started
            print(
                f"[{idx + 1}/{args.count}] rate_limit "
                f"elapsed={elapsed:.2f}s "
                f"details={format_rate_limit_headers(err)}",
                file=sys.stderr,
            )
            failures += 1
            if args.stop_on_error:
                break
        except openai.APIConnectionError as err:
            elapsed = time.perf_counter() - started
            print(
                f"[{idx + 1}/{args.count}] connection_error "
                f"elapsed={elapsed:.2f}s "
                f"details={err}",
                file=sys.stderr,
            )
            failures += 1
            if args.stop_on_error:
                break
        except Exception as err:
            elapsed = time.perf_counter() - started
            print(
                f"[{idx + 1}/{args.count}] error "
                f"elapsed={elapsed:.2f}s "
                f"type={type(err).__name__} "
                f"details={err}",
                file=sys.stderr,
            )
            failures += 1
            if args.stop_on_error:
                break

        if args.sleep > 0 and idx + 1 < args.count:
            time.sleep(args.sleep)

    total_elapsed = time.perf_counter() - started_all
    print(
        f"done successes={successes} failures={failures} total_elapsed={total_elapsed:.2f}s"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
