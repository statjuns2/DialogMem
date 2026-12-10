#!/usr/bin/env python3
"""Generate NavChat memory experiment config variants.

The base configs are intentionally plain YAML. To avoid adding a dependency on a
YAML writer, this script edits known top-level keys line-by-line and preserves
the rest of the local configuration.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


Variant = Tuple[str, str, Dict[str, str]]


def _replace_top_level_keys(text: str, replacements: Dict[str, str]) -> str:
    out = []
    used = set()
    for line in text.splitlines():
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if indent == 0 and ":" in stripped and not stripped.startswith("#"):
            key = stripped.split(":", 1)[0].strip()
            if key in replacements:
                comment = ""
                if "#" in line:
                    comment = "  #" + line.split("#", 1)[1].rstrip()
                out.append(f"{key}: {replacements[key]}{comment}")
                used.add(key)
                continue
        out.append(line)
    for key, value in replacements.items():
        if key not in used:
            out.append(f"{key}: {value}")
    return "\n".join(out).rstrip() + "\n"


def _quote(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def _variants() -> List[Variant]:
    variants: List[Variant] = []

    # Main baselines. Existing checked-in configs already cover these, but
    # generated copies make a self-contained experiment suite.
    for backend in ["3dmem", "conceptgraph", "frames", "frames_dialogue", "dialogue", "blind"]:
        variants.append(
            (
                "eval_navchat_memory_3dmem.yaml",
                f"eval_navchat_memory_suite_{backend}.yaml",
                {
                    "exp_name": _quote(f"exp_eval_navchat_memory_suite_{backend}"),
                    "memory_backend": backend,
                    "phase1_observation_mode": "lowlevel",
                    "raw_frame_memory_num_frames": "16",
                    "dialogue_memory_mode": "full",
                },
            )
        )

    # Raw frame memory budget.
    for backend in ["frames_dialogue", "frames"]:
        for budget in ["8", "16", "32", "64", "full"]:
            variants.append(
                (
                    "eval_navchat_memory_frames_dialogue.yaml",
                    f"eval_navchat_memory_suite_{backend}_{budget}.yaml",
                    {
                        "exp_name": _quote(f"exp_eval_navchat_memory_suite_{backend}_{budget}"),
                        "memory_backend": backend,
                        "raw_frame_memory_num_frames": budget,
                        "phase1_observation_mode": "lowlevel",
                        "dialogue_memory_mode": "full",
                    },
                )
            )

    # Dialogue window ablation.
    for backend in ["dialogue", "frames_dialogue", "3dmem", "conceptgraph"]:
        for n_turns in ["5", "10", "20"]:
            variants.append(
                (
                    "eval_navchat_memory_3dmem.yaml",
                    f"eval_navchat_memory_suite_{backend}_recent{n_turns}.yaml",
                    {
                        "exp_name": _quote(f"exp_eval_navchat_memory_suite_{backend}_recent{n_turns}"),
                        "memory_backend": backend,
                        "phase1_observation_mode": "lowlevel",
                        "raw_frame_memory_num_frames": "16",
                        "dialogue_memory_mode": "recent_turns",
                        "dialogue_memory_recent_turns": n_turns,
                    },
                )
            )

    # Dialogue ablation for structured memories.
    for backend in ["3dmem", "conceptgraph"]:
        variants.append(
            (
                "eval_navchat_memory_3dmem.yaml",
                f"eval_navchat_memory_suite_{backend}_no_dialogue.yaml",
                {
                    "exp_name": _quote(f"exp_eval_navchat_memory_suite_{backend}_no_dialogue"),
                    "memory_backend": backend,
                    "phase1_observation_mode": "lowlevel",
                    "use_dialogue_memory": "false",
                    "dialogue_memory_mode": "none",
                },
            )
        )

    # Low-level vs keyframe observation ablation.
    for backend in ["3dmem", "conceptgraph", "frames_dialogue"]:
        for mode in ["keyframe", "lowlevel"]:
            variants.append(
                (
                    "eval_navchat_memory_3dmem.yaml",
                    f"eval_navchat_memory_suite_{backend}_{mode}.yaml",
                    {
                        "exp_name": _quote(f"exp_eval_navchat_memory_suite_{backend}_{mode}"),
                        "memory_backend": backend,
                        "phase1_observation_mode": mode,
                        "raw_frame_memory_num_frames": "16",
                        "dialogue_memory_mode": "full",
                    },
                )
            )
    return variants


def generate_configs(cfg_dir: Path, output_dir: Path, selected: Iterable[str]) -> List[Path]:
    selected_set = set(selected)
    written: List[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for base_name, out_name, replacements in _variants():
        stem = Path(out_name).stem
        if selected_set and stem not in selected_set and out_name not in selected_set:
            continue
        base_path = cfg_dir / base_name
        if not base_path.is_file():
            raise FileNotFoundError(base_path)
        text = base_path.read_text(encoding="utf-8")
        out_path = output_dir / out_name
        out_path.write_text(_replace_top_level_keys(text, replacements), encoding="utf-8")
        written.append(out_path)
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg_dir", default="3D-Mem/cfg")
    parser.add_argument("--output_dir", default="3D-Mem/cfg/navchat_memory_suite")
    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="Optional config filenames or stems to generate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written = generate_configs(Path(args.cfg_dir), Path(args.output_dir), args.only)
    for path in written:
        print(path)
    print(f"generated={len(written)}")


if __name__ == "__main__":
    main()
