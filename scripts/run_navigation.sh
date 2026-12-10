#!/bin/bash
# Navigation evaluation for one memory representation.
# Usage: bash scripts/run_navigation.sh configs/3dmem_dialogue.yaml /path/to/benchmark
set -eu
CFG=${1:?config yaml}; BENCH=${2:?benchmark dir}
python dialogmem/evaluation/run_navchat_memory_evaluation.py \
  --cfg_file "$CFG" --benchmark_dir "$BENCH" --task nav
