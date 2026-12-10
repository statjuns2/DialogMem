#!/bin/bash
# Controlled-linker sweep (Figure 2). configs/linker_sweep/ holds representative
# points: d000/d050 (missing links), w050 (wrong links), p100 (perfect links).
# The full sweep varies the link-quality field of these configs from 0 to 100
# and runs three evaluation seeds (77/7/123); aggregate with
# analysis/aggregate_synlink_seedstd.py and plot with analysis/plot_synlink_curves.py.
# Usage: bash scripts/run_link_sweep.sh data/benchmark data/diagnostic_subset_500.json
set -eu
BENCH=${1:?benchmark dir}; MANIFEST=${2:?500-item subset manifest}
for CFG in configs/linker_sweep/*.yaml; do
  python dialogmem/evaluation/run_navchat_memory_evaluation.py \
    --cfg_file "$CFG" --benchmark_dir "$BENCH" --task both \
    --item_manifest "$MANIFEST" --resume
done
