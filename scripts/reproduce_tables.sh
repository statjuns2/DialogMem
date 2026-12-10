#!/bin/bash
# Re-aggregates the paper tables from raw result files (no re-running of models).
# Expected outputs are provided in expected_results/*.csv.
# Usage: bash scripts/reproduce_tables.sh data/benchmark results
# The last two scripts read their input locations from constants at the top of
# each file (BENCH / ROOT / RESULTS); set those before running.
set -eu
BENCH=${1:?benchmark dir}; RESULTS=${2:?results dir}
python analysis/make_navchat_requested_tables.py \
  --benchmark_dir "$BENCH" --results_dir "$RESULTS"
python analysis/detect_answer_leakage.py
python analysis/analyze_verbalized_oracle_and_distribution.py
