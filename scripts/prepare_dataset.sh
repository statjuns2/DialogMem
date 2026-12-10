#!/bin/bash
# Benchmark construction pipeline (requires HM3D scenes, GOAT-Bench annotations,
# and an OpenAI key for the generation/audit stages). Stage order:
#  1. dialogmem/generation/build_memory_benchmark.py        # paths + observations
#     (released benchmark: --min_coverage_ratio 0.05 --min_observation_coverage 0.008)
#  2. dialogmem/generation/build_nav_goals_from_path.py     # phase2 goals
#  3. dialogmem/generation/generate_household_persona.py    # resident profiles
#  4. dialogmem/generation/generate_object_lifecycle_events.py
#  5. dialogmem/generation/generate_memory_dialogue.py      # structured turns -> utterances
#  6. dialogmem/generation/build_memory_eval_tasks.py       # QA + navigation items
# Filtering (dialogue grounding, ambiguity, answer leakage) runs inside the
# evaluation tooling and analysis/detect_answer_leakage.py.
echo "See the stage list in this script and dialogmem/generation/ for per-stage options."
