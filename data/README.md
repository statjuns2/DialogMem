# Benchmark Data

`benchmark/` contains the full final benchmark: 142 episodes across 27 scenes,
with 14,193 QA pairs, 11,890 navigation instructions, and 10,197 dialogue
turns. The QA and navigation files contain exactly the final filtered item
sets reported in the paper. RGB-D streams are re-rendered from HM3D with
Habitat-Sim and are therefore not redistributed; `episode_info.json` stores
the poses needed to reproduce them.

Each episode is a directory:

```
benchmark/<scene_id>_<episode>/
  episode_info.json        # phase-1 path, poses, goals, observed objects
  facts_table.json         # structured object facts (perceptual/episodic/social)
  dialogue_metadata.json   # structured turns with fact references
  <episode>_dialogue.txt   # rendered dialogue transcript
  qa.json                  # final QA items (question, expected_answer, cues, evidence)
  navigation_instructions.json  # final navigation items (instruction, target, cues)
  episode_object_social_metadata_with_{episode,perceptual}.json
```

Construction-time intermediates (task specifications, validation reports,
rendered frames) are not included; they can be regenerated with the pipeline
in `dialogmem/generation/`. Point `--benchmark_dir` at `data/benchmark` to
evaluate on this data.

## Other files

- `diagnostic_subset_500.json`: the fixed diagnostic subset (500 QA and 500
  navigation items) used for the diagnostic probes, the controlled-linker
  sweep, and the reasoner comparisons. Pass it with `--item_manifest`. The
  subset was frozen before the last benchmark filters were applied: 457 of its
  QA items and 477 of its navigation items are in `benchmark/`; each item
  carries an `in_final_benchmark` flag.
- `hm3d_annotated_basis.scene_dataset_config.json`: the Habitat scene-dataset
  config referenced by the evaluation configs (same file as in the 3D-Mem
  repository). The HM3D scenes themselves are not included.

## Provenance

Scene identifiers, agent poses, and object annotations derive from HM3D and
GOAT-Bench. Dialogue was written by an LLM from structured turn
specifications (`dialogue_metadata.json` records the model as `gpt-4.1`); QA
and navigation items were generated and then filtered as described in the
paper. Each `episode_info.json` records the visibility thresholds used at
construction time (`min_coverage_ratio` 0.05, `min_observation_coverage` 0.008).
