# DialogMem: Evaluating Dialogue-Grounded Embodied Memory in 3D Environments

SeongJun Jeong<sup>1</sup>, Junghyun Kim<sup>1</sup>, Gi-Cheon Kang<sup>2,†</sup>, Byoung-Tak Zhang<sup>1,†</sup>

<sup>1</sup>Seoul National University · <sup>2</sup>Ajou University · <sup>†</sup>Corresponding authors

AAAI 2027 · [Project page](https://statjuns2.github.io/DialogMem/) · Paper (link coming soon)

DialogMem is a two-phase benchmark for embodied memory that has to combine what
an agent **sees** with what people **tell** it. In phase 1 the agent builds
memory from time-aligned streams of posed RGB-D observations and dialogue. In
phase 2 it uses that memory for instance-level object navigation and question
answering (QA).

- 142 episodes across 27 real-world HM3D scenes
- 10,197 dialogue turns, 14,193 QA pairs, 11,890 navigation instructions
- Nine memory representations evaluated in one framework
  (memory formation → evidence retrieval → reasoning)

This repository contains the benchmark, the evaluation framework, the benchmark
construction pipeline, and the analysis scripts behind the paper's tables and
figures.

## Repository layout

```
configs/              configs for the nine paper baselines (+ linker_sweep/)
scripts/              entry points: run_qa, run_navigation, run_link_sweep, reproduce_tables
dialogmem/
  evaluation/         evaluation framework (memory construction, retrieval, reasoning, judging)
  generation/         benchmark construction pipeline
analysis/             table/figure scripts (incl. human_eval/)
prompts/              prompt templates (reference copies of the paper appendix)
data/                 the benchmark (JSON + dialogue text), the diagnostic subset, format docs
expected_results/     reference numbers for the main tables and the link-quality sweep
docs/                 project page (GitHub Pages)
```

## Setup

Python 3.9. habitat-sim comes from conda, everything else from pip:

```bash
conda create -n dialogmem python=3.9 -y && conda activate dialogmem
conda install habitat-sim=0.2.5 withbullet headless -c conda-forge -c aihabitat
pip install -r requirements.txt
```

**Scenes.** Episodes are built on the HM3D v0.2 validation scenes, which are not
redistributed here. Obtain HM3D under its own access agreement and set
`scene_data_path` in the config you run to your HM3D root (the directory that
contains `val/`). RGB-D streams are re-rendered with Habitat-Sim from the poses
stored in each episode.

**Models.** Configs refer to models by name (Qwen3-VL-4B-Instruct as reasoner
and judge; `yolov8x-world.pt` and `sam_l.pt` for structured memory). They are
downloaded on first use by transformers / ultralytics.

## Running the evaluation

Run all commands from the repository root.

```bash
# Text-only baseline, QA only: the cheapest first check
bash scripts/run_qa.sh configs/dialogue.yaml data/benchmark

# 3D-Mem + Dialogue: exercises the full pipeline
bash scripts/run_qa.sh         configs/3dmem_dialogue.yaml data/benchmark
bash scripts/run_navigation.sh configs/3dmem_dialogue.yaml data/benchmark
```

Results are written under the config's `output_parent_dir` (`results/` by
default), one `exp_...` directory per run with per-item JSON and summary scores.

| Paper row | Config |
|---|---|
| Dialogue | `configs/dialogue.yaml` |
| Frames | `configs/frames.yaml` |
| Frames + Dialogue | `configs/frames_dialogue.yaml` |
| ConceptGraph | `configs/conceptgraph.yaml` |
| ConceptGraph + Dialogue | `configs/conceptgraph_dialogue.yaml` |
| 3D-Mem | `configs/3dmem.yaml` |
| 3D-Mem + Dialogue | `configs/3dmem_dialogue.yaml` |
| CLIP linker | `configs/clip_linker.yaml` |
| VLM linker | `configs/vlm_linker.yaml` |

Useful options of `dialogmem/evaluation/run_navchat_memory_evaluation.py`:

- `--item_manifest FILE` evaluates a fixed subset
  (`data/diagnostic_subset_500.json` is the diagnostic subset).
- `--shard_count N --shard_index I` splits episodes across GPUs.
- `--resume` continues an interrupted run.

**Metrics.** QA is scored by a Qwen3-VL-4B LLM-match judge. Navigation reports
execution-free geodesic success. For execution metrics,
`analysis/replay_navchat_rollout.py` replays each rollout and
`analysis/aggregate_execution_metrics.py` aggregates execution success and SPL.

**Link-quality sweep.** `scripts/run_link_sweep.sh data/benchmark
data/diagnostic_subset_500.json` runs the controlled-linker points in
`configs/linker_sweep/`.

## Reference results

Main results on the full benchmark (`expected_results/table1_main_results.csv`):

| Memory | QA (LLM-match) | Nav geodesic | Nav exec. | SPL |
|---|---:|---:|---:|---:|
| Dialogue | 56.5 | – | – | – |
| Frames | 24.3 | 11.3 | 10.3 | 0.101 |
| Frames + Dialogue | 60.1 | 12.7 | 11.5 | 0.113 |
| ConceptGraph | 19.8 | 25.2 | 22.1 | 0.219 |
| 3D-Mem | 35.1 | 31.0 | 30.9 | 0.306 |
| ConceptGraph + Dialogue | 58.4 | 25.5 | 22.8 | 0.227 |
| 3D-Mem + Dialogue | 63.4 | 31.1 | 30.1 | 0.297 |
| CLIP linker | 58.8 | 30.6 | 30.3 | 0.299 |
| VLM linker | 48.6 | 30.8 | 30.4 | 0.301 |

`expected_results/` also holds the per-content-type breakdowns, the task
composition, and the link-quality sweep. `scripts/reproduce_tables.sh`
re-aggregates the tables from raw result files; the analysis scripts keep
their input locations as constants near the top of each file, so point those at
your benchmark and results directories first.

## Benchmark construction

`dialogmem/generation/` contains the construction pipeline: paths and
observations, resident profiles, object facts and events, structured dialogue
turns and their verbalization, task instantiation, validation, and filtering.
The stage order is listed in `scripts/prepare_dataset.sh`. Construction needs
the HM3D scenes, the GOAT-Bench object annotations, and an OpenAI API key
(`OPENAI_API_KEY`).

## Data format

See [`data/README.md`](data/README.md).

## Citation

```bibtex
@inproceedings{jeong2027dialogmem,
  title     = {DialogMem: Evaluating Dialogue-Grounded Embodied Memory in 3D Environments},
  author    = {Jeong, SeongJun and Kim, Junghyun and Kang, Gi-Cheon and Zhang, Byoung-Tak},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and acknowledgements

Our code is released under the MIT License (see [`LICENSE`](LICENSE)). The
evaluation framework builds on [3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem)
and [ConceptGraphs](https://github.com/concept-graphs/concept-graphs); the
benchmark is built on HM3D scenes and GOAT-Bench object annotations.
Third-party components keep their own licenses, listed in
[`LICENSES.md`](LICENSES.md) with copies in `third_party_licenses/`.
