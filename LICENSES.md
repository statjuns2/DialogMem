# Third-Party Components

This code builds on the following third-party components; each retains its
original license:

- **3D-Mem** (snapshot memory implementation basis) -- MIT.
- **ConceptGraphs** (object-graph memory implementation basis) -- MIT.
- **GOAT-Bench** (object annotations used for benchmark construction) -- MIT / CC-BY.
- **HM3D scenes** -- Matterport license (research use); scenes are not redistributed here.
- **Habitat-Sim / Habitat-Lab** -- MIT.
- **Qwen3-VL** (reasoner and judge) -- Apache 2.0 (Qwen license terms).
- **CLIP / open_clip, YOLO-World (ultralytics), Segment Anything** -- respective licenses
  (MIT / AGPL-3.0 for ultralytics / Apache 2.0).

Copies of the 3D-Mem and ConceptGraphs license texts are in
`third_party_licenses/`.

Benchmark text (dialogue and task items) is LLM-generated; see the paper for the
generation and audit pipeline, and `data/README.md` for the model recorded in
the released files. Our own code is released under MIT (see `LICENSE`).
