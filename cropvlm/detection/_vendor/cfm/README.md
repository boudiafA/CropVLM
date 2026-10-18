# CFM detector definitions

These eight configuration files are unchanged copies from the recovered
`cooperative-foundational-models_mode2` archive. They also match the corresponding
CFM definitions used in the verified reproduction. `source_manifest.json` records
their SHA-256 hashes. The upstream CFM repository is
https://github.com/rohit901/cooperative-foundational-models, inspected at commit
`66477f004e22788a96a118570bb22c2a96c15a48`.

The R-CNN configuration includes its custom background-as-unknown box predictor.
Replacing it with a stock Detectron2 predictor would lose the unknown proposals.
Training configuration dependencies are retained so Detectron2's LazyConfig
resolves the original model definition; the detection runner does not train or
load datasets through these configurations.

CFM's MIT license is preserved in `LICENSE`. The surrounding CropVLM detection
pipeline is a refactor of the author's model2 modifications to that CFM code.
