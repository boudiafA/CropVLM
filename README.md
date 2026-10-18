# CropVLM and HOS

CropVLM provides agricultural image–text representations for crop classification and retrieval. HOS uses CropVLM region semantics with detector and segmentation evidence for crop localization.

This revision release includes the final **SigLIP SO400M/14 full fine-tuning20 + both-encoder LoRA20** implementation, matched evaluation scripts and reviewer reproducibility records. Earlier CLIP-based model2 code remains available under its existing interfaces and is documented separately.

## Reproduce the revised experiments

| Task | Guide | Entry point |
|---|---|---|
| Full fine-tuning and LoRA | [Training](docs/final_training.md) | `scripts/train_final.py` |
| Classification and retrieval | [Evaluation](docs/final_evaluation.md) | `python -m cropvlm.final.evaluate` |
| External VLM comparisons | [Evaluation](docs/final_evaluation.md#external-encoders) | `python -m cropvlm.final.baselines` |
| Final HOS detection, D1–D5 | [Detection](docs/final_detection.md) | `scripts/reproduce_detection.py --mode fresh` |
| CPU replay of detection results | [Detection replay](docs/final_detection.md#route-1-replay-recorded-proposals-and-semantics-on-cpu) | `scripts/reproduce_detection.py --mode replay` |
| Filename/hash/split verification | [Records](reproducibility/README.md) | `scripts/verify_reproducibility.py` |

Run commands from this repository root. Install a CUDA-compatible Torch/Torchvision pair and `requirements-final.txt`. Fresh proposal inference additionally requires Detectron2, GroundingDINO and SAM. Bulk outputs and caches belong on a dedicated storage volume, selected through explicit paths and environment variables.

```bash
python -m pip install -r requirements-final.txt
python scripts/verify_reproducibility.py
python -m unittest discover -s tests -v
```

## Models and fixed text conditions

The final full37 checkpoint is the LoRA epoch20 export initialized from full fine-tuning epoch20. The class-disjoint counterpart excludes eight species from both adaptation stages. Classification uses **`a farming photo of {class}.`** by default. Detection uses the exact **clear-photo** mapping in `cropvlm/final/prompts.py`. Native-truncated and chunk-pooled retrieval are separate reported conditions.

[Checkpoint identities](reproducibility/checkpoints.json) list the exact files and checksums. Final weights and detection replay assets are prepared locally outside Git. **Their public download locations have not yet been published.** Existing weights under the earlier Hugging Face release identify the historical CLIP model and are not substitutes for the revised checkpoint.

## Data and evaluation conventions

D1–D4 are publicly available through the links and verified downloader in the [detection guide](docs/final_detection.md). Exact evaluation image rosters and original-coordinate annotations are included. D5 uses the author's original-resolution crop collection. No source photographs are bundled with this code.

The [reviewer records](reproducibility/README.md) include filenames, hashes, split membership, duplicate candidates and calibration-fold membership. Recorded revised runs use 36,610 train / 4,067 validation / 7,399 test images. These are distinct from the historical manuscript counts pending author reconciliation. Full-gallery retrieval, seen/unseen cohort definitions, inclusive-coordinate AP and frozen/refitted calibration distinctions are specified in the guides.

## Historical implementation and attribution

The earlier `cropvlm.model` classifier, demo and `scripts/detect.py` retain the CLIP/model2 interface. See [historical release documentation](docs/historical_readme.md) and [model2 detection](docs/detection.md). They do not invoke final HOS.

HOS proposal infrastructure builds on [Cooperative Foundational Models](https://github.com/rohit901/cooperative-foundational-models), [Detectron2](https://github.com/facebookresearch/detectron2), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) and [SAM](https://github.com/facebookresearch/segment-anything). CropVLM uses [SigLIP](https://arxiv.org/abs/2303.15343) through OpenCLIP. Upstream configuration notices are retained in `cropvlm/detection/_vendor/cfm`. Downloaded datasets and model assets retain their upstream terms.

Code and reviewer records are maintained in this repository. Bulk model weights and reproduction assets are tracked separately in the asset catalogs.
