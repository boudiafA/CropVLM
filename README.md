# CropVLM and HOS-Net: Open-Vocabulary Crop Recognition and Localization

Crop recognition and localization across diverse agricultural scenes require models that can work with crop categories specified in text. **CropVLM** learns agricultural image–text representations for classification and retrieval. **HOS-Net** combines these representations with detector proposals and segmentation evidence to localize crops using a supplied vocabulary.

<p align="center">
  <a href="https://arxiv.org/abs/2605.03259"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/boudiafA/CropVLM"><img src="https://img.shields.io/badge/Model-Hugging%20Face-FFD21E" alt="CropVLM model repository on Hugging Face"></a>
</p>

This repository includes two-stage CropVLM training, classification and retrieval evaluation, HOS detection, and filename/hash records for reproducing the experiments. The diagrams below match the final manuscript. The arXiv paper and existing Hugging Face weights document the earlier CLIP-based release. The revised SigLIP-based checkpoint identities and asset availability are described [below](#models-and-fixed-text-conditions).

## CropVLM overview

CropVLM starts from a pretrained vision–language model and adapts both its image and text encoders with agricultural image–caption pairs. The final configuration uses **SigLIP SO400M/14**, with **20 epochs of full fine-tuning followed by 20 epochs of both-encoder LoRA**. Dense captions describe crop identity, appearance, maturity, count and spatial context. The training objectives combine image–text alignment and class-prompt supervision with representation-preservation terms.

<p align="center">
  <img src="docs/figures/cropvlm_framework.png" alt="CropVLM framework showing agricultural images, descriptive caption generation, two-stage encoder adaptation, and downstream tasks" width="700">
</p>

The resulting embeddings support three tasks:

- **Classification:** compare an image with text descriptions of candidate crop classes using cosine similarity.
- **Retrieval:** rank images from text queries or captions from image queries in the shared embedding space.
- **Detection:** supply crop semantics to HOS-Net for combining region recognition with localization evidence.

The class-disjoint evaluation excludes eight crop categories from both adaptation stages and evaluates against all 37 candidate names. Seen/unseen refers to agricultural adaptation exposure. See the [evaluation guide](docs/final_evaluation.md) for prompts, gallery construction and metrics.

## Agricultural image–caption supervision

The agricultural collection covers **37 crop categories**, spanning fruits, vegetables, other crops and cereals/grains. The examples below illustrate differences in appearance and acquisition context within these categories.

![Examples from the 37-category agricultural collection](docs/figures/agri_semantics_coverage.png)

Descriptive captions connect crop names with visible attributes and scene context. The colored phrases in these examples mark the semantic elements used for supervision.

<p align="center">
  <img src="docs/figures/semantic_annotation_examples.png" alt="Agricultural photographs paired with descriptive captions highlighting crop names, maturity, count, color and spatial context" width="800">
</p>

The [training guide](docs/final_training.md) explains caption preparation, the two adaptation stages and the matched caption-supervision ablations.

## HOS-Net detection

HOS-Net combines **Mask R-CNN and Grounding DINO proposals**, **SAM geometric refinement**, and **CropVLM semantics**. Both R-CNN proposal streams receive CropVLM matching while native detector evidence is retained. Refined proposals are grouped, and representative region crops receive an additional semantic readout. A learned validity-fusion head combines source evidence with region-semantic features, followed by class selection and non-maximum suppression.

<p align="center">
  <img src="docs/figures/hos_framework.png" alt="HOS-Net textual, visual and detection branches, with proposal generation, CropVLM matching, geometric refinement, grouping, learned confidence fusion and final class selection" width="900">
</p>

Detection is evaluated on five agricultural datasets. The [detection guide](docs/final_detection.md) provides public dataset links, exact evaluation rosters, checkpoint requirements, fresh-inference commands and a CPU replay route. Calibration-fold records specify how target-dataset labels are excluded from fitting.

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
