# Reproducing final HOS detection

Final HOS uses retained Mask R-CNN and Grounding DINO proposals, SAM-refined boxes, geometry grouping, fresh CropVLM crop semantics and the supplied frozen validity-fusion heads. `scripts/detect.py` remains **historical model2**, not final HOS. Use the commands below for the revised method.

## One-command reproduction

After obtaining the local companion assets, the main D1–D4 scores can be reproduced without GPU inference:

```bash
python scripts/reproduce_detection.py --mode replay \
  --assets /your/storage/detection_replay --output /your/storage/hos_replay
```

For downloaded images and the exact checkpoints, the same wrapper runs proposals and semantics serially for all four datasets:

```bash
python scripts/reproduce_detection.py --mode fresh \
  --data-root /your/storage/detection_data --config configs/final/proposer.local.json \
  --checkpoint /your/weights/cropvlm_full37_lora20.pt --output /your/storage/hos_fresh
```

The detailed routes below explain input verification, dependencies and numerical conventions. Add `--datasets 1 2 3 4 5` when the D5 inputs/assets are available.

## Exact benchmark inputs

| ID | Public source | Evaluated images |
|---|---|---:|
| D1 | [Fruit Detection](https://www.kaggle.com/datasets/andrewmvd/fruit-detection) | 200 |
| D2 | [Fruit Images for Object Detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) | 300 |
| D3 | [Fruit Object Detection](https://www.kaggle.com/datasets/eunpyohong/fruit-object-detection) | 639 |
| D4 | [Fruits Images Dataset Object Detection](https://www.kaggle.com/datasets/afsananadia/fruits-images-dataset-object-detection) | 345 |
| D5 | Author crop detection collection | 1,227 |

Install the Kaggle CLI and authenticate locally. No Kaggle credentials belong in the repository.

```bash
python scripts/download_detection_datasets.py --output /your/storage/detection_data
```

The downloader verifies exact source bytes against `reproducibility/detection/dataset*.json`. Published datasets can change. Verification must succeed before a run can be described as reproducing these evaluations. `--verify-only` validates existing downloaded folders. Downloaded folder organization may differ, since matching uses image hashes. Source images are not redistributed here. D5 requires the author's original-resolution images or cached replay assets.

The repository supplies the exact benchmark annotations in `reproducibility/detection/ground_truth`. Source online labels can use different coordinates or names. Do not substitute resized annotations. D3's literal `unknown` label and D4's literal names are preserved. The prediction vocabulary is the fixed ordered 23-name list in `configs/final/detection_classes.json`, not a per-image list of GT classes.

## Route 1: replay recorded proposals and semantics on CPU

The local companion asset directory contains proposal tensors and final semantic arrays for all 2,711 images, with checksums. It contains no source photographs. It is stored outside Git because it is a bulk release asset. Its final public download location will be added after publication. `reproducibility/checkpoints.json` records the final weight identities separately from the earlier CLIP weights.

```bash
python -m cropvlm.final.detection replay \
  --assets /your/storage/detection_replay \
  --datasets 1 2 3 4 5 --output /your/storage/hos_replay
```

This verifies each cached stage/feature hash, rebuilds label candidates and fusion scores, selects one class per group, applies NMS and recomputes VOC/COCO metrics. `summary.json` reports dataset-wise seen/unseen AP, the D1–D4 mean and the all-dataset mean. This route tests the scoring/evaluator independently of GPU and proposal-library differences. It is distinct from fresh image inference.

## Route 2: fresh inference from downloaded images

Install `requirements-final.txt`, then the optional proposal dependencies in `requirements-detection.txt`, Detectron2 and a compatible GroundingDINO build. The recorded dependency commits and runtime are in `reproducibility/detection/runtime.json`. Compile CUDA extensions against your installed Torch version. The final D5 run used Torch 2.6 and a recorded GroundingDINO scalar-type compatibility patch. See the included patch and install notes in that runtime record.

Obtain the exact R-CNN, Grounding DINO, SAM ViT-H and historical proposal-stage agricultural CLIP checkpoint listed by checksum in `reproducibility/checkpoints.json`. Copy `configs/final/proposer.example.json` to a private `proposer.local.json` and set its checkpoint paths. **The historical proposal-stage agricultural CLIP file and final SigLIP-based CropVLM are distinct assets.** Proposal retention/crop handling is replayed with the historical file. Final R-CNN and grouped-region semantic scores are recomputed with the final CropVLM checkpoint in the next process.

Run the two phases serially for each dataset to release proposal models before loading CropVLM:

```bash
python -m cropvlm.final.infer propose --dataset 1 \
  --images /your/storage/detection_data/D1 \
  --config configs/final/proposer.local.json --output /your/storage/hos/D1
python -m cropvlm.final.infer semantic --dataset 1 \
  --checkpoint /your/weights/cropvlm_full37_lora20.pt --output /your/storage/hos/D1
```

Repeat for D2–D4 using the corresponding `--dataset` and paths. Phase outputs and image caches are resumable. `semantic` writes `predictions.json` and `results.json`. For a matched SigLIP encoder substitution, set `CROPVLM_BASE_CHECKPOINT` and use `--baseline` instead of `--checkpoint`. This is a controlled pipeline comparison, not a claim that every fresh upstream CFM installation is numerically identical.

## Frozen settings and evaluation

- Complete-link box grouping at IoU 0.7, seeded by class-agnostic SAM quality.
- Native 23-name clear-photo prompts, normalized half-precision text readout, fixed 100× softmax over labels. The farming classification phrase is a separate task condition.
- Original-resolution SAM representative crop, floor/ceil clipping and centered square padding RGB (122,117,104), with native 224 preprocessing.
- Eleven validity inputs combine R-CNN, DINO, native detector and mask evidence with region-semantic features. DINO-only groups retain source evidence and explicit semantic availability handling.
- One predicted class per group, stable top 300 before class-agnostic NMS at IoU 0.5. Exported boxes retain two decimal places and score precision is retained.
- The provided primary heads are frozen reference-feature heads. Each D1–D4 head excludes its target dataset. The D5 head uses D1–D4 with exact D5 pixel matches excluded. D5 labels are not used in fitting. Released fold membership documents the eligible fitting pools. Refitted heads are separate ablation conditions and must not be silently substituted.
- VOC AP50/AP75 uses inclusive-pixel IoU and all-point AP. COCO AP uses official pycocotools, 101 recall points, IoU .50:.05:.95 and maxDets [1,10,100], with inclusive xyxy converted to xywh using +1 on both GT and prediction sides. Classes without GT are outside AP scope. Dataset means are unweighted means, and named-unseen summaries exclude the literal `unknown` category.

To evaluate another saved prediction file under exactly these conventions:

```bash
python -m cropvlm.final.detection evaluate --dataset 1 \
  --predictions /your/storage/hos/D1/predictions.json --output /your/storage/hos/D1/rechecked.json
```

Expected final D5: VOC AP50 **78.9169**, AP75 **65.9341**, COCO AP **60.6415**. Other full-dataset values and CPU prediction-parity validation are in `reproducibility/validation`. Fresh proposal inference can vary with CUDA/runtime changes. Report that route separately from exact cached replay, and retain its runtime and input bindings.

## Calibration reconstruction and component ablations

The companion `calibration_reference` folder contains the recorded original reference candidate vectors, validity targets and weighting terms. It reproduces the supplied frozen heads without photographs or fitting on target-dataset labels:

```bash
python -m cropvlm.final.calibration --dataset 1 \
  --assets /your/storage/calibration_reference --output /your/storage/rebuilt_head1.json
```

The script checks the rebuilt parameters against the supplied head and fails if the maximum absolute difference exceeds 1e-6. The fitting objective and LODO exclusion rules are included in source.

Component ablations use `detection_controls` alongside `detection_replay`. The controls contain freshly computed semantic views for source-removal/no-SAM interventions and unknown-only CFM-policy classification, rather than reusing a crop from a different intervention.

```bash
python -m cropvlm.final.ablations --variant no_sam \
  --assets /your/storage/detection_replay --controls /your/storage/detection_controls \
  --output /your/storage/ablations/no_sam
```

Available variants are `full`, `rcnn_only`, `dino_only`, `no_sam`, `no_fusion`, `no_region_semantics`, `legacy_crop` and `cfm_policy`. Add `--refit` to use the separately supplied LODO-refitted heads for supported conditions. Semantic-only `no_fusion` has no refitted condition. Primary frozen heads and refitted ablations remain explicitly separate.

The matched SigLIP assets are `detection_replay_siglip` and `detection_controls_siglip`, sharing proposal stages from the sibling `detection_replay` folder. Keep those sibling folders together. Use `--heads-dir configs/final/refitted_heads_siglip` for its refitted conditions. These assets cover D1–D4. For example, the four matched pipeline/encoder comparison rows are:

```bash
python -m cropvlm.final.ablations --variant cfm_policy --refit \
  --assets /your/storage/detection_replay_siglip --controls /your/storage/detection_controls_siglip \
  --heads-dir configs/final/refitted_heads_siglip --output /your/storage/comparison/cfm_siglip
python -m cropvlm.final.ablations --variant cfm_policy --refit \
  --assets /your/storage/detection_replay --controls /your/storage/detection_controls \
  --output /your/storage/comparison/cfm_cropvlm
python -m cropvlm.final.ablations --variant full --refit \
  --assets /your/storage/detection_replay_siglip --controls /your/storage/detection_controls_siglip \
  --heads-dir configs/final/refitted_heads_siglip --output /your/storage/comparison/hos_siglip
python -m cropvlm.final.ablations --variant full --refit \
  --assets /your/storage/detection_replay --controls /your/storage/detection_controls \
  --output /your/storage/comparison/hos_cropvlm
```

These rows reproduce the controlled policy/encoder experiment. They should not be confused with the archived nine-detector benchmark rows or the primary frozen-head HOS scores. Historical detector scores retain their recorded model/runtime provenance. This release does not claim to retrain or freshly run all nine archived baseline detectors.
