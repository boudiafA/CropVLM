# CropVLM detection: recovered model2

This implementation reconstructs the archived experiment associated with the
paper's detection results. It is derived from the author's `model2` modifications
to [Cooperative Foundational Models (CFM)](https://github.com/rohit901/cooperative-foundational-models).
It does not depend on a sibling CFM checkout, the research archive, or notebooks.

## Method and preserved details

1. Generate up to 300 R-CNN proposals using the CFM COCO-trained R101-FPN model
   and its custom background-as-unknown predictor. Classify both known and
   unknown proposals with the adapted CropVLM ViT-B/32 image and text encoders.
2. Generate up to 300 Grounding DINO query/category proposals. Keep DINO's own
   categories and confidence scores.
3. Min-max normalize the combined semantic scores, refine boxes with SAM ViT-H,
   min-max normalize SAM quality, and multiply the two normalized scores.
4. Keep the top 300 fused detections. Export raw JSON, then apply the archived
   class-agnostic NMS at IoU 0.5 and round scores and coordinates to two decimals.
5. Evaluate VOC all-point AP50 and AP75 with inclusive-pixel IoU. These are not
   COCO AP or AP averaged over thresholds 0.50:0.95.

The 63 prompt templates, `This is` prefix rule, punctuation, underscores in
CropVLM prompts, DINO token averaging with its `1e-6` divisor adjustment, image
resizing, crop-coordinate truncation, and floating-point operation order are
preserved. CropVLM crops come from the detector-resized BGR image and are
converted to RGB. Classification uses `(100.0 * image_features @ text_features.T)`
followed by softmax. That multiplication order and the extra text normalization
are intentional numerical compatibility details.

SAM boxes retain inclusive pixel maxima and empty-mask boxes. NMS nevertheless
uses the original continuous-edge overlap calculation. These conventions may
look inconsistent but must remain paired to reproduce the archived experiment.

## Setup

Use a separate detection environment. The tested inference stack is Python
3.9.19, PyTorch 1.13.1 (CUDA 11.6), torchvision 0.14.1, and Detectron2 0.6, on an
RTX 3090. Install a Detectron2 build compatible with that Torch/CUDA combination;
see [Detectron2 installation](https://detectron2.readthedocs.io/en/latest/tutorials/install.html).
The archived environment used Torch 1.10.1 and torchvision 0.11.2; exact numerical
agreement across different software stacks is not assumed.

After Torch, torchvision and Detectron2 are installed:

```bash
python -m pip install -r requirements-detection.txt
```

The new detector reuses the existing validated GPU environment locally. A new
environment installation from scratch has not been tested. The classification
demo continues to use `requirements.txt`; the optional detector does not require
Gradio, SigLIP, LVIS datasets, or a separate CFM checkout.

Grounding DINO initializes a `bert-base-uncased` text encoder. Its files must be
available in the Hugging Face cache or downloadable on first use. `HF_HOME` and
`TORCH_HOME` can point to existing caches. The validation runs use cached files.

### Checkpoints

Obtain CropVLM from [Hugging Face](https://huggingface.co/boudiafA/CropVLM/tree/main/models)
and the remaining three checkpoints from CFM's
[model-weight instructions](https://github.com/rohit901/cooperative-foundational-models#model-weights).
Use the fully supervised `maskrcnn_v2/model_final.pth`, not the OVD-trained R-CNN.

| Component | Expected file | Verified SHA-256 |
|---|---|---|
| CropVLM ViT-B/32 | `CropVLM.pth` | `90b3cde63c27959bad6d174d8a9411b3a3c4cf5bb069943af6acb1e5678e17fe` |
| R-CNN R101-FPN | `maskrcnn_v2/model_final.pth` | `7b8b6d18cf8278c5a1de08835f888947e75155302e4f10484243a1bdebd16602` |
| Grounding DINO Swin-T | `GDINO_weights.pth` | `3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799` |
| SAM ViT-H | `SAM_weights.pth` | `a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e` |

Copy `configs/detection/model2.json` to `configs/detection/model2.local.json` and
set its four checkpoint paths. Paths are resolved relative to the configuration
file; absolute paths also work. Local configurations, weights, caches and
prediction outputs are ignored by Git. No checkpoint is bundled or uploaded.

## Inference

Run from the repository root. `--images` accepts a single image or a directory.
Folder entries are processed in filename order. `--output` must name a new
directory; completed results are never silently overwritten.

```bash
python scripts/detect.py \
  --images /path/to/dataset/images \
  --config configs/detection/model2.local.json \
  --output outputs/model2_dataset1
```

Use `--limit 3` for a smoke test. The output contains:

- `predictions.json`: raw top-300 detections, before NMS, with one-based category
  IDs and `[x, y, width, height]` boxes following the archived coordinate export.
- `run.json`: ordered vocabulary, resolved configuration, source hashes, package
  versions, timing, GPU memory, and number of known-crop fallbacks.
- `progress.jsonl`: completed predictions and timing per image, flushed after
  every image so partial runs can be inspected.

The default configuration has the exact ordered 23-category vocabulary used for
Datasets 1–4. The paper's Dataset 5 row used an earlier ten-category run. Use
`--classes configs/detection/classes_cvtcropdet10.json` for that vocabulary.
Custom classes can be supplied as an ordered JSON list through the same flag;
their order determines category IDs. Custom settings have not been validated
against the paper.

## Evaluation

The archive's NMS quicksort tie ordering requires **NumPy 1.23.5**. Install it in
an isolated directory so inference continues to use its verified NumPy 1.26.4:

```bash
python -m pip install --target .cache/evaluation-numpy -r requirements-detection-eval.txt
PYTHONPATH="$PWD/.cache/evaluation-numpy" python scripts/evaluate_detection.py \
  --predictions outputs/model2_dataset1/predictions.json \
  --ground-truth /path/to/matching/ground_truth \
  --output outputs/model2_dataset1_evaluation
```

Ground-truth files use `class_name left top right bottom` on each line, optionally
followed by `difficult`. Each image has a matching `.txt` filename. Empty image
annotations are allowed; image IDs must match exactly. The evaluator does not
silently intersect datasets, correct labels, or rescale coordinates.

The vocabulary is read from the sibling `run.json`. For archived JSON without
that metadata, it defaults to the 23 model2 names; pass `--classes` to override.
Multiple disjoint JSON parts can be given after `--predictions`. The script
rejects overlapping image IDs and invalid category IDs. Outputs are post-NMS
`detections/*.txt` and `metrics.json`, including per-class AP, precision/recall
curves, image/object counts and input digests.

**Dataset 5 provenance:** the table-matching prediction files are the earlier
`All(1st_half)_model2(m_crops_list).json` and
`All(2nd_half)_model2(m_crops_list).json`, stored in the recovered mode3 directory.
Their original ground truth differs from a later copy in 79 apple files / 112
boxes; the later coordinates were divided by 20. Use the original matching
annotations and image versions. Do not pair those older predictions with the
later rescaled annotations. Fresh Dataset 5 inference has not been validated.

## Cleanup and optimization

- Removed the unused all-R-CNN CropVLM inference pass and duplicate crop
  preprocessing; known and unknown crops retain their original separate batch
  sizes and execution order.
- SAM computes one image embedding and processes 16 box prompts at a time,
  converting masks to boxes immediately instead of retaining all full-resolution
  masks. Image embeddings are reused only within the current image.
- Crop tensors use one host-to-device copy per stream. CropVLM initializes
  directly from its adapted checkpoint without first downloading base weights.
- Removed unused LVIS metadata, synonym pickle loading, plotting, debug statements,
  absolute research paths, notebook execution and training setup side effects.
- Replaced misleading stream names with explicit R-CNN known/unknown and actual
  DINO streams. The archive's empty-known-crop fallback still duplicates the
  unknown stream; it is now explicit and counted. Unrelated errors propagate.
  Empty unknown/all-R-CNN crop sets now allow remaining streams to proceed instead
  of crashing; this is a robustness extension outside the verified dataset path.
- Reimplemented the archived AP evaluator in memory, retaining matching and
  confidence-tie order while removing per-detection temporary JSON file I/O.

The eight CFM model/configuration dependencies remain unchanged in
`cropvlm/detection/_vendor/cfm`, with their source hashes and MIT license. They
include training-only settings required by LazyConfig imports, but no training
is performed by the detection runner.

## Validation

Validated on 15 September 2026. The cleaned implementation was run on all 200
Dataset 1 images using the same checkpoints and inference environment as the
previous archived-code reproduction.

| Dataset 1 run | AP50 | AP75 |
|---|---:|---:|
| Paper | 50.73 | 46.03 |
| Previous fresh run using archived model2 code | 50.77090 | 46.53197 |
| **Cleaned implementation, fresh inference** | **50.77090** | **46.53197** |

All **60,000 ordered raw detections** match the previous fresh run, including
boxes, categories and confidence values. The raw prediction JSON files are
byte-identical. All **200 post-NMS text files** and every per-class AP match
exactly; 10,516 detections remain after NMS. The empty-known-crop fallback was
exercised on three images and also preserved the reference outputs. The remaining
difference from the original paper is unchanged by this cleanup.

The complete process took **15:10.03**, compared with **18:15.62** for the previous
fresh archived-code run. Inference took 866.75 seconds, averaging **4.33 seconds
per image**, versus 1,036.92 seconds / 5.18 seconds previously. Peak PyTorch memory
fell from **7.32 to 6.83 GiB allocated**, and from **8.97 to 8.35 GiB reserved**.
These are observed measurements on a shared RTX 3090, not an isolated performance
benchmark. The clean per-image timer additionally includes image reading and
R-CNN resizing; full-process wall times include initialization and output writing.

The cleaned postprocessing/evaluator was also checked against the matching saved
predictions for all five datasets:

| Dataset | Images | AP50 | AP75 | Exact post-NMS text matches |
|---|---:|---:|---:|---:|
| 1: Fruit Detection | 200 | 50.73247 | 46.02968 | 200/200 |
| 2: Fruit Images for Object Detection | 300 | 53.17734 | 23.30396 | 300/300 |
| 3: Fruit Object Detection | 639 | 27.46567 | 19.92527 | 639/639 |
| 4: Fruits Images Dataset Object Detection | 345 | 12.31544 | 7.26882 | 345/345 |
| 5: CVTCropDet / My Dataset | 1,227 | 49.16558 | 38.43831 | 1,227/1,227 |

Every per-class AP matches the recovered evaluator exactly. These five rows
reevaluate saved predictions; fresh inference validation covers Dataset 1 only.

Exact scores, equivalence checks, versions and source hashes are recorded in
[detection_validation.json](detection_validation.json). Full prediction artifacts
are kept in the local revision workspace rather than committed to the repository.

Run the small protocol regression suite with:

```bash
PYTHONPATH="$PWD/.cache/evaluation-numpy:$PWD" python -m unittest discover -s tests -v
```

The suite checks cross-class NMS, export rounding, inclusive one-pixel boxes,
duplicate detections and score ties, missing predictions for a GT class,
difficult annotations, exact image coverage, invalid IDs and archived prompts.
