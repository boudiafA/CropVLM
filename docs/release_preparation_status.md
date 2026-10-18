# Local revision-release preparation

Prepared on 18 October 2026 for publication as the main GitHub version. Model weights and bulk reproduction assets remain separate from the Git repository.

## Included

- Final native SigLIP model loading and classification API, separate from historical CLIP/model2 interfaces.
- Full fine-tuning and both-encoder Q/V LoRA, frozen-initialization preservation objectives, gradient caching, checkpoint/RNG recovery and retrying launcher.
- Exact-order full37/class-disjoint inputs and matched 25% dense, short and name-masked caption conditions.
- Classification, native/chunk-pooled bidirectional retrieval, external encoder comparison commands.
- Fresh HOS proposal/semantic phases, one-command D1–D4 runner, exact-image downloader/verifier, frozen heads and exact annotation files.
- CPU replay for primary HOS, matched CFM/HOS × SigLIP/CropVLM comparisons, component ablations and reference-head reconstruction.
- Reviewer filename/hash/split/overlap/fold records, checkpoint catalogs, dependency pins and runtime patch.

Bulk artifacts reside under the private ignored `release_assets` link to E:. Git-tracked release content contains no weights, source photographs, embeddings or prediction caches.

## Validation completed

| Check | Result |
|---|---|
| Protocol regression tests | 16 passed |
| Main HOS CPU replay | Exact saved prediction strings on all 2,711 images, D1–D5 |
| Matched four-row pipeline/encoder comparison | Exact saved prediction strings on all D1–D4 images in all four rows |
| Component ablation pilot | Exact prediction strings in 15 frozen/refitted conditions, four images each |
| Classification/retrieval scoring | Matches original full-gallery recorded scores from saved embeddings |
| Model smoke | Final checkpoint, native tokenizer, CPU forward and 2,027,520 LoRA parameters validated |
| Calibration reconstruction | D1 and D5 heads rebuilt with zero parameter difference |
| Source image matching | All 1,484 original D1–D4 files matched to byte-hash rosters |
| Caption binding | All 48,893 original-export captions matched stored caption hashes |
| Caption conditions/order | Full recorded input orders and all training short/masked captions match frozen inputs |
| Metadata integrity | Original record checksums, split/cohort membership and evaluation counts passed |
| CLI imports | Nine module entry points passed help checks without GPU execution |

Detailed machine-readable evidence is in `reproducibility/validation`. No new training or GPU detection run was launched during preparation.

## Remaining before public release

1. Resolve the manuscript's historical 47,688/5,299 counts against checkpoint-bound 36,610/4,067/7,399 records. The release preserves observed facts and does not reconstruct an unavailable historical split.
2. Publish the final full37/class-disjoint full-tuning/LoRA weights and companion assets when authorized, then replace null public URLs in the catalogs. Historical public CLIP weights are not the revised SigLIP model.
3. Validate a fresh environment installation and a fresh end-to-end GPU image inference. Local CPU model smoke reused the recorded OpenCLIP/timm dependency trees. Exact cached replay and its scores have already passed, and are identified separately.
4. Check the current online dataset downloads against the supplied rosters. Original local D1–D4 images pass. Dataset webpages can deliver changed files, so the downloader intentionally rejects hash mismatches.

Archived nine-detector benchmark rows retain their existing provenance. This release provides final HOS and controlled CFM-policy reproduction, not a new training/inference package for every archived baseline detector.
