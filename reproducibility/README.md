# Reproducibility records

This directory provides the code-associated filename, identity and split records requested during review. It contains metadata and benchmark annotations, not source photographs or generated caption text.

- `records/image_identities.csv.gz`: stable IDs, relative source filenames, dimensions, labels where available, file/pixel/caption SHA256 and perceptual hashes.
- `records/experiment_split_membership.csv.gz` and `experiment_order.json`: actual revised-experiment membership and exact input order, including the class-disjoint and caption-subset flags.
- `records/original_folder_membership.csv.gz`: original folders, distinct from actual checkpoint exposure.
- `records/training_exclusions.csv`: recorded excluded source-training images and reasons.
- `records/detection_evaluation_membership.csv.gz`: exact D1–D5 evaluation image membership, including original-resolution D5.
- `records/detection_calibration_membership.csv.gz`: per-target eligible D1–D4 fitting images, excluding target datasets and exact target pixel matches.
- `records/exact_overlap_summary.csv`, `exact_duplicate_groups.csv.gz` and `near_duplicate_candidates.csv`: exact identities and the recorded perceptual screen. Similarity candidates are not confirmed duplicates. The recorded 484-candidate screen covered the legacy D5 version and is not an exhaustive final-D5 source-family audit.
- `records/audit_summary.json` and `checksums.json`: counts, scope, conventions and original record-file checksums.
- `detection/dataset*.json`, `detection/ground_truth`, `detection/runtime.json`: exact benchmark image rosters, evaluation labels and runtime bindings.
- `checkpoints.json`: model filenames, sizes, hashes and publication status. The revised SigLIP checkpoints are distinct from the earlier public CLIP checkpoint.
- `source_provenance.json`: scientific implementation sources copied into this release.
- `validation/`: local validation results. Cached replay is identified separately from fresh inference and from training validation.

Pixel hashes use EXIF-transposed RGB, with `RGB:<width>:<height>:` followed by decoded RGB bytes. Byte hashes verify the physical files. Exact no-overlap findings refer to the recorded screened experiment inputs. Original collection and evaluation-folder overlaps are retained in the records.

The released experiment records bind 36,610 train, 4,067 validation and 7,399 test images. The original folders contain 41,494 training and 7,399 testing images. The historical manuscript's 47,688/5,299 split has not been reconstructed by these records. These quantities have different provenance and must remain explicit until the author resolves the manuscript counts.

```bash
python scripts/verify_reproducibility.py --output /your/storage/metadata_verification.json
```

Add `--fruit-root` or `--detection-root` to check physical source-file hashes. The detection root follows the archived directory layout for this whole-inventory audit. For downloaded D1–D4 folders with different layout, use `scripts/download_detection_datasets.py --verify-only` instead.

## Local publication preparation

Bulk weights, replay tensors, predictions, tokenizer files, logs and checks are stored on E: outside Git. The private `configs/final/paths.local.json` records local locations and is ignored. No remote Git operation, model upload or dataset publication is performed by preparation. Final public asset URLs must be filled after the upload is authorized and completed. Do not use the older public CLIP weights in place of a final checkpoint with a different checksum.
