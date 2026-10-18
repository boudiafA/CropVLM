CropVLM reviewer reproducibility records

Image identifiers, split membership, and duplicate/overlap checks are supplied
with the code and model weights. This package contains metadata only: no images,
caption text, credentials, or machine-specific absolute paths.

Files
- image_identities.csv.gz: stable 24-hex image IDs, relative filenames, crop
  labels where available, dimensions, byte/pixel/caption hashes and perceptual
  hashes. Original-folder and legacy/final D5 versions are distinguished.
- original_folder_membership.csv.gz: the available original training/testing
  folders, with 41,494 / 7,399 entries. Folder role does not assert historical
  checkpoint exposure.
- experiment_split_membership.csv.gz: the recorded revised full-data split
  (36,610 train / 4,067 validation / 7,399 test), class-disjoint membership
  and caption-subset flags. These are not a reconstruction of 47,688 / 5,299.
- training_exclusions.csv: 817 excluded source-training images and recorded
  exclusion reasons. Training plus validation plus exclusions recovers the
  entire original training folder.
- detection_evaluation_membership.csv.gz: all 2,711 evaluation images across
  five datasets, including the original-resolution D5 used in the final run.
- detection_calibration_membership.csv.gz: per-target image eligibility in
  the D1-D4 fitting pool; excludes the target dataset and exact pixel matches.
  The fifth dataset is never used to fit a calibration head. This file describes
  eligible image membership, not which images generated positive candidate rows.
- exact_overlap_summary.csv: overlap for all named cohort pairs; shared-hash
  counts and matching-image counts on both sides are separate quantities.
- exact_duplicate_groups.csv.gz: IDs sharing bytes or decoded-pixel identities.
- near_duplicate_candidates.csv: the 484 recorded pHash/dHash candidates,
  with algorithmic status preserved. Thresholds: pHash <=4, dHash <=8,
  aspect-ratio factor within [0.9,1.1], exact-pixel matches omitted.
  The screen covered adaptation/test and their detection comparisons; it was
  not an exhaustive within-detection-split search. It included the legacy D5
  image version, not a new screen of final original-resolution D5.
- audit_summary.json: counts, source-manifest checksums, scope and conventions.
- checksums.json: SHA256 for every other package file.

Interpretation
The raw original folders and experiment inputs are distinct views. Overlaps
in the raw folders must not be called training leakage without identifying
checkpoint exposure; likewise raw-folder overlaps must not be hidden by
reporting only the screened split. Similarity candidates are not confirmed
duplicates. Exact identity does not establish source-family independence
or exclusion from foundation-model pretraining. The author's collection-wide
manual review is separate provenance from the machine-readable candidate log.

Rebuild
Run build_records.py in the project workspace. It verifies current file SHA256
against the existing image audit, checks original-folder and caption-manifest
membership, and binds recorded experiment split entries by filename and hashes.
All generated artifacts are stored on E:. No source datasets are modified.
