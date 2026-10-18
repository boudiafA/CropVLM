# Final CropVLM training

The revised model uses SigLIP SO400M/14, with 224 × 224 inputs, 1,152-dimensional embeddings and the native 16-token text context. It receives **20 epochs of full fine-tuning followed by 20 epochs of both-encoder LoRA**. `cropvlm/model.py` and its existing demo remain the historical CLIP-B/32 interface. Use `cropvlm.final` for this release.

## Environment and storage

Use Python 3.10 and a compatible PyTorch/Torchvision pair. The recorded training runtime used PyTorch 2.6.0. Install `requirements-final.txt`. GPU training uses BF16. Full tuning was run on a 24 GB GPU with microbatch 4 and a true global batch of 128. Disk space must cover image caches, teacher vectors, full optimizer/recovery states and merged exports. Allocate at least 60 GB free space before preparation, with additional room for repeated runs.

```bash
python -m pip install -r requirements-final.txt
export CROPVLM_RUN_DIR=/your/storage/cropvlm/full37
export CROPVLM_BASE_CHECKPOINT=/your/weights/siglip_so400m14_webli.bin
export CROPVLM_TOKENIZER=/your/weights/siglip_tokenizer
export NOVELTY_CUDA_BUDGET_BYTES=22500000000
export HF_HOME=/your/storage/cache/huggingface
export TORCH_HOME=/your/storage/cache/torch
export TMPDIR=/your/storage/tmp
mkdir -p "$TMPDIR"
```

Run commands from the repository root. `CROPVLM_RUN_DIR` is resolved when a worker starts. Set it before every preparation/training/evaluation command. Keep separate run directories for different split or caption conditions. No training starts automatically when importing the package.

The initialization checksum is pinned in `reproducibility/checkpoints.json`. The tokenizer is the native canonicalizing SigLIP tokenizer used by the recorded CFM initialization, from the `timm/ViT-B-16-SigLIP` snapshot. Its name identifies the shared tokenizer, not the vision architecture. Without a local tokenizer directory, the loader retrieves the pinned snapshot revision from `reproducibility/tokenizer.json`. It verifies the tokenizer files by SHA256 in either case. Local release storage contains an offline tokenizer copy.

## Image and caption inputs

Obtain the original caption dataset and preserve filenames. The supplied `reproducibility/records` files bind source images to stable IDs, hashes and actual experiment membership. Provide a JSON object mapping these stable IDs to the **exact caption strings**. No captions are generated during training.

```json
{"stable_image_id_from_image_identities": "The exact image caption."}
```

To convert an existing image-path-to-caption annotation export to this format, use `scripts/prepare_caption_map.py`. It matches filenames and verifies the stored caption hash, rejecting ambiguous or altered captions.

```bash
python scripts/prepare_caption_map.py \
  --annotations /data/trainging_annotations.json /data/testing_annotations.json \
  --output /your/storage/captions_by_id.json
python -m cropvlm.final.data --root /data/FruitDataset \
  --captions /your/storage/captions_by_id.json
python scripts/verify_reproducibility.py --output /your/storage/metadata_verification.json
```

Preparation preserves the recorded image order, native bicubic RGB squash, tokenization and lossless sentence/word caption chunks. It validates byte and caption hashes. Counts represented by the released experiment records are 36,610 training, 4,067 validation and 7,399 test images. These are the checkpoint-bound counts. They must not be replaced with the historical manuscript counts of 47,688/5,299. Their reconciliation remains an author decision before publication.

## Train both stages

```bash
python scripts/train_final.py --run-dir "$CROPVLM_RUN_DIR" --regime full37
```

The launcher computes original-initialization teacher vectors, then runs full tuning and LoRA serially. It retries interrupted workers and resumes committed states. Logs go to the run directory. Checkpoints include optimizer, sampler step, NumPy/Python/Torch/CUDA RNG and protocol identity, with atomic replacement and a previous committed checkpoint retained. Infrastructure or disk failures still require restoring the machine/storage. Rerun the same command after recovery.

For individual stages:

```bash
python -m cropvlm.final.features --mode teacher --regime full37
python -m cropvlm.final.train --regime full37 --arm staged --phase full --until-epoch 20
python -m cropvlm.final.train --regime full37 --arm staged --phase lora --until-epoch 20
```

Exports are `runs/full37/staged/full/epoch020.pt` and `runs/full37/staged/lora/epoch020.pt`. The latter contains merged FP32 model tensors and loads without adapter modules.

## Class-disjoint experiment

Use another run directory and repeat preparation, then select `--regime disjoint` for teacher and training. The same released records exclude eight species and captions designated ineligible from **both adaptation stages and validation**. Expected train/validation counts are 28,345/3,151, with the unchanged full 7,399-image test gallery and 37 candidate class names. The withheld species are broccoli, tomato, olive, cacao, soyabean, pumpkin, watermelon and canola. This controls agricultural adaptation exposure, not unknown foundation-pretraining exposure.

## Fixed optimization

`configs/final/training.json` is the executable configuration. Both stages use the same native sigmoid image/caption loss, class-prompt cross-entropy and frozen-initialization representation/relationship preservation terms. Training class prompts retain `a photo of a {class}.`, independently of evaluation phrase selection. Identical caption token rows are multiple positive pairs. Gradient caching differentiates the full 128 × 128 negative pool.

Full-tuning LR is 5e-7, LoRA LR is 1e-5, AdamW betas are (0.9, 0.98), epsilon is 1e-6, weight decay is 0.01, clip norm is 1, and 50-update warmup precedes cosine decay to one tenth. Logit scale/bias stay frozen. LoRA targets Q/V in all 27 blocks of each tower and vision attention pooling, rank 8, alpha 16, with 2,027,520 trainable parameters. Caption chunks cycle deterministically per global epoch. The original initialization remains the teacher in both phases.

## Matched caption ablations

Prepare three **separate** run directories using `--subset quarter` and `--caption-condition dense`, `short` or `masked`. The released 25% training roster contains 9,153 images. Validation and the test gallery stay unchanged. All three arms use the same selection, initialization, training budget and evaluation policy.

```bash
python -m cropvlm.final.data --root /data/FruitDataset \
  --captions /your/storage/captions_by_id.json --subset quarter --caption-condition masked
```

`short` uses the recorded grammatical class-name photo caption. `masked` replaces declared crop aliases, training-observed cultivar names and listed binomials with `[crop]`, while retaining the recorded conservative handling of orange as a color. The exact rules and alias list are released in `masking.py` and `configs/final/caption_aliases.json`. Test captions remain original in all arms. The comparison establishes caption-condition effects under the matched subset budget, not identical outcomes from a newly selected subset.
