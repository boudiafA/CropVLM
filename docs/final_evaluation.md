# Classification and retrieval reproduction

Follow [training input preparation](final_training.md) to bind the original images and captions to the released recorded split. Evaluation from a supplied checkpoint does not require retraining. Use a distinct output directory for each checkpoint, phrase and regime. Outputs contain native/chunk embeddings, progress and identity files, exact prompt strings and machine-readable metrics.

```bash
export CROPVLM_RUN_DIR=/your/storage/cropvlm/full37
export CROPVLM_TOKENIZER=/your/weights/siglip_tokenizer
python -m cropvlm.final.evaluate \
  --checkpoint /your/weights/cropvlm_full37_lora20.pt \
  --regime full37 --prompt farming --output /your/storage/evaluation/cropvlm_full37_farming
```

For the adaptation-unseen comparison, use the **class-disjoint checkpoint**, `--regime disjoint`, and the same complete test gallery. Setting a flag does not turn a full-37-class checkpoint into an unseen-class experiment.

```bash
python -m cropvlm.final.evaluate \
  --checkpoint /your/weights/cropvlm_disjoint_lora20.pt \
  --regime disjoint --prompt farming --output /your/storage/evaluation/cropvlm_disjoint_farming
```

Evaluate SigLIP with the same command and omit `--checkpoint`. Set `CROPVLM_BASE_CHECKPOINT` to the recorded initialization. All models receive identical candidate class names and the same prompt policy. Farming prompts are exactly `a farming photo of {class}.`, replacing underscores with spaces. `--prompt clear` uses the archived grammatical clear-photo mapping, and `--prompt photo` uses `a photo of a {class}.`. These conditions have different scores. The reported class-disjoint comparison uses farming. Phrase exploration inspected held-out outcomes, so this is a development-selected readout rather than independent prompt-selection evidence.

Classification uses cosine similarity between each image embedding and all 37 class-text embeddings. Overall accuracy is image-weighted. Macro accuracy averages per-class accuracies. Seen/unseen membership is agricultural adaptation exposure. Foundation-pretraining exposure remains unknown.

Retrieval uses image/caption pairs, not class labels. Both image-to-text and text-to-image exact-pair R@1/5/10 are reported. Native captions are truncated to the encoder context. The second condition averages normalized lossless caption-chunk embeddings, then normalizes the pooled vector. Both conditions retain one vector per original caption and the full gallery. Seen/unseen changes the query cohort, never the gallery. Exact ties follow the recorded gallery order. Average retrieval is the mean of the two directions.

## External encoders

The matched baseline command reads the same images/captions and uses each encoder's native tokenizer, context length and image preprocessing:

```bash
python -m cropvlm.final.baselines --model clip_b32 --regime disjoint --prompt farming \
  --output /your/storage/evaluation/clip_b32_farming
python -m cropvlm.final.baselines --model openclip_b32 --regime disjoint --prompt farming \
  --output /your/storage/evaluation/openclip_farming
python -m cropvlm.final.baselines --model metaclip_b32 --regime disjoint --prompt farming \
  --output /your/storage/evaluation/metaclip_farming
```

Also supported: `clip_b16`, `longclip_b16` and an optional fresh `bioclip` evaluation. LongCLIP requires its upstream checkout via `--longclip-root` and the pinned `--checkpoint`. The recorded external checkpoints and upstream source commit are in `reproducibility/external_encoders.json`. Use explicit recorded local checkpoints when reproducing, rather than relying on a future model-hub default. BioCLIP's historical score is not a verified final-protocol result.

For direct Python classification:

```python
from cropvlm.final.api import CropVLM
model = CropVLM('/your/weights/cropvlm_full37_lora20.pt')
print(model.classify('/data/image.jpg', ['apple', 'dragon_fruit', 'banana']))
```

The API returns cosine similarities. They are not calibrated probabilities. Detection has its own fixed softmax and validity-fusion scoring, described in [detection reproduction](final_detection.md).
