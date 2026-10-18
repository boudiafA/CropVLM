"""Exact archived CropVLM templates and Grounding DINO token averaging."""

import json
from pathlib import Path

import torch


TEMPLATES = tuple(json.loads(Path(__file__).with_name("templates.json").read_text()))
CLASSES_PER_PROMPT = 81


def cropvlm_prompts(class_name):
    texts = [template.format(class_name) for template in TEMPLATES]
    return ["This is " + text if text.startswith(("a", "the")) else text for text in texts]


def grounding_prompts(classes, tokenizer):
    """Keep the archived spaces, word spans and 1e-6 divisor adjustment."""
    names = [name.lower().replace("_", " ") for name in classes]
    captions, positive_maps = [], []
    for start in range(0, len(names), CLASSES_PER_PROMPT):
        caption, spans = "", []
        for name in names[start:start + CLASSES_PER_PROMPT]:
            words = []
            for word in name.split():
                if caption:
                    caption += " "
                begin = len(caption)
                caption += word
                words.append((begin, len(caption)))
            caption += " ."
            spans.append(words)
        tokens = tokenizer(caption)
        if len(tokens["input_ids"]) > 256:
            raise ValueError("Grounding DINO caption exceeds 256 tokens; reduce the vocabulary")
        positive = torch.zeros((len(spans), 256), dtype=torch.float)
        for row, words in enumerate(spans):
            for begin, end in words:
                first = tokens.char_to_token(begin)
                last = tokens.char_to_token(end - 1)
                if first is None:
                    first = tokens.char_to_token(begin + 1)
                    if first is None:
                        first = tokens.char_to_token(begin + 2)
                if last is None:
                    last = tokens.char_to_token(end - 2)
                    if last is None:
                        last = tokens.char_to_token(end - 3)
                if first is None or last is None:
                    continue
                positive[row, first:last + 1].fill_(1)
        if (positive.sum(-1) == 0).any():
            raise ValueError("A category has no Grounding DINO tokens")
        positive /= positive.sum(-1)[:, None] + 1e-6
        captions.append(caption)
        positive_maps.append(positive)
    return captions, positive_maps
