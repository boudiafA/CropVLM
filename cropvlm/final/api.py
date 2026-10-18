"""Small inference interface for the final merged SigLIP-based CropVLM."""
from pathlib import Path
import contextlib
import torch
import torch.nn.functional as F
from PIL import Image
from .adapters import load
from .prompts import phrase


class CropVLM:

    def __init__(self, checkpoint, device='cuda'):
        self.device = torch.device(device)
        self.model, self.tokenizer, self.preprocess, self.provenance = load(checkpoint,
                                                                            device=self.device)

    def autocast(self):
        return torch.autocast(
            'cuda',
            dtype=torch.float16) if self.device.type == 'cuda' else contextlib.nullcontext()

    @torch.inference_mode()
    def classify(self, image, classes, prompt='farming'):
        if not classes or len(classes) != len(set(classes)):
            raise ValueError('Classes must be nonempty and unique')
        if prompt not in ('farming', 'clear', 'photo'): raise ValueError('Unknown prompt policy')
        strings = [
            'a farming photo of ' + c.replace('_', ' ') +
            '.' if prompt == 'farming' else phrase(c) if prompt == 'clear' else 'a photo of a ' +
            c.replace('_', ' ') + '.' for c in classes
        ]
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                pixels = self.preprocess(im.convert('RGB'))
        else:
            pixels = self.preprocess(image.convert('RGB'))
        with self.autocast():
            visual = self.model.encode_image(pixels[None].to(self.device))
            text = self.model.encode_text(self.tokenizer(strings, truncate=False).to(self.device))
        cosine = (F.normalize(visual.float(), dim=-1) @ F.normalize(text.float(), dim=-1).T)[0]
        return sorted([dict(label=c, cosine=float(v)) for c, v in zip(classes, cosine)],
                      key=lambda r: r['cosine'],
                      reverse=True)
