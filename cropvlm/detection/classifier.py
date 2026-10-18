"""CropVLM region classification with the historical floating-point order."""

import cv2
from PIL import Image
import torch
import torch.nn.functional as F

from .prompts import cropvlm_prompts


def load_checkpoint(path):
    # The author's full checkpoint contains optimizer and scalar metadata.
    # PyTorch 1.x's experimental restricted loader cannot decode that metadata.
    restricted = int(torch.__version__.split(".")[0]) >= 2
    return torch.load(str(path), map_location="cpu", weights_only=restricted)


class RegionClassifier:
    def __init__(self, checkpoint, classes, device):
        import clip
        from clip.clip import _transform
        from clip.model import build_model

        self.device = device
        saved = load_checkpoint(checkpoint)
        state = saved.get("model_state_dict", saved.get("state_dict", saved))
        if tuple(state["visual.conv1.weight"].shape) != (768, 3, 32, 32):
            raise ValueError("Detection expects the published CropVLM ViT-B/32 checkpoint")
        # No redundant download of the original CLIP weights before replacing them.
        self.model = build_model(dict(state)).eval().to(device).requires_grad_(False)
        self.preprocess = _transform(self.model.visual.input_resolution)
        features = []
        with torch.no_grad(), torch.cuda.amp.autocast():
            for name in classes:
                tokens = clip.tokenize(cropvlm_prompts(name)).to(device)
                embeddings = self.model.encode_text(tokens)
                embeddings /= embeddings.norm(dim=-1, keepdim=True)
                feature = embeddings.mean(dim=0)
                feature /= feature.norm()
                # Retain the archive's extra normalization even though there is
                # only one synonym: removing it changes half-precision values.
                feature = torch.stack([feature], dim=0).to(device).mean(dim=0)
                feature /= feature.norm()
                features.append(feature)
            self.text_features = torch.stack(features, dim=0).to(device)

    @torch.no_grad()
    def classify_crops(self, crops):
        with torch.cuda.amp.autocast():
            features = F.normalize(self.model.encode_image(crops), dim=-1)
            # Multiplication precedes matmul in the archive. Do not move it
            # outside the matmul: that changes float16 rounding.
            probabilities = (100.0 * features @ self.text_features.T).softmax(dim=-1)
            scores, labels = probabilities.topk(1)
        return scores[:, 0].cpu(), labels[:, 0].cpu()

    def prepare_crops(self, resized_bgr, original_size, boxes):
        """Scale and truncate tensor coordinates exactly as the archived code."""
        height, width = original_size
        new_height, new_width = resized_bgr.shape[1:]
        selected, crops = [], []
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            x1, x2 = int(x1 * new_width / width), int(x2 * new_width / width)
            y1, y2 = int(y1 * new_height / height), int(y2 * new_height / height)
            crop = resized_bgr[:, y1:y2, x1:x2].permute(1, 2, 0).numpy()
            if crop.shape[0] and crop.shape[1]:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crops.append(self.preprocess(Image.fromarray(rgb)))
                selected.append(index)
        # One host-to-device copy; retain each known/unknown batch's original
        # size instead of changing CLIP's numerics through minibatching.
        batch = torch.stack(crops).to(self.device) if crops else None
        return torch.tensor(selected, dtype=torch.long), batch
