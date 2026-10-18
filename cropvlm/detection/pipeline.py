"""The recovered model2 inference method, with explicitly named proposal streams."""

from pathlib import Path
import warnings

from PIL import Image
from sklearn.preprocessing import MinMaxScaler
import torch
from torchvision.ops import box_convert
from torchvision.transforms import functional as TF

from .backends import SAMRefiner, load_proposers
from .classifier import RegionClassifier
from .prompts import CLASSES_PER_PROMPT, grounding_prompts


def prepare_dino_image(path, device):
    """Archived PIL bilinear resize (its rounding differs from R-CNN resize)."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    size = 800
    if max(width, height) / min(width, height) * size > 1333:
        size = int(round(1333 * min(width, height) / max(width, height)))
    if (width <= height and width == size) or (height <= width and height == size):
        dimensions = (height, width)
    elif width < height:
        dimensions = (int(size * height / width), size)
    else:
        dimensions = (size, int(size * width / height))
    tensor = TF.to_tensor(TF.resize(image, dimensions))
    return TF.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).to(device)[None]


def normalize_scores(scores, dtype):
    # Retain sklearn's handling of constant and nearly constant ranges and its
    # float16 arithmetic. An algebraic torch replacement can change rankings.
    values = MinMaxScaler().fit_transform(scores.reshape(-1, 1)).reshape(-1)
    return torch.tensor(values, dtype=dtype)


class Model2Detector:
    def __init__(self, config, device="cuda"):
        from detectron2.data.transforms import ResizeShortestEdge

        if not torch.cuda.is_available() or torch.device(device).type != "cuda":
            raise RuntimeError("The verified model2 inference configuration requires CUDA")
        self.device = device
        self.classes = config["classes"]
        self.classifier = RegionClassifier(config["checkpoints"]["cropvlm"], self.classes, device)
        self.rcnn, self.dino = load_proposers(config["checkpoints"], device)
        self.resize = ResizeShortestEdge(800, 1333)
        self.sam = SAMRefiner(config["checkpoints"]["sam"], device, config["sam_batch_size"])
        self.captions, self.positive_maps = grounding_prompts(self.classes, self.dino.tokenizer)
        self.known_crop_fallbacks = 0

    def classify_rcnn(self, inputs, boxes, original_labels):
        unknown = original_labels == 80
        unknown_boxes, known_boxes = boxes[unknown], boxes[~unknown]
        original_size = (inputs["height"], inputs["width"])
        unknown_idx, unknown_crops = self.classifier.prepare_crops(inputs["image"], original_size, unknown_boxes)
        known_idx, known_crops = self.classifier.prepare_crops(inputs["image"], original_size, known_boxes)
        if known_crops is None and unknown_crops is not None:
            # The archive's broad exception duplicated the unknown stream when
            # known crops were empty. Preserve that result explicitly, without
            # hiding unrelated errors or repeating the crop preparation.
            self.known_crop_fallbacks += 1
            warnings.warn("No valid known R-CNN crops; applying archived unknown-stream fallback")
            known_boxes, known_idx, known_crops = unknown_boxes, unknown_idx, unknown_crops
        streams = {}
        # Keep separate batch sizes and unknown-first execution for numerical
        # agreement. The archive's third all-R-CNN classification was discarded.
        for name, stream_boxes, indices, crops in (
            ("unknown", unknown_boxes, unknown_idx, unknown_crops),
            ("known", known_boxes, known_idx, known_crops),
        ):
            if crops is not None:
                scores, labels = self.classifier.classify_crops(crops)
                streams[name] = (stream_boxes[indices], scores, labels)
        retained = [streams[name] for name in ("known", "unknown") if name in streams]
        if not retained:
            # The archive crashed on empty crops; allow DINO to handle the image.
            return torch.empty((0, 4)), torch.empty(0, dtype=torch.float16), torch.empty(0, dtype=torch.long)
        return tuple(torch.cat([stream[i] for stream in retained]) for i in range(3))

    def dino_proposals(self, inputs):
        image = prepare_dino_image(inputs["file_name"], self.device)
        output = self.dino(image.repeat(len(self.captions), 1, 1, 1), captions=self.captions)
        token_probs = output["pred_logits"].sigmoid()
        probabilities = torch.cat([
            (token_probs[i] @ positive.to(token_probs.device).T).cpu()
            for i, positive in enumerate(self.positive_maps)
        ], dim=1)
        scores, indices = torch.topk(probabilities.view(-1), min(300, probabilities.numel()), 0)
        queries = indices // probabilities.shape[1]
        labels = indices % probabilities.shape[1]
        batches = labels // CLASSES_PER_PROMPT
        boxes = output["pred_boxes"][batches, queries].cpu()
        height, width = inputs["height"], inputs["width"]
        boxes = boxes * torch.Tensor([width, height, width, height])
        return box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy"), scores, labels

    @torch.no_grad()
    def predict(self, path):
        from detectron2.data.detection_utils import read_image

        path = Path(path)
        bgr = read_image(str(path), format="BGR")
        height, width = bgr.shape[:2]
        resized = self.resize.get_transform(bgr).apply_image(bgr)
        inputs = {"image": torch.as_tensor(resized.transpose(2, 0, 1).copy()),
                  "height": height, "width": width, "file_name": str(path), "image_id": path.stem}
        output = self.rcnn([inputs])[0]["instances"].to("cpu")
        rcnn = self.classify_rcnn(inputs, output.pred_boxes.tensor, output.pred_classes)
        # The actual DINO stream retains DINO's own labels and confidence.
        dino = self.dino_proposals(inputs)
        boxes, scores, labels = (torch.cat([rcnn[i], dino[i]]) for i in range(3))
        scores = normalize_scores(scores, rcnn[1].dtype)
        refined_boxes, mask_quality = self.sam(path, boxes)
        mask_quality = normalize_scores(mask_quality, scores.dtype)
        scores, selected = torch.topk(scores * mask_quality, min(300, len(scores)))
        predictions = []
        for box, score, label in zip(refined_boxes[selected].float().tolist(), scores.tolist(), labels[selected].tolist()):
            x1, y1, x2, y2 = box
            predictions.append({"image_id": path.stem, "category_id": label + 1,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
        return predictions
