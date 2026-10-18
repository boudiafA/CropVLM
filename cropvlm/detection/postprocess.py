"""Archived class-agnostic NMS followed by two-decimal text export."""

from collections import defaultdict
import math
from pathlib import Path

import numpy as np


def nms(boxes, scores, threshold=0.5):
    # Default NumPy quicksort is deliberate: a stable sort changes ties.
    indices = np.argsort(scores)[::-1]
    selected = []
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    while indices.size:
        index, rest = indices[0], indices[1:]
        selected.append(index)
        intersection = np.maximum(0, np.minimum(boxes[index, 2:], boxes[rest, 2:]) -
                                  np.maximum(boxes[index, :2], boxes[rest, :2])).prod(axis=1)
        union = areas[index] + areas[rest] - intersection
        # NMS uses continuous-edge IoU; AP evaluation uses inclusive-pixel IoU.
        # Even degenerate-box behavior is retained for historical equivalence.
        with np.errstate(divide="ignore", invalid="ignore"):
            overlap = intersection / union
        indices = rest[np.where(overlap <= threshold)[0]]
    return selected


def validate_image_id(image_id):
    if not image_id or image_id in {".", ".."} or "/" in image_id or "\\" in image_id:
        raise ValueError(f"Invalid image identifier: {image_id!r}")
    return image_id


def export_detections(predictions, classes, image_ids=()):
    """Convert one-based category IDs and historical xywh boxes to VOC text."""
    groups = defaultdict(list)
    for image_id in image_ids:
        groups[validate_image_id(str(image_id))]
    for detection in predictions:
        image_id = validate_image_id(str(detection["image_id"]))
        category = detection["category_id"]
        if not isinstance(category, int) or isinstance(category, bool) or not 1 <= category <= len(classes):
            raise ValueError(f"Invalid one-based category ID {category!r} for {image_id}")
        if len(detection["bbox"]) != 4 or not all(
                math.isfinite(float(v)) for v in [*detection["bbox"], detection["score"]]):
            raise ValueError(f"Non-finite score or invalid box for {image_id}")
        groups[image_id].append(detection)
    output = {}
    for image_id, detections in groups.items():
        if not detections:
            output[image_id] = []
            continue
        boxes = np.array([d["bbox"] for d in detections], dtype=float)
        boxes[:, 2:] += boxes[:, :2]
        scores = np.array([d["score"] for d in detections])
        lines = []
        for index in nms(boxes, scores):
            name = classes[detections[index]["category_id"] - 1].replace(" ", "_")
            coordinates = " ".join(f"{value:.2f}" for value in boxes[index])
            lines.append(f"{name} {scores[index]:.2f} {coordinates}")
        output[image_id] = lines
    return output


def write_detections(groups, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for image_id, lines in groups.items():
        validate_image_id(image_id)
        (directory / (image_id + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
