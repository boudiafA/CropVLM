"""VOC all-point AP using the paper's inclusive-pixel overlap convention.

Ground truth and predictions are parsed once and matched in memory. Stable
confidence ordering, first-match IoU ties and difficult-object handling follow
the recovered evaluator; no shared temporary files or working-directory changes.
"""

from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path


def directory_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.txt")):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def read_records(directory, detections=False):
    records = {}
    for path in sorted(Path(directory).glob("*.txt")):
        rows = []
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            valid = (len(parts) == 6 if detections else
                     len(parts) == 5 or (len(parts) == 6 and parts[-1] == "difficult"))
            if not valid:
                raise ValueError(f"Invalid annotation at {path}:{number}: {line}")
            values = [float(v) for v in parts[1:6 if detections else 5]]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"Non-finite annotation at {path}:{number}")
            row = {"class": parts[0], "bbox": values[1:] if detections else values}
            if detections:
                row["score"] = values[0]
                row["image_id"] = path.stem
            else:
                row["difficult"] = len(parts) == 6
            rows.append(row)
        records[path.stem] = rows
    return records


def inclusive_iou(box, target):
    width = min(box[2], target[2]) - max(box[0], target[0]) + 1
    height = min(box[3], target[3]) - max(box[1], target[1]) + 1
    if width <= 0 or height <= 0:
        return 0.0
    union = ((box[2] - box[0] + 1) * (box[3] - box[1] + 1) +
             (target[2] - target[0] + 1) * (target[3] - target[1] + 1) - width * height)
    return width * height / union


def all_point_ap(recall, precision):
    recall = [0.0, *recall, 1.0]
    precision = [0.0, *precision, 0.0]
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    value = 0.0
    for index in range(1, len(recall)):
        if recall[index] != recall[index - 1]:
            value += (recall[index] - recall[index - 1]) * precision[index]
    return value


def evaluate_records(ground_truth, detections, iou=0.5):
    if not 0 < iou < 1:
        raise ValueError("IoU threshold must be between 0 and 1")
    if not ground_truth or ground_truth.keys() != detections.keys():
        raise ValueError("Ground truth and detections must cover exactly the same nonempty image set")
    counts = Counter(obj["class"] for rows in ground_truth.values() for obj in rows if not obj["difficult"])
    if not counts:
        raise ValueError("Ground truth contains no non-difficult objects")
    by_class = defaultdict(list)
    # Reading files in sorted order, then preserving line order, matches the
    # original evaluator's stable sort for two-decimal confidence ties.
    # Sort filenames including '.txt', not just stems: e.g. 'a (1).txt'
    # precedes 'a.txt'. Dataset 5 contains such names and tied confidences.
    for image_id in sorted(detections, key=lambda image_id: image_id + ".txt"):
        for detection in detections[image_id]:
            by_class[detection["class"]].append({**detection, "image_id": image_id})
    per_class, curves, ap_values = {}, {}, []
    for name in sorted(counts):
        ordered = sorted(by_class[name], key=lambda d: d["score"], reverse=True)
        used, true_positives, false_positives = set(), 0, 0
        precision, recall = [], []
        for detection in ordered:
            image_id = detection["image_id"]
            best_overlap, best_index = -1, None
            for index, obj in enumerate(ground_truth[image_id]):
                if obj["class"] == name:
                    overlap = inclusive_iou(detection["bbox"], obj["bbox"])
                    if overlap > best_overlap:
                        best_overlap, best_index = overlap, index
            if best_overlap >= iou:
                obj = ground_truth[image_id][best_index]
                if not obj["difficult"]:
                    key = (image_id, best_index)
                    if key in used:
                        false_positives += 1
                    else:
                        used.add(key)
                        true_positives += 1
            else:
                false_positives += 1
            recall.append(true_positives / counts[name])
            total = true_positives + false_positives
            precision.append(true_positives / total if total else 0.0)
        ap = all_point_ap(recall, precision)
        ap_values.append(ap)
        per_class[name] = ap * 100
        curves[name] = {"precision": precision, "recall": recall,
                        "ground_truth_objects": counts[name], "detections": len(ordered)}
    # Divide before converting to percent, as in the original evaluator.
    mean = sum(ap_values) / len(ap_values) * 100
    return {"iou": iou, "map_percent": mean, "per_class_percent": per_class, "curves": curves}


def evaluate_directories(ground_truth, detections):
    gt = read_records(ground_truth)
    predicted = read_records(detections, detections=True)
    return {"images": len(gt), "ground_truth_objects": sum(map(len, gt.values())),
            "ground_truth": str(Path(ground_truth).resolve()), "detections": str(Path(detections).resolve()),
            "ground_truth_sha256": directory_digest(ground_truth),
            "detections_sha256": directory_digest(detections),
            "protocol": "VOC all-point AP with inclusive-pixel IoU; not COCO AP",
            "results": [evaluate_records(gt, predicted, iou) for iou in (0.5, 0.75)]}
