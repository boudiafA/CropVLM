"""Apply archived NMS/export and evaluate AP50/AP75 against matching VOC text GT."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cropvlm.detection.config import DEFAULT_CONFIG
from cropvlm.detection.evaluation import evaluate_directories
from cropvlm.detection.postprocess import export_detections, write_detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True,
                        help="Raw JSON file(s); multiple files must have disjoint image IDs")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--classes", type=Path, help="Ordered JSON list, otherwise use sibling run.json or model2 defaults")
    parser.add_argument("--output", type=Path, required=True, help="New evaluation output directory")
    args = parser.parse_args()
    if np.__version__ != "1.23.5":
        parser.error("Archived NMS tie ordering requires NumPy 1.23.5; see docs/detection.md")
    predictions, image_ids, vocabulary = [], set(), None
    for path in args.predictions:
        current = json.loads(path.read_text())
        ids = {str(d["image_id"]) for d in current}
        metadata_path = path.with_name("run.json")
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            ids.update(str(row["image_id"]) for row in metadata["images"])
            if vocabulary is not None and metadata["vocabulary"] != vocabulary:
                parser.error("Prediction parts have different vocabulary orders")
            vocabulary = metadata["vocabulary"]
        if image_ids.intersection(ids):
            parser.error("Prediction parts contain overlapping image IDs")
        image_ids.update(ids)
        predictions.extend(current)
    if args.classes:
        vocabulary = json.loads(args.classes.read_text())
    elif vocabulary is None:
        vocabulary = json.loads(DEFAULT_CONFIG.read_text())["classes"]
    groups = export_detections(predictions, vocabulary, image_ids)
    gt_ids = {p.stem for p in args.ground_truth.glob("*.txt")}
    if not gt_ids or gt_ids != set(groups):
        parser.error(f"Image coverage mismatch: {len(gt_ids - groups.keys())} missing predictions, "
                     f"{len(groups.keys() - gt_ids)} missing GT files")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_detections(groups, output / "detections")
    metrics = evaluate_directories(args.ground_truth, output / "detections")
    metrics.update({"numpy_version": np.__version__, "vocabulary": vocabulary,
                    "raw_detections": len(predictions), "after_nms": sum(map(len, groups.values()))})
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"images": metrics["images"], "after_nms": metrics["after_nms"],
                      "ap50_ap75": [r["map_percent"] for r in metrics["results"]]}, indent=2))


if __name__ == "__main__":
    main()
