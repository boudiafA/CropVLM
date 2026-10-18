"""Run CropVLM model2 on one image or a folder; export raw top-300 detections."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cropvlm.detection.config import DEFAULT_CONFIG, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--classes", type=Path, help="Override the ordered vocabulary with a JSON list")
    parser.add_argument("--limit", type=int, help="Run a smoke test on the first N images")
    args = parser.parse_args()
    config = load_config(args.config, classes=args.classes)
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    source = args.images.resolve()
    paths = ([source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.is_file() and p.suffix.lower() in extensions))
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        paths = paths[:args.limit]
    if not paths or len({p.stem for p in paths}) != len(paths):
        parser.error("Expected a nonempty image selection with unique filename stems")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    import torch
    from cropvlm.detection.pipeline import Model2Detector

    start = time.perf_counter()
    print("Loading CropVLM, R-CNN, Grounding DINO and SAM", flush=True)
    detector = Model2Detector(config)
    torch.cuda.synchronize()
    startup = time.perf_counter() - start
    print(f"Ready in {startup:.2f}s; {len(paths)} images", flush=True)
    predictions, timings = [], []
    torch.cuda.reset_peak_memory_stats()
    with (output / "progress.jsonl").open("w") as progress:
        for index, path in enumerate(paths, 1):
            torch.cuda.synchronize()
            image_start = time.perf_counter()
            detections = detector.predict(path)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - image_start
            row = {"image_id": path.stem, "seconds": elapsed, "detections": len(detections)}
            timings.append(row)
            predictions.extend(detections)
            progress.write(json.dumps({**row, "predictions": detections}) + "\n")
            progress.flush()
            print(f"[{index}/{len(paths)}] {path.name}: {elapsed:.3f}s, {len(detections)} detections", flush=True)
    run = {"method": "CropVLM archived model2, cleaned implementation",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(), "config": config,
           "vocabulary": config["classes"], "gdino_prompts": detector.captions,
           "startup_seconds": startup, "inference_seconds": sum(t["seconds"] for t in timings),
           "process_seconds": time.perf_counter() - start, "images": timings,
           "known_crop_fallbacks": detector.known_crop_fallbacks,
           "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
           "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
           "gpu": torch.cuda.get_device_name(),
           "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted((ROOT / "cropvlm/detection").rglob("*"))
                             if p.is_file() and p.suffix in {".py", ".json"}},
           "versions": {p: importlib.metadata.version(p) for p in ["torch", "torchvision", "detectron2",
                        "openai-clip", "groundingdino-py", "segment-anything", "numpy", "scikit-learn"]}}
    (output / "predictions.json").write_text(json.dumps(predictions) + "\n")
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"Saved {len(paths)} images; inference total {run['inference_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
