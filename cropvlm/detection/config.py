"""Portable model paths and the ordered detection vocabulary."""

import json
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/detection/model2.json"


def load_config(path=DEFAULT_CONFIG, classes=None, check_paths=True):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if classes is not None:
        config["classes"] = json.loads(Path(classes).read_text())
    names = config["classes"]
    if (not isinstance(names, list) or not names or
            any(not isinstance(n, str) or not n.strip() or "/" in n for n in names)):
        raise ValueError("classes must be a nonempty ordered JSON list of names without '/' aliases")
    normalized = [n.strip().lower().replace("_", " ") for n in names]
    if len(set(normalized)) != len(names):
        raise ValueError("Class names must be unique after Grounding DINO normalization")
    config["classes"] = [n.strip() for n in names]
    for name in ("cropvlm", "rcnn", "gdino", "sam"):
        checkpoint = Path(config["checkpoints"][name]).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        config["checkpoints"][name] = str(checkpoint.resolve())
        if check_paths and not checkpoint.is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint: {checkpoint}")
    batch_size = config.get("sam_batch_size", 16)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("sam_batch_size must be a positive integer")
    config["sam_batch_size"] = batch_size
    return config
