"""Load config.yaml, the only source of paths, thresholds, model files and settings."""
import os
from pathlib import Path

import yaml


def load(path="config.yaml"):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["server"]["host"] = os.environ.get("LLAMA_HOST", cfg["server"]["host"])
    return cfg
