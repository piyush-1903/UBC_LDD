"""Shared settings for the training pipeline.

Every script in this folder imports from here, so paths, class order and
DHF 1 targets are defined in one place.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

MANIFEST = REPO_ROOT / "data" / "clean" / "manifests" / "normalization_manifest.csv"
CACHE_DIR = REPO_ROOT / "data" / "cache"            # resized copies for fast training (not committed)
FOLDS_FILE = REPO_ROOT / "data" / "splits" / "group_folds.csv"
WEIGHTS_DIR = REPO_ROOT / "pretrained"              # ImageNet weights (not committed)
RUNS_DIR = REPO_ROOT / "runs"                       # checkpoints and predictions (not committed)

# Class order used by every model output. Do not reorder after training.
CLASSES = ("healthy", "pneumonia", "covid")
DISEASE_CLASSES = ("pneumonia", "covid")

SEED = 457

# The stills are 1-channel. ImageNet weights are adapted to 1 channel by summing
# the RGB filters, so the input is normalized with the RGB-averaged ImageNet stats.
GRAY_MEAN = 0.449
GRAY_STD = 0.226

# ImageNet-pretrained weights for the DHF 3 candidate models. These are the
# timm release files on GitHub (the Hugging Face copies are the same weights).
# The 8 characters after the last "-" are the start of the file's SHA-256.
_RELEASES = "https://github.com/rwightman/pytorch-image-models/releases/download"
PRETRAINED = {
    "efficientnet_b0": f"{_RELEASES}/v0.1-weights/efficientnet_b0_ra-3dd342df.pth",
    "mobilenetv2_100": f"{_RELEASES}/v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth",
    "mobilenetv3_large_100": f"{_RELEASES}/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth",
    "resnet50": f"{_RELEASES}/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth",
}

# DHF 1 requirements that this pipeline measures.
SPEC = {
    "R03_min_sensitivity": 0.85,   # per disease class
    "R05_min_specificity": 0.80,   # per disease class
    "R04_min_macro_f1": 0.80,
    "N3_max_f1_drop": 0.15,        # internal vs. external data
    "R11_max_p95_seconds": 5.0,    # per image, on the CPU
    "R12_max_weights_mb": 250.0,
    "R12_max_ram_gb": 4.0,
}


def available_cpus() -> int:
    """CPU cores this process may use. On a cluster this is the job's share
    (e.g. --cpus-per-task in Slurm), not every core on the node."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # Windows and macOS
        return os.cpu_count() or 1
