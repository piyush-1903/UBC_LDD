"""Datasets, augmentation and sampling for training on the cached stills."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import Dataset, Sampler

from config import CACHE_DIR, CLASSES, FOLDS_FILE, GRAY_MEAN, GRAY_STD


def load_cache(size: int = 224, folds_file=FOLDS_FILE):
    """Return (images, index). images is a read-only memory map (N, size, size) uint8;
    index has one row per image with group_id, class, dataset, label and (unless
    folds_file is None) the fold from folds_file."""
    img_path = CACHE_DIR / f"images_{size}.npy"
    idx_path = CACHE_DIR / f"index_{size}.csv"
    if not img_path.exists():
        raise FileNotFoundError(f"{img_path} is missing. Run: python training/prepare_cache.py --size {size}")
    images = np.load(img_path, mmap_mode="r")
    index = pd.read_csv(idx_path)
    if folds_file is not None:
        folds_file = Path(folds_file)
        if not folds_file.exists():
            raise FileNotFoundError(f"{folds_file} is missing. Run: python training/make_splits.py")
        folds = pd.read_csv(folds_file)[["group_id", "fold"]]
        index = index.merge(folds, on="group_id", how="left", validate="many_to_one")
        if index["fold"].isna().any():
            missing = index.loc[index["fold"].isna(), "group_id"].unique()[:5]
            raise ValueError(f"Groups missing from {folds_file.name} (re-run make_splits.py): {missing}")
        index["fold"] = index["fold"].astype(int)
    index["label"] = index["class"].map({c: i for i, c in enumerate(CLASSES)})
    if len(index) != len(images):
        raise ValueError("Cache index and image array have different lengths; rebuild the cache")
    return images, index


def build_transform(train: bool):
    """Augmentation for training; plain normalization for evaluation.

    Kept mild on purpose: small rotations, shifts and zoom (probe angle and depth
    vary), left-right flips (probe orientation varies), and brightness/contrast
    changes (gain settings vary). No vertical flips: depth runs top to bottom.
    """
    ops = []
    if train:
        ops += [T.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.9, 1.1)),
                T.RandomHorizontalFlip()]
    ops.append(T.ToDtype(torch.float32, scale=True))
    if train:
        ops.append(T.ColorJitter(brightness=0.25, contrast=0.25))
    ops.append(T.Normalize([GRAY_MEAN], [GRAY_STD]))
    return T.Compose(ops)


class CachedFrames(Dataset):
    """Images from the cache, selected by manifest row number."""

    def __init__(self, images, rows, labels, train: bool):
        self.images = images
        self.rows = np.asarray(rows)
        self.labels = np.asarray(labels)
        self.transform = build_transform(train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = int(self.rows[i])
        x = torch.from_numpy(np.array(self.images[row])).unsqueeze(0)  # (1, H, W) uint8
        return self.transform(x), int(self.labels[i]), row


class GroupBalancedSampler(Sampler):
    """Draw the same number of images per class each epoch, one patient group at a time.

    Each draw picks a class's patient group uniformly at random, then one of that
    group's stills uniformly at random. So every class gets equal weight, and a group
    with 2,000 video frames counts the same as a group with one still. Without this,
    a handful of long videos would dominate training.
    """

    def __init__(self, group_ids, labels, per_class: int, seed: int):
        group_ids = np.asarray(group_ids)
        labels = np.asarray(labels)
        self.positions = {g: np.flatnonzero(group_ids == g) for g in np.unique(group_ids)}
        self.groups_by_class = {}
        for g, pos in self.positions.items():
            self.groups_by_class.setdefault(int(labels[pos[0]]), []).append(g)
        self.per_class = per_class
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.per_class * len(self.groups_by_class)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        picks = []
        for _, groups in sorted(self.groups_by_class.items()):
            for gi in rng.integers(len(groups), size=self.per_class):
                pos = self.positions[groups[gi]]
                picks.append(int(pos[rng.integers(len(pos))]))
        rng.shuffle(picks)
        return iter(picks)
