"""Resize every still in the manifest once and store them in a single .npy file.

Decoding 21,673 PNGs at 512 x 512 on every epoch is the slowest part of CPU
training. This script does it once and writes:

    data/cache/images_<size>.npy   uint8 array, shape (N, size, size), manifest row order
    data/cache/index_<size>.csv    the manifest columns the trainer needs, one row per image

Usage (from the repository root):
    python training/prepare_cache.py            # 224 x 224, the default model input
    python training/prepare_cache.py --size 256
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from config import CACHE_DIR, CLASSES, MANIFEST, REPO_ROOT, available_cpus

INDEX_COLUMNS = [
    "group_id", "class", "dataset", "probe", "origin", "frame_index",
    "is_default", "normalized_path",
]


def load_resized(path, size):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read {path}")
    if img.shape != (size, size):
        # INTER_AREA is the right filter for shrinking; it avoids aliasing speckle.
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=224, help="output side length in pixels")
    args = ap.parse_args()

    m = pd.read_csv(MANIFEST, low_memory=False)
    unknown = set(m["class"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Manifest has classes outside {CLASSES}: {unknown}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / f"images_{args.size}.npy"
    index_path = CACHE_DIR / f"index_{args.size}.csv"

    images = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8,
                                       shape=(len(m), args.size, args.size))
    paths = [REPO_ROOT / p for p in m["normalized_path"]]
    t0 = time.time()
    # OpenCV releases the GIL while decoding, so threads use every core.
    with ThreadPoolExecutor(max_workers=available_cpus()) as pool:
        for i, img in enumerate(pool.map(lambda p: load_resized(p, args.size), paths)):
            images[i] = img
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1:>6}/{len(m)} images  ({time.time() - t0:.0f} s)")
    images.flush()
    del images

    index = m[INDEX_COLUMNS].copy()
    index["probe"] = index["probe"].str.lower()
    index["row"] = np.arange(len(m))
    index.to_csv(index_path, index=False)
    print(f"Wrote {out_path} and {index_path} ({len(m)} images, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
