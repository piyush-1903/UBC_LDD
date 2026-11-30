"""Classify lung ultrasound images on the CPU and save a Grad-CAM explanation for each.

This is the end-to-end prototype from the function structure diagram:
receive image -> validate file -> standardize -> class scores -> highlight
evidence (Grad-CAM) -> display and save result.

Usage (from the repository root):
    python training/infer.py --weights runs/efficientnet_b0/all/model.pt path/to/scan.png
    python training/infer.py --weights ... data/clean/images/born_0001_00001.png --out predictions/
    python training/infer.py --weights ... --benchmark 200      # R11/R12 timing and memory check

For each image it writes <name>_result.png (scan, heatmap, class scores) and
adds a row to results.csv in the output folder.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from config import CLASSES, REPO_ROOT, SPEC
from model import load_checkpoint, predict_with_gradcam

CANVAS = 512          # the harmonized standard from data_support (512 x 512, padded)
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class InvalidImage(ValueError):
    pass


def validate_and_load(path: Path) -> np.ndarray:
    """FSD function 2: reject files the system cannot use, with a clear reason."""
    if not path.is_file():
        raise InvalidImage("file not found")
    if path.suffix.lower() not in IMAGE_TYPES:
        raise InvalidImage(f"unsupported file type {path.suffix or '(none)'}; use PNG, JPEG, BMP or TIFF")
    data = np.fromfile(str(path), dtype=np.uint8)          # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise InvalidImage("not a readable image")
    if min(img.shape) < 64:
        raise InvalidImage(f"image too small ({img.shape[1]} x {img.shape[0]} px; need at least 64 px)")
    if img.std() < 2:
        raise InvalidImage("image is blank")
    return img


def standardize(img: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """FSD function 3: same standard as the training data. Fit the image inside a
    512 x 512 black canvas without changing its aspect ratio, then shrink to the
    model's input size. (Source-specific crops and overlay masks are not applied.)"""
    h, w = img.shape
    scale = CANVAS / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    canvas = np.zeros((CANVAS, CANVAS), np.uint8)
    y0, x0 = (CANVAS - nh) // 2, (CANVAS - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    small = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return canvas, small


def to_tensor(small: np.ndarray, mean: float, std: float) -> torch.Tensor:
    x = torch.from_numpy(small).float().div_(255).sub_(mean).div_(std)
    return x[None, None]


def render(canvas: np.ndarray, cam: np.ndarray, probs: np.ndarray, title: str) -> np.ndarray:
    """FSD function 7: the scan, the heatmap over it, and the class scores."""
    cam_big = cv2.resize(cam, (CANVAS, CANVAS), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((cam_big * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(base, 0.6, heat, 0.4, 0)
    panel = np.full((CANVAS, 300, 3), 255, np.uint8)
    cv2.putText(panel, title[:28], (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    top = int(probs.argmax())
    for i, c in enumerate(CLASSES):
        y = 90 + i * 70
        colour = (40, 40, 200) if i == top else (90, 90, 90)
        cv2.putText(panel, f"{c}: {probs[i]:.0%}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
        cv2.rectangle(panel, (12, y + 12), (12 + int(270 * probs[i]), y + 30), colour, -1)
    cv2.putText(panel, "Heatmap: regions that raised", (12, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(panel, f"the '{CLASSES[top]}' score (Grad-CAM)", (12, 362), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(panel, "Research prototype. Not for", (12, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 160), 1, cv2.LINE_AA)
    cv2.putText(panel, "clinical decisions.", (12, 492), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 160), 1, cv2.LINE_AA)
    return np.concatenate([base, overlay, panel], axis=1)


def peak_memory_mb() -> float:
    if platform.system() == "Windows":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 2**20 if platform.system() == "Darwin" else kb / 1024


def run(model, ckpt, path: Path, out_dir: Path | None, class_weights=None):
    """One image through the whole pipeline. Returns a result row."""
    t0 = time.perf_counter()
    img = validate_and_load(path)
    canvas, small = standardize(img, ckpt["img_size"])
    x = to_tensor(small, ckpt["gray_mean"], ckpt["gray_std"])
    target = None
    if class_weights is not None:
        with torch.no_grad():
            p = model(x).softmax(1)[0].numpy() * class_weights
        target = int(p.argmax())                       # explain the class the weights pick
    probs, cam = predict_with_gradcam(model, x, target=target)
    probs, cam = probs[0].numpy(), cam[0].numpy()
    if class_weights is not None:
        probs = probs * class_weights
        probs = probs / probs.sum()
    if out_dir is not None:
        out = render(canvas, cam, probs, path.name)
        cv2.imencode(".png", out)[1].tofile(str(out_dir / f"{path.stem}_result.png"))
    seconds = time.perf_counter() - t0
    return {"file": str(path), "prediction": CLASSES[int(probs.argmax())],
            **{f"p_{c}": round(float(p), 4) for c, p in zip(CLASSES, probs)}, "seconds": round(seconds, 4)}


def collect(inputs):
    files = []
    for item in inputs:
        p = Path(item)
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_TYPES) if p.is_dir() else [p]
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="image files or folders")
    ap.add_argument("--weights", required=True, help="model.pt saved by train.py")
    ap.add_argument("--out", default="predictions", help="output folder")
    ap.add_argument("--class-weights", default=None,
                    help="decision_weights.json from evaluate.py: multiply the class probabilities by "
                         "these weights before picking a class (favours the disease classes)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--benchmark", type=int, default=0,
                    help="time N images from the clean dataset one at a time (R11/R12 check)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    t_load = time.perf_counter()
    model, ckpt = load_checkpoint(args.weights)
    class_weights = None
    if args.class_weights:
        cfg = json.loads(Path(args.class_weights).read_text())
        if tuple(cfg["classes"]) != tuple(CLASSES):
            sys.exit(f"Class order in {args.class_weights} does not match {CLASSES}")
        class_weights = np.asarray(cfg["weights"], dtype=np.float32)
    load_seconds = time.perf_counter() - t_load
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.benchmark:
        manifest = pd.read_csv(REPO_ROOT / "data/clean/manifests/normalization_manifest.csv", low_memory=False)
        sample = manifest.sample(n=min(args.benchmark, len(manifest)), random_state=0)
        files = [REPO_ROOT / p for p in sample["normalized_path"]]
        run(model, ckpt, files[0], None, class_weights)       # warm-up, not timed
        times = [run(model, ckpt, f, out_dir if i < 5 else None, class_weights)["seconds"]
                 for i, f in enumerate(files)]
        weights_mb = os.path.getsize(args.weights) / 2**20
        ram_gb = peak_memory_mb() / 1024
        report = {
            "images": len(times), "threads": torch.get_num_threads(), "cpu": platform.processor() or platform.machine(),
            "model_load_seconds": round(load_seconds, 2),
            "seconds_per_image": {"median": round(float(np.median(times)), 4),
                                  "p95": round(float(np.percentile(times, 95)), 4),
                                  "max": round(float(np.max(times)), 4)},
            "weights_mb": round(weights_mb, 1), "peak_ram_gb": round(ram_gb, 2),
            "R11_pass": float(np.percentile(times, 95)) <= SPEC["R11_max_p95_seconds"],
            "R12_pass": weights_mb <= SPEC["R12_max_weights_mb"] and ram_gb <= SPEC["R12_max_ram_gb"],
            "includes": "read file, validate, standardize, predict, Grad-CAM; first 5 also save the result image",
        }
        (out_dir / "benchmark.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return

    files = collect(args.inputs)
    if not files:
        sys.exit("No images given. Pass image files or folders, or use --benchmark N.")
    rows = []
    for f in files:
        try:
            row = run(model, ckpt, f, out_dir, class_weights)
            print(f"{f.name}: {row['prediction']}  "
                  + "  ".join(f"{c} {row['p_' + c]:.0%}" for c in CLASSES) + f"  ({row['seconds']:.2f} s)")
        except InvalidImage as e:
            row = {"file": str(f), "prediction": "", "error": str(e)}
            print(f"{f.name}: rejected ({e})")
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)
    print(f"Saved result images and results.csv to {out_dir}")


if __name__ == "__main__":
    main()
