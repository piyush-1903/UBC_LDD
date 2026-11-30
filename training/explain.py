"""Check where the Grad-CAM explanation maps point, using the cross-validation models.

For every patient group, takes its default still (is_default=True) and explains
it with the fold model that never saw that patient. Records whether the map's
peak falls inside the ultrasound scan area (not on the black padding or the
background around the fan) and how much of the map lies inside it.

This is only a proxy for E4 ("90% of map peaks inside the lung"): telling lung
from chest wall needs expert annotation. It does catch models that look at
borders, padding or corners instead of the scan.

Usage (from the repository root):
    python training/explain.py --model efficientnet_b0

Writes runs/<model>/results/explanations.csv, explanation_check.json and
gradcam_examples.png.
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch

from config import CLASSES, GRAY_MEAN, GRAY_STD, RUNS_DIR
from data import load_cache
from model import load_checkpoint, predict_with_gradcam


def scan_mask(img: np.ndarray) -> np.ndarray:
    """The ultrasound field of view: the convex hull of the largest bright region.

    Scan sectors and rectangles are convex, so the hull also covers dark areas
    inside the scan (deep tissue, shadows) that a plain threshold would miss.
    """
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    mask = (blur > 12).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.ones_like(img, dtype=bool)
    largest = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(largest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(contours))
    filled = np.zeros_like(largest)
    cv2.fillConvexPoly(filled, hull, 1)
    return filled.astype(bool)


def overlay(img, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", "--run", dest="model", default="efficientnet_b0",
                    help="folder under runs/ to read (the model name unless train.py --out said otherwise)")
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    images, index = load_cache(args.size, folds_file=None)
    run_dir = RUNS_DIR / args.model
    out_dir = run_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    defaults = index[index["is_default"].astype(str) == "True"]

    rows, tiles = [], {}
    # Each fold model explains the patients it was tested on, read from that fold's
    # predictions.csv, so this works whichever fold table the run used.
    for fold_dir in sorted(run_dir.glob("fold[0-9]*")):
        ckpt_path, pred_path = fold_dir / "model.pt", fold_dir / "predictions.csv"
        if not (ckpt_path.exists() and pred_path.exists()):
            print(f"skip {fold_dir.name}: model.pt or predictions.csv missing")
            continue
        fold = int(fold_dir.name.removeprefix("fold"))
        held_out = set(pd.read_csv(pred_path, usecols=["group_id"])["group_id"])
        model, _ = load_checkpoint(ckpt_path)
        for _, r in defaults[defaults["group_id"].isin(held_out)].iterrows():
            img = np.array(images[r["row"]])
            x = torch.from_numpy(img).float().div(255).sub(GRAY_MEAN).div(GRAY_STD)[None, None]
            probs, cam = predict_with_gradcam(model, x)
            probs, cam = probs[0].numpy(), cam[0].numpy()
            mask = scan_mask(img)
            py, px = np.unravel_index(cam.argmax(), cam.shape)
            pred = int(probs.argmax())
            rows.append({"group_id": r["group_id"], "class": r["class"], "dataset": r["dataset"], "fold": fold,
                         "pred": CLASSES[pred], "p_pred": round(float(probs[pred]), 3),
                         "peak_in_scan": bool(mask[py, px]),
                         "map_share_in_scan": round(float((cam * mask).sum() / max(cam.sum(), 1e-8)), 3)})
            tiles[r["group_id"]] = overlay(img, cam)

    if not rows:
        raise SystemExit(f"No fold models found under {run_dir}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "explanations.csv", index=False)
    summary = {
        "images": len(df),
        "peak_in_scan_share": round(float(df["peak_in_scan"].mean()), 3),
        "mean_map_share_in_scan": round(float(df["map_share_in_scan"].mean()), 3),
        "peak_in_scan_by_class": df.groupby("class")["peak_in_scan"].mean().round(3).to_dict(),
        "note": "Proxy for E4: inside the scan area, not verified to be inside the lung.",
    }
    (out_dir / "explanation_check.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Example grid: per class, two correct and one wrong prediction where available.
    picked = []
    for c in CLASSES:
        d = df[df["class"] == c]
        right, wrong = d[d["pred"] == c], d[d["pred"] != c]
        picked += right.sample(min(2, len(right)), random_state=1).to_dict("records")
        picked += wrong.sample(min(1, len(wrong)), random_state=1).to_dict("records")
    cells = []
    for t in picked:
        tile = tiles[t["group_id"]].copy()
        colour = (0, 160, 0) if t["pred"] == t["class"] else (0, 0, 220)
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, 34), (0, 0, 0), -1)
        cv2.putText(tile, f"true {t['class']} | pred {t['pred']} {t['p_pred']:.0%}", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1, cv2.LINE_AA)
        cv2.putText(tile, f"{t['group_id'][:22]} ({t['dataset']})", (4, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(tile)
    cols = 3
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    grid = np.concatenate([np.concatenate(cells[i:i + cols], axis=1) for i in range(0, len(cells), cols)], axis=0)
    cv2.imwrite(str(out_dir / "gradcam_examples.png"), grid)
    print(f"Wrote {out_dir / 'gradcam_examples.png'}")


if __name__ == "__main__":
    main()
