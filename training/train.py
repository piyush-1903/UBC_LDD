"""Fine-tune an ImageNet CNN on the harmonized lung ultrasound stills (CPU or GPU).

Cross-validation: --fold k trains on every patient group outside fold k, then
predicts every still of the groups in fold k (never seen in training).
Running k = 0..4 gives one out-of-fold prediction for all 159 groups.

External test (N3): --holdout-dataset katumba trains on every group from the
other datasets and tests on all Katumba groups, a scanner and site the model
never saw.

Final model: --fold all trains on every group (no test set) for the demo and
inference script. Report the cross-validation numbers, not this model's.

Usage (from the repository root):
    python training/train.py --model efficientnet_b0 --fold 0
    python training/train.py --model efficientnet_b0 --holdout-dataset katumba
    python training/train.py --model efficientnet_b0 --fold all

Outputs go to runs/<model>/fold<k>/: model.pt, predictions.csv (held-out
stills, with class probabilities) and log.json.

Uses a GPU automatically when PyTorch can see one (e.g. on Sockeye, see
sockeye/README.md); pass --device cpu to force the CPU.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import CLASSES, FOLDS_FILE, GRAY_MEAN, GRAY_STD, RUNS_DIR, SEED, available_cpus
from data import CachedFrames, GroupBalancedSampler, load_cache
from model import build_model, freeze_early_layers


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="efficientnet_b0",
                    help="timm model name, e.g. efficientnet_b0, mobilenetv2_100, resnet50")
    ap.add_argument("--fold", default="0", help="held-out fold number, or 'all' for the final model")
    ap.add_argument("--folds-file", default=str(FOLDS_FILE),
                    help="which patient-fold table to use (make_splits.py --out); default data/splits/group_folds.csv")
    ap.add_argument("--holdout-dataset", default=None, choices=["born_pocus", "covidx_us", "katumba"],
                    help="external test: train on every other dataset, test on all of this one (ignores --fold)")
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--per-class", type=int, default=600,
                    help="images drawn per class per epoch (see GroupBalancedSampler)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--freeze", type=int, default=3,
                    help="freeze the stem and this many early stages (0 = train every layer)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto = the GPU if PyTorch can see one, otherwise the CPU")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = every core this job may use)")
    ap.add_argument("--workers", type=int, default=0, help="data loader worker processes")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-pretrained", action="store_true", help="train from random weights")
    ap.add_argument("--out", default=None, help="output folder (default runs/<model>/fold<k>)")
    return ap.parse_args()


def lr_at(step, total, warmup, base_lr):
    """Linear warm-up, then cosine decay to zero."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    rows, probs = [], []
    for x, _, row in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        probs.append(model(x).softmax(1).cpu())
        rows.append(row)
    return torch.cat(rows).numpy(), torch.cat(probs).numpy()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads or available_cpus())
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda, but PyTorch can't see a GPU (check nvidia-smi and your PyTorch build)")
        device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU ({torch.get_num_threads()} threads)"

    images, index = load_cache(args.img_size, args.folds_file)
    if args.holdout_dataset:
        held = index["dataset"] == args.holdout_dataset
        train_idx, test_idx = index[~held], index[held]
        fold_name = f"external_{args.holdout_dataset}"
    elif args.fold == "all":
        train_idx, test_idx = index, index.iloc[0:0]
        fold_name = "all"
    else:
        k = int(args.fold)
        if k not in set(index["fold"]):
            raise SystemExit(f"Fold {k} not in {sorted(index['fold'].unique())}")
        train_idx, test_idx = index[index["fold"] != k], index[index["fold"] == k]
        fold_name = f"fold{k}"
    out = RUNS_DIR / args.model / fold_name if args.out is None else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = CachedFrames(images, train_idx["row"], train_idx["label"], train=True)
    sampler = GroupBalancedSampler(train_idx["group_id"], train_idx["label"], args.per_class, args.seed)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                          num_workers=args.workers, drop_last=True, pin_memory=pin,
                          persistent_workers=args.workers > 0)

    n_groups = train_idx.groupby("class")["group_id"].nunique().reindex(CLASSES).tolist()
    print(f"{args.model} | {fold_name} | train: {len(train_idx)} stills, groups per class "
          f"{dict(zip(CLASSES, n_groups))} | held out: {len(test_idx)} stills, "
          f"{test_idx['group_id'].nunique()} groups | device: {device_name}")

    model = build_model(args.model, pretrained=not args.no_pretrained)
    frozen = freeze_early_layers(model, args.freeze)
    model = model.to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    steps_per_epoch = len(train_dl)
    if steps_per_epoch == 0:
        raise SystemExit(f"--per-class {args.per_class} x {len(sampler.groups_by_class)} classes is fewer "
                         f"images than one batch ({args.batch_size}); raise --per-class or lower --batch-size")
    total_steps = steps_per_epoch * args.epochs
    step, log = 0, []
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        for module in frozen:
            module.eval()
        sampler.set_epoch(epoch)
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for x, y, _ in train_dl:
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total_steps, steps_per_epoch, args.lr)
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        secs = time.time() - t0
        log.append({"epoch": epoch + 1, "loss": loss_sum / seen, "train_acc": correct / seen,
                    "seconds": round(secs, 1), "images_per_s": round(seen / secs, 1)})
        print(f"  epoch {epoch + 1:>2}/{args.epochs}  loss {loss_sum / seen:.3f}  "
              f"train acc {correct / seen:.3f}  {secs:.0f} s ({seen / secs:.0f} img/s)", flush=True)

    ckpt = {
        "model_name": args.model, "classes": CLASSES, "img_size": args.img_size,
        "gray_mean": GRAY_MEAN, "gray_std": GRAY_STD, "fold": fold_name,
        "train_groups": sorted(train_idx["group_id"].unique()), "args": vars(args),
        "state_dict": {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt, out / "model.pt")
    summary = {"model": args.model, "fold": fold_name, "device": device_name, "seed": args.seed,
               "folds_file": Path(args.folds_file).name, "epochs": log,
               "train_minutes": round((time.time() - t_start) / 60, 1)}

    if len(test_idx):
        test_ds = CachedFrames(images, test_idx["row"], test_idx["label"], train=False)
        test_dl = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=args.workers,
                             pin_memory=pin)
        t0 = time.time()
        rows, probs = predict(model, test_dl, device)
        pred = pd.DataFrame(probs, columns=[f"p_{c}" for c in CLASSES])
        pred.insert(0, "row", rows)
        pred = test_idx[["row", "group_id", "class", "dataset", "probe", "fold", "label"]].merge(pred, on="row")
        pred["pred"] = pred[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(1)
        pred.to_csv(out / "predictions.csv", index=False)

        frame_acc = (pred["pred"] == pred["label"]).mean()
        grp = pred.groupby("group_id").agg(label=("label", "first"),
                                           **{f"p_{c}": (f"p_{c}", "mean") for c in CLASSES})
        grp_acc = (grp[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(1) == grp["label"]).mean()
        recall = pred.groupby("class").apply(lambda d: (d["pred"] == d["label"]).mean(),
                                             include_groups=False).reindex(CLASSES)
        summary.update(heldout_stills=len(pred), heldout_groups=len(grp),
                       still_accuracy=round(frame_acc, 4), group_accuracy=round(grp_acc, 4),
                       predict_seconds=round(time.time() - t0, 1))
        print(f"  held-out: still accuracy {frame_acc:.3f} | patient-group accuracy {grp_acc:.3f} | "
              "recall " + ", ".join(f"{c} {r:.2f}" for c, r in recall.items()))

    (out / "log.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out / 'model.pt'}  ({summary['train_minutes']} min)")


if __name__ == "__main__":
    main()
