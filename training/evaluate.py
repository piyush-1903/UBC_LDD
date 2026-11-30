"""Score cross-validation predictions against the DHF 1 classification targets.

Reads runs/<model>/fold*/predictions.csv (one held-out fold each), so every
patient group is scored by a model that never saw it. Reports three views:

  per_image          every still counts once (long videos dominate)
  per_image_balanced every still counts, but each patient group's stills share
                     a total weight of 1, so every patient counts equally
  per_patient        average the class probabilities over a group's stills and
                     score one prediction per patient group

95% confidence intervals come from resampling patient groups (1,000 bootstrap
samples), since stills from the same patient are not independent.

If runs/<model>/external_<dataset>/predictions.csv exists (train.py
--holdout-dataset), it is scored as the external test for N3.

Usage (from the repository root):
    python training/evaluate.py --model efficientnet_b0
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import CLASSES, DISEASE_CLASSES, RUNS_DIR, SEED, SPEC

PROB_COLS = [f"p_{c}" for c in CLASSES]
LEVELS = ("per_image", "per_image_balanced", "per_patient")
LEVEL_NAMES = {
    "per_image": "Per image (every still counts once)",
    "per_image_balanced": "Per image, each patient weighted equally",
    "per_patient": "Per patient (probabilities averaged over a patient's stills)",
}


def group_confusions(pred: pd.DataFrame, level: str, n=len(CLASSES)):
    """One confusion matrix per patient group; summing them gives the overall matrix."""
    out = {}
    for g, d in pred.groupby("group_id", sort=True):
        cm = np.zeros((n, n))
        if level == "per_patient":
            cm[d["label"].iloc[0], d[PROB_COLS].to_numpy().mean(0).argmax()] = 1
        else:
            w = 1.0 if level == "per_image" else 1.0 / len(d)
            np.add.at(cm, (d["label"].to_numpy(), d["pred"].to_numpy()), w)
        out[g] = cm
    return out


def metrics_from_cm(cm, classes=CLASSES):
    """Sensitivity, specificity, precision and F1 per class, plus macro-F1.

    Classes with no true examples in cm are left out of the macro average.
    """
    total = cm.sum()
    res, f1s = {}, []
    for i, c in enumerate(CLASSES):
        if c not in classes:
            continue
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        has_pos = (tp + fn) > 0
        res[c] = {
            "sensitivity": tp / (tp + fn) if has_pos else float("nan"),
            "specificity": tn / (tn + fp) if (tn + fp) > 0 else float("nan"),
            "precision": tp / (tp + fp) if (tp + fp) > 0 else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if has_pos else float("nan"),
        }
        if has_pos:
            f1s.append(res[c]["f1"])
    res["macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    res["accuracy"] = float(np.trace(cm) / total) if total else float("nan")
    return res


def bootstrap(confusions: dict, labels: dict, reps=1000, seed=SEED):
    """95% CI for every metric by resampling patient groups within each class."""
    groups = np.array(sorted(confusions))
    stack = np.stack([confusions[g] for g in groups])
    by_class = [np.flatnonzero([labels[g] == i for g in groups]) for i in range(len(CLASSES))]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class if len(ix)])
        samples.append(flatten(metrics_from_cm(stack[idx].sum(0))))
    df = pd.DataFrame(samples)
    return {k: [float(df[k].quantile(0.025)), float(df[k].quantile(0.975))] for k in df}


def flatten(m: dict, prefix=""):
    flat = {}
    for k, v in m.items():
        if isinstance(v, dict):
            flat.update(flatten(v, f"{prefix}{k}."))
        else:
            flat[f"{prefix}{k}"] = float(v)
    return flat


def aucs(pred: pd.DataFrame, level: str, classes=CLASSES):
    """One-vs-rest area under the ROC curve per class: how well the scores rank
    that class above the others, independent of any decision threshold."""
    if level == "per_patient":
        d = pred.groupby("group_id").agg(label=("label", "first"), **{c: (c, "mean") for c in PROB_COLS})
        w = None
    else:
        d = pred
        w = None if level == "per_image" else 1.0 / pred.groupby("group_id")["label"].transform("size")
    out = {}
    for i, c in enumerate(CLASSES):
        y = (d["label"] == i).to_numpy()
        if c in classes and 0 < y.sum() < len(y):
            out[f"{c}.auc"] = float(roc_auc_score(y, d[f"p_{c}"], sample_weight=w))
    return out


WEIGHT_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def reweight(pred: pd.DataFrame, w) -> pd.DataFrame:
    """Multiply the class probabilities by w, renormalize, and re-pick the class.
    A weight above 1 makes the model call that class more readily."""
    out = pred.copy()
    p = out[PROB_COLS].to_numpy() * np.asarray(w)[None, :]
    p /= p.sum(1, keepdims=True)
    out[PROB_COLS] = p
    out["pred"] = p.argmax(1)
    return out


def tune_weights(pred: pd.DataFrame):
    """Class weights (healthy fixed at 1) that maximize balanced accuracy, i.e. the
    mean sensitivity over the three classes with every patient weighted equally."""
    probs = pred[PROB_COLS].to_numpy()
    y = pred["label"].to_numpy()
    w_row = 1.0 / pred.groupby("group_id")["label"].transform("size").to_numpy()
    best, best_w = -1.0, (1.0, 1.0, 1.0)
    for wp in WEIGHT_GRID:
        for wc in WEIGHT_GRID:
            w = (1.0, wp, wc)
            yhat = (probs * np.asarray(w)).argmax(1)
            sens = [w_row[(y == i) & (yhat == i)].sum() / w_row[y == i].sum() for i in range(len(CLASSES))]
            score_ = float(np.mean(sens)) - 1e-6 * (abs(np.log(wp)) + abs(np.log(wc)))  # ties -> closest to 1
            if score_ > best:
                best, best_w = score_, w
    return best_w


def cross_fitted(pred: pd.DataFrame):
    """For each fold, tune class weights on the OTHER folds' predictions and apply them
    to this fold. No fold's labels are used to choose its own weights."""
    parts, chosen = [], {}
    for k, d in pred.groupby("fold"):
        w = tune_weights(pred[pred["fold"] != k])
        chosen[int(k)] = list(w)
        parts.append(reweight(d, w))
    return pd.concat(parts, ignore_index=True), chosen


def spec_checks(flat: dict):
    checks = []
    for c in DISEASE_CLASSES:
        v = flat[f"{c}.sensitivity"]
        checks.append(("R03", f"{c} sensitivity", v, SPEC["R03_min_sensitivity"], v >= SPEC["R03_min_sensitivity"]))
    for c in DISEASE_CLASSES:
        v = flat[f"{c}.specificity"]
        checks.append(("R05", f"{c} specificity", v, SPEC["R05_min_specificity"], v >= SPEC["R05_min_specificity"]))
    v = flat["macro_f1"]
    checks.append(("R04", "macro-F1", v, SPEC["R04_min_macro_f1"], v >= SPEC["R04_min_macro_f1"]))
    return checks


def plot_confusion(cm, title, path, fmt):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    norm = cm / cm.sum(1, keepdims=True).clip(min=1e-12)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:{fmt}}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score(pred: pd.DataFrame, classes=CLASSES, with_ci=True):
    labels = pred.groupby("group_id")["label"].first().to_dict()
    out = {}
    for level in LEVELS:
        conf = group_confusions(pred, level)
        cm = sum(conf.values())
        flat = flatten(metrics_from_cm(cm, classes))
        flat.update(aucs(pred, level, classes))
        entry = {"metrics": flat, "confusion": cm.round(3).tolist()}
        if with_ci:
            entry["ci95"] = bootstrap(conf, labels)
        out[level] = entry
    return out


def fmt_ci(entry, key):
    v = entry["metrics"][key]
    if "ci95" not in entry:
        return f"{v:.2f}"
    lo, hi = entry["ci95"][key]
    return f"{v:.2f} ({lo:.2f}–{hi:.2f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", "--run", dest="model", default="efficientnet_b0",
                    help="folder under runs/ to read (the model name unless train.py --out said otherwise)")
    args = ap.parse_args()

    run_dir = RUNS_DIR / args.model
    files = sorted(run_dir.glob("fold[0-9]*/predictions.csv"))
    if not files:
        raise SystemExit(f"No fold predictions under {run_dir}. Run train.py --fold 0..4 first.")
    pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out_dir = run_dir / "results"
    out_dir.mkdir(exist_ok=True)

    report = {"model": args.model, "folds": [f.parent.name for f in files],
              "stills": int(len(pred)), "patient_groups": int(pred["group_id"].nunique()),
              "groups_per_class": pred.groupby("class")["group_id"].nunique().reindex(CLASSES).astype(int).to_dict(),
              "cross_validation": score(pred)}

    # Disease-favouring operating point, chosen without looking at each fold's own labels.
    tuned, chosen = cross_fitted(pred)
    final_w = tune_weights(pred)
    report["tuned_weights"] = {
        "per_fold": chosen, "all_folds": list(final_w),
        "note": "Probabilities multiplied by these class weights (healthy, pneumonia, covid), "
                "chosen to maximize balanced accuracy on the other folds.",
    }
    report["cross_validation_tuned"] = score(tuned)
    (out_dir / "decision_weights.json").write_text(json.dumps(
        {"classes": list(CLASSES), "weights": list(final_w),
         "note": "Tuned on all cross-validation predictions. Use with infer.py --class-weights."}, indent=2))

    # Breakdown by source dataset (per patient and balanced per image).
    by_ds = {}
    for ds, d in pred.groupby("dataset"):
        present = tuple(c for c in CLASSES if c in set(d["class"]))
        by_ds[ds] = {"groups": int(d["group_id"].nunique()), "classes": present,
                     **{lvl: score(d, present, with_ci=False)[lvl]["metrics"]
                        for lvl in ("per_image_balanced", "per_patient")}}
    report["by_dataset"] = by_ds

    # External test (N3), if a held-out-dataset run exists.
    external = {}
    for f in sorted(run_dir.glob("external_*/predictions.csv")):
        d = pd.read_csv(f)
        present = tuple(c for c in CLASSES if c in set(d["class"]))
        ext = score(d, present)
        # Same classes as the external set, from the other datasets' cross-validation results.
        same = pred[(pred["dataset"] != d["dataset"].iloc[0]) & pred["class"].isin(present)]
        internal = score(same, present, with_ci=False)
        external[f.parent.name] = {
            "dataset": d["dataset"].iloc[0], "groups": int(d["group_id"].nunique()), "classes": present,
            "external": ext,
            "internal_same_classes": {lvl: internal[lvl]["metrics"] for lvl in LEVELS},
        }
    report["external"] = external

    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))

    cv = report["cross_validation"]
    for level, fmt in (("per_image_balanced", ".1f"), ("per_patient", ".0f")):
        plot_confusion(np.array(cv[level]["confusion"]),
                       f"{args.model}: {LEVEL_NAMES[level].split(' (')[0].lower()}",
                       out_dir / f"confusion_{level}.png", fmt)

    # Markdown summary for the DHF / slides.
    lines = [f"# {args.model}: {len(files)}-fold patient-group cross-validation", "",
             f"{report['patient_groups']} patient groups "
             f"({', '.join(f'{v} {k}' for k, v in report['groups_per_class'].items())}), "
             f"{report['stills']:,} stills. Values are estimates with 95% confidence intervals "
             "from resampling patient groups.", "",
             "## DHF 1 targets", "",
             "| Req. | Measure | Target | Per image (patients weighted equally) | Per patient |",
             "|---|---|---|---|---|"]
    img_checks = spec_checks(cv["per_image_balanced"]["metrics"])
    pat_checks = spec_checks(cv["per_patient"]["metrics"])
    keys = [f"{c}.sensitivity" for c in DISEASE_CLASSES] + [f"{c}.specificity" for c in DISEASE_CLASSES] + ["macro_f1"]
    for (req, name, _, target, ok_i), (_, _, _, _, ok_p), key in zip(img_checks, pat_checks, keys):
        lines.append(f"| {req} | {name} | ≥ {target:.2f} | {fmt_ci(cv['per_image_balanced'], key)} "
                     f"{'pass' if ok_i else 'FAIL'} | {fmt_ci(cv['per_patient'], key)} {'pass' if ok_p else 'FAIL'} |")
    tv = report["cross_validation_tuned"]
    lines += ["", "### With class weights tuned on the other folds", "",
              "Multiplying the probabilities by class weights trades specificity for sensitivity. "
              "Each fold uses weights chosen on the other four folds, so no fold's own labels pick its threshold. "
              f"Weights (healthy, pneumonia, covid) per fold: "
              + "; ".join(f"fold {k}: {tuple(round(x, 2) for x in w)}" for k, w in chosen.items()) + ".", "",
              "| Req. | Measure | Target | Per image (patients weighted equally) | Per patient |",
              "|---|---|---|---|---|"]
    for (req, name, _, target, ok_i), (_, _, _, _, ok_p), key in zip(
            spec_checks(tv["per_image_balanced"]["metrics"]), spec_checks(tv["per_patient"]["metrics"]), keys):
        lines.append(f"| {req} | {name} | ≥ {target:.2f} | {fmt_ci(tv['per_image_balanced'], key)} "
                     f"{'pass' if ok_i else 'FAIL'} | {fmt_ci(tv['per_patient'], key)} {'pass' if ok_p else 'FAIL'} |")
    lines += ["", "## Every class", "",
              "| Level | Class | Sensitivity | Specificity | Precision | F1 | AUC |", "|---|---|---|---|---|---|---|"]
    for level in LEVELS:
        for c in CLASSES:
            m = cv[level]["metrics"]
            lines.append(f"| {LEVEL_NAMES[level]} | {c} | {m[c + '.sensitivity']:.2f} | "
                         f"{m[c + '.specificity']:.2f} | {m[c + '.precision']:.2f} | {m[c + '.f1']:.2f} | "
                         f"{m.get(c + '.auc', float('nan')):.2f} |")
        lines.append(f"| {LEVEL_NAMES[level]} | macro-F1 / accuracy | | | | "
                     f"{cv[level]['metrics']['macro_f1']:.2f} / {cv[level]['metrics']['accuracy']:.2f} | |")
    lines += ["", "## By source dataset (per patient)", "",
              "| Dataset | Groups | Classes | Accuracy | Macro-F1 (classes present) | Sensitivity by class |",
              "|---|---|---|---|---|---|"]
    for ds, e in by_ds.items():
        m = e["per_patient"]
        sens = ", ".join(f"{c} {m[c + '.sensitivity']:.2f}" for c in e["classes"])
        lines.append(f"| {ds} | {e['groups']} | {', '.join(e['classes'])} | {m['accuracy']:.2f} | "
                     f"{m['macro_f1']:.2f} | {sens} |")
    for name, e in external.items():
        ext_f1 = e["external"]["per_image_balanced"]["metrics"]["macro_f1"]
        int_f1 = e["internal_same_classes"]["per_image_balanced"]["macro_f1"]
        drop = int_f1 - ext_f1
        ok = drop <= SPEC["N3_max_f1_drop"]
        lines += ["", f"## External test: {e['dataset']} held out entirely ({name})", "",
                  f"Trained without any {e['dataset']} groups, tested on its {e['groups']} groups "
                  f"({', '.join(e['classes'])}). Macro-F1 over those classes, per image with patients weighted equally:", "",
                  f"- Internal (cross-validation, other datasets): {int_f1:.2f}",
                  f"- External ({e['dataset']}): {fmt_ci(e['external']['per_image_balanced'], 'macro_f1')}",
                  f"- Drop: {drop:.2f} (N3 target ≤ {SPEC['N3_max_f1_drop']:.2f}: {'pass' if ok else 'FAIL'})", "",
                  "| Class | External sensitivity (per patient) | External sensitivity (per image, balanced) |",
                  "|---|---|---|"]
        for c in e["classes"]:
            lines.append(f"| {c} | {e['external']['per_patient']['metrics'][c + '.sensitivity']:.2f} | "
                         f"{e['external']['per_image_balanced']['metrics'][c + '.sensitivity']:.2f} |")
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
