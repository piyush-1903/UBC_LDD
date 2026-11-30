"""Average repeated runs and compare models against the DHF 1.5 evaluation criteria.

For each run it reads what the other scripts wrote:
    runs/<run>/results/metrics.json           evaluate.py
    runs/<run>/results/explanation_check.json explain.py
    runs/<run>/benchmark/benchmark.json       infer.py --benchmark
    runs/<run>/fold0/log.json                 train.py (model name and seed)

Runs whose names differ only in a final _s<number> (the seed), like
efficientnet_b0_s1 and efficientnet_b0_s2, are grouped, and each group is
reported as mean ± standard deviation across its seeds.

Usage (from the repository root):
    python training/summarize_runs.py 'efficientnet_b0_s*' 'mobilenetv2_100_s*' 'resnet50_s*'
    python training/summarize_runs.py --name seeds_only 'efficientnet_b0_s*'

Writes runs/summary/<name>.md (tables for the DHF) and <name>.csv (every run, every metric).
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from config import RUNS_DIR, SPEC

LEVEL = "per_image_balanced"      # every still counts, each patient weighted equally


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def run_metrics(run: str) -> dict:
    d = RUNS_DIR / run
    m = read_json(d / "results" / "metrics.json")
    if m is None:
        raise SystemExit(f"{d}/results/metrics.json is missing. Run evaluate.py --run {run} first.")
    log = read_json(d / "fold0" / "log.json") or {}
    cv, pat = m["cross_validation"][LEVEL]["metrics"], m["cross_validation"]["per_patient"]["metrics"]
    row = {
        "run": run, "group": re.sub(r"_s\d+$", "", run), "model": log.get("model", "?"),
        "seed": log.get("seed"), "folds_file": log.get("folds_file"),
        "sens_pneumonia": cv["pneumonia.sensitivity"], "sens_covid": cv["covid.sensitivity"],
        "spec_pneumonia": cv["pneumonia.specificity"], "spec_covid": cv["covid.specificity"],
        "macro_f1": cv["macro_f1"], "accuracy": cv["accuracy"],
        "patient_sens_pneumonia": pat["pneumonia.sensitivity"], "patient_sens_covid": pat["covid.sensitivity"],
        "patient_macro_f1": pat["macro_f1"], "patient_accuracy": pat["accuracy"],
        "patient_auc_covid": pat.get("covid.auc", np.nan), "patient_auc_pneumonia": pat.get("pneumonia.auc", np.nan),
    }
    ext = m.get("external", {}).get("external_katumba")
    if ext:
        row["external_macro_f1"] = ext["external"][LEVEL]["metrics"]["macro_f1"]
        row["internal_macro_f1"] = ext["internal_same_classes"][LEVEL]["macro_f1"]
        row["n3_f1_drop"] = row["internal_macro_f1"] - row["external_macro_f1"]
    expl = read_json(d / "results" / "explanation_check.json")
    if expl:
        row["e4_peak_on_scan"] = expl["peak_in_scan_share"]
    bench = read_json(d / "benchmark" / "benchmark.json")
    if bench:
        row["e5_p95_seconds"] = bench["seconds_per_image"]["p95"]
        row["weights_mb"] = bench["weights_mb"]
        row["peak_ram_gb"] = bench["peak_ram_gb"]
    return row


# (column, label, target text, format)
CRITERIA = [
    ("sens_pneumonia", "E1 (weight 0.30) sensitivity, pneumonia", "R03 ≥ 0.85; full score 0.95", "{:.2f}"),
    ("sens_covid", "E1 (weight 0.30) sensitivity, COVID-19", "R03 ≥ 0.85; full score 0.95", "{:.2f}"),
    ("spec_pneumonia", "E2 (weight 0.15) specificity, pneumonia", "R05 ≥ 0.80; full score 0.90", "{:.2f}"),
    ("spec_covid", "E2 (weight 0.15) specificity, COVID-19", "R05 ≥ 0.80; full score 0.90", "{:.2f}"),
    ("n3_f1_drop", "E3 (weight 0.25) F1 drop on Katumba, never seen in training",
     f"N3 ≤ {SPEC['N3_max_f1_drop']:.2f}; full score 0.05", "{:.2f}"),
    ("e4_peak_on_scan", "E4 (weight 0.20) Grad-CAM peaks on the scan (proxy)", "full score: 90% inside the lung", "{:.0%}"),
    ("e5_p95_seconds", "E5 (weight 0.10) CPU seconds per image, 95th percentile",
     f"R11 ≤ {SPEC['R11_max_p95_seconds']:.0f} s; full score 1 s", "{:.2f}"),
    ("macro_f1", "R04 macro-F1", f"≥ {SPEC['R04_min_macro_f1']:.2f}", "{:.2f}"),
    ("weights_mb", "R12 model file size (MB)", f"≤ {SPEC['R12_max_weights_mb']:.0f} MB", "{:.0f}"),
    ("patient_auc_covid", "COVID-19 AUC, per patient (ranking quality)", "higher is better", "{:.2f}"),
]


def mean_sd(values: pd.Series, fmt: str) -> str:
    v = values.dropna()
    if v.empty:
        return "not run"
    if len(v) == 1:
        return fmt.format(v.iloc[0])
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folder names under runs/, wildcards allowed (quote them)")
    ap.add_argument("--name", default="comparison", help="output file name (without extension)")
    args = ap.parse_args()

    names = []
    for pattern in args.runs:
        found = sorted(p.name for p in RUNS_DIR.glob(pattern) if (p / "results" / "metrics.json").exists())
        if not found:
            print(f"warning: no finished runs match '{pattern}'")
        names += [n for n in found if n not in names]
    if not names:
        raise SystemExit("No finished runs to summarize.")
    df = pd.DataFrame([run_metrics(n) for n in names])

    out_dir = RUNS_DIR / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.name}.csv", index=False)

    groups = list(dict.fromkeys(df["group"]))
    seeds = {g: sorted(int(s) for s in df.loc[df["group"] == g, "seed"].dropna()) for g in groups}
    lines = [f"# {args.name}: {len(df)} runs", "",
             "Each run is a full 5-fold cross-validation by patient group with its own random split "
             "and training seed. Values are the mean ± standard deviation across seeds, per image with "
             "each patient weighted equally (E3 uses the same level). The spread shows how much a "
             "result moves from one run to the next.", "",
             "E4 is a proxy: the share of heatmap peaks that land on the ultrasound image, not on the "
             "padding. E5 was timed on a Sockeye CPU node limited to 2 threads, so compare models with "
             "it, and confirm the final model on the reference laptop with "
             "`python training/infer.py --benchmark 200`.", "",
             "## DHF 1.5 criteria", "",
             "| Criterion | Target | " + " | ".join(groups) + " |",
             "|---|---|" + "---|" * len(groups)]
    for col, label, target, fmt in CRITERIA:
        if col not in df:
            continue
        cells = [mean_sd(df.loc[df["group"] == g, col], fmt) for g in groups]
        lines.append(f"| {label} | {target} | " + " | ".join(cells) + " |")
    lines.append("| Runs (seeds) | | " + " | ".join(
        f"{len(seeds[g]) or len(df[df['group'] == g])} ({', '.join(map(str, seeds[g]))})" for g in groups) + " |")

    cols = [c for c in ["sens_pneumonia", "sens_covid", "spec_pneumonia", "spec_covid", "macro_f1",
                        "n3_f1_drop", "e4_peak_on_scan", "e5_p95_seconds"] if c in df]
    lines += ["", "## Every run", "",
              "| Run | Model | Seed | " + " | ".join(cols) + " |",
              "|---|---|---|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        vals = ["" if pd.isna(r[c]) else (f"{r[c]:.0%}" if c == "e4_peak_on_scan" else f"{r[c]:.2f}") for c in cols]
        seed = "" if pd.isna(r["seed"]) else int(r["seed"])
        lines.append(f"| {r['run']} | {r['model']} | {seed} | " + " | ".join(vals) + " |")

    text = "\n".join(lines) + "\n"
    (out_dir / f"{args.name}.md").write_text(text)
    print(text)
    print(f"Wrote {out_dir / (args.name + '.md')} and {args.name}.csv")


if __name__ == "__main__":
    main()
