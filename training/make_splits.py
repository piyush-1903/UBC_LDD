"""Assign every patient group to one of K cross-validation folds.

All stills from a group_id land in the same fold, so no patient is ever in
both training and test data. Folds are stratified on class and source
dataset together, so each fold gets a similar mix of healthy, pneumonia and
COVID-19 groups from Born POCUS, COVIDx-US and Katumba.

Writes data/splits/group_folds.csv with one row per group.

Usage (from the repository root):
    python training/make_splits.py           # 5 folds
    python training/make_splits.py --folds 3
    python training/make_splits.py --seed 2 --out data/splits/group_folds_s2.csv   # another random split
"""
from pathlib import Path
import argparse
import warnings

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import FOLDS_FILE, MANIFEST, SEED


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(FOLDS_FILE), help="where to write the fold table")
    args = ap.parse_args()
    out = Path(args.out)

    m = pd.read_csv(MANIFEST, low_memory=False)
    groups = (m.groupby("group_id")
                .agg(**{"class": ("class", "first"), "dataset": ("dataset", "first"),
                        "n_classes": ("class", "nunique"), "n_stills": ("group_id", "size")})
                .reset_index())
    mixed = groups[groups.n_classes > 1]
    if len(mixed):
        raise ValueError(f"Groups with more than one label: {mixed.group_id.tolist()}")
    groups = groups.drop(columns="n_classes")

    strata = groups["class"] + "|" + groups["dataset"]
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    groups["fold"] = -1
    with warnings.catch_warnings():
        # Some class/dataset pairs have fewer groups than folds (e.g. 1 COVIDx-US healthy group).
        warnings.simplefilter("ignore", UserWarning)
        for fold, (_, test_idx) in enumerate(skf.split(groups, strata)):
            groups.loc[test_idx, "fold"] = fold

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")                 # write, then rename: readers never see half a file
    groups.sort_values(["fold", "class", "group_id"]).to_csv(tmp, index=False)
    tmp.replace(out)

    print(f"Wrote {out}\n")
    print("Patient groups per fold:")
    print(pd.crosstab(groups.fold, groups["class"], margins=True).to_string())
    print("\nStills per fold:")
    print(groups.pivot_table(index="fold", columns="class", values="n_stills",
                             aggfunc="sum", margins=True).to_string())


if __name__ == "__main__":
    main()
