"""Screen OpenPOCUS previews for image issues and possible duplicate matches."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import chain, combinations
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def inspect_image(path):
    pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        return None, "", ["unreadable"], {}
    height, width = pixels.shape
    flags = [] if (height, width) == (512, 512) else ["unexpected_dimensions"]
    foreground = pixels > 12
    fraction = np.count_nonzero(foreground) / pixels.size
    metrics = {"width": width, "height": height, "foreground_fraction": round(fraction, 5)}
    digest = sha256(f"{width}x{height}:".encode() + pixels.tobytes()).hexdigest()
    if not fraction:
        return None, digest, flags + ["no_foreground"], metrics
    if fraction < 0.03:
        flags.append("sparse_foreground")
    y, x = np.where(foreground)
    scan = pixels[y.min():y.max() + 1, x.min():x.max() + 1]
    low, high = np.percentile(pixels[foreground], (5, 95))
    metrics["foreground_contrast"] = round(float(high - low), 2)
    if high - low < 12:
        flags.append("low_foreground_contrast")
    if min(scan.shape) < 2 or scan.min() == scan.max():
        return None, digest, flags + ["uniform_foreground"], metrics
    small = cv2.resize(scan, (9, 8), interpolation=cv2.INTER_AREA)
    perceptual = int.from_bytes(np.packbits(small[:, :-1] > small[:, 1:]).tobytes(), "big")
    return perceptual, digest, flags, metrics


def match_pairs(previews, baseline, distance):
    cross_source = ((left, right) for left in previews for right in baseline)
    cross_group = ((left, right) for left, right in combinations(previews, 2)
                   if left["group_id"] != right["group_id"])
    for left, right in chain(cross_source, cross_group):
        hamming = (left["perceptual"] ^ right["perceptual"]).bit_count()
        exact = left["digest"] == right["digest"]
        if exact or hamming <= distance:
            yield {
                "status": "exact_match" if exact else "possible_match",
                "comparison": "baseline" if right["is_baseline"] else "openpocus_cross_group",
                "hash_distance": hamming, "preview_group_id": left["group_id"],
                "preview_clip_id": left["clip_id"], "preview_path": left["path"],
                "other_dataset": right["dataset"], "other_group_id": right["group_id"],
                "other_class": right["class"], "other_path": right["path"],
                "review_decision": "", "review_notes": "",
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, help="New output directory for the QC results.")
    parser.add_argument("--distance", type=int, default=8, choices=range(65),
                        metavar="0..64", help="Maximum perceptual hash distance (default 8).")
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    staging = repo / "data/intermediate/openpocus"
    out = (args.out or staging / "qc").resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}. Choose a new --out to preserve decisions.")

    candidates = [r for r in rows(staging / "frame_audit.csv")
                  if r["status"] == "candidate" and r["normalized_path"]]
    if not candidates:
        parser.error("No candidate previews found in frame_audit.csv.")

    previews = []
    baseline = []
    quality = []
    baseline_skipped = []
    for is_baseline, records in (
        (False, candidates),
        (True, rows(repo / "data/clean/manifests/normalization_manifest.csv")),
    ):
        for row in records:
            path = repo / row["normalized_path"]
            perceptual, digest, flags, metrics = inspect_image(path)
            if is_baseline and perceptual is None:
                baseline_skipped.append({"path": path.as_posix(), "flags": "|".join(flags)})
            if not is_baseline:
                quality.append({
                    "group_id": row["group_id"], "clip_id": row["clip_id"],
                    "path": path.as_posix(), **metrics, "flags": "|".join(flags),
                    "review_decision": "", "review_notes": "",
                })
            if perceptual is not None:
                record = {**row, "path": path.as_posix(), "perceptual": perceptual,
                          "digest": digest, "is_baseline": is_baseline}
                (baseline if is_baseline else previews).append(record)
    if not baseline or not previews:
        parser.error("At least one readable preview and baseline image are required.")

    pairs = sorted(match_pairs(previews, baseline, args.distance),
                   key=lambda row: (row["status"] != "exact_match", row["hash_distance"],
                                    row["preview_path"], row["other_path"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="openpocus_qc_", dir=out.parent))
    write_csv(work / "preview_quality.csv", quality,
              ("group_id", "clip_id", "path", "width", "height", "foreground_fraction",
               "foreground_contrast", "flags", "review_decision", "review_notes"))
    write_csv(work / "possible_duplicates.csv", pairs,
              ("status", "comparison", "hash_distance", "preview_group_id", "preview_clip_id",
               "preview_path", "other_dataset", "other_group_id", "other_class", "other_path",
               "review_decision", "review_notes"))
    write_csv(work / "baseline_unchecked.csv", baseline_skipped, ("path", "flags"))
    work.rename(out)
    print(f"Checked {len(quality):,} previews; {sum(bool(r['flags']) for r in quality):,} flagged.")
    print(f"Compared {len(previews):,} usable previews with {len(baseline):,} baseline images "
          f"and across OpenPOCUS groups; {len(baseline_skipped):,} baseline images unchecked.")
    print(f"Duplicate review pairs: {dict(Counter((r['comparison'], r['status']) for r in pairs))}")
    print(f"Reports: {out}")


if __name__ == "__main__":
    main()

