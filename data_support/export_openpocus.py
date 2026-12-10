"""Export a validated OpenPOCUS expansion and combined UBC LDD manifest."""
import argparse
from collections import Counter
import csv
import filecmp
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, mkdtemp
from zipfile import ZipFile

import cv2
import numpy as np


PROVENANCE = (
    "archive_member", "workbook_ai_id", "source_group_id", "zone",
    "zone_finding_code", "sha256_normalized_pixels",
)


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or ()), list(reader)


def read_pixels(source, member, archive):
    data = archive.read(member) if archive else source.read_bytes()
    pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f"Cannot decode {source} {member}")
    return pixels


def dataset_path(path, repo):
    return path.relative_to(repo).as_posix() if path.is_relative_to(repo) else path.as_posix()


MANIFEST = "normalization_manifest.csv"


def publish_export(repo, export):
    clean = repo / "data/clean"
    active = clean / "manifests" / MANIFEST
    active_bytes = active.read_bytes()
    old_fields, old = load_csv(active)
    fields, combined = load_csv(export / "manifests" / MANIFEST)
    if not set(old_fields).issubset(fields):
        raise ValueError("Combined manifest drops active manifest columns.")

    baseline = [row for row in combined if row["dataset"] != "openpocus"]
    new = [row for row in combined if row["dataset"] == "openpocus"]
    old_baseline = [row for row in old if row["dataset"] != "openpocus"]
    if not new or baseline != [{key: row.get(key, "") for key in fields} for row in old_baseline]:
        raise ValueError("Export baseline does not match the active baseline rows.")
    for row in baseline:
        if not (repo / row["normalized_path"]).is_file():
            raise FileNotFoundError(row["normalized_path"])

    files = {}
    target_dir = clean / "images/openpocus"
    for row in new:
        source = (repo / row["normalized_path"]).resolve()
        if source.parent != export / "images" or source.suffix != ".png" or not source.is_file():
            raise ValueError(f"Invalid exported PNG path: {source}")
        if source.name in files:
            raise ValueError(f"Repeated exported image: {source.name}")
        files[source.name] = source
        row["normalized_path"] = (target_dir / source.name).relative_to(repo).as_posix()
    groups = {row["group_id"] for row in new}
    defaults = Counter(row["group_id"] for row in new if row["is_default"] == "True")
    if defaults != Counter(dict.fromkeys(groups, 1)) or groups & {r["group_id"] for r in baseline}:
        raise ValueError("Invalid OpenPOCUS split groups or defaults.")
    if any(row["class"] != "covid" for row in new):
        raise ValueError("Unexpected class in OpenPOCUS export.")
    if old == combined:
        if any(not (repo / row["normalized_path"]).is_file() for row in combined):
            raise ValueError("An active OpenPOCUS image is missing.")
        print(f"Training manifest already matches: {active}")
        return
    if any(row["dataset"] == "openpocus" for row in old):
        raise ValueError("The active manifest already contains a different OpenPOCUS release.")
    if len({row["normalized_path"] for row in combined}) != len(combined):
        raise ValueError("Combined manifest contains duplicate image paths.")

    print(f"Validated {len(files):,} OpenPOCUS files, {len(groups)} groups, "
          f"and {len(combined):,} combined manifest rows.", flush=True)

    # Stage the directory before installing it. An interrupted run can safely retry.
    if not target_dir.exists():
        pending = target_dir.with_name(".openpocus_promotion")
        pending.mkdir(exist_ok=True)
        if any(path.name not in files for path in pending.iterdir()):
            raise ValueError(f"Unexpected files in staging directory: {pending}")
        for name, source in files.items():
            destination = pending / name
            if not destination.is_file() or not filecmp.cmp(source, destination, shallow=False):
                shutil.copyfile(source, destination)
        pending.rename(target_dir)
    else:
        if {path.name for path in target_dir.iterdir()} != files.keys():
            raise ValueError(f"Existing OpenPOCUS image directory differs: {target_dir}")
        for name, source in files.items():
            if not filecmp.cmp(source, target_dir / name, shallow=False):
                raise ValueError(f"Existing OpenPOCUS image differs: {name}")

    if any(not (repo / row["normalized_path"]).is_file() for row in combined):
        raise ValueError("Combined manifest has a missing installed image.")
    if active.read_bytes() != active_bytes:
        raise ValueError("Active manifest changed during promotion. Rerun against the new state.")
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=active.parent,
                            prefix=".manifest_", suffix=".tmp", delete=False) as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(combined)
        replacement = Path(stream.name)
    replacement.replace(active)
    print(f"Training manifest updated: {active}")
    print("Regenerate group folds and the image cache before training.")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, help="Directory for a new or previously validated combined export.")
    parser.add_argument("--publish", action="store_true",
                        help="Install images and update the active data/clean manifest.")
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    out = (args.out or repo / "data/intermediate/openpocus/combined_export").resolve()
    if out.is_relative_to(repo / "data/clean"):
        parser.error("Choose an output outside data/clean.")
    if out.exists():
        if not args.publish:
            parser.error(f"Output already exists: {out}")
        publish_export(repo, out)
        return

    sys.path.insert(0, str(repo / "data_support"))
    from normalize_stills import SIZE, fit_to_canvas
    from stage_openpocus import FRAME_NAME, patient_key, workbook_status

    raw = repo / "data/raw/openPOCUS"
    cases = workbook_status(raw / "Database for Github copy.xlsx")
    staging = repo / "data/intermediate/openpocus/reconciled"
    _, candidates = load_csv(staging / "candidate_queue.csv")
    fields, baseline = load_csv(repo / "data/clean/manifests/normalization_manifest.csv")
    if not baseline or not candidates:
        raise ValueError("Both the existing manifest and the candidate queue must contain rows.")
    fields += [name for name in PROVENANCE if name not in fields]

    existing_paths = set()
    baseline_groups = set()
    classes = Counter()
    for row in baseline:
        if row["dataset"] == "openpocus":
            raise ValueError("The baseline already contains OpenPOCUS.")
        path = (repo / row["normalized_path"]).resolve()
        if not path.is_file() or path in existing_paths:
            raise ValueError(f"Missing or repeated baseline image: {path}")
        existing_paths.add(path)
        baseline_groups.add(row["group_id"])
        classes[row["class"]] += 1

    groups = Counter(row["group_id"] for row in candidates)
    defaults = Counter(row["group_id"] for row in candidates if row["is_default"] == "True")
    if groups.keys() & baseline_groups or defaults != Counter(dict.fromkeys(groups, 1)):
        raise ValueError("OpenPOCUS group IDs collide with baseline or group defaults are invalid.")

    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="openpocus_export_", dir=out.parent))
    (work / "images").mkdir()
    (work / "manifests").mkdir()
    manifest = work / "manifests/normalization_manifest.csv"
    stills = Counter()
    clip_seen = set()
    verified_hashes = set()
    sample = None
    print(f"Validated {len(baseline):,} baseline paths and {len(groups)} new split groups.", flush=True)

    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(baseline)
        for source_name, batch in groupby(candidates, key=lambda row: row["source_path"]):
            source = (repo / source_name).resolve()
            if not source.is_relative_to(raw.resolve()):
                raise ValueError(f"Source is outside the OpenPOCUS directory: {source}")
            archive = ZipFile(source) if source.suffix.lower() == ".zip" else None
            try:
                for row in batch:
                    member = row["archive_member"]
                    group = row["group_id"]
                    if bool(member) != bool(archive) or not re.fullmatch(r"openpocus_[a-z0-9.]+", group):
                        raise ValueError(f"Invalid export row for {source} {member}")
                    patient = patient_key(row["source_patient_id"])
                    case = cases[patient]
                    match = FRAME_NAME.fullmatch(Path(member or source.name).name)
                    zone = int(row["zone"])
                    if (row["class"] != "covid" or row["status"] != "candidate"
                            or row["dataset"] != "openpocus" or case["C"] != "1"
                            or row["workbook_ai_id"] != case["A"]
                            or not match or not match["patient"]
                            or patient_key(match["patient"]) != patient
                            or int(match["zone"]) != zone
                            or int(match["frame"]) != int(row["frame_index"])
                            or not 1 <= zone <= 12
                            or case.get(chr(ord("E") + zone - 1)) not in {"0", "1", "2", "3", "4"}
                            or case.get(chr(ord("E") + zone - 1)) != row["zone_finding_code"]):
                        raise ValueError(f"Case, source or label mismatch for {source} {member}")

                    pixels = fit_to_canvas(read_pixels(source, member, archive), SIZE)
                    digest = sha256(pixels.tobytes()).hexdigest()
                    if digest != row["sha256_normalized_pixels"] or digest in verified_hashes:
                        raise ValueError(f"Pixel hash mismatch or repeated frame: {source} {member}")
                    verified_hashes.add(digest)
                    stills[group] += 1
                    filename = f"{group}_{stills[group]:05d}.png"
                    target = work / "images" / filename
                    if not cv2.imwrite(str(target), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(f"Could not write {target}")
                    clip = row["clip_id"]
                    record = {name: row.get(name, "") for name in fields}
                    record.update(
                        still_number=stills[group], source_id=row["source_patient_id"],
                        origin="video_frame", image_path="",
                        additional_frame_from_same_clip=clip in clip_seen,
                        status="review", crop_x0=0, crop_y0=0,
                        crop_x1=row["original_width"], crop_y1=row["original_height"],
                        output_width=SIZE, output_height=SIZE,
                        normalized_path=dataset_path(out / "images" / filename, repo),
                        normalization_qc="needs_frame_review",
                        reuse_evidence="OpenPOCUS workbook COVID-positive case status",
                    )
                    writer.writerow(record)
                    classes["covid"] += 1
                    clip_seen.add(clip)
                    sample = (target, digest)
                    if len(verified_hashes) % 25000 == 0:
                        print(f"Exported {len(verified_hashes):,} OpenPOCUS PNGs.", flush=True)
            finally:
                if archive:
                    archive.close()

    if stills != groups or len(verified_hashes) != len(candidates):
        raise ValueError("The export did not reconcile with the candidate queue.")
    fields_check, combined = load_csv(manifest)
    if fields_check != fields or len(combined) != len(baseline) + len(candidates):
        raise ValueError("Combined manifest failed schema or row-count validation.")
    for row in combined[len(baseline):]:
        path = (repo / row["normalized_path"]).relative_to(out)
        if not (work / path).is_file():
            raise ValueError(f"Missing exported image: {path}")
    target, expected = sample
    decoded = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
    if decoded is None or sha256(decoded.tobytes()).hexdigest() != expected:
        raise ValueError("PNG round-trip validation failed.")

    work.rename(out)
    print(f"New COVID-positive frames: {len(candidates):,} across {len(groups):,} split groups.")
    print(f"Combined class totals: {dict(sorted(classes.items()))}")
    print(f"Combined manifest: {out / 'manifests/normalization_manifest.csv'}")
    if args.publish:
        publish_export(repo, out)


if __name__ == "__main__":
    main()

