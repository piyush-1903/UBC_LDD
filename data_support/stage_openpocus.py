"""Audit OpenPOCUS and stage one normalized preview per verified patient/zone.

Run with --repo-root pointing to UBC_LDD and --out to a new staging folder.
The complete candidate ledger records every indexed COVID-positive frame.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
import sys
from tempfile import mkdtemp
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np

SIZE = 512


SOURCE_URL = "https://academictorrents.com/details/63ad0470f43e022cc73407be9c760449d947cb97"
FRAME_NAME = re.compile(
    r"(?:image_\d+_)?(?:(?P<patient>(?:pt|ed)?\d+(?:\.\d+)?[a-c]?)_)?"
    r"z(?P<zone>\d+)_frame_(?P<frame>\d+)\.jpg", re.IGNORECASE
)
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def patient_key(value):
    value = value.strip().lower().replace(" ", "").removeprefix("pt")
    match = re.fullmatch(r"(ed)?(\d+(?:\.\d+)?)([a-c])?", value)
    if not match:
        raise ValueError(f"Unrecognized OpenPOCUS patient ID: {value}")
    prefix, number, suffix = match.groups()
    number = Decimal(number).quantize(Decimal("0.01")).normalize()
    return f"{prefix or ''}{number:f}{suffix or ''}"


def workbook_status(path):
    def all_text(element):
        return "".join(t.text or "" for t in element.findall(".//s:t", NS))

    def read_sheet(archive, name, shared):
        entries = {}
        sheet = ET.fromstring(archive.read(name))
        for row in sheet.findall(".//s:sheetData/s:row", NS):
            values = {}
            for cell in row:
                column = re.match(r"[A-Z]+", cell.attrib["r"])[0]
                value = cell.findtext("s:v", default="", namespaces=NS)
                if cell.get("t") == "s":
                    value = shared[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = all_text(cell)
                values[column] = value.strip()
            if values.get("C") not in {"0", "1"} or not values.get("A"):
                continue
            if not re.fullmatch(r"(?:ED)?\d+(?:\.\d+)?(?:\s*[A-C])?", values["A"], re.I):
                continue
            key = patient_key(values["A"])
            if key in entries:
                raise ValueError(f"Duplicate workbook ID: {key}")
            entries[key] = values
        return entries

    with ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = [all_text(x) for x in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        primary = read_sheet(archive, "xl/worksheets/sheet1.xml", shared)
        if "xl/worksheets/sheet2.xml" in archive.namelist():
            secondary = read_sheet(archive, "xl/worksheets/sheet2.xml", shared)
            columns = "CDEFGHIJKLMNOPQ"
            if primary.keys() != secondary.keys() or any(
                row.get(c, "") != secondary[key].get(c, "")
                for key, row in primary.items() for c in columns
            ):
                raise ValueError("Workbook sheets disagree on cohort metadata.")
    if not primary:
        raise ValueError("No OpenPOCUS workbook cases with binary COVID status.")
    return primary


def media_batches(folder):
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                yield path, (
                    (member.filename, lambda member=member: archive.read(member))
                    for member in archive.infolist()
                    if not member.is_dir() and member.filename.lower().endswith(".jpg")
                )
        elif path.suffix.lower() == ".jpg":
            yield path, [(None, path.read_bytes)]


def pixel_key(pixels):
    return sha256(pixels.tobytes()).digest()


def baseline_hashes(repo):
    hashes = {}
    with (repo / "data/clean/manifests/normalization_manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            path = row["normalized_path"]
            pixels = cv2.imread(str(repo / path), cv2.IMREAD_GRAYSCALE)
            if pixels is None or pixels.shape != (SIZE, SIZE):
                raise ValueError(f"Cannot compare baseline image: {path}")
            hashes.setdefault(pixel_key(pixels), path)
    return hashes


FIELDS = (
    "group_id", "class", "dataset", "group_scope", "source_patient_id",
    "workbook_ai_id", "clip_id", "zone", "zone_finding_code", "frame_index",
    "source_path", "archive_member", "source_url", "original_label", "status",
    "original_width", "original_height", "sha256_normalized_pixels", "duplicate_of",
    "normalized_path", "normalization_qc", "is_default",
)


def stage(repo, raw, work, final, cases, baseline, fit_to_canvas):
    counts = Counter()
    previews = set()
    preview_groups = set()
    seen = {}
    hash_owners = {}
    zone_counts = Counter()
    folders = {}
    for folder in sorted(raw.iterdir()):
        if folder.is_dir():
            key = patient_key(folder.name)
            if key in folders:
                raise ValueError(f"Multiple directories for {key}")
            folders[key] = folder

    with (work / "frame_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        for key, clinical in cases.items():
            if clinical["C"] != "1" or key not in folders:
                continue
            folder = folders[key]
            # Treat lettered acquisitions as possible repeat scans for split purposes.
            family = re.sub(r"(?<=\d)[a-c]$", "", key)
            group = f"openpocus_{family}"
            for path, members in media_batches(folder):
                source = path.relative_to(repo).as_posix()
                for member, read in members:
                    class_row = {
                        "group_id": group, "class": "covid", "dataset": "openpocus",
                        "group_scope": "provisional_patient", "source_patient_id": key,
                        "workbook_ai_id": clinical["A"], "source_path": source,
                        "archive_member": member or "", "source_url": SOURCE_URL,
                        "original_label": "COVID +=1", "is_default": False,
                    }
                    match = FRAME_NAME.fullmatch(Path(member or path.name).name)
                    if not match or not match["patient"]:
                        status = "hold_missing_filename_patient"
                    elif patient_key(match["patient"]) != key:
                        status = "hold_patient_mismatch"
                    else:
                        zone, frame = int(match["zone"]), int(match["frame"])
                        zone_code = clinical.get(chr(ord("E") + zone - 1), "") if 1 <= zone <= 12 else ""
                        clip = f"openpocus_{key}_z{zone:02d}"
                        class_row.update(zone=zone, frame_index=frame, clip_id=clip,
                                         zone_finding_code=zone_code)
                        zone_counts[key, zone] += 1
                        if zone_code not in {"0", "1", "2", "3", "4"}:
                            status = "hold_unverified_zone"
                        else:
                            locator = f"{source}::{member}" if member else source
                            pixels = cv2.imdecode(np.frombuffer(read(), np.uint8), cv2.IMREAD_GRAYSCALE)
                            if pixels is None:
                                status = "hold_decode_failure"
                            else:
                                height, width = pixels.shape
                                pixels = fit_to_canvas(pixels, SIZE)
                                digest = pixel_key(pixels)
                                identity = (key, zone, frame)
                                class_row.update(original_width=width, original_height=height,
                                                 sha256_normalized_pixels=digest.hex())
                                previous = seen.setdefault(identity, (digest, locator))
                                if previous[1] != locator:
                                    status = ("duplicate_source_frame" if previous[0] == digest
                                              else "hold_conflicting_source_frame")
                                    class_row["duplicate_of"] = previous[1]
                                elif digest in baseline:
                                    status = "duplicate_baseline"
                                    class_row["duplicate_of"] = baseline[digest]
                                elif digest in hash_owners:
                                    owner_group, owner_path = hash_owners[digest]
                                    status = ("duplicate_within_group" if owner_group == group
                                              else "hold_cross_group_exact_match")
                                    class_row["duplicate_of"] = owner_path
                                else:
                                    hash_owners[digest] = (group, locator)
                                    status = "candidate"
                                    class_row["normalization_qc"] = "needs_frame_review"
                                    if clip not in previews:
                                        filename = f"{clip}_{frame:06d}.png"
                                        if not cv2.imwrite(str(work / "previews" / filename), pixels):
                                            raise OSError(f"Cannot write {filename}")
                                        class_row["normalized_path"] = (final / "previews" / filename).as_posix()
                                        class_row["is_default"] = group not in preview_groups
                                        previews.add(clip)
                                        preview_groups.add(group)
                    class_row["status"] = status
                    writer.writerow(class_row)
                    counts[status] += 1
    with (work / "zone_reconciliation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("workbook_ai_id", "folder_present", "zone", "workbook_zone_code",
                         "filename_verified_frames"))
        for key, clinical in cases.items():
            if clinical["C"] == "1":
                for zone, column in enumerate("EFGHIJKLMNOP", 1):
                    writer.writerow((clinical["A"], key in folders, zone, clinical.get(column, ""),
                                     zone_counts[key, zone]))
    return counts, len(previews), len(preview_groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, help="New output directory for this staging run.")
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    sys.path.insert(0, str(repo / "data_support"))
    from normalize_stills import fit_to_canvas

    raw = repo / "data/raw/openPOCUS"
    final = (args.out or repo / "data/intermediate/openpocus").resolve()
    if final.exists():
        parser.error(f"Output directory already exists: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="openpocus_work_", dir=final.parent))
    (work / "previews").mkdir()
    cases = workbook_status(raw / "Database for Github copy.xlsx")
    print(f"Workbook status counts: {Counter(row['C'] for row in cases.values())}", flush=True)
    baseline = baseline_hashes(repo)
    print(f"Indexed {len(baseline):,} distinct baseline pixel hashes.", flush=True)
    counts, previews, groups = stage(repo, raw, work, final, cases, baseline, fit_to_canvas)
    work.rename(final)
    print(f"Frame status counts: {dict(counts)}")
    print(f"{previews} previews from {groups} provisional groups in {final}")


if __name__ == "__main__":
    main()

