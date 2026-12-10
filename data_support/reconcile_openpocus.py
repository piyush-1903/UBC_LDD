"""Apply reviewed OpenPOCUS group links and create a pre-merge candidate queue."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import mkdtemp


# Secondary ID, canonical split group, zones with sampled sequence overlap.
# A hold preserves both recordings for later frame-by-frame comparison.
LINKS = {
    "openpocus_81": ("openpocus_67", {1, 2, 3, 4, 7, 8, 9, 10}),
    "openpocus_177": ("openpocus_169", {1, 4, 7}),
    "openpocus_147": ("openpocus_163", {1, 2, 4, 6, 7, 8, 9, 10}),
}


def path_key(repo, value):
    return (repo / value).resolve().as_posix().casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, help="New output directory for the revised staging CSVs.")
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    staging = repo / "data/intermediate/openpocus"
    out = (args.out or staging / "reconciled").resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}. Choose a new --out.")

    with (staging / "qc/preview_quality.csv").open(encoding="utf-8-sig", newline="") as handle:
        quality_flags = {
            path_key(repo, row["path"]): row["flags"]
            for row in csv.DictReader(handle) if row["flags"]
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="openpocus_reconcile_", dir=out.parent))
    counts = Counter()
    before_groups = set()
    candidate_groups = set()
    seen_overlap_zones = set()

    with (
        (staging / "frame_audit.csv").open(encoding="utf-8-sig", newline="") as source,
        (work / "reconciled_frame_audit.csv").open("w", encoding="utf-8", newline="") as audit,
        (work / "candidate_queue.csv").open("w", encoding="utf-8", newline="") as queue,
    ):
        reader = csv.DictReader(source)
        fields = (reader.fieldnames or []) + [
            "source_group_id", "source_status", "reconciliation_note", "preview_quality_flags"
        ]
        audit_writer, queue_writer = (csv.DictWriter(handle, fieldnames=fields)
                                      for handle in (audit, queue))
        for writer in (audit_writer, queue_writer):
            writer.writeheader()

        default_groups = set()
        for row in reader:
            source_group = row["group_id"]
            source_status = row["status"]
            group, overlap_zones = LINKS.get(source_group, (source_group, set()))
            row.update(group_id=group, source_group_id=source_group, source_status=source_status,
                       reconciliation_note="", preview_quality_flags="", is_default="False")
            if source_status == "candidate":
                before_groups.add(source_group)
                if int(row["zone"]) in overlap_zones:
                    seen_overlap_zones.add((source_group, int(row["zone"])))
                    row.update(status="hold_sequence_overlap",
                               reconciliation_note="Secondary recording in a matched scan zone")
                elif row["normalized_path"]:
                    flag = quality_flags.get(path_key(repo, row["normalized_path"]))
                    if flag:
                        row.update(status="hold_preview_quality", preview_quality_flags=flag,
                                   reconciliation_note="Flag applies to this preview frame only")

            counts[row["status"]] += 1
            if row["status"] == "candidate":
                candidate_groups.add(group)
                if group not in default_groups:
                    row["is_default"] = "True"
                    default_groups.add(group)
                queue_writer.writerow(row)
            audit_writer.writerow(row)

    expected_links = {(secondary, zone) for secondary, (_, zones) in LINKS.items() for zone in zones}
    expected_groups = {group for pair in LINKS.items() for group in (pair[0], pair[1][0])}
    if missing := expected_groups - before_groups:
        raise ValueError(f"Expected groups missing from the source candidates: {sorted(missing)}")
    if missing := expected_links - seen_overlap_zones:
        raise ValueError(f"Expected overlap zones missing from source candidates: {sorted(missing)}")

    work.rename(out)
    print(f"Candidate groups: {len(before_groups)} before linkage, {len(candidate_groups)} after.")
    print(f"Frame statuses: {dict(sorted(counts.items()))}")
    print(f"Reconciled staging files: {out}")


if __name__ == "__main__":
    main()

