# AI Based Lung Disease and Detection from Ultrasound Data

BMEG 457 Group 2 capstone project. We are building a lung ultrasound classifier for three classes: healthy, pneumonia, and COVID-19.

## Datasets and preprocessing

### General Dataset

We built a preprocessing pipeline that combines lung ultrasound recordings from multiple sources into a shared dataset for training and evaluation. For each source, we match metadata to the original images and videos, map labels to healthy, pneumonia, or COVID-19, and group recordings using the available patient or case identifiers. When adding a dataset, we check for overlap with existing recordings and review ambiguous labels before selecting stills.

The expanded export includes one candidate per eligible still image and every decodable frame from eligible videos and animated GIFs within the applicable scan range. We remove exact duplicates after normalization and designate one default still per patient group. We apply crops and overlay masks where needed, then export the stills as **512 × 512 grayscale PNGs** with aspect ratio preserved. A shared manifest records each still’s class, source, patient group, and preprocessing details.

| Class | Born POCUS images | COVIDx-US images | Katumba images | OpenPOCUS images | Total images | Provisional groups |
|---|---:|---:|---:|---:|---:|---:|
| Healthy | 10,789 | 241 | 362 | 0 | 11,392 | 82 |
| Pneumonia | 3,600 | 478 | 0 | 0 | 4,078 | 55 |
| COVID-19 | 5,644 | 516 | 43 | 135,612 | 141,815 | 126 |
| **Total** | **20,033** | **1,235** | **405** | **135,612** | **157,285** | **263** |

Born POCUS, COVIDx-US, Katumba, and OpenPOCUS contribute 109, 6, 44, and 104 provisional groups, respectively. COVID-19 represents 90.2% of images and 47.9% of groups. Count groups separately from images and split using `group_id`.

Sources: [Born POCUS](https://github.com/jannisborn/covid19_ultrasound), [COVIDx-US](https://github.com/nrc-cnrc/COVID-US), [Katumba v2](https://data.mendeley.com/datasets/hb3p34ytvx/2), and [OpenPOCUS](https://github.com/kumarandre/OpenPOCUS).

### Born POCUS Dataset Summaries

| Class | Matched recordings | Candidate recordings | Provisional patient groups | Normalized stills |
|---|---:|---:|---:|---:|
| Healthy | 69 | 68 | 41 | 10,789 |
| Pneumonia | 57 | 56 | 52 | 3,600 |
| COVID-19 | 40 | 40 | 16 | 5,644 |
| **Total** | **166** | **164** | **109** | **20,033** |


The original 275-still baseline used the following per-group selection counts.

| Class | Provisional patient groups | Share of groups | Groups with 1 still | Groups with 3 stills |
|---|---:|---:|---:|---:|
| Healthy | 41 | 37.6% | 10 | 31 |
| Pneumonia | 52 | 47.7% | 14 | 38 |
| COVID-19 | 16 | 14.7% | 2 | 14 |
| **Total** | **109** | **100.0%** | **26** | **83** |

The source metadata listed 171 entries as hosted. We matched 166 to files in the main image and video folders and excluded two matched recordings that shared a patient key but had conflicting labels. The expanded build retains eligible stills and decodable frames from these candidate recordings.

### COVIDx-US Dataset Summary

| Class | Source clips audited | Source clips included | Provisional patient groups | Normalized stills |
|---|---:|---:|---:|---:|
| Healthy | 28 | 1 | 1 | 241 |
| Pneumonia | 49 | 3 | 3 | 478 |
| COVID-19 | 72 | 3 | 2 | 516 |
| **Total** | **149** | **7** | **6** | **1,235** |

The original nine-still shortlist used the following per-group selection counts.

| Class | Provisional patient groups | Share of groups | Groups with 1 still | Groups with 2 stills | Groups with 3 stills |
|---|---:|---:|---:|---:|---:|
| Healthy | 1 | 16.7% | 1 | 0 | 0 |
| Pneumonia | 3 | 50.0% | 2 | 1 | 0 |
| COVID-19 | 2 | 33.3% | 0 | 2 | 0 |
| **Total** | **6** | **100.0%** | **3** | **3** | **0** |

We audited 149 COVIDx-US clips across the three target classes. The release includes **seven source clips from six provisional patient groups**. The two Kalafat clips belong to one patient group. The initial review selected nine of 21 draft stills. The expanded export decodes the approved clips and marks newly extracted frames `needs_frame_review`. Clip `174_core_covid` contributes the two previously approved frames, at zero-based indices 38 and 57. A verified continuous lung-only range may be supplied using `--lung-range-174 FIRST LAST`.

- **Included - 7 clips.** These represent three pneumonia groups, two COVID-19 groups, and one documented healthy control.
- **On hold - 89 clips.** The available evidence left questions about the clip-to-case link, patient identity, overlap with Born POCUS, or whether the source supported the target label.
- **Excluded or deferred - 53 clips.** This includes recordings already represented in Born POCUS, clips with unsuitable anatomy or labels, and candidates deferred from this release. Examples include the five Volpicelli clips already represented in Born POCUS and normal-side comparison views from patients with pneumothorax.
- **Outside audit scope - 94 entries.** COVIDx-US labels these `Other`. They are outside the 149 clips audited for the three target classes.

The audit totals count source clips. Patient-group totals are reported for the included clips, where the available case information supports grouping. 

Clips on hold need manual review and source attribution before an inclusion decision.  

### Katumba Dataset Summary

| Class | Initial candidate images | Candidate patient groups | Published patient groups | Normalized stills |
|---|---:|---:|---:|---:|
| Healthy | 362 | 40 | 40 | 362 |
| COVID-19 | 325 | 25 | 4 | 43 |
| **Total** | **687** | **65** | **44** | **405** |

The intake manifest indexed 1,062 source images. The initial candidate screen matched workbook conclusions to source folders. The expanded release maps `Healthy Lung` to `healthy`. For COVID-19, it retains four reviewed groups whose workbook symptom history explicitly reports a positive rapid diagnostic test. The `Probably Covid` conclusion records the source ultrasound assessment. Test-to-scan timing remains under review. The other 375 images were outside the selected categories or had a folder label that disagreed with the workbook. This includes 13 images in the source COVID folder that the workbook marked as probably not COVID.

During the initial audit, staging skipped 10 exact duplicates within patient groups and selected 190 stills. The overlap audit found three exact image pairs linking the same two Katumba COVID groups. We kept one copy of each still under a single provisional group. The visual review cleared the 44 remaining within-Katumba image pairs, and the audit found zero exact image matches with Born POCUS or COVIDx-US. The expanded build retains the previously established duplicate-group exclusion and exports all eligible unique images for the retained groups.

We pooled Katumba’s original train, validation, and test sets by patient group. The manifest retains the original split for provenance. Generate project splits using `group_id` so all stills from each group stay together.

### OpenPOCUS Dataset Summary

OpenPOCUS contributed 135,612 COVID-19 frames from 981 clips across 104 provisional groups. The median was 120 frames per clip, with a range of 17–874. The exporter retained every frame in the reconciled queue.

The source workbook establishes case-level COVID status. Retained frames inherit the positive case label after verification of the source ID and zone. COVID-negative records remain unassigned pending a clinical diagnosis key.

| OpenPOCUS frame disposition | Count |
|---|---:|
| Exported candidates | 135,612 |
| Exact within-group duplicates skipped | 1,314 |
| Held for missing filename case ID | 1,807 |
| Held for unverified scan zone | 421 |
| Held for overlapping recording sequences | 2,137 |
| Held for flagged preview quality | 21 |
| **Total audited** | **141,312** |

Quality and perceptual overlap screening covered 1,000 previews. Sequence checks linked source ID pairs 67/81, 147/163, and 169/177 for splitting. Reconciliation holds overlapping secondary zones and keeps eligible footage from other zones. OpenPOCUS rows retain `needs_frame_review`.

Source attribution and reuse terms are documented in the [OpenPOCUS study](https://doi.org/10.24908/pocusj.v11i01.19439) and the [archive used for this build](https://academictorrents.com/details/63ad0470f43e022cc73407be9c760449d947cb97), which lists CC BY-NC-SA 4.0.

## Harmonized Image Standard

We use a common output standard for lung ultrasound stills from all source datasets. This lets us add new recordings without changing how the training pipeline loads images, reads labels, or groups patient views.

| Characteristic | Standard |
|---|---|
| Image format | Single-channel, 8-bit grayscale PNG. Each file contains one lung ultrasound still, either supplied as an image or extracted from a video. |
| Image dimensions | 512 × 512 pixels, including padding. The image is resized proportionally and centered on a black canvas. |
| Class labels | Each image has one harmonized label in the manifest: `healthy`, `pneumonia`, or `covid`. |
| Stills per patient group | Each provisional group contributes its eligible unique stills and frames without a fixed cap. Exactly one is marked `is_default=True`. Keep all stills with the same `group_id` in the same dataset split. |
| Cropping and overlay masking | Apply configured crops to isolate lung views and masks to remove distracting overlays where feasible. The manifest records crop bounds, mask polygons where applied, and review status. |
| Traceability | Each still has one row in the shared manifest with its source dataset, recording, frame index where applicable, and repo-relative `normalized_path`. |

The 512 × 512 dimensions describe the exported canvas. Native image resolution, physical scan depth, and field of view still vary by source.

### Universal Pre-Processing Steps

The pipeline applies the following techniques as needed for each source dataset:

- **Match metadata to media.** Link source records to the original images or videos, map source labels to the three project classes, and group recordings using available patient or case identifiers.
- **Check for overlap and label conflicts.** Compare source URLs, clip identifiers, and case descriptions against recordings already in the dataset. Flag unresolved matches or labels for review.
- **Decode eligible media.** Use one frame per still image and decode video and animated GIF frames sequentially within any verified restrictions.
- **Crop and mask where needed.** Crop to isolate the relevant lung view when a frame contains multiple panels. Apply targeted masks to scanner text, icons, depth markings, or watermarks where feasible.
- **Convert to grayscale.** Standardize the output to single-channel, 8-bit PNGs.
- **Upscale or downscale.** Resize proportionally to fit a **512 × 512** canvas. Larger images are downscaled, and smaller images are upscaled when needed.
- **Pad to a common size.** Center the resized image on a black canvas to fill the remaining space while preserving the scan’s aspect ratio.
- **Remove exact duplicates.** Compare final normalized pixels after cropping, masking, and resizing. Record baseline skips in `data/clean/manifests/exact_duplicates.csv` and OpenPOCUS decisions in its staging audit and mark one retained still per group as the default.
- **Export images and record provenance.** Save the PNGs in `data/clean/images/` and the shared manifest at `data/clean/manifests/normalization_manifest.csv`. The manifest records the source, label, patient group, frame index where applicable, and crop or mask details.

The three-source baseline uses `expand_dataset_frames.py`. OpenPOCUS uses a separate staging, review, reconciliation, and export workflow. Publication installs the PNGs under `data/clean/images/openpocus/` and switches the active training manifest after checking installed paths. Regenerate group folds and the image cache after publication.

See the [data support README](data_support/README.md) for what each script does, why each step is used, and the order in which to run them.


### Normalization manifest

[`data/clean/manifests/normalization_manifest.csv`](data/clean/manifests/normalization_manifest.csv) contains one row per exported still from Born POCUS, COVIDx-US, Katumba, or OpenPOCUS. Load images using `normalized_path` relative to the repository root. Keep all rows sharing a `group_id` in the same train, validation, or test split. Some provenance fields are populated only where the source provides them.

| Column | Meaning |
|---|---|
| `group_id` | Provisional patient group ID. All stills assigned to the same group share this ID. |
| `group_scope` | Basis of the grouping. `source_patient` uses source patient or case information. `clip_only`, if present in a draft export, groups frames by clip. |
| `class` | Harmonized label. Values are `healthy`, `pneumonia`, or `covid`. |
| `dataset` | Source dataset. Values are `born_pocus`, `covidx_us`, `katumba`, and `openpocus`. |
| `still_number` | One-based still or frame number within the group. |
| `is_default` | `True` for the designated still to use in a one-image-per-group baseline. |
| `source_id` | Identifier or name of the contributing source, depending on the dataset. |
| `source_patient_id` | Original patient identifier, where recorded. |
| `clip_id` | Source clip or scan-zone recording identifier, where recorded. |
| `source_url` | Upstream media URL, where recorded. |
| `source_path` | Original media or archive path. OpenPOCUS uses repository-relative paths. |
| `frame_index` | Zero-based frame index for a still extracted from a video or animated GIF. Blank for an original still. |
| `origin` | How the still was obtained. Values are `original_still` or `video_frame`. |
| `additional_frame_from_same_clip` | `True` if an earlier selected still in the same group came from the same clip. |
| `image_path` | Repo-relative path to an intermediate review image when available. The expanded export leaves this blank and identifies the source using `source_path` and `frame_index`. |
| `normalized_path` | Repo-relative path to the exported PNG in `data/clean/images/`. Use this column to load the image. |
| `probe` | Ultrasound probe type when available. |
| `original_width`, `original_height` | Image dimensions before cropping or resizing, in pixels. |
| `crop_x0`, `crop_y0` | Inclusive left and top edges of the retained region, in original-image pixels. |
| `crop_x1`, `crop_y1` | Exclusive right and bottom edges of the retained region, in original-image pixels. |
| `output_width`, `output_height` | Final canvas dimensions, including padding. Both are currently 512 pixels. |
| `overlay_mask_polygons` | JSON-encoded polygon coordinates in output-image pixels. Populated where an overlay mask was applied. |
| `status` | Stage or selection status. `review` is carried forward from still extraction, and `approved` identifies selected COVIDx-US and Katumba export rows. |
| `normalization_qc` | Review state. `review_crop` flags a configured crop for review, `needs_crop_review` flags a full-frame export for review, `needs_frame_review` flags newly extracted COVIDx-US and OpenPOCUS frames, and `approved` records prior frame approval. |
| `original_label` | Original source label before harmonization, where recorded. For Katumba this is the workbook conclusion. |
| `source_split` | Original Katumba split for provenance. Generate project splits using `group_id`. |
| `reuse_evidence` | Optional reference documenting reuse terms, where recorded. |
| `archive_member` | Frame path inside the OpenPOCUS archive. |
| `workbook_ai_id` | OpenPOCUS workbook case ID. |
| `source_group_id` | OpenPOCUS group ID before overlap reconciliation. |
| `zone`, `zone_finding_code` | OpenPOCUS scan zone and source finding code. |
| `sha256_normalized_pixels` | SHA-256 of the normalized OpenPOCUS grayscale pixel bytes. |
