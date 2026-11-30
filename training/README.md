# Training pipeline

Trains and evaluates the lung ultrasound classifier (healthy, pneumonia, COVID-19) on the harmonized stills in `data/clean/`. Everything runs on a CPU. This folder is our critical function prototype for FSD function 4 (recognize LUS patterns), plus functions 2, 3, 5 and 6 around it (validate, standardize, class scores, Grad-CAM evidence).

## Results

EfficientNet-B0 (the first candidate, and the model in the demo app), 5-fold cross-validation by patient group: all 159 groups (82 healthy, 55 pneumonia, 22 COVID-19) are scored by a model that never saw them. Ranges are 95% confidence intervals from resampling patients. Full tables: [`results/efficientnet_b0/metrics.md`](results/efficientnet_b0/metrics.md).

| Req. | Target | Per patient | Per image (each patient weighted equally) | Met? |
|---|---|---|---|---|
| R03 pneumonia sensitivity | ≥ 0.85 | 0.91 (0.84–0.96) | 0.88 (0.80–0.94) | Yes |
| R03 COVID-19 sensitivity | ≥ 0.85 | 0.50 (0.27–0.73) | 0.41 (0.26–0.56) | **No** |
| R05 pneumonia specificity | ≥ 0.80 | 0.97 (0.93–1.00) | 0.94 (0.90–0.97) | Yes |
| R05 COVID-19 specificity | ≥ 0.80 | 0.96 (0.92–0.99) | 0.94 (0.91–0.97) | Yes |
| R04 macro-F1 | ≥ 0.80 | 0.79 (0.71–0.86) | 0.74 (0.67–0.80) | **No** (just under) |
| N3 F1 drop on unseen dataset | ≤ 0.15 | | 0.08 (Katumba: 0.66 internal → 0.57 external) | Yes, but both low |
| R06 explanation map | every image | Grad-CAM on every image | | Yes |
| E4 map peak placement (proxy) | 90% in lung = full score | 77% of peaks land on the scan image | | Partly |
| R10 runs offline on a CPU | CPU only | Trained and run on a 2-core CPU, no GPU or network | | Yes |
| R11 time per image, 95th percentile | ≤ 5 s | 0.12 s (2 CPU threads, including Grad-CAM) | | Yes |
| R12 weights / RAM | ≤ 250 MB / ≤ 4 GB | 15.6 MB / 1.1 GB peak | | Yes |

**What this says about our key question:** a lightweight model on a laptop-class CPU is easily fast and small enough. It also separates pneumonia from healthy lungs well enough to meet R03 and R05. It is not yet accurate enough for COVID-19: it finds half the COVID-19 patients, and 9 of the 11 it misses are called healthy ([confusion matrix](results/efficientnet_b0/confusion_per_patient.png)).

Why COVID-19 is the weak class, and what to try next:

- **Too few patients.** Only 22 COVID-19 groups, so each fold trains on about 18. Only 3 of the 72 COVID-19 clips audited in COVIDx-US made it in, so clearing some of the clips on hold is the quickest way to add more.
- **Patient labels on every frame.** A COVID-19 patient's clip includes normal-looking lung, but every frame carries the COVID-19 label. Frame-level review, or a model that scores a whole clip, would help.
- **Some maps point off the scan.** About 1 in 4 Grad-CAM peaks sit on the padding or image edges, not the ultrasound itself ([examples](results/efficientnet_b0/gradcam_examples.png)). The model may be partly learning how each source frames its images. Masking everything outside the scan area before training would test this.
- **A different threshold doesn't fix it.** Raising the COVID-19 weight (tuned on the other folds) lifts its sensitivity to about 0.60, but pushes pneumonia sensitivity below 0.85 and doesn't improve macro-F1. The model's COVID-19 features are the limit, not the cut-off.

Each fold took about 6.5 minutes to train on a 2-core cloud CPU. A typical laptop should be similar or faster.

### Model comparison on Sockeye (DHF 3.4)

Three candidate models, each trained 3 times on Sockeye GPUs with all layers trained. Each run used a different random patient split and training seed, and each was a full 5-fold cross-validation. Values are the mean ± standard deviation across the 3 runs, per image with each patient weighted equally. Full tables, including every run: [`results/comparison/comparison.md`](results/comparison/comparison.md). How to run it: [`../sockeye/README.md`](../sockeye/README.md).

| | Target | EfficientNet-B0 | MobileNetV2 | ResNet-50 |
|---|---|---|---|---|
| COVID-19 sensitivity | R03 ≥ 0.85 | 0.47 ± 0.03 | 0.49 ± 0.05 | 0.55 ± 0.06 |
| Pneumonia sensitivity | R03 ≥ 0.85 | 0.85 ± 0.02 | 0.85 ± 0.03 | 0.87 ± 0.04 |
| Macro-F1 | R04 ≥ 0.80 | 0.72 ± 0.01 | 0.73 ± 0.02 | 0.77 ± 0.01 |
| F1 drop on Katumba (never seen in training) | N3 ≤ 0.15 | 0.12 ± 0.09 | 0.23 ± 0.01 | 0.16 ± 0.06 |
| Grad-CAM peaks on the scan (E4 proxy) | 90% in lung = full score | 69% ± 6% | 67% ± 7% | 89% ± 8% |
| CPU time per image, 95th percentile (2 threads) | R11 ≤ 5 s | 0.24 s | 0.13 s | 0.30 s |
| Model file | R12 ≤ 250 MB | 16 MB | 9 MB | 90 MB |

- **ResNet-50 is the strongest candidate.** Every ResNet-50 run put more heatmap peaks on the scan (80–96%) than any run of the other two models (60–76%), and its macro-F1 is higher with almost no overlap. Its higher COVID-19 sensitivity is within the run-to-run spread, so it is likely but not proven.
- **MobileNetV2 is the weakest.** It failed N3 in all three runs.
- **Speed and size don't separate them.** All three models are well under 1 s per image and 250 MB. Specificities were 0.90–0.94 for all three.
- **No model meets R03 for COVID-19 or R04.** All three have about the same COVID-19 AUC (0.90–0.91), so the limit looks like the data (22 COVID-19 patients, only 4 of them in Katumba), not the model choice.

## Demo app (for the CFP presentation)

A point-and-click version of the prototype that runs in the browser on the laptop, with no internet. It doesn't need the dataset, only the code and a model file.

```powershell
pip install -r training/requirements-demo.txt     # once, before presentation day
python training/demo_app.py                        # opens http://127.0.0.1:7860
```

It loads the fold 0 model (`runs/efficientnet_b0/fold0/model.pt`). The 11 example buttons are images from fold 0 patients that this model never saw, so what the audience sees is an honest test. Sources are listed in `demo_images/demo_images.csv`. You can also drag in any other ultrasound image.

Suggested demo order, about 3 minutes:

1. **Open the app.** Point out that it runs on the laptop CPU with no internet (R10).
2. **Example 1 (healthy).** Healthy at 99%, with the heatmap and about 0.2 s per image (R11: 5 s or less).
3. **Example 4 (pneumonia).** Pneumonia at 99%. Pneumonia meets R03 and R05 in cross-validation.
4. **Example 7 (COVID-19).** Caught at 94%.
5. **Example 10 (COVID-19, missed).** The model says healthy at 98%. This is our main finding: it finds only half of COVID-19 patients, and most misses get called healthy. Lead into results and next steps here.
6. **Example 11 (blank image).** The file check rejects it before analysis (FSD function 2).

## Quick start

Run everything from the repository root. Lines ending in `` ` `` continue in PowerShell.

```powershell
pip install -r training/requirements.txt
python training/download_weights.py          # ImageNet weights for the candidate models (~160 MB)
python training/prepare_cache.py             # resize all stills to 224 x 224 once (~1 min, 1.1 GB)
python training/make_splits.py               # patient-group folds (already in data/splits/)
```

Cross-validation, the external test, and the scores:

```powershell
foreach ($k in 0..4) { python training/train.py --model efficientnet_b0 --fold $k }
python training/train.py --model efficientnet_b0 --holdout-dataset katumba
python training/evaluate.py --model efficientnet_b0     # -> runs/efficientnet_b0/results/metrics.md
python training/explain.py --model efficientnet_b0      # Grad-CAM check and example maps
```

The final model for the demo, and the prototype on new images:

```powershell
python training/train.py --model efficientnet_b0 --fold all
python training/infer.py --weights runs/efficientnet_b0/all/model.pt path/to/scan.png
python training/infer.py --weights runs/efficientnet_b0/all/model.pt --benchmark 200   # R11/R12 check
```

The `all` model was trained on every image, so running it on images from `data/clean/` shows how the prototype works, not how accurate it is. The demo app uses the fold 0 model for this reason.

To train on UBC's Sockeye GPUs instead, follow [`sockeye/README.md`](../sockeye/README.md). The five folds run in parallel there.

Swap `efficientnet_b0` for `mobilenetv2_100` or `resnet50` to train the other DHF 3 candidates with identical data, splits and scoring. NASNetMobile is not in `timm`, so it isn't included. ResNet-50 is about 10 times slower to train on a CPU.

## What each script does

| Script | What it does |
|---|---|
| `config.py` | Paths, class order, pretrained weight links and the DHF 1 targets, in one place. |
| `download_weights.py` | Downloads ImageNet weights from the `timm` GitHub releases and checks each file's SHA-256. |
| `prepare_cache.py` | Decodes all 21,673 PNGs once and stores them as one 224 × 224 array (`data/cache/`), so training doesn't re-read PNGs every epoch. |
| `make_splits.py` | Puts each patient group into one of 5 folds, stratified by class and source dataset. Writes `data/splits/group_folds.csv`. |
| `data.py` | Loads the cache, applies augmentation, and samples training images group by group (below). |
| `model.py` | Builds a 1-channel, 3-class model from ImageNet weights, freezes early layers, and computes Grad-CAM. |
| `train.py` | Trains one fold (or all data, or everything except one source dataset) and saves `model.pt`, `predictions.csv` and `log.json` under `runs/`. |
| `evaluate.py` | Combines the fold predictions and scores them against R03, R04, R05 and N3, with confidence intervals. |
| `explain.py` | Grad-CAM for each patient's default still, using the fold model that never saw that patient. |
| `infer.py` | The prototype: validate a file, standardize it, classify it, and save the image with its heatmap and class scores. `--benchmark` measures time per image and peak RAM. |
| `demo_app.py` | The same prototype as a browser app for the presentation, with held-out example images from `demo_images/`. |
| `summarize_runs.py` | Averages repeated runs (different splits and seeds) and compares models on the DHF 1.5 criteria, as mean ± spread. |

## Design choices

**Split by patient group, never by image.** Frames from the same video are nearly identical. If one frame were in training and its neighbour in testing, the test would mostly measure memory. Every still of a `group_id` stays in one fold, as the data README requires.

**Cross-validation instead of one test split.** With only 22 COVID-19 groups, a single 15% test split would hold 3 or 4 COVID patients, so one mistake would move sensitivity by 25 percentage points. With 5 folds, every one of the 159 groups is tested once by a model that never saw it.

**Group-balanced sampling.** Group sizes range from 1 still to 2,010 frames. Each epoch draws 600 images per class: pick a group of that class at random, then one of its stills at random. Every class and every patient gets equal weight, so a few long videos can't dominate training.

**Frozen early layers.** The stem and first three stages keep their ImageNet weights. They detect edges and textures that transfer well, and they run at the highest resolution, so freezing them roughly doubles CPU training speed and reduces overfitting.

**Mild augmentation.** Small rotations, shifts and zoom (probe angle and depth vary), left-right flips (probe orientation varies), and brightness and contrast changes (gain varies). No vertical flips, because depth always runs top to bottom.

**Three ways to score.** Per image (every still counts once) is dominated by a few long videos, so we also report per image with each patient weighted equally, and per patient (probabilities averaged over the patient's stills). Confidence intervals come from resampling patient groups, not stills, because stills from one patient aren't independent.

**External test for N3.** `--holdout-dataset katumba` trains without any Katumba group and tests on all 44. Katumba was scanned in Uganda on different devices, so it is the closest thing we have to new data and new readers.

## Limitations

- **Small cohort.** 159 patient groups, with only 22 COVID-19 groups, so the confidence intervals are wide.
- **Source and label are linked.** Katumba is 40 healthy and 4 COVID-19 groups, and every pneumonia group comes from Born POCUS or COVIDx-US. A model can partly learn "which dataset is this" instead of "which disease is this". The external test and the by-dataset table show how much this matters.
- **Provisional labels and groups.** These come from the source metadata (see the data README). COVIDx-US frames are still flagged `needs_frame_review`.
- **Grad-CAM check is a proxy.** We check that map peaks fall on the ultrasound image rather than the padding. Checking that they fall on the lung needs expert annotation.
- **Not a medical device.** Research prototype only.
