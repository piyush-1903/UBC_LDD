# comparison: 9 runs

Each run is a full 5-fold cross-validation by patient group with its own random split and training seed. Values are the mean ± standard deviation across seeds, per image with each patient weighted equally (E3 uses the same level). The spread shows how much a result moves from one run to the next.

E4 is a proxy: the share of heatmap peaks that land on the ultrasound image, not on the padding. E5 was timed on a Sockeye CPU node limited to 2 threads, so compare models with it, and confirm the final model on the reference laptop with `python training/infer.py --benchmark 200`.

## DHF 1.5 criteria

| Criterion | Target | efficientnet_b0 | mobilenetv2_100 | resnet50 |
|---|---|---|---|---|
| E1 (weight 0.30) sensitivity, pneumonia | R03 ≥ 0.85; full score 0.95 | 0.85 ± 0.02 | 0.85 ± 0.03 | 0.87 ± 0.04 |
| E1 (weight 0.30) sensitivity, COVID-19 | R03 ≥ 0.85; full score 0.95 | 0.47 ± 0.03 | 0.49 ± 0.05 | 0.55 ± 0.06 |
| E2 (weight 0.15) specificity, pneumonia | R05 ≥ 0.80; full score 0.90 | 0.90 ± 0.02 | 0.90 ± 0.02 | 0.93 ± 0.01 |
| E2 (weight 0.15) specificity, COVID-19 | R05 ≥ 0.80; full score 0.90 | 0.93 ± 0.01 | 0.93 ± 0.01 | 0.94 ± 0.01 |
| E3 (weight 0.25) F1 drop on Katumba, never seen in training | N3 ≤ 0.15; full score 0.05 | 0.12 ± 0.09 | 0.23 ± 0.01 | 0.16 ± 0.06 |
| E4 (weight 0.20) Grad-CAM peaks on the scan (proxy) | full score: 90% inside the lung | 69% ± 6% | 67% ± 7% | 89% ± 8% |
| E5 (weight 0.10) CPU seconds per image, 95th percentile | R11 ≤ 5 s; full score 1 s | 0.24 ± 0.02 | 0.13 ± 0.05 | 0.30 ± 0.01 |
| R04 macro-F1 | ≥ 0.80 | 0.72 ± 0.01 | 0.73 ± 0.02 | 0.77 ± 0.01 |
| R12 model file size (MB) | ≤ 250 MB | 16 ± 0 | 9 ± 0 | 90 ± 0 |
| COVID-19 AUC, per patient (ranking quality) | higher is better | 0.90 ± 0.03 | 0.91 ± 0.02 | 0.91 ± 0.01 |
| Runs (seeds) | | 3 (1, 2, 3) | 3 (1, 2, 3) | 3 (1, 2, 3) |

## Every run

| Run | Model | Seed | sens_pneumonia | sens_covid | spec_pneumonia | spec_covid | macro_f1 | n3_f1_drop | e4_peak_on_scan | e5_p95_seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| efficientnet_b0_s1 | efficientnet_b0 | 1 | 0.84 | 0.44 | 0.90 | 0.92 | 0.72 | 0.10 | 63% | 0.24 |
| efficientnet_b0_s2 | efficientnet_b0 | 2 | 0.87 | 0.46 | 0.92 | 0.93 | 0.74 | 0.22 | 69% | 0.22 |
| efficientnet_b0_s3 | efficientnet_b0 | 3 | 0.84 | 0.51 | 0.88 | 0.93 | 0.72 | 0.04 | 76% | 0.25 |
| mobilenetv2_100_s1 | mobilenetv2_100 | 1 | 0.84 | 0.43 | 0.91 | 0.92 | 0.71 | 0.24 | 60% | 0.10 |
| mobilenetv2_100_s2 | mobilenetv2_100 | 2 | 0.88 | 0.52 | 0.91 | 0.94 | 0.76 | 0.24 | 69% | 0.10 |
| mobilenetv2_100_s3 | mobilenetv2_100 | 3 | 0.83 | 0.51 | 0.88 | 0.93 | 0.72 | 0.22 | 73% | 0.18 |
| resnet50_s1 | resnet50 | 1 | 0.83 | 0.60 | 0.94 | 0.94 | 0.77 | 0.14 | 96% | 0.30 |
| resnet50_s2 | resnet50 | 2 | 0.88 | 0.49 | 0.92 | 0.94 | 0.76 | 0.12 | 80% | 0.29 |
| resnet50_s3 | resnet50 | 3 | 0.91 | 0.56 | 0.92 | 0.95 | 0.79 | 0.23 | 91% | 0.32 |
