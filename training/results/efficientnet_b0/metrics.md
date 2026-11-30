# efficientnet_b0: 5-fold patient-group cross-validation

159 patient groups (82 healthy, 55 pneumonia, 22 covid), 21,673 stills. Values are estimates with 95% confidence intervals from resampling patient groups.

## DHF 1 targets

| Req. | Measure | Target | Per image (patients weighted equally) | Per patient |
|---|---|---|---|---|
| R03 | pneumonia sensitivity | ≥ 0.85 | 0.88 (0.80–0.94) pass | 0.91 (0.84–0.96) pass |
| R03 | covid sensitivity | ≥ 0.85 | 0.41 (0.26–0.56) FAIL | 0.50 (0.27–0.73) FAIL |
| R05 | pneumonia specificity | ≥ 0.80 | 0.94 (0.90–0.97) pass | 0.97 (0.93–1.00) pass |
| R05 | covid specificity | ≥ 0.80 | 0.94 (0.91–0.97) pass | 0.96 (0.92–0.99) pass |
| R04 | macro-F1 | ≥ 0.80 | 0.74 (0.67–0.80) FAIL | 0.79 (0.71–0.86) FAIL |

### With class weights tuned on the other folds

Multiplying the probabilities by class weights trades specificity for sensitivity. Each fold uses weights chosen on the other four folds, so no fold's own labels pick its threshold. Weights (healthy, pneumonia, covid) per fold: fold 0: (1.0, 1.5, 3.0); fold 1: (1.0, 1.0, 3.0); fold 2: (1.0, 2.0, 4.0); fold 3: (1.0, 1.5, 3.0); fold 4: (1.0, 1.5, 3.0).

| Req. | Measure | Target | Per image (patients weighted equally) | Per patient |
|---|---|---|---|---|
| R03 | pneumonia sensitivity | ≥ 0.85 | 0.80 (0.71–0.88) FAIL | 0.84 (0.75–0.93) FAIL |
| R03 | covid sensitivity | ≥ 0.85 | 0.60 (0.44–0.78) FAIL | 0.59 (0.36–0.82) FAIL |
| R05 | pneumonia specificity | ≥ 0.80 | 0.92 (0.87–0.96) pass | 0.94 (0.89–0.98) pass |
| R05 | covid specificity | ≥ 0.80 | 0.88 (0.83–0.92) pass | 0.89 (0.83–0.94) pass |
| R04 | macro-F1 | ≥ 0.80 | 0.73 (0.66–0.79) FAIL | 0.75 (0.68–0.83) FAIL |

## Every class

| Level | Class | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|
| Per image (every still counts once) | healthy | 0.87 | 0.81 | 0.83 | 0.85 | 0.89 |
| Per image (every still counts once) | pneumonia | 0.84 | 0.90 | 0.67 | 0.74 | 0.95 |
| Per image (every still counts once) | covid | 0.56 | 0.93 | 0.75 | 0.65 | 0.85 |
| Per image (every still counts once) | macro-F1 / accuracy | | | | 0.75 / 0.78 | |
| Per image, each patient weighted equally | healthy | 0.90 | 0.82 | 0.84 | 0.87 | 0.91 |
| Per image, each patient weighted equally | pneumonia | 0.88 | 0.94 | 0.88 | 0.88 | 0.95 |
| Per image, each patient weighted equally | covid | 0.41 | 0.94 | 0.53 | 0.46 | 0.81 |
| Per image, each patient weighted equally | macro-F1 / accuracy | | | | 0.74 / 0.82 | |
| Per patient (probabilities averaged over a patient's stills) | healthy | 0.93 | 0.83 | 0.85 | 0.89 | 0.93 |
| Per patient (probabilities averaged over a patient's stills) | pneumonia | 0.91 | 0.97 | 0.94 | 0.93 | 0.96 |
| Per patient (probabilities averaged over a patient's stills) | covid | 0.50 | 0.96 | 0.65 | 0.56 | 0.86 |
| Per patient (probabilities averaged over a patient's stills) | macro-F1 / accuracy | | | | 0.79 / 0.86 | |

## By source dataset (per patient)

| Dataset | Groups | Classes | Accuracy | Macro-F1 (classes present) | Sensitivity by class |
|---|---|---|---|---|---|
| born_pocus | 109 | healthy, pneumonia, covid | 0.84 | 0.79 | healthy 0.88, pneumonia 0.90, covid 0.56 |
| covidx_us | 6 | healthy, pneumonia, covid | 0.67 | 0.50 | healthy 1.00, pneumonia 1.00, covid 0.00 |
| katumba | 44 | healthy, covid | 0.93 | 0.77 | healthy 0.97, covid 0.50 |

## External test: katumba held out entirely (external_katumba)

Trained without any katumba groups, tested on its 44 groups (healthy, covid). Macro-F1 over those classes, per image with patients weighted equally:

- Internal (cross-validation, other datasets): 0.66
- External (katumba): 0.57 (0.47–0.68)
- Drop: 0.08 (N3 target ≤ 0.15: pass)

| Class | External sensitivity (per patient) | External sensitivity (per image, balanced) |
|---|---|---|
| healthy | 0.90 | 0.82 |
| covid | 0.50 | 0.42 |
