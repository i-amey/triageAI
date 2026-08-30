# Model Validation Report

`python engine/validate.py --cv` · model = `models/real_model.joblib` (HistGradientBoostingClassifier, 200 iters, trained on the 47,993-row 60% split of `train.csv`, history-masking augmentation).

**`test.csv` has no `triage_acuity` column**, so error/accuracy metrics come from the held-out 20% split of `train.csv` (16,012 rows, seed 42 — the same split `train_and_persist.py` reports on). `test.csv` (20,000 rows) is validated with label-free methods: distribution match, conformal-set behaviour, adversarial validation, and PSI.

---

## A. Labelled validation — held-out split of `train.csv` (n = 16,012)

### A1 · Error metrics (ML point prediction)

Confusion matrix (rows = true ESI, cols = predicted):

| | p1 | p2 | p3 | p4 | p5 |
|---|---:|---:|---:|---:|---:|
| **t1** | 526 | 120 | 0 | 0 | 0 |
| **t2** | 106 | 2518 | 68 | 0 | 0 |
| **t3** | 0 | 25 | 5145 | 589 | 26 |
| **t4** | 0 | 0 | 595 | 3521 | 490 |
| **t5** | 0 | 0 | 7 | 451 | 1825 |

| class | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| ESI 1 | 0.832 | 0.814 | 0.823 | 646 |
| ESI 2 | 0.946 | 0.935 | 0.940 | 2,692 |
| ESI 3 | 0.885 | 0.889 | 0.887 | 5,785 |
| ESI 4 | 0.772 | 0.764 | **0.768** | 4,606 |
| ESI 5 | 0.780 | 0.799 | 0.789 | 2,283 |
| **macro avg** | 0.843 | 0.841 | 0.842 | |

| metric | value |
|---|---:|
| Exact accuracy | **0.8453** |
| Within-one-ESI-level | **0.9979** |
| Mean absolute error (ESI) | 0.157 |
| Quadratic weighted κ | **0.926** (strong ordinal agreement) |
| Linear weighted κ | 0.863 |

**Read:** errors are almost entirely ±1 level (only 33 of 2,479 errors jump 2 levels). ESI 4 is the weakest class — confused roughly equally with 3 and 5 (it's the low-middle band with no hard vital signature). ESI 1 misclassifications go to ESI 2 (120 of 646, 18.6%).

### A2 · Safety asymmetry (under-triage is the dangerous error)

| | rate | count |
|---|---:|---:|
| Under-triaged (predicted less urgent), any amount | **8.08%** | 1,293 |
| Under-triaged by ≥ 2 ESI levels (dangerous) | **0.16%** | 26 |
| Over-triaged (predicted more urgent) | 7.39% | 1,184 |
| Missed high-acuity — true ESI 1–2 predicted ESI 3+ | **2.0%** | 68 of 3,338 |

Under : over ratio ≈ **1.09** — the *ML model alone* is near-symmetric, which is not the desired triage bias (you want over ≫ under). The deterministic rules floor is meant to correct this — see A5.

### A3 · Per age band (validates age-stratification)

| age band | n | exact | within-1 | QWK | under-triage | under ≥2 |
|---|---:|---:|---:|---:|---:|---:|
| pediatric | 1,059 | 0.822 | 0.997 | 0.914 | **0.093** | 0.003 |
| adolescent | 659 | 0.851 | 0.998 | 0.931 | 0.077 | 0.000 |
| adult | 9,960 | 0.850 | 0.998 | 0.927 | 0.079 | 0.002 |
| geriatric | 4,334 | 0.840 | 0.998 | 0.924 | 0.081 | 0.002 |

Within-one-level is uniform (~99.8%) across all bands. Pediatric is the weakest (smallest support) and carries the highest under-triage rate (9.3%) — a monitoring flag for a real deployment.

### A4 · Conformal coverage — Mondrian (per class / per age band)

| target | overall | avg set | singleton | empty | per-class coverage | per-band coverage |
|---|---:|---:|---:|---:|---|---|
| 80% | 0.798 | 0.912 | 0.912 | **8.8%** | 1:.79 2:.93 3:.86 **4:.69 5:.72** | .78–.82 |
| 90% | 0.896 | 1.118 | 0.881 | 0.0% | 1:.85 2:.95 3:.92 4:.85 5:.87 | **.88–.90** |
| 95% | 0.951 | 1.299 | 0.704 | 0.0% | 1:.90 2:.97 3:.96 4:.94 5:.94 | .94–.96 |

**Read:** at the **90% target the guarantee holds well** — per-age-band coverage 0.881–0.900 (including the thin pediatric/adolescent strata), per-class 0.85–0.95. At the **80% target the LAC method under-covers ESI 4/5 (≈0.69–0.72)** — marginal, not class-conditional, coverage. **Run the dashboard at 90%** (the default); treat 80% as "tight sets + explicit empty-set escalation" only.

### A5 · Full pipeline — ML + conformal + deterministic rules floor (stratified sample, n = 3,202)

| pipeline | exact | within-1 | QWK | under-triage | under ≥2 | over-triage |
|---|---:|---:|---:|---:|---:|---:|
| ML point only | 0.838 | 0.998 | 0.923 | 0.079 | 0.002 | 0.083 |
| **+ rules floor** | **0.309** | 0.771 | 0.473 | 0.018 | 0.000 | **0.673** |

The rules floor changed the final acuity for **66.5%** of the sample (every move toward more urgent). **This is a real finding, not a bug.** `real_rules_engine.py` is calibrated for a rich hand-written nurse note (as in the bus-accident scenario); applied in bulk to this dataset's **templated `chief_complaint_raw`** field (~5,000 short strings) plus the `hx_*` flags, its ConText symptom triggers and high-risk-Hx tightening fire far too often — massively over-triaging and collapsing accuracy to 0.31. Addendum Section 2 explicitly flagged that ConText is not the right tool for `chief_complaint_raw`.

**Consequence:** the deployed pipeline should run the deterministic floor on a **genuine free-text nurse observation only**, not `chief_complaint_raw`. On the labelled data the ML + conformal layers are the trustworthy predictor.

### A6 · 5-fold stratified cross-validation (whole 80,000-row labelled set)

| metric | mean | std |
|---|---:|---:|
| exact accuracy | **0.8477** | 0.0022 |
| within-one-level | 0.9980 | 0.0005 |
| quadratic weighted κ | 0.9267 | 0.0014 |
| under-triage rate | 0.0811 | 0.0015 |
| under ≥2 (dangerous) | 0.0016 | 0.0003 |

Fold-to-fold variance is tiny — **the model is stable and not overfitting**; the held-out-split number (0.8453) sits inside the CV band.

---

## B. Unlabelled `test.csv` validation (n = 20,000)

### B1 · Predicted distribution vs training labels

| ESI | train label % | test.csv predicted % | Δ pp |
|---|---:|---:|---:|
| 1 | 4.0 | 3.7 | −0.3 |
| 2 | 16.8 | 16.9 | +0.1 |
| 3 | 36.2 | 36.5 | +0.3 |
| 4 | 28.8 | 29.0 | +0.2 |
| 5 | 14.2 | 13.9 | −0.3 |

Sum of squared relative deviation = **0.0004**. The predicted acuity mix on `test.csv` matches the training label distribution to within ±0.3 pp — no model collapse, no gross prediction bias.

### B2 · Conformal behaviour on `test.csv` vs the labelled split

| target | avg set | singleton | empty-set | labelled split empty |
|---|---:|---:|---:|---:|
| 80% | 0.912 | 0.912 | **8.7%** | 8.8% |
| 90% | 1.119 | 0.881 | 0.0% | 0.0% |
| 95% | 1.299 | 0.703 | 0.0% | 0.0% |

Set sizes and empty-set rates on `test.csv` are **identical** to the labelled calibration/test split → `test.csv` is exchangeable with the training data; the conformal coverage guarantee transfers.

### B3 · Adversarial validation (can a classifier separate train from `test.csv`?)

**Train-vs-test AUC = 0.5018 ± 0.0035** (5-fold). 0.50 = the two sets are statistically indistinguishable. **No covariate shift.**

### B4 · Population Stability Index (train vs `test.csv`, per feature)

| feature | PSI | | feature | PSI |
|---|---:|---|---|---:|
| age | 0.0009 | | temperature_c | 0.0003 |
| heart_rate | 0.0005 | | gcs_severity | 0.0000 |
| respiratory_rate | 0.0003 | | pain_score_clean | 0.0004 |
| systolic_bp | 0.0003 | | num_comorbidities | 0.0003 |
| diastolic_bp | 0.0006 | | spo2 | 0.0002 |

Every feature PSI < 0.001 (threshold for "stable" is 0.10). `test.csv` is drawn from the same population as `train.csv` on every input.

### B5 · Deterministic safety-net firing rate on `test.csv` (sample n = 2,000)

| | rate |
|---|---:|
| rules layer more urgent than ML | 60.0% |
| final acuity < ML point (all toward more urgent) | 64.2% |
| escalated for uncertainty | 9.3% |
| flagged `requires_senior_review` | 0.0% |

Confirms A5 on `test.csv` — the rules floor over-fires on `chief_complaint_raw` here too.

---

## Submission

`submission.csv` — 20,000 rows, `patient_id → predicted triage_acuity` (**ML point prediction**, the most accurate estimator per A1/A5). Predicted distribution: `{1: 740, 2: 3380, 3: 7299, 4: 5802, 5: 2779}`.

---

## Verdict

| Component | Verdict |
|---|---|
| **ML model** (5-class HGBC) | **Validated.** 84.5% exact / 99.8% within-1 / QWK 0.93 on held-out data; CV std ≤ 0.002; errors ±1 level; ESI 4 the weakest class. |
| **Conformal layer** | **Validated at the 90% target** — Mondrian coverage holds per age band and roughly per class. At 80% it under-covers ESI 4/5; keep the dashboard on 90%. |
| **`test.csv` generalisation** | **Strong.** Zero covariate shift (adversarial AUC 0.50, all PSI < 0.001), predicted distribution matches labels, conformal behaviour transfers. |
| **Deterministic rules floor** | **Not fit for bulk use on this dataset's `chief_complaint_raw`.** Over-fires (~65%), collapses accuracy to 0.31. Restrict it to a genuine free-text nurse note (where the bus-accident scenario shows it working correctly — e.g. the BUS03 anticoagulant rescue), or retune its triggers. |
| **Safety bias** | ML alone is near-symmetric (under:over ≈ 1.09). Achieving the "over ≫ under" triage bias depends on a *correctly scoped* deterministic floor plus the conformal escalation — not the ML model by itself. |
