# PatientTriage.ai — Handoff

Context transfer for continuing this project in a fresh session. Written 2026-08-31.
State verified against the repo at commit `36ab0f9`, not from memory.

---

## 1. What this is

An AI-assisted emergency-department triage engine — Round 2 prototype deliverable for
an Accenture-style case competition ("Nation with NaMo" format). Scores real-schema ED
encounters, quantifies its own uncertainty, keeps a deterministic safety net and a
clinician in the loop.

The **business proposal is a separate track** and is not in this repo.

Built across three layered specs (all three were provided as markdown, now gitignored):
- `PatientTriageAI_BuildSpec.md` (Part 1) — synthetic hybrid engine, 18 demo patients
- `PatientTriageAI_SOTA_DataSpec.md` (Part 2) — conformal prediction, ConText NLP, monotonic constraints, cost-derived thresholds
- `PatientTriageAI_RealData_Addendum.md` (Part 3) — the real 80k dataset, SHAP, queue aging, mass-casualty scenario

---

## 2. Repo location and git

```
D:\Github\Accenture_challenge\        <- repo root (the project IS the repo root)
```

- Branch `main`, **26 commits**, remote `https://github.com/i-amey/triageAI.git`
- **4 commits unpushed.** Pushing needs `--force`: the remote has 2 unrelated commits
  ("done", "2nd") from before the repo was restructured.
- History note: the project originally lived in a nested `patient_triage_ai/` subfolder
  with its own `.git`. That made the outer repo store it as a bare **gitlink** — pushing
  would have published *no source code*, just a dead grey folder. Fixed in `74b0c7e` by
  promoting the inner repo (files + `.git`) up one level; all history preserved.

---

## 3. Architecture — one scoring path

```
real-schema encounter (age, vitals, GCS, mental status, hx_* flags, nurse note)
        |
        +--> ML risk layer          engine/real_ml_pipeline.py
        |      HistGradientBoosting, 5-class, history-masking augmentation
        |      + split-conformal wrapper (engine/conformal.py) -> PREDICTION SET
        |
        +--> Deterministic safety net  engine/real_rules_engine.py
               GCS<=8 -> ESI 1 floor; age-stratified vital bands;
               anticoag-proxy Hx + head-strike -> at least ESI 2;
               life-threat/emergent symptoms in the note via pyConTextNLP
                        |
                        v
        engine/conformal.py :: resolve_acuity()
          base = min(ml_point, prediction_set, safety_floor)
          singleton set -> trust | >=2-class -> escalate 1 | EMPTY -> escalate + senior review
          escalation is one-directional, floored at ESI 1
                        |
                        v
        engine/real_scorer.py :: score_real_patient()   <- THE single entry point
                        |
        app.py (live board) / demo.py / bus_accident_scenario.py / tests
```

**Invariant to preserve:** nothing may move a recommendation toward *less* urgent except
an explicit, logged clinician override. Every UI/CLI path goes through
`score_real_patient()` — there is deliberately no second scoring path.

---

## 4. Two models, two purposes (do not conflate)

| | Operational model | Final-submission model |
|---|---|---|
| Script | `engine/train_and_persist.py` | `engine/train_final_submission.py` |
| Trained on | 60% of train.csv (47,993 rows) | **all 80,000** rows |
| Holds back | 20% calibration + 20% test | nothing |
| Conformal sets | yes (needs disjoint calibration split) | no |
| Used by | dashboard, demo.py, bus scenario, tests | `submission.csv` only |
| Artifacts | `models/*.joblib` (gitignored) | writes `submission.csv` (gitignored) |

Conformal calibration **requires** data the model never trained on — that's why the
operational model can't use 100% of train.csv. Don't "fix" this.

---

## 5. Validated numbers (this repo's actual measurements)

Full writeup: `docs/VALIDATION_REPORT.md`. Regenerate: `python engine/validate.py --cv`.

| Metric | Value |
|---|---|
| Exact accuracy (held-out 16,012) | **0.8453** |
| Within-one-ESI-level | **0.9979** |
| Quadratic weighted kappa | 0.9262 |
| Binary high-acuity (monotonic aux) | 0.9948 |
| 5-fold CV exact | 0.8477 ± 0.0022 |
| Out-of-fold over all 80k | 0.8470 exact / 0.9980 within-1 |
| Conformal coverage @ 80/90/95% | 79.8 / 89.6 / 95.1% |
| Empty prediction sets @ 80% target | 8.8% -> escalate + senior review |
| Cost thresholds: default / Elkan / tuned | 589 / 1150 / 515 (tuned p*=0.373) |
| NLP assertion accuracy vs regex baseline | 95.9% vs 82.5% |
| Rules engine vs hand labels (synthetic 18) | **17/18** (miss: P05, ESI5 vs 4) |
| Hybrid never-under-triaged (synthetic 18) | **17/18** (same P05) |
| Synthetic conformal coverage | 78.5 / 89.2 / 94.1% |
| pytest | **60/60** |

> **Warning about spec numbers.** The Part 3 spec quotes 84.27% / 99.81% and cost
> 522/1149/465. This repo measures 84.53% / 99.79% and 589/1150/515. The gap is
> sklearn-1.9/platform variance, **not** a bug. A separate parallel build of this project
> exists with slightly different numbers — if someone hands you an audit citing the spec
> figures, verify against this repo before acting. Do not adjust code to force a match.

---

## 6. Environment quirks — these bit us, they will bite again

1. **Windows Smart App Control is ENFORCED on the dev machine.** It blocks spaCy's
   unsigned compiled `.pyd`, so **medspaCy cannot load** — even though the Part 2 spec
   names it. `engine/nlp_assertion.py` uses **pyConTextNLP** instead (Chapman's original
   ConText reference implementation: same algorithm, pure Python, no compiled deps).
   Result was *better* than the medspaCy benchmark: 95.9% vs the spec's 94.9%, with all
   residual errors being the deliberate uncertain->present design choice.
   Don't try to reinstall medspaCy/spaCy; it will fail the same way.

2. **`monotonic_cst` has no multiclass support in scikit-learn.** The primary 5-class
   model is unconstrained; a separate binary high-acuity model carries the constraint as
   a sanity check. Forcing it onto the 5-class model raises `ValueError`.

3. **`.gitignore` does not support trailing comments.** `#` is only a comment at the
   *start* of a line. `foo.csv  # note` silently matches nothing. Always verify with
   `git check-ignore -q <file>`.

4. **cmd.exe `echo` treats unescaped `>` as a redirect.** This is what repeatedly
   destroyed `submission.csv` — `run.bat` had `... -> submission.csv` in a help line and
   overwrote the file with 91 bytes of text every run. Escape as `-^>`. Fixed in `6d2d8d3`.

5. **OpenBLAS memory errors** when the Streamlit dashboard is running alongside model
   training. Kill the dashboard first, or set `OMP_NUM_THREADS=1`.

6. **Moved Python files break their `sys.path` bootstrap.** Files use
   `dirname(dirname(abspath(__file__)))` to find the repo root; a file one directory
   deeper needs *three* `dirname` calls. Check after any move.

---

## 7. How to run

Data files (`train.csv`, `test.csv`, `patient_history.csv`, `chief_complaints.csv`,
~36 MB) must be in `data/` — they are gitignored and not in the repo.

```bash
# one-click (Windows: double-click run.bat; elsewhere ./run.sh)
#   venv -> deps -> data check -> train if needed -> tests -> demo -> dashboard
run.bat

# or step by step
python engine/train_and_persist.py      # once -> models/*.joblib (~90s)
python data/make_dashboard_sample.py    # once -> data/dashboard_sample.csv (committed)
streamlit run app.py                    # live board
python demo.py                          # CLI walkthrough
pytest                                  # 60 tests

# generated outputs (gitignored)
python engine/train_final_submission.py # -> submission.csv (patient_id, score)
python engine/cv_predictions.py         # -> cv_predictions*.csv (OOF, verifiable)
python engine/validate.py --cv          # -> docs/VALIDATION_REPORT.md
```

**Dashboard demo:** the queue starts empty. Press **"Start bus-accident replay"** in the
sidebar — 10 mass-casualty patients arrive one at a time (speed slider 2–10s per scenario
minute), each scored on arrival, queue re-projected every 2s. `feed_bus_accident.py` is
an optional external producer for the same feed.

---

## 8. Repo layout

```
app.py                     Streamlit single-screen live board (real model)
demo.py                    real-pipeline CLI walkthrough
feed_bus_accident.py       optional external feed producer
run.bat / run.sh           one-click launcher
data/
  schema.py                AgeBand/Vitals/PatientRecord -- SHARED by both pipelines
  real_data_loader.py      join train/history/complaints, stratified 60/20/20 split
  synthetic_patients.py    18 hand-crafted patients (permanent sanity fixture)
  make_dashboard_sample.py 50 rows from test.csv -> dashboard_sample.csv (committed)
  legacy_synthetic/        pre-real-data harness -- see its README
    features.py, ml_scorer.py, hybrid_scorer.py          (Part 1 scoring pipeline)
    synthetic_training_corpus.py, text_generation.py,
    red_flag_template_bank.py                            (generation machinery)
engine/
  real_scorer.py           score_real_patient() -- THE entry point
  real_ml_pipeline.py      5-class model, monotonic aux, feature builders
  real_rules_engine.py     deterministic real-schema safety net (BUS03 floor)
  conformal.py             split-conformal + resolve_acuity() tier logic
  modeling.py              shared monotonic-constraint + cost-threshold helpers
  train_and_persist.py     train once -> models/*.joblib
  train_final_submission.py  train on all 80k -> submission.csv
  validate.py              full validation harness -> docs/VALIDATION_REPORT.md
  cv_predictions.py        out-of-fold CV predictions (verifiable accuracy)
  cost_threshold.py / cost_threshold_real.py / monotonic_check.py  standalone validators
  nlp_assertion.py         pyConTextNLP assertion-aware red-flag extraction (LIVE)
  thresholds.py            age-stratified vital bands -- LOAD-BEARING for real path
  rules_engine.py          red-flag patterns -- LOAD-BEARING for real path
  queue_surge.py           priority queue + aging + uncertainty bump + surge
  bus_accident_scenario.py scripted mass-casualty cohort
  audit.py                 append-only JSON-lines audit log
tests/                     60 tests
docs/VALIDATION_REPORT.md  full validation writeup
```

**Do not move** `data/schema.py`, `engine/thresholds.py`, `engine/rules_engine.py` — all
three are imported by the *real* pipeline (`real_rules_engine.py`, `real_data_loader.py`,
`real_ml_pipeline.py`, `validate.py`), despite looking like synthetic-era files.

---

## 9. The BUS03 finding (the strongest argument in the deck)

Patient **BUS03** — 78F, anticoagulated (`hx_coagulopathy` + `hx_atrial_fibrillation`),
minor head bump, entirely reassuring vitals. The 84%-accurate ML model alone predicts
**ESI 4**. The deterministic rules floor rescues it to **ESI 2**: an anticoagulated
head-strike carries intracranial-bleed risk early vitals cannot show.

This is a real-data reproduction of a failure a synthetic case (P07) predicted, and it
mirrors the Epic Sepsis Model's external-validation collapse (Wong et al., *JAMA Intern
Med* 2021: 33% sensitivity, AUC 0.63). It is the concrete evidence for why the
architecture is hybrid rather than a single model.

---

## 10. Known limitations / open items

**Documented honestly in the README — do not quietly "fix" by hiding:**

1. **The rules floor over-fires on `chief_complaint_raw`.** Measured in
   `docs/VALIDATION_REPORT.md` §A5/B5: fires on ~60–67% of patients, collapsing
   full-pipeline accuracy from 0.845 to 0.309 via over-triage. It is correctly scoped for
   a *rich hand-written nurse note* (where BUS03 works), wrong for the templated
   training-corpus complaint field. `submission.csv` therefore uses the ML point
   prediction. **This is the most important unresolved technical item** — the rules engine
   needs retuning or restricting to genuine free-text before the floor-enhanced pipeline
   is production-usable.

2. **`triage_acuity` is a dataset label, not clinically validated ground truth.** Not a
   medical device.

3. **Static-snapshot data.** No true longitudinal deterioration; only queue-sim
   re-assessment triggers and one scripted worsening example. Roadmap: multi-timepoint
   trend layer (never built).

4. Queue-aging constants and the 1:10 cost ratio are prototype placeholders.

**Deferred / not built:**
- Multi-timepoint trend data layer
- Nurse intake form: working ("Add walk-in" popover) but missing inline range-validation
  errors and the addendum's derived meta-fields
- Dedicated `test_nlp_assertion.py` / `test_monotonic.py` (logic validated via `__main__`
  self-tests instead)
- Dashboard assertion-highlighting + legacy-regex-vs-NLP toggle panel
- BUS09 "anxious" rule tightening — the low-pain-vs-distress rule fires on the word
  *anxious*, mild over-triage. Left as-is (escalation-biased by design). **User's call.**

**Cannot be done by an agent:**
- Demo video (README has a placeholder + shot-list)
- `git push` (outward-facing; needs `--force`, see §2)

---

## 11. Unreported audit — patient-requirement tagging drift

An audit was run but never written up. Findings, verified:

The brief requires 15–20 records, >=1 ambiguous, >=1 pediatric or geriatric, >=1
zero-history. `data/synthetic_patients.py` has **18 patients, all tagged**. But the
docstring's category lists **undercount vs the actual data**:

| Category | Tagged | Actually true in the data |
|---|---|---|
| ambiguous | P03, P09, P18 (3) | — (no structural field) |
| pediatric | P02, P08, P14 (3) | P02, P08, P14 (3) ✓ |
| geriatric | P03, P07, P13 (3) | P03, P07, P13, **P17** (4) |
| zero-history | P04, P14 (2) | P02, P04, **P09, P11**, P14, **P18** (6) |

So P17 is geriatric by `age_band` but untagged, and 4 patients are zero-history by
`is_zero_history` but untagged. The requirement is still *met* — this is a completeness
drift in the tagging convention, not a failure.

**Bigger gap:** `demo.py` no longer surfaces these categories at all (it runs the real
pipeline). A judge running the demo without reading source **cannot see** the brief's
patient requirements are satisfied. Only `python data/synthetic_patients.py` prints them.
That's "technically satisfied" vs "demonstrably satisfied". Nothing has been changed —
awaiting a decision.

---

## 12. Working style that has worked here

- **Verify before acting.** Multiple audits handed to this project were from a parallel
  build and were substantially wrong about this repo. Always check actual file contents.
- **Never adjust a number to force a match with a spec.** Report the divergence.
- **Nothing gets deleted, only moved** (`git mv`, so history follows).
- Run the real thing rather than describing it — Streamlit work is verified with
  `streamlit.testing.v1.AppTest`, which catches real render errors.
- Long jobs go to background + Monitor; model training is ~90s, full validation ~10min.
