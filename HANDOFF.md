# PatientTriage.ai — Handoff

Context transfer for continuing this project in a fresh session. Written 2026-08-31;
updated 2026-09-01 (synthetic-harness removal, §13) and 2026-09-02 (architecture
walkthrough notebook, §14; 24h shift simulation, §15; rules-floor retune, §16; the
five-tab dashboard build + owner's "fix all" pass — round-2 retune, event-driven
queue, surge control — §17). State verified against the working tree, not from
memory. Last commit `48b1622`; **§13 through §17 are all in the working tree, not
yet committed.**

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

**The Part 1 synthetic layer no longer exists in the repo** — see §13. Everything now
runs on the provided CSVs. The specs still describe it; the code does not.

---

## 2. Repo location and git

```
D:\Github\Accenture_challenge\        <- repo root (the project IS the repo root)
```

- Branch `main`, **27 commits**, remote `https://github.com/i-amey/triageAI.git`
- **5 commits unpushed**, plus the uncommitted §13-§16 work. Pushing needs `--force`:
  the remote has 2 unrelated commits ("done", "2nd") from before the repo was restructured.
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
        app.py (5-tab dashboard) / demo.py / bus_accident_scenario.py / tests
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

## 5. Datasets

Four provided CSVs in `data/` (~36 MB, gitignored, not in the repo):

| File | Rows | Cols | Role |
|---|---|---|---|
| `train.csv` | 80,000 | 40 | labelled encounters (`triage_acuity`) |
| `test.csv` | 20,000 | 37 | unlabelled holdout (no acuity / disposition / LOS) |
| `patient_history.csv` | 100,000 | 26 | `patient_id` + 25 `hx_*` flags |
| `chief_complaints.csv` | 100,000 | 3 | `chief_complaint_raw` + system |

Verified: `train ∪ test` patient_ids **exactly equal** the 100,000 ids in both side
tables, with zero train/test overlap. Label distribution in train — ESI 1: 3,222 ·
2: 13,439 · 3: 28,921 · 4: 23,020 · 5: 11,398.

Derived and committed: `data/dashboard_sample.csv` (50 rows from test.csv, wide-joined).
Runtime artifact: `data/live_feed.jsonl`.

The only remaining hand-written cohort is `engine/bus_accident_scenario.py` —
**10 real-schema records**: BUS01–BUS09 plus `INCIDENTAL01`, the unrelated walk-in
arriving mid-surge. It is a scripted scenario, not a training or evaluation set.

---

## 6. Validated numbers (this repo's actual measurements)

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
| Monotonic sweep, 25 boundary rows (HR / RR / SpO2) | constrained **0 / 0 / 0** violations vs unconstrained **31 / 32 / 43**, same 0.9948 accuracy |
| ConText vs regex baseline, nurse-note phrasings | **6/6 vs 3/6** |
| Full pipeline w/ rules floor, after the §16+§17 retunes | 0.582 exact / 0.376 over-triage / 33.2% firing (was 0.309 / 0.673 / 66.5%) |
| pytest | **102/102** |

> **Warning about spec numbers.** The Part 3 spec quotes 84.27% / 99.81% and cost
> 522/1149/465. This repo measures 84.53% / 99.79% and 589/1150/515. The gap is
> sklearn-1.9/platform variance, **not** a bug. A separate parallel build of this project
> exists with slightly different numbers — if someone hands you an audit citing the spec
> figures, verify against this repo before acting. Do not adjust code to force a match.

> **Numbers that used to be here and no longer reproduce** (their fixtures were deleted
> in §13): rules engine 17/18 vs hand labels, hybrid 17/18 never-under-triaged, synthetic
> conformal coverage 78.5/89.2/94.1%, and the NLP assertion benchmark **95.9% vs 82.5%**
> over 300 generated notes. All four were real measurements at the time. Do not re-quote
> them as reproducible; the monotonic and ConText rows above are what replaced them.

---

## 7. Environment quirks — these bit us, they will bite again

1. **Windows Smart App Control is ENFORCED on the dev machine.** It blocks spaCy's
   unsigned compiled `.pyd`, so **medspaCy cannot load** — even though the Part 2 spec
   names it. `engine/nlp_assertion.py` uses **pyConTextNLP** instead (Chapman's original
   ConText reference implementation: same algorithm, pure Python, no compiled deps).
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

7. **The venv now contains packages that are NOT in `requirements.txt`.**
   `nbformat`, `nbconvert` and `ipykernel` were installed to build and execute the §14
   notebook. They are docs-only and were deliberately left out of `requirements.txt` so
   the runtime install stays lean — which means a fresh clone can open the notebook's
   saved outputs but cannot re-execute it without installing them first. If that trips
   someone up, the fix is a separate `requirements-dev.txt`, not adding them to the main
   file. **Awaiting a decision.**

8. **Source files have mixed CRLF/LF line endings.** A line-index edit that splits on
   `\r\n` will silently corrupt the wrong lines. Edit by exact string match. And never
   let a Python string layer interpret escapes inside code you are writing into a file —
   a single-backslash `\n` inside an f-string you are generating becomes a real newline
   and you get unterminated string literals. Write the block to a file verbatim and
   splice it. This cost a full restore-and-redo during §13.

---

## 8. How to run

Data files (`train.csv`, `test.csv`, `patient_history.csv`, `chief_complaints.csv`)
must be in `data/` — they are gitignored and not in the repo.

```bash
# one-click (Windows: double-click run.bat; elsewhere ./run.sh)
#   venv -> deps -> data check -> train if needed -> tests -> demo -> dashboard
run.bat

# or step by step
python engine/train_and_persist.py      # once -> models/*.joblib (~90s)
python data/make_dashboard_sample.py    # once -> data/dashboard_sample.csv (committed)
streamlit run app.py                    # five-tab dashboard (theme: .streamlit/config.toml)
python demo.py                          # CLI walkthrough
pytest                                  # 102 tests

# read-only architecture explainer (see §14) -- needs the docs-only deps:
#   pip install nbformat nbconvert ipykernel
jupyter notebook docs/architecture_walkthrough.ipynb

# 24h ED shift simulation (see §15) -- ~30s, writes simulation/out/
python simulation/ed_shift_simulation.py --n 300 --seed 42

# standalone validators (all real-data now)
python engine/monotonic_check.py        # constrained vs unconstrained sweeps (~2 min)
python engine/cost_threshold_real.py    # Elkan vs TunedThresholdClassifierCV
python engine/nlp_assertion.py          # ConText vs regex baseline + the scoping finding
python engine/conformal.py              # resolve_acuity() tier behaviour
python engine/queue_surge.py            # queue aging / surge / uncertainty bonus

# generated outputs (gitignored)
python engine/train_final_submission.py # -> submission.csv (patient_id, score)
python engine/cv_predictions.py         # -> cv_predictions*.csv (OOF, verifiable)
python engine/validate.py --cv          # -> docs/VALIDATION_REPORT.md
```

**Dashboard demo:** the queue starts empty. On the **Mass-casualty demo** tab pick
10–40 casualties and press **Start replay** — they arrive one at a time on the **Live
board** tab (speed slider 2–10s per scenario minute), each scored on arrival, queue
re-projected every 2s. Sidebar has the treatment-bay slider and the ×1/×2/×3
arrival-volume stress; walk-ins go in on the **New patient** tab.
`feed_bus_accident.py` is an optional external producer for the same feed.

---

## 9. Repo layout

```
app.py                     Streamlit dashboard, five tabs: live board / new patient /
                           mass-casualty demo (10-40) / model validation / audit trail
demo.py                    real-pipeline CLI walkthrough
feed_bus_accident.py       optional external feed producer
run.bat / run.sh           one-click launcher
data/
  schema.py                AgeBand + Vitals -- LOAD-BEARING for engine/thresholds.py
  real_data_loader.py      join train/history/complaints, stratified 60/20/20 split
  make_dashboard_sample.py 50 rows from test.csv -> dashboard_sample.csv (committed)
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
  cost_threshold_real.py / monotonic_check.py   standalone real-data validators
  nlp_assertion.py         pyConTextNLP assertion-aware red-flag extraction (LIVE)
  thresholds.py            age-stratified vital bands -- LOAD-BEARING for real path
  rules_engine.py          shared red-flag patterns + _text_matches -- LOAD-BEARING
  queue_surge.py           priority queue (event-driven admission since §17) + aging +
                           uncertainty bump + surge + deterioration re-assessment trigger
  bus_accident_scenario.py scripted mass-casualty cohort (10 real-schema records)
  audit.py                 append-only JSON-lines audit log
tests/                     102 tests (§17 added test_queue_surge.py and
                           test_dashboard_panels.py)
docs/VALIDATION_REPORT.md  full validation writeup (all real-data; unchanged by §13)
docs/architecture_walkthrough.ipynb
                           executed read-only explainer of the two layers and how
                           resolve_acuity() joins them -- see §14
simulation/ed_shift_simulation.py
                           24h discrete-event ED shift over real test.csv rows,
                           scored through score_real_patient() -- see §15
simulation/out/            event_log.csv + summary.md (gitignored build artifacts)
.streamlit/config.toml     dashboard theme -- the Manchester/START triage tag colours
```

**Do not move** `data/schema.py`, `engine/thresholds.py`, `engine/rules_engine.py` — all
three are imported by the real pipeline (`real_rules_engine.py`, `real_data_loader.py`,
`real_ml_pipeline.py`, `validate.py`). `rules_engine.py` is now only the shared pattern
lists plus `_text_matches`; `real_rules_engine.py` imports exactly those three names.

---

## 10. The BUS03 finding (the strongest argument in the deck)

Patient **BUS03** — 78F, anticoagulated (`hx_coagulopathy` + `hx_atrial_fibrillation`),
minor head bump, entirely reassuring vitals. The 84%-accurate ML model alone predicts
**ESI 4**. The deterministic rules floor rescues it to **ESI 2**: an anticoagulated
head-strike carries intracranial-bleed risk early vitals cannot show.

It mirrors the Epic Sepsis Model's external-validation collapse (Wong et al., *JAMA Intern
Med* 2021: 33% sensitivity, AUC 0.63). It is the concrete evidence for why the
architecture is hybrid rather than a single model. Verified end-to-end by
`tests/test_real_rules_engine.py` and `tests/test_real_scorer.py`, and printed by
`demo.py` section 2.

---

## 11. Known limitations / open items

**Documented honestly in the README — do not quietly "fix" by hiding:**

1. **The rules floor over-fires — but NOT because of `chief_complaint_raw`.**
   The over-firing itself is confirmed: `docs/VALIDATION_REPORT.md` §A5/B5 measures a
   ~60–67% firing rate and full-pipeline accuracy collapsing from 0.845 to 0.309 via
   over-triage, and §15's simulation independently reproduces 59.7% on its 300-patient
   sample. `submission.csv` therefore still uses the ML point prediction. **This remains
   the most important unresolved technical item.**

   **The attribution was wrong, and this was corrected on 2026-09-02.** This document and
   `README.md` both blamed the templated `chief_complaint_raw` field. Measured directly
   over 2,000 `test.csv` rows (rerun the diagnostic from §15):

   | rule | firings | share |
   |---|---|---|
   | high-risk chronic Hx tightening (Step 5) | 1,115 | 47% |
   | abnormal-vitals accumulation (Step 4) | 612 | 26% |
   | critical vitals (Step 1) | 379 | 16% |
   | `mental_status_triage 'unresponsive'` | 86 | 4% |
   | GCS <= 8 hard floor (Step 0) | 56 | 2% |
   | **all text-driven rules combined** | **124** | **5.2%** |

   Withholding the complaint text entirely changes the final rules acuity on only
   **68 of 2,000 rows (3.4%)**. The dominant driver is **Step 5, the high-risk chronic Hx
   tightening** — it subtracts a level whenever any of 10 `hx_*` flags is set and acuity
   is already >= 3, and most patients carry at least one of those flags.

   **Two retunes were carried out on 2026-09-02 — see §16 and §17.** Round 1: Step 5
   gained an acute-finding guard, Step 4's ESI-3 rung moved to `abnormal >= 2`
   (66.5% → 43.7% firing, 0.309 → 0.492 exact). Round 2 (owner-authorized "fix all",
   driven by a per-rule binding diagnostic): Step 5 removed entirely, Step 4 collapsed
   to one `abnormal >= 3 → ESI 3` rung — firing 33.2%, exact **0.582**, over-triage
   0.376, under-triage still ~half of ML-alone. Still below ML-alone (0.838), so
   `submission.csv` continues to use the ML point prediction. **What remains is a
   design tension, not a bug:** the residual gap is the deliberately-kept clinical
   rules (critical vitals, GCS, unresponsive, text life-threats) that the dataset
   labels punish — see VALIDATION_REPORT A5 for the binding table. Closing it further
   means either retuning `engine/thresholds.py`'s CRITICAL bands against the labels or
   accepting the clinical posture; that is a clinical-governance call, not a tuning
   one. Restricting ConText to genuine free-text remains correct on its own merits but
   is worth ~3% of rows and is not the fix.

   The stale attribution has been corrected in `README.md` and in all four
   `docs/VALIDATION_REPORT.md` locations.

2. **`triage_acuity` is a dataset label, not clinically validated ground truth.** Not a
   medical device.

3. **Static-snapshot data.** No true longitudinal deterioration. The repeat-vitals
   re-assessment trigger (`queue_surge.simulate_deterioration_trigger`, demonstrated on
   BUS05 in `demo.py`) is a scripted worsening, not observed trend data. Roadmap:
   multi-timepoint trend layer (never built).

4. Queue-aging constants and the 1:10 cost ratio are prototype placeholders.

**Deferred / not built:**
- Multi-timepoint trend data layer
- ~~Nurse intake form: missing inline range-validation and derived meta-fields~~
  **Built 2026-09-02** (§17): full-page intake tab, live per-field range checks read
  out of `engine/thresholds.py` by sweeping its own classifiers, and a derived
  feature-vector preview straight from `row_to_feature_dict()`
- ~~Dashboard assertion-highlighting + regex-vs-ConText toggle panel~~ **Built 2026-09-02** (§17)
- The §14 notebook covers the scoring path only. Nothing yet walks through training or
  the audit trail in the same read-only way (the queue/surge side is now exercised by
  §15's simulation, though not explained cell-by-cell).
- ~~BUS09 "anxious" rule tightening~~ **Fixed 2026-09-02** (§17): "anxious" removed from
  the Step 6 pattern list — an emotional state is not an observed physical
  contradiction of a low pain score. BUS09's floor no longer fires; its final acuity
  is unchanged (ESI 3, from the ML + conformal uncertainty escalation).

**Cannot be done by an agent:**
- Demo video (README has a placeholder + shot-list)
- `git push` (outward-facing; needs `--force`, see §2)

---

## 12. Working style that has worked here

- **Verify before acting.** Multiple audits handed to this project were from a parallel
  build and were substantially wrong about this repo. Always check actual file contents.
- **Never adjust a number to force a match with a spec.** Report the divergence.
- Run the real thing rather than describing it — Streamlit work is verified with
  `streamlit.testing.v1.AppTest`, which catches real render errors.
- Long jobs go to background + Monitor; model training is ~90s, full validation ~10min.
- The old rule "nothing gets deleted, only moved" was **retired by user instruction** in
  §13. Deletions go through `git rm`, so history still holds every removed file.

---

## 13. The synthetic-harness removal (2026-09-01)

User instruction: remove everything that processes the synthetic fixtures, and run the
project on `train.csv` and the other provided CSVs only.

**Deleted** (recoverable via `git show 48b1622:<path>`):
- `data/synthetic_patients.py` — the 18 hand-crafted patients P01–P18
- `data/legacy_synthetic/` — all 7 files: `features.py`, `ml_scorer.py`,
  `hybrid_scorer.py`, `synthetic_training_corpus.py`, `text_generation.py`,
  `red_flag_template_bank.py`, `README.md`
- `engine/cost_threshold.py` — the synthetic twin of `cost_threshold_real.py`
- `tests/test_hybrid_scorer.py` — tested the deleted synthetic scorer

**Slimmed** (dead once the synthetic path went):
- `engine/rules_engine.py` — 159 lines removed. `rules_based_acuity()` and the pattern
  lists only it used are gone; what remains is `MODERATE_CONCERN_PATTERNS`,
  `HEAD_STRIKE_PATTERNS`, `_text_matches` — exactly what `real_rules_engine.py` imports.
- `data/schema.py` — `PatientRecord` removed (only `rules_based_acuity` and the deleted
  fixtures used it). `AgeBand` and `Vitals` stay; both are load-bearing.
- `engine/audit.py` — `record_recommendation()` (the Part 1 log shape) removed;
  `record_real_recommendation()` is the only recommendation writer now.
- `engine/conformal.py` — `evaluate_conformal()` + `_three_way_split_arrays()` removed;
  the shared split-conformal helpers the real pipeline uses are untouched.

**Ported to real data rather than deleted** (they carried brief requirements):
- `engine/monotonic_check.py` — now trains on the canonical seed-42 split and sweeps 25
  **near-decision-boundary** held-out encounters. The first version swept from
  `X_test[0]`, a row already saturated at P=1.0 where nothing can move — it reported 0
  violations for *both* models, proving nothing. Boundary rows give the real result:
  constrained 0/0/0 vs unconstrained 31/32/43.
- `engine/nlp_assertion.py` `__main__` — the labelled-note generator is gone, so there is
  no assertion ground truth left to score against. It now (a) runs over the 4,979 distinct
  real `chief_complaint_raw` strings and shows the disagreements are the template's
  trailing clause, which is *why* ConText is scoped to the note, and (b) checks six
  nurse-note phrasings where ConText scores 6/6 against the baseline's 3/6.
- `engine/queue_surge.py` — `simulate_deterioration_trigger()` now takes a real-schema
  dict and re-scores through `score_real_patient()`. Its `__main__` needs no patient
  fixture at all (queue mechanics only need ids, arrival times and an acuity each).
  Wired into `demo.py` on **BUS05**, which genuinely escalates ESI 3 -> 2 on repeat
  vitals — INCIDENTAL01 was tried first and does not move.

**Tests: 60 -> 62.** `test_rules_engine.py` was rewritten from "17/18 vs hand labels" to
pinning the surviving matcher (head-strike and moderate-concern phrasings fire, unrelated
notes don't, the word-bounded LOC pattern doesn't match "local"). Two `test_audit.py`
tests were repointed from the deleted `record_recommendation` to
`record_real_recommendation`.

**Verified after the change:** 62/62 pytest · `compileall` clean over every source file ·
`demo.py` end-to-end · `AppTest` renders `app.py` with 0 exceptions · all five module
self-tests run · `monotonic_check.py` reproduces the 0.9948 aux-model accuracy.

**Consequences to be aware of:**

1. Four previously-documented numbers no longer reproduce — listed in §6.
2. **The brief's patient-record requirement is no longer demonstrable from this repo.**
   It asked for 15–20 records with at least one ambiguous, one pediatric or geriatric, and
   one zero-history case; `data/synthetic_patients.py` was the artifact that satisfied it,
   and it is gone. The bus cohort is 10 records and is not tagged against those
   categories. If a judge asks to see that requirement met, the fix is to sample ~18 rows
   from `train.csv` spanning those categories — real data, so it stays within the
   instruction — but **this has not been done and is awaiting a decision.**
3. `docs/VALIDATION_REPORT.md` needed no edits — every section in it was already
   real-data. README was updated to match §6 and the new file layout.

---

## 14. The architecture walkthrough notebook (2026-09-02)

User instruction: verify the current layer separation first, then build a **read-only**
explainer notebook. Explicitly *not* a refactor — no production `.py` was to be modified,
merged or restructured, `score_real_patient()` stays the single entry point, and the
`min(rules, ml)` escalation-only invariant stays untouched.

### What was verified before anything was written

- `real_ml_pipeline.py` and `real_rules_engine.py` are **separate files and neither
  imports the other**. Confirmed from actual imports, not from this document.
- `conformal.py` imports only `numpy` and `mapie` at module level, so `resolve_acuity()`
  takes plain ints and **structurally cannot** reach back into either layer.

Three refinements to the architecture picture in §3, worth carrying forward:

1. **`conformal.py` is not only the combiner.** It also holds the shared split-conformal
   machinery (`fit_split_conformal`, `prediction_sets`, `coverage_stats`) that
   `real_ml_pipeline.py` imports at line 22. That edge exists for *fitting calibrators*
   during training, not for combining at scoring time.
2. **Importing `real_ml_pipeline` does not get you a trained model.** At scoring time the
   estimator and calibrators come from `models/*.joblib` via `load_artifacts()`
   (`real_scorer.py:49-51`); `real_ml_pipeline` supplies only the feature contract
   (`row_to_feature_dict`, `FEATURE_COLUMNS`).
3. **`score_real_patient()` is the single *recommendation* path, but not the only caller
   of the two layers.** `validate.py:158-159` and `269-270` call `real_rules_acuity` +
   `resolve_acuity` directly for the batch harness, because it needs vectorised
   `model.predict` over thousands of rows. It routes through the same `resolve_acuity`,
   so the invariant is preserved. Tests also call both layers directly, by design.

### The notebook

`docs/architecture_walkthrough.ipynb` — 31 cells (15 markdown, 16 code), executed end to
end with `nbconvert`: **0 errors, execution counts 1–16, every cell has output.**

Sections: the ML side → the rules side → how `resolve_acuity()` combines them → a proof
that the notebook matches the engine.

**Three pinned worked encounters.** Do not change these ids casually — the markdown
narrative is written around their exact numbers:

| id | ML | conformal set | rules | final | true | why it is there |
|---|---|---|---|---|---|---|
| `BUS03` | 4 | `{4}` confident | **2** | **2** | — | the rules floor is the only thing that catches it |
| `TG-00AI75ZHP` | 2 | `{2}` confident | 2 | 2 | 2 | both layers agree independently — the common case |
| `TG-02JZQRF9X` | 4 | `{3,4}` ambiguous | **5** | **2** | 3 | uncertainty escalation, the other half of `resolve_acuity()`. Rules was 4 before the §16 retune; it now finds nothing, so the conformal set is the only signal doing work. Narrative updated to match. |

The two `TG-` rows are real labelled encounters from `train.csv`, both in the **held-out**
slice of the canonical seed-42 split — the notebook asserts that, so their
`triage_acuity` is an independent check. `BUS03` comes from `BUS_ACCIDENT_PATIENTS` and
has no dataset label.

### How it is kept honest

- Every code cell calls the **real** functions. Nothing is paraphrased or reimplemented.
- It imports `real_scorer._feature_frame` (private, deliberately) so the feature-building
  step cannot drift from what `score_real_patient` actually does.
- It uses `inspect.getsource()` to *display* `resolve_acuity()` and rules step 4c rather
  than describing them, so those cells can never go stale.
- Section 4 re-runs all three encounters through `score_real_patient()` and **asserts**
  every hand-derived value matches, plus asserts
  `final <= min(ml_point, rules_acuity, *prediction_set)`. **If the notebook ever
  disagrees with the engine, that cell fails** instead of quietly misleading a reader.

### One finding worth carrying into the deck

The BUS03 story is stronger than §10 states. The model does not merely get her wrong — it
puts **77% on ESI 4**, and the conformal prediction set agrees with it (`{4}`, singleton,
`confident`). The uncertainty machinery does not flag her at all. **Conformal prediction
is not a substitute for a deterministic safety rule**, and this is the evidence.

### Rebuilding / re-executing it

```bash
pip install nbformat nbconvert ipykernel          # docs-only, NOT in requirements.txt (§7.7)
cd docs && python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=900 architecture_walkthrough.ipynb
```

Needs `data/*.csv` and `models/` present; takes ~1 minute (`load_joined()` reads all three
CSVs). The notebook finds the repo root by walking up for `engine/`, so it runs from
`docs/`, from the repo root, or from an IDE with any working directory.

**Nothing in `engine/`, `data/`, `app.py` or `demo.py` was touched.** `git status` after
this work is identical to the end of §13, plus the one new notebook file. 62/62 tests
still pass.

---

## 15. The 24-hour shift simulation (2026-09-02)

`simulation/ed_shift_simulation.py` — a discrete-event ED shift driven by the real
scoring path. Samples N real encounters from `test.csv` (joined to history + complaints),
generates arrivals over 24h from a non-homogeneous Poisson process, scores each patient
through `score_real_patient()` **on arrival**, queues them with `queue_surge`'s
priority/aging/uncertainty mechanics, and holds a treatment bay for a sampled LOS.

```bash
python simulation/ed_shift_simulation.py --n 300 --seed 42     # ~30s
python simulation/ed_shift_simulation.py --n 20 --bays 3       # smoke test
python simulation/ed_shift_simulation.py --coverage 0.80       # exercises empty sets
```

Outputs `simulation/out/event_log.csv` (one row per patient per arm) and
`summary.md`. Both are gitignored. The simulation points `audit.LOG_PATH` at
`simulation/out/sim_audit_log.jsonl` so a 300-patient run does not flood the shared
append-only log.

### Why a new event loop instead of extending `queue_surge.simulate_queue()`

`simulate_queue` **does** already model bay occupancy and service completion —
`server_free_at`, `SERVICE_MINUTES`, and bays freeing in `try_admit`. Three things
blocked reusing it directly:

1. **Service completions are not events.** `try_admit(now)` is called only at *arrival*
   times, so a bay that frees at t=50 with the next arrival at t=90 sits idle for 40
   minutes. Harmless with dense arrivals; over a 24h shift with a 7.3x peak-to-trough
   curve it systematically overstates waits.
2. **No mid-wait re-scoring hook** — `acuity_map` is fixed at call time, so a
   deterioration cannot feed back into queue order.
3. It needs every patient and every score upfront, which conflicts with scoring on arrival.

`simulate_queue` was left untouched at the time; the new loop *imports*
`SAFE_WAIT_MINUTES`, `_effective_priority()` and `simulate_deterioration_trigger()` from
it. **No simpy** — a heapq loop was enough, and a new dependency would worsen §7.7.
*(Update 2026-09-02, §17: flaw 1 — admission only at arrival times — was subsequently
fixed inside `simulate_queue` itself; flaws 2 and 3 still justify this separate loop.)*

### Assumptions (invented — `test.csv` has no arrival time, LOS or disposition)

Same category as the queue-aging constants in §11.4. They are stated in the module
docstring **and** echoed into every generated report.

- **Arrival curve** — 24 hourly relative rates, 7.3x peak-to-trough, trough 04:00,
  midday peak 11:00, second evening peak 20:00. Shaped to resemble published ED
  patterns; not fitted to anything.
- **LOS** — lognormal per acuity, medians ESI1–5 = 300/240/180/105/70 min, sigma
  0.45–0.55. Deliberately *not* `queue_surge.SERVICE_MINUTES` (45/35/25/15/10), which
  models time-with-physician rather than bay occupancy.
- **Deterioration** — P=0.15 that a patient breaching their safe-wait ceiling actually
  deteriorates. The trigger applies a *fixed* worsening, so firing it on every long
  waiter would escalate nearly all of them.
- **Bays** — `--bays auto` sizes to 85% target utilisation from N and the LOS mix:
  15 / 45 / 74 bays at N=100 / 300 / 500.

### The three arms

| arm | what it does |
|---|---|
| `complaint` | passes `chief_complaint_raw` as the note — **what ships today** |
| `suppressed` | withholds the complaint text from the rules layer |
| `ml_only` | same ML point + conformal set, re-resolved with `safety_floor=None` — what `submission.csv` does |

All three use identical patients, arrival times and LOS draws, so every delta is
attributable to the scoring decision rather than sampling noise. `ml_only` calls the real
`resolve_acuity()` with no floor — nothing is reimplemented and `score_real_patient` is
not modified.

> The `suppressed` arm was designed to price §11.1's over-firing and turned out to be
> **nearly a no-op** (3.4% of rows). That negative result is what produced the §11.1
> correction above. `ml_only` was added afterwards because it is the contrast that
> actually prices the safety net. Keep both — the null result is the evidence.

### Results at N=300, seed 42, 45 bays

Numbers below are **after** the §16 retune; the pre-retune figures are in brackets.

| metric | `complaint` | `suppressed` | `ml_only` |
|---|---|---|---|
| rules floor fired | 113 [179] | 96 [171] | 0 |
| mean acuity at arrival | 2.68 [2.42] | 2.79 [2.49] | 3.19 |
| ESI 1–2 patients | 152 [183] | 135 [175] | 78 |
| mean wait (min) | 206.7 [245.4] | 185.6 [231.7] | 99.5 |
| p90 wait (min) | 710.6 [831.8] | 666.4 [806.5] | 365.3 |
| safe-wait breaches | 211 [230] | 201 [228] | 141 |
| total bay-hours | 1128.9 [1201.4] | 1096.2 [1181.8] | 979.2 |
| peak queue | 98 [103] | 95 [103] | 62 |

**The headline is a capacity finding.** The shipped pipeline demands **1,129 bay-hours
against 1,080 available** (45 bays x 24h) — it still does not fit in the shift, though the
retune cut the overshoot from 121 bay-hours to 49. `ml_only` needs 979 and does fit. The
deterministic safety net costs roughly **150 bay-hours/day and +107 min mean wait** on
this sample (was 222 and +146). That is the BUS03 trade-off priced in beds rather than in
accuracy points, and it is the number the deck needs.

### Things that will confuse a reader (already annotated in the report)

- **Empty conformal sets are 0 at the default `--coverage 0.90`** — the persisted
  calibrators measure a 0.0% empty-set rate there and 8.8% at 0.80. Senior-review
  escalations are zero *by construction*, not because the path is broken. Use
  `--coverage 0.80` to exercise it.
- **ESI 1's safe-wait ceiling is 0 minutes**, so any wait at all counts as a breach for
  that row. Read it as "not seen instantly".
- **Bay-hours demanded > capacity, yet utilisation reads 74%** — utilisation is measured
  *inside* the 24h window, the shift **starts empty** (cold start, not steady state), and
  work admitted late runs past the horizon uncounted.
- Per-acuity tables key on `acuity_at_admission` (post-deterioration); the comparison
  table uses `acuity_at_arrival`. That is why ESI 1 shows 83 in one and 77 in the other.

### Verification

Every figure in `summary.md` was recomputed independently from `event_log.csv` and
matched exactly. Structural checks that also pass: all patients admitted, no negative
waits, `departure == bay_assigned + los` for every row, and identical arrival times
across arms. Validated at N=20/3 bays, N=100, N=300 and N=500.

**Nothing in `engine/`, `data/`, `app.py` or `demo.py` was modified.** The only edits
outside `simulation/` are this document and one `.gitignore` entry (verified with
`git check-ignore`). 62/62 tests still pass.

---

## 16. The rules-floor retune (2026-09-02)

The first change to production safety-critical code in this run of work. §11.1's corrected
attribution identified the target; this section is what was done about it.

### What changed, in `engine/real_rules_engine.py`

Two edits, nothing else. `score_real_patient()`, `conformal.py` and the escalation-only
invariant were not touched — `validate.py` re-confirms *"all moves toward more urgent: True"*.

**Step 5 — chronic-history tightening.** The guard was `hr_hits and acuity >= 3`. Because
lower ESI means *more* urgent, `>= 3` also matches ESI 5, so chronic history alone
escalated patients with no findings at all. 660 of its 1,115 firings (59%) were ESI 5 → 4
on someone with zero abnormal and zero critical vitals, and 86% of patients carry at least
one of its ten `hx_*` flags. It now additionally requires a concurrent acute finding:

```python
has_acute_finding = (critical + abnormal) >= 1
if hr_hits and has_acute_finding and acuity >= 3:
```

**Step 4 — vitals accumulation.** The ESI-3 rung moved from `abnormal >= 1` (fired on
56.5% of patients) to `abnormal >= 2` (26.9%), via new named constants
`ABNORMAL_VITALS_FOR_ESI3 = 2` / `ABNORMAL_VITALS_FOR_ESI2 = 3`. The ESI-2 rung is
unchanged.

### Options considered and rejected

- **Require >= 2 of the ten flags.** Precondition 87.6% → 64.6%, but discrimination barely
  improves (P(ESI<=2) 0.225 → 0.245) and it leaves the ESI 5 → 4 branch intact.
- **Restrict to a "higher-risk" subset of the ten flags.** Rejected on the data: all ten
  sit in a 1.16–1.26x lift band over the 0.208 baseline, and the ranking is *inverted with
  prevalence* — the highest-lift flags are exactly the ~20%-prevalence ones, the lowest
  are the ~28% ones. That is a prevalence artifact, not a risk signal. Subsetting here
  would be fitting noise.
- **Also exclude baseline ESI 5 (`3 <= acuity <= 4`).** Measured: exact 0.502 vs 0.492,
  over-triage 0.456 vs 0.471, but under-triage 0.041 vs 0.038. Marginal gain, slightly
  worse in the dangerous direction. **Not applied** — it remains a one-line change if
  wanted.

> **A prediction that was wrong, recorded so nobody re-derives it.** The acute-finding
> guard was expected to eliminate *all* 660 ESI 5 → 4 firings "by construction", on the
> reasoning that anyone still at ESI 5 must have zero abnormal vitals. That held under the
> *old* Step 4. With Step 4 now requiring `abnormal >= 2`, a patient with exactly one
> abnormal vital stays at ESI 5 through Step 4, and Step 5 then sees an acute finding and
> bumps them to 4. **324 of those firings remain.** The two steps interact; changing one
> in isolation gives a different answer than changing both.

### Measured effect

`python engine/validate.py --cv`, A5 stratified sample n=3,202:

| | before | after |
|---|---:|---:|
| exact | 0.309 | **0.492** |
| within-1 | 0.771 | 0.854 |
| QWK | 0.473 | 0.653 |
| over-triage | 0.673 | 0.471 |
| **under-triage** | **0.018** | **0.038** |
| under >= 2 | 0.000 | 0.001 |
| floor changed acuity | 66.5% | 43.7% |

B5 on `test.csv`: rules more urgent than ML 60.0% → **35.1%**; final < ML point 64.2% →
**43.5%**. ML-alone is unchanged at 0.838 — the retune does not touch the model.

**Under-triage roughly doubled.** That is the error direction the whole architecture
exists to avoid, so it is stated plainly rather than buried: it is still less than half
ML-alone's 0.079, and under-by->=2 stayed at 0.001, but it is the real cost of the change
and the number to watch if Steps 4/5 are loosened further.

Firing counts over 2,000 `test.csv` rows: total rule firings 2,372 → **1,322**; patients
moved off the ESI-5 baseline 95.7% → **59.5%**. Step 5 1,115 → 455, Step 4 612 → 222;
critical-vitals, GCS, unresponsive and all text rules unchanged by construction.

### Downstream re-validation

- **pytest 62/62, no test needed updating.** Near-misses worth knowing:
  `test_gcs_9_is_not_auto_esi1` now yields a different acuity but only asserts the absence
  of a "deterministic floor" reason; the BUS03 tests route through Step 4c, untouched;
  `test_healthy_walk_in_stays_esi5` sets no `hx_*` flags.
- **Simulation** (§15) rerun; its table carries the new numbers with the old in brackets.
- **Notebook** (§14) re-executed: 0 errors, assertions pass. **BUS03 and TG-00AI75ZHP are
  unchanged** — the deck's headline story is intact. `TG-02JZQRF9X`'s rules acuity moved
  4 → 5 (Step 5 no longer fires on it); final acuity is still 2. Three markdown cells were
  rewritten to match, and the example arguably improved: with the rules layer contributing
  nothing, it is now a pure demonstration of conformal-set-driven escalation.

### Documentation corrected

The old `chief_complaint_raw` attribution was removed from all five locations:
`README.md` line 205, and `docs/VALIDATION_REPORT.md` §A5 prose, §A5 Consequence, §B5 and
the verdict table. §A5 now also carries the firing-breakdown table, so it is a citable
artifact rather than living only here. The A5/B5 tables show before-and-after columns.

### What this does NOT fix

At 0.492 exact the full pipeline is still far below ML-alone's 0.838, so `submission.csv`
still uses the ML point prediction and **§11.1 stays open**. Remaining candidates: the
critical-vitals rungs (Step 1, 379 firings, unchanged) and the `abnormal >= 3 -> ESI 2`
rung. Both were left alone deliberately — they are the rules that *should* fire, and
tightening them pushes directly on under-triage, which already doubled here.

---

## 17. The dashboard build + owner's "fix all" pass (2026-09-02, later session)

Everything below was verified by `pytest` (**102 passed**), `AppTest` (0 exceptions),
`demo.py` end-to-end, and the in-dashboard 40-patient replay.

**Dashboard (app.py + .streamlit/config.toml, UI only):**
- Five tabs: live board / new patient / mass-casualty demo / model validation / audit
  trail. Standard Manchester/START tag colours; one colour rule (the five hues mean
  clinical severity, violet = system action, gray = neutral).
- Curated queue board (not a spreadsheet): per-patient rows with acuity tag, vitals,
  model line (`ML → final`, set, tier, floor/senior-review chips), wait bar vs ceiling,
  filters, drill-down with decision path, regex-vs-ConText assertion panel,
  re-assessment (BUS05 trigger surfaced live) and the clinician decision form.
- Intake tab collects every raw field the engine reads (the four `num_*` utilisation
  counts were silently missing before) with live range checks swept out of
  `engine/thresholds.py`, plus a `row_to_feature_dict()` preview.
- Mass-casualty demo scales 10 → 40 (scripted cohort + real `dashboard_sample.csv`
  rows through the same `score_real_patient()`).
- Safe-wait breaches are now audited from the board (`wait_time_exceeded`, once per
  patient, suppressed under the what-if stress view); audit tab filters by event type.
- Sidebar "arrival volume stress" ×1/×2/×3 exposes `time_compression` — the brief's 3×
  surge requirement, previously reachable only from `queue_surge.py`'s self-test.

**Engine (owner-authorized "fix all"):**
- `queue_surge.simulate_queue`: service completions are now real events — a bay
  freeing between arrivals admits the next patient immediately instead of idling until
  the next arrival. Bus-scenario numbers are essentially unchanged (avg 9.8 min,
  4 breaches); the fix matters under sparse-arrival regimes (regression-tested in
  `tests/test_queue_surge.py`).
- Rules-floor round-2 retune (see §11.1 and VALIDATION_REPORT A5/B5): Step 5 removed,
  Step 4 collapsed to `abnormal >= 3 → ESI 3`, Step 6 no longer fires on "anxious"
  (BUS09). Firing 43.7% → 33.2%, fused exact 0.492 → 0.582, over-triage 0.471 → 0.376,
  under-triage still ~half of ML-alone. BUS03's rescue and every pinned clinical
  invariant survive (all pre-existing tests pass unmodified).
- `simulate_deterioration_trigger`'s scripted SBP drop is now −30 (was −22) so the
  repeat check crosses a genuine CRITICAL threshold (SBP < 90) rather than the removed
  accumulation rung; BUS05 still demonstrates ESI 3 → 2.

**Still open after this pass:**
- The 0.582 → 0.838 gap = the deliberately-kept clinical rules vs the dataset labels
  (see §11.1). Next lever is `engine/thresholds.py`'s CRITICAL bands — a clinical call.
- Queue-aging constants, `SERVICE_MINUTES`, safe-wait ceilings, 1:10 cost ratio:
  still prototype placeholders.
- `submission.csv` still uses the ML point prediction.
- Demo video; `git push` (needs `--force`) — human tasks.
