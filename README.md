# PatientTriage.ai

**An AI-assisted emergency-department triage engine, trained on the provided 80,000-encounter dataset.**
Round 2 deliverable for an Accenture-style case competition ("Nation with NaMo" format). This repo is the *prototype* track — a runnable engine + dashboard that scores real-schema patient encounters, quantifies its own uncertainty, and keeps a deterministic safety net and a clinician in the loop.

The brief's hard constraints drove every design decision:

- vital-sign thresholds differ by age — a single adult-calibrated model is a silent safety risk, so classification is **age-stratified** (`engine/thresholds.py`);
- data completeness at intake is wildly variable — missingness is a modelled signal, and prior-history availability is tracked separately (`has_history`);
- **under-triage is categorically worse than over-triage** — the engine is deliberately biased toward escalation under uncertainty, and that bias is *demonstrable* (see the bus-accident scenario), not just claimed;
- every recommendation is **explainable** (per-feature SHAP attributions) and **overridable** by a clinician, with an append-only audit trail and a named jurisdiction (US / HIPAA).

---

## Architecture

Three layers, combined one-directionally — nothing can push the recommendation *less* urgent except a logged clinician override.

```
              real-schema encounter  (age, vitals, GCS, mental status,
              hx_* flags, chief complaint / nurse note)
                              │
              ┌───────────────┴───────────────────┐
              ▼                                   ▼
 ┌──────────────────────────────┐   ┌────────────────────────────────────┐
 │  1. ML risk layer             │   │  2. Deterministic safety net        │
 │  engine/real_ml_pipeline.py   │   │  engine/real_rules_engine.py        │
 │  HistGradientBoosting, 5-class │   │  GCS<=8 -> ESI 1 floor              │
 │  masking augmentation (train)  │   │  age-stratified vital bands         │
 │  -> point ESI + class probs    │   │  anticoag-proxy Hx + head-strike    │
 │                                │   │    -> at least ESI 2 (bleed risk)   │
 │  split-conformal wrapper       │   │  life-threat / emergent symptoms    │
 │  engine/conformal.py           │   │    in the note via pyConTextNLP     │
 │  -> PREDICTION SET at 80/90/95%│   │    (assertion-aware: "denies chest  │
 │     coverage. set size is the  │   │    pain" does NOT escalate)         │
 │     uncertainty signal.        │   │  -> rules_acuity + reasons[]        │
 └───────────────┬──────────────┘   └────────────────┬───────────────────┘
                 └───────────────┬───────────────────┘
                                 ▼
              ┌──────────────────────────────────────────────┐
              │  3. resolve_acuity()  (engine/conformal.py)   │
              │  base = min(ml_point, prediction_set, floor)  │
              │  singleton set  -> trust it                   │
              │  >=2-class set   -> escalate one ESI level    │
              │  EMPTY set       -> escalate one level AND    │
              │                     requires_senior_review    │
              │  escalation only lowers the number, floor 1   │
              └───────────────┬──────────────────────────────┘
                              ▼
   final_acuity · prediction_set · set_tier · SHAP drivers · flags
                              │
        engine/real_scorer.py :: score_real_patient()  — the ONE entry point
                              │
        ┌─────────────────────┼──────────────────────┐
        ▼                     ▼                       ▼
 engine/queue_surge.py   engine/audit.py        app.py (5-tab dashboard) / demo.py /
 event-driven priority   append-only,           feed_bus_accident.py /
 queue, aging, uncert.   45 CFR 164.312(b)       engine/bus_accident_scenario.py
 bump, surge sim
```

**Why the hybrid, concretely.** In the scripted bus-accident scenario, patient **BUS03** — 78, anticoagulated (`hx_coagulopathy` + `hx_atrial_fibrillation`), minor head bump, entirely reassuring vitals — is predicted **ESI 4 by the 84%-accurate ML model alone**. The deterministic rules floor rescues it to **ESI 2**: an anticoagulated head-strike carries intracranial-bleed risk that early vitals cannot show. It mirrors the external-validation collapse of the Epic Sepsis Model (Wong et al., *JAMA Internal Medicine* 2021: 33% sensitivity / AUC 0.63). A single model — however good its headline metric — needs a deterministic net under it.

---

## Repository layout

```
triageAI/                       (repo root)
  data/
    real_data_loader.py         join train/history/complaints; rebins age band;
                                stratified disjoint train/calibration/test split
    make_dashboard_sample.py    freezes 50 Kaggle test.csv rows -> dashboard_sample.csv
    schema.py                   AgeBand / Vitals — the age-stratification and vitals
                                holder used by engine/thresholds.py
  engine/
    real_ml_pipeline.py         5-class model, monotonic aux model, feature builders
    real_rules_engine.py        deterministic real-schema safety net (BUS03 floor)
    conformal.py                shared split-conformal machinery + resolve_acuity() tiers
    modeling.py                 shared monotonic-constraint builder + cost-threshold
                                derivation (single home for both pipelines)
    real_scorer.py              score_real_patient()  — the single entry point
    train_and_persist.py        train once -> models/*.joblib
    validate.py                 full validation harness -> docs/VALIDATION_REPORT.md
    cv_predictions.py           out-of-fold CV predictions for every labelled patient
                                (verifiable against true labels; test.csv has none)
    train_final_submission.py   retrains on ALL 80,000 labelled rows (no held-out split)
                                and predicts test.csv -> submission.csv; separate from
                                train_and_persist.py, which keeps models/ conformal-valid
    bus_accident_scenario.py    scripted mass-casualty demo (via score_real_patient)
    queue_surge.py              priority queue (event-driven admission) + aging +
                                uncertainty bump + surge + deterioration trigger
    nlp_assertion.py            pyConTextNLP assertion-aware red-flag extraction
    cost_threshold_real.py      Elkan vs TunedThresholdClassifierCV on the real dataset
    monotonic_check.py          monotonic-constraint validation on the real dataset
    thresholds.py, rules_engine.py
                                age-stratified vital bands + shared red-flag patterns;
                                LOAD-BEARING (real_rules_engine.py imports both)
    audit.py                    append-only JSON-lines audit log
  tests/                        pytest suite (102 tests, incl. dashboard-panel and
                                queue-mechanics regression files)
  docs/VALIDATION_REPORT.md     full validation writeup (accuracy, coverage, CV, PSI)
  docs/architecture_walkthrough.ipynb
                                executed read-only explainer of the scoring path
  simulation/ed_shift_simulation.py
                                24h discrete-event ED shift over real test.csv rows
  .streamlit/config.toml        dashboard theme -- the triage tag colour system
  app.py                        Streamlit dashboard: live board / new patient / mass-casualty demo / validation / audit tabs
  feed_bus_accident.py          optional external producer -- streams the same scenario into
                                data/live_feed.jsonl from a terminal (the dashboard's own
                                "Start replay" on the Mass-casualty demo tab is the usual path)
  demo.py                       real-data CLI walkthrough
                                (submission.csv is a generated output, not committed --
                                 rebuild with engine/train_final_submission.py)
  patienttriage-demo.html       presentation deck 1 -- concept, ground-level impact,
                                project overview, architecture (11 scenes, ~68 s autoplay)
  patienttriage-ai-layer-demo (1).html
                                presentation deck 2 -- inside the AI layer: conformal
                                coverage receipts, ConText vs regex, monotonic
                                constraints, the BUS03 / TG-02 worked examples
  patienttriage-business-impact.html
                                presentation deck 3 -- business impact: error-cost
                                asymmetry, the 24h simulation priced in bay-hours and
                                waits, day-one value, deployment path
  requirements.txt
  run.bat / run.sh              one-click launcher (venv, deps, train, tests, demo, dashboard)
  LICENSE
```

---

## Setup and run

Python 3.10+ (developed on 3.12). Place the provided `train.csv`, `test.csv`, `patient_history.csv`, `chief_complaints.csv` in `data/` (they are gitignored — ~36 MB).

**Fastest path — one-click launcher.** After the CSVs are in `data/`, double-click **`run.bat`** (Windows) or run **`./run.sh`** (macOS/Linux/Git-Bash). Either script creates the venv if missing, installs dependencies, trains the model if `models/` isn't there yet, runs the test suite and `demo.py`, then launches the dashboard and opens your browser. The queue starts empty — open the **Mass-casualty demo** tab, pick 10–40 casualties and press **Start replay** to watch them arrive one at a time, each scored on arrival with the queue re-projected every 2 seconds. Every step is idempotent, so re-running it just skips whatever's already done (e.g. re-launching after the first run skips venv/install/train and goes straight to tests → demo → dashboard).

Or step by step:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt

python engine/train_and_persist.py     # once -> models/*.joblib (~90 s)
python data/make_dashboard_sample.py   # once -> data/dashboard_sample.csv (committed)

streamlit run app.py                    # five-tab dashboard -- press "Start replay" on the
                                        # Mass-casualty demo tab to watch 10-40 casualties
                                        # arrive one at a time, scored on arrival
python feed_bus_accident.py             # optional: drive the same feed from a second terminal
python demo.py                          # CLI walkthrough
pytest                                  # 102 tests (model-dependent tests skip without data/ or models/)

python engine/validate.py --cv          # full validation report -> docs/VALIDATION_REPORT.md
python engine/train_final_submission.py # retrain on ALL 80,000 rows, predict test.csv -> submission.csv
```

`models/` is gitignored; rebuild it from the CSVs with `train_and_persist.py`.

---

## Dashboard

`streamlit run app.py` — five tabs, one job each. Theming lives in `.streamlit/config.toml`: the standard Manchester/START triage tag colours (ESI 1 red · 2 orange · 3 yellow · 4 green · 5 blue) under one rule — **those five hues mean clinical severity and nothing else**; violet marks a system action, gray a neutral note.

| Tab | What it does |
|---|---|
| **Live board** | Polls `data/live_feed.jsonl` every 2 s and scores each arrival through `score_real_patient()`. A curated queue board (deliberately not a spreadsheet): per-patient rows with the acuity tag, vitals at triage, `ML → final` with the conformal set/tier and floor / senior-review chips, and a wait bar against that band's safe-wait ceiling, plus filters (ESI 1-2 · breaching · senior review · rules floor · re-assessed). **Open** pins a drill-down: the decision path (which layer drove `resolve_acuity()`), class probabilities in band colours, SHAP drivers, the floor's reasons, a regex-vs-ConText assertion view of the free text, a repeat-vitals re-assessment trigger (the BUS05 demo, live), and the clinician decision form. The projected-waits chart colours bars by acuity; the black tick is each patient's own ceiling, a black outline a projected breach. |
| **New patient** | Every raw field the engine reads — including the four utilisation counts — with live per-field range checks swept out of `engine/thresholds.py` (never blocking: a genuinely critical vital is out of range by definition) and a preview of the exact `row_to_feature_dict()` vector the model receives. |
| **Mass-casualty demo** | The bus-accident replay scaled **10–40**: the scripted cohort (minutes 0–7) plus real `dashboard_sample.csv` encounters released across a 25-minute window, all through the same scoring path. |
| **Model & validation** | Held-out metrics, confusion-matrix heatmap, conformal coverage, and the ConText-vs-regex evidence (6/6 vs 3/6 on nurse notes; the opt-in `chief_complaint_raw` corpus sweep). |
| **Audit trail** | The append-only log, filterable by patient and by event type. |

Sidebar: clinician ID, conformal coverage target, treatment bays, and an **arrival-volume stress** control (×1/×2/×3) that compresses arrival spacing via `queue_surge`'s `time_compression` — the brief's 3× surge test against the same fixed bays. Safe-wait breaches shown on the board are also written to the audit trail as `wait_time_exceeded` re-assessment triggers (once per patient, and never from the what-if stress view).

---

## Validated benchmarks (real held-out test set, n = 16,012)

Full writeup — per-class/per-band breakdowns, Mondrian conformal coverage, 5-fold CV, adversarial validation, PSI — in [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md).

| Metric | Value |
|---|---|
| Primary 5-class exact accuracy | **84.5%** |
| Within-one-ESI-level accuracy | **99.8%** (errors are almost all adjacent-class) |
| Binary high-acuity model (monotonic aux) | **99.5%** |
| Split-conformal empirical coverage @ 80 / 90 / 95% target | 79.8% / 89.6% / 95.1% |
| Empty prediction sets @ 80% target | **8.8%** → escalate + mandatory senior review |
| Stratified split | 47,993 train / 15,995 calibration / 16,012 test |

**Two models, two purposes.** The numbers above come from the **operational model** (`engine/train_and_persist.py` → `models/`) — trained on 60% of `train.csv` so 20% can stay disjoint for conformal calibration and 20% for held-out reporting; this is what the live dashboard, `demo.py`, and the bus-accident scenario use. `submission.csv` instead comes from a **separate final-submission model** (`engine/train_final_submission.py`) trained on **all 80,000** labelled rows for maximum data efficiency, then applied to `test.csv`'s 20,000 rows — the standard "validate via CV, retrain on everything" competition workflow. It has no conformal sets (no calibration split was held back) and its expected accuracy is the 5-fold CV estimate (0.848 ± 0.002), not a fresh held-out number. The two models agree on 95.1% of `test.csv` predictions — consistent with the CV's tight variance.

**NLP assertion layer** (`engine/nlp_assertion.py`). Run `python engine/nlp_assertion.py` to reproduce both halves of the case for it:

- On **nurse-note phrasings** — the field ConText is actually applied to on the live path — it scores **6/6** against a negation-blind regex baseline's **3/6**, correctly rejecting *"denies chest pain"* and *"history of chest pain last year"* while keeping the hedged *"possible facial droop"* (uncertain → still counts as present, by design) and the family-mention-plus-real-symptom case.
- On the dataset's **templated `chief_complaint_raw`** it disagrees with the baseline 35 times across 4,979 distinct strings, and almost every disagreement is the template's trailing *"no prior history of this"* clause being read as scope. That is the concrete reason `real_rules_engine.py` runs ConText on the free-text note **only** and matches the templated complaint field with plain patterns.

> An earlier 95.9%-vs-82.5% figure was measured against 300 generated notes carrying known assertion labels. That generator has been removed along with the rest of the synthetic harness, so the figure is **no longer reproducible in this repo** — the checks above are what it now ships with.

### Two corrections this real data forced

1. **`monotonic_cst` has no multiclass support in scikit-learn.** The primary 5-class model is unconstrained; a **separate binary high-acuity model** carries the monotonic constraint as a sanity check (99.5%). Do not try to force it onto the 5-class model — it raises `ValueError`. Reproduce with `python engine/monotonic_check.py`: sweeping heart rate, respiratory rate and SpO₂ across 25 near-decision-boundary held-out encounters, the constrained model records **0 violations** on all three, the unconstrained model **31 / 32 / 43** — same held-out accuracy (0.9948), structurally different behaviour.
2. **Elkan's cost-ratio threshold underperforms on real data.** Elkan's theorem assumes near-perfect calibration, which this data does not have. On real data the theoretical threshold (p\* = 0.091 from a 1:10 undertriage:overtriage ratio) cost *more* than the naive 0.5 default (1150 vs 589 on the held-out split); **`TunedThresholdClassifierCV`** (learned threshold **0.373**) was the best (cost 515). Reproduce with `python engine/cost_threshold_real.py` (canonical seed-42 split). Deploy the tuned threshold; keep Elkan's as a logged sanity check only.

### Environment note

medspaCy (the SOTA spec's named NLP library) cannot load on the development machine — Windows Smart App Control blocks spaCy's unsigned compiled extensions. `engine/nlp_assertion.py` uses **pyConTextNLP** instead: Chapman's original ConText reference implementation, same algorithm, pure Python, no compiled dependencies.

---

## Regulatory jurisdiction: US / HIPAA

The audit log (`engine/audit.py`) is built to the **45 CFR 164.312(b)** audit-control shape — every automated recommendation and every clinician override logged **who / when / what**, append-only. A real deployment would also honour **45 CFR 164.316(b)(2)(i)** (six-year retention) and write to a retained, tamper-evident store. This assumption is stated identically in `audit.py`, here, and the business proposal — do not let one part drift to a GDPR framing without updating all three.

---

## Tests

```bash
pytest    # 102 tests
```

| File | Pins |
|---|---|
| `test_thresholds.py` | identical vitals classify **differently by age band** |
| `test_rules_engine.py` | the shared red-flag matcher: head-strike and moderate-concern phrasings fire, unrelated notes don't, `\bloc\b` doesn't match "local" |
| `test_conformal_tiers.py` | **empty conformal set escalates AND flags senior review**; never returns without a recommendation; one-directional + floored at 1 |
| `test_real_rules_engine.py` | **BUS03**: anticoag Hx + head-strike → ≤ ESI 2 despite reassuring vitals; GCS ≤ 8 → ESI 1; negated note symptom does not escalate; the round-2 retune (chronic Hx alone never escalates, accumulation caps at ESI 3, "anxious" alone doesn't fire Step 6); range/robustness |
| `test_real_scorer.py` | `score_real_patient()` shape; healthy → low & unflagged; BUS03 rescued with `rules_floor_fired`; final never less urgent than `min(ml, set, rules)`; coverage selectable |
| `test_queue_surge.py` | **a bay freeing between arrivals admits immediately** (the wait-overstatement fix); priority order; ×3 compression worsens waits; aging never outranks a more urgent level |
| `test_dashboard_panels.py` | the engine contracts the dashboard panels assert: thresholds bands are contiguous and age-stratified; a walk-in reaches the model feature-complete; ConText 6/6 vs regex 3/6; the BUS05 re-assessment escalates and writes exactly one audit entry |
| `test_audit.py` | override record shape; later writes never mutate earlier lines |

---

## Known limitations

- **`triage_acuity` is a dataset label, not clinically validated ground truth.** Not a medical device.
- **The deterministic rules floor over-fires — and the cause was misdiagnosed until 2026-09-02.** [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) (§A5/B5) originally blamed the templated `chief_complaint_raw` field. Measured directly over 2,000 `test.csv` rows, withholding that text changes the final rules acuity on only **3.4%** of rows, and text-driven rules are just **5.2%** of all firings. The real drivers were structural: **Step 5** tightened acuity on chronic-history flags even for patients with no findings at all (86% of patients carry ≥1 of its ten `hx_*` flags, and 59% of its firings were ESI 5→4 on someone with zero abnormal vitals), and **Step 4** escalated on a single abnormal vital (56.5% of patients). Two same-day retunes followed. Round 1: Step 5 gained an acute-finding guard and Step 4's ESI-3 rung moved to `abnormal >= 2` (firing **66.5% → 43.7%**, exact **0.309 → 0.492**). Round 2 (owner-authorized, driven by a per-rule binding diagnostic): **Step 5 removed entirely** — the ML already carries every `hx_*` flag plus a monotonic `num_comorbidities`, so the floor was double-counting chronic burden — and Step 4 collapsed to a single `abnormal >= 3 → ESI 3` rung. Result: firing **33.2%**, exact **0.582**, over-triage **0.376**, with under-triage still roughly half of ML-alone (0.042 vs 0.079). The remaining gap to ML-alone (0.838) is the deliberately-kept clinical rules (critical vitals, GCS, unresponsive, text life-threats) that the dataset labels punish — a clinical-governance tension, documented in VALIDATION_REPORT §A5, not a tuning bug. `submission.csv` continues to use the ML point prediction (from `engine/train_final_submission.py`, trained on all 80,000 labelled rows); the floor's value is the targeted catch — the BUS03 rescue survives both retunes. Every threshold and the 1:10 cost ratio remain prototype placeholders pending a real hospital's stated risk tolerance.
- `chief_complaint_raw` in the training corpus is templated (~5,000 short strings); the assertion-aware NLP layer is built for the richer free-text a nurse types at intake, and is applied there.
- **Static-snapshot data.** Real longitudinal deterioration monitoring is represented only by the queue-sim re-assessment triggers and a scripted worsening example, not a true time series (roadmap: a multi-timepoint trend layer).
- Queue-aging constants (`AGING_MINUTES_PER_STEP`, `AGING_STEP`, `UNCERTAINTY_QUEUE_BONUS`) are tuned by inspection, not clinically validated.

---

## Key references

- **ESI v5** — AHRQ *Emergency Severity Index Handbook v5*. Basis for the acuity levels and escalate-from-baseline logic.
- **Epic Sepsis Model external-validation failure** — Wong et al., *JAMA Internal Medicine* 2021 (33% sensitivity / AUC 0.63). The case for a deterministic net + mandatory local revalidation.
- **Geriatric under-triage** — Blomaard et al., *J Am Geriatrics Society* 2020 (30-day mortality ~3× higher in geriatric high-risk vs low-risk within every urgency category). Justifies the geriatric-specific thresholds.
- **Conformal prediction** — distribution-free, finite-sample coverage; set size as the uncertainty signal. Implemented via MAPIE.
- **Elkan, "The Foundations of Cost-Sensitive Learning"** (IJCAI 2001) — the cost-ratio threshold, kept as a sanity check.
- **ConText algorithm** — Harkema et al. 2009 (generalises NegEx to negation / temporality / experiencer). Implemented via pyConTextNLP.
- **Mistriage scale** — Sax et al., *JAMA Network Open* 2023 (Kaiser, 21 EDs): 32.2% mistriage, 3.3% undertriage vs 28.9% overtriage — the asymmetry the cost model encodes.
- **HIPAA audit controls** — 45 CFR 164.312(b); 45 CFR 164.316(b)(2)(i).

---

## Presentation decks

Three self-contained HTML decks (open in any browser, no server needed) share one visual system and animate their own scenes. Controls on each: **Play** for autoplay, space/→ next, ← prev, `p` play/pause, `r` restart, and `?s=N` in the URL jumps straight to scene N.

| Deck | Covers | Autoplay |
|---|---|---|
| [patienttriage-demo.html](patienttriage-demo.html) | The concept and ground-level stakes (crowding–mortality, the ESI-3 pile-up measured from `train.csv`), a patient's journey through the system, what changes on the floor, the project's data scale, and the architecture on one slide | ~68 s |
| [patienttriage-ai-layer-demo (1).html](<patienttriage-ai-layer-demo (1).html>) | Inside the AI layer: the two independent layers, conformal coverage promised-vs-measured, ConText 6/6 vs regex 3/6, monotonic-constraint violations (106 → 0 at equal accuracy), `resolve_acuity()`, and the BUS03 / TG-02 worked examples | ~56 s |
| [patienttriage-business-impact.html](patienttriage-business-impact.html) | Business impact: the 1:10 error-cost asymmetry, the Epic Sepsis production failure as the case for hybrid, and the §15 shift simulation's trade-off priced in bay-hours (~150/day) and waits — plus day-one value and a shadow → assisted → scale deployment path | ~57 s |

Chart series colours were validated for colourblind separation and contrast against the deck surface. Every figure on the slides traces to a measured number in this repo ([docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md), the shift simulation) except two cited externals: Wong et al. *JAMA Intern Med* 2021 and the crowding–mortality literature (Richardson *MJA* 2006; Guttmann *BMJ* 2011).

## Demo video

_To be recorded._ Planned walkthrough: the three presentation decks, then `streamlit run app.py` — press **Start replay** on the Mass-casualty demo tab (40 casualties) and watch the scenario arrive on the live board one patient at a time (BUS03's anticoag rescue), drill into a patient (decision path, conformal set, SHAP drivers, regex-vs-ConText view), flip the ×3 arrival-volume stress, then open the Model validation and Audit trail tabs.

_(link here once recorded)_

## License

MIT — see `LICENSE`.
