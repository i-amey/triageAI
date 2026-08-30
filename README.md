# PatientTriage.ai

**A working prototype of an AI-assisted emergency-department triage scorer.**
Round 2 deliverable for an Accenture-style case competition ("Nation with NaMo"
format). This repository is the *prototype* track — a runnable demonstration of
the core triage-scoring mechanism on simulated data. The business proposal
(problem framing, business case, roadmap) is a separate track.

The brief's hard constraints drove every design decision here:

- symptoms present **differently by age** — a single adult-calibrated model is a
  silent safety risk, so vitals thresholds and escalation are age-stratified;
- **data completeness at intake is wildly variable** — a first-time patient may
  arrive with almost nothing, so missing data is itself a modelled signal and
  drags confidence down;
- **under-triage is categorically worse than over-triage** — the engine is
  deliberately biased toward escalation under uncertainty, and that bias is
  *demonstrable* (see the results table), not just claimed;
- every recommendation is **explainable in seconds** and **overridable by a
  clinician**, with a full audit trail and a named regulatory jurisdiction.

---

## Why hybrid, and not a single ML model

The engine runs two independent layers and combines them with a third:

```
                     ┌─────────────────────────────┐
                     │  PatientRecord (intake)      │
                     │  vitals · demographics ·     │
                     │  chief complaint · history · │
                     │  observed distress           │
                     └──────────────┬──────────────┘
              ┌─────────────────────┴─────────────────────┐
              ▼                                           ▼
 ┌──────────────────────────────┐        ┌──────────────────────────────────┐
 │  1. Rules safety net          │        │  2. ML risk layer                 │
 │  engine/rules_engine.py       │        │  engine/ml_scorer.py              │
 │  deterministic, ESI-v5 style  │        │  calibrated GradientBoosting      │
 │  age-stratified vital bands   │        │  vitals · demographics ·          │
 │  red-flag / concern text      │        │  data-completeness patterns       │
 │  patterns                     │        │  — deliberately BLIND to free     │
 │  starts at ESI-5, escalates   │        │  text so it reasons independently │
 │  → rules_acuity + reasons[]   │        │  → ml_acuity + class probabilities│
 └───────────────┬──────────────┘        └────────────────┬─────────────────┘
                 └───────────────┬───────────────────────┘
                                 ▼
              ┌────────────────────────────────────────────┐
              │  3. Hybrid combiner                         │
              │  engine/hybrid_scorer.py                    │
              │                                            │
              │  final = min(rules_acuity, ml_acuity)       │
              │      (lower ESI = more urgent; either layer │
              │       can escalate, neither can talk the    │
              │       other down)                          │
              │                                            │
              │  combined_confidence =                      │
              │      ml_confidence                          │
              │      × (0.5 + 0.5 · data_completeness)      │
              │      × agreement_weight(rules, ml)          │
              │      × (0.85 if zero prior history else 1)  │
              │                                            │
              │  confidence < 0.40 → escalate one ESI level │
              │  confidence < 0.22 → escalate AND flag      │
              │                      requires_senior_review │
              │  escalation only ever lowers the number,    │
              │  floored at ESI 1                           │
              │  never returns a score without a confidence │
              └───────────────┬────────────────────────────┘
                              ▼
       final_acuity · confidence · rationale (both layers) · flags
                              │
        ┌─────────────────────┼──────────────────────────┐
        ▼                     ▼                           ▼
 engine/queue_surge.py   engine/audit.py            app.py / demo.py
 priority queue,         append-only who/when/what   Streamlit UI +
 3× surge sim,           45 CFR 164.312(b) shape     clinician override +
 re-assessment triggers                              audit viewer
```

**The hybrid design is not decoration.** In validation, the ML layer *alone*
missed two of the most dangerous cases in the test set — **P13** (geriatric
hypothermia masking sepsis — no fever at all, so a fever-tuned model sails past
it) and **P17** (acute stroke — presents through complaint text and mild vitals
deviation). The rules layer caught both. This mirrors the real-world external-
validation failure of the **Epic Sepsis Model** (Wong et al., *JAMA Internal
Medicine* 2021: 33% sensitivity, AUC 0.63 at Michigan Medicine). A single model
— however good its headline metrics — is a liability without a deterministic
safety net underneath it, and without mandatory local revalidation before
go-live.

---

## Repository layout

```
patient_triage_ai/
  data/
    schema.py                     PatientRecord, Vitals, AgeBand
    synthetic_patients.py         18-patient validation / demo set (held out)
    synthetic_training_corpus.py  ML training-data generator (synthetic)
  engine/
    thresholds.py                 age-stratified vital-sign classification
    rules_engine.py               ESI-style deterministic safety net
    features.py                   feature extraction for the ML layer
    ml_scorer.py                  trains + serves the calibrated ML layer
    hybrid_scorer.py              min() combiner, confidence, escalation
    audit.py                      append-only JSON-lines audit log
    queue_surge.py                priority queue, wait ceilings, surge sim
  tests/                          pytest suite (see "Tests" below)
  demo.py                         end-to-end CLI walkthrough (all 5 sections)
  app.py                          Streamlit nurse-facing UI
  requirements.txt
```

---

## Setup and run

Requires Python 3.10+ (developed and validated on 3.12).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Then:

```bash
python demo.py            # end-to-end CLI walkthrough: scores 18 patients,
                          # runs a normal shift + a 3× surge, fires a
                          # deterioration re-assessment, captures a clinician
                          # override, prints the audit trail

streamlit run app.py      # nurse-facing UI: intake (synthetic or manual) →
                          # colour-coded ESI badge + confidence + dual-layer
                          # rationale → escalation banner → override form →
                          # queue/surge view → audit-log viewer

pytest                    # test suite (~20s: the ML layer trains once)
```

The ML layer trains on first use (a few seconds) and is cached for the process
lifetime; there is no checked-in model artifact.

---

## Validated benchmarks

`python demo.py` from the repo root reproduces the numbers below. The ML-side
figures carry mild non-determinism across scikit-learn versions
(`GradientBoostingClassifier` + `CalibratedClassifierCV`); everything else is
deterministic.

| Check | Expected (build spec §5) | This build |
|---|---|---|
| Patients scored with a non-null confidence | 18 / 18 | **18 / 18** |
| Escalated for low confidence | 6 / 18 — P03, P07, P10, P11, P14, P18 | **6 / 18, same IDs** |
| Flagged `requires_senior_review` | 2 / 18 — P07, P14 | **2 / 18 — P14, P17** ¹ |
| Rules-only layer vs. hand-labelled ESI | 17 / 18 — sole miss P05 | **17 / 18 — sole miss P05** |
| Hybrid never under-triaged vs. clinical expectation | 17 / 18 — sole exception P05 | **17 / 18 — sole exception P05** |
| ML held-out exact accuracy | ≈ 0.70 | **0.697** |
| ML held-out within-one-ESI-level accuracy | ≈ 0.98 | **0.984** |
| Normal shift — average / max wait (10 bays) | ≈ 3.4 / ≈ 17 min | **3.4 / 17.0 min** |
| Normal shift — safe-wait-ceiling breaches | 4 — P12, P17, P14, P15 | **4, same IDs** |
| 3× surge — average / max wait (same 10 bays) | ≈ 11.1 / ≈ 33 min | **11.1 / 33.0 min** |
| 3× surge — safe-wait-ceiling breaches | 7 (incl. ESI-1 stroke P17) | **7, incl. P17** |
| P04 deterioration re-assessment | ESI 3 → ESI 2, `reassessment_trigger` logged | **ESI 3 → ESI 2, logged** |
| P09 clinician override captured in audit trail | yes | **yes** |

¹ `requires_senior_review` fires when combined confidence < 0.22. Three patients
sit within ±0.05 of that line (P07 ≈ 0.27, P14 ≈ 0.21, P17 ≈ 0.20); which two
land below it shifts with the scikit-learn version's probability calibration.
The **count is unchanged (2/18)**, P07 is still auto-escalated to ESI 1, and P17
is still correctly ESI 1 — no safety property changes.

### The single strongest "surge is a safety issue" data point

Under normal load the ESI-1 stroke patient **P17** is seen effectively
immediately. Under a 3× surge with the *same* bay capacity, P17 breaches its
zero-minute safe-wait ceiling. Surge mode is a genuine patient-safety event, not
just a throughput inconvenience — and the system flags it automatically via the
re-assessment trigger.

---

## Regulatory jurisdiction: US / HIPAA

The audit log is built to the **45 CFR 164.312(b)** audit-control shape:
mechanisms to record and examine activity in systems that touch ePHI — every
automated recommendation and every clinician override is logged with
**who / when / what**, append-only. A real deployment would also honour
**45 CFR 164.316(b)(2)(i)** (six-year retention) and write to a retained,
tamper-evident store rather than a local JSON-lines file; the record *shape* in
`engine/audit.py` is what carries over.

This assumption is load-bearing for the audit design. It is stated identically
in `engine/audit.py`, here, and (separately) in the business proposal — do not
let one part of the project drift to a GDPR framing without updating all three.

---

## Tests

```bash
pytest
```

| File | What it pins |
|---|---|
| `tests/test_thresholds.py` | identical vitals classify **differently by age band** — HR 115 (normal for a toddler, abnormal for an adult), low-grade fever and hypothermia (critical only for geriatric), reduced consciousness weighted harder in children, missing ≠ normal |
| `tests/test_rules_engine.py` | rules-only layer holds **17/18** against hand labels; the sole discrepancy stays P05 and stays non-urgent; stroke (P17) and masked sepsis (P13) are caught |
| `tests/test_hybrid_scorer.py` | **every patient gets a usable confidence**; the hybrid **never lands less urgent than the rules layer** — checked on the 18 *and* adversarially by monkeypatching the ML layer to insist every patient is ESI 5 with high confidence; ML can still escalate *toward* more urgent; escalation only ever lowers the number; `requires_senior_review` ⇒ confidence < 0.22; never-under-triage 17/18 |
| `tests/test_audit.py` | override record shape (who/when/what), `direction` derivation, and that later writes **never mutate earlier lines** (append-only) |

The core safety invariant — *the ML layer, alone, can never make the final
recommendation less urgent than the deterministic safety net* — has its own
dedicated adversarial test in `test_hybrid_scorer.py`.

---

## Known limitations

Stated plainly, because the honesty is worth more than a confidence claim:

- **The ML layer is trained on synthetic data.** No credentialed MIMIC-IV-ED
  access was available; `data/synthetic_training_corpus.py` is built to be
  *structurally* plausible (age-banded vitals, severity-linked deviation,
  missingness, ~12% label noise in the ballpark of published ESI inter-rater
  reliability) — **not** to claim clinical validity. A real deployment retrains
  this layer on the target hospital's own historical triage data before go-live.
- **Not clinically validated. Not a medical device.** This is a mechanism
  demonstration for a case competition.
- **Vital-sign thresholds in `engine/thresholds.py` are simplified/illustrative**
  (prototype-appropriate per the brief). The *age-branching structure* mirrors
  real practice (PALS-style paediatric bands, NEWS2-style adult bands, geriatric
  adjustments for blunted fever/tachycardia response); the exact numbers are
  not a clinical reference.
- **Single-centre-style bias.** One synthetic distribution, one implied care
  setting. Generalisation across hospitals of different scale/staffing is
  argued in the roadmap (Phase 1: shadow-mode validation), not proven here.
- **The 18-patient set is a demonstration/validation aid**, not a statistically
  powered evaluation. `expected_acuity` labels are hand-assigned.

---

## Key references

The decisions in *this codebase* rest most directly on:

- **ESI v5** — AHRQ, *Emergency Severity Index Handbook v5*. Basis for the
  rules-engine acuity levels and escalate-from-ESI-5 logic.
- **Epic Sepsis Model external-validation failure** — Wong et al., *JAMA
  Internal Medicine* 2021 (33% sensitivity / AUC 0.63 at Michigan Medicine).
  The strongest single argument for a hybrid architecture and for mandatory
  local revalidation before go-live.
- **Geriatric under-triage** — Blomaard et al., *J Am Geriatrics Society* 2020
  (30-day mortality ~3× higher in geriatric high-risk vs. low-risk within every
  MTS urgency category). Justifies the geriatric-specific thresholds.
- **Mednition KATE** — Ivanov et al. 2020 — commercial analogue; ESI accuracy
  75.9% (KATE) vs. 59.8% (nurses). Comparator for the business case, and the
  source of the ~60% baseline that informs the training corpus's label-noise rate.
- **Alert fatigue** — Felisberto et al. 2024 meta-analysis (~90% physician
  alert-override prevalence). Why the UI's escalation banner is reserved for
  genuinely low-confidence cases rather than firing on every patient.
- **HIPAA audit controls** — 45 CFR 164.312(b); 45 CFR 164.316(b)(2)(i) — the
  audit log's who/when/what shape and six-year retention requirement.

---

## Demo video

_To be recorded._ Planned walkthrough: `python demo.py` end-to-end, then
`streamlit run app.py` — score a clear critical case (P01), a subtle geriatric
case (P03), and a zero-history case (P14, `requires_senior_review`); show the
dual-layer rationale; capture a clinician override on P09; open the audit trail;
switch to the Queue & surge tab and show P17 breaching under surge.

_(link here once recorded)_

---

## License

MIT — see `LICENSE`.
