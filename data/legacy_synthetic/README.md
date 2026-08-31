# legacy_synthetic — the pre-real-data validation harness

This folder holds the synthetic data **generation** machinery and the
**synthetic scoring pipeline** that were used to build and validate every
technique in the engine *before* the real 80k-encounter dataset existed.
It is not dead code — it is the harness the standalone validation scripts
and `tests/` still run against — but it is **not on the live inference
path**, and nothing here influenced the headline accuracy numbers in the
evaluation reports (those all come from `engine/train_and_persist.py` /
`engine/validate.py` on the real CSVs).

## Generation machinery

| File | Role |
|---|---|
| `synthetic_training_corpus.py` | Generates the structural-similarity training corpus (age-banded vitals, severity-linked deviation, 12% label noise) the synthetic ML layer trains on. |
| `text_generation.py` | Composes free-text chief complaints from structured symptom booleans, deliberately injecting negated/uncertain/historical/family mentions. |
| `red_flag_template_bank.py` | The phrasing template bank behind `text_generation.py`. (Its `SYMPTOM_TARGET_PHRASES` map moved to `engine/nlp_assertion.py` — that half is live inference config, not generation machinery.) |

## Synthetic scoring pipeline (Part 1 engine)

| File | Role |
|---|---|
| `features.py` | Feature extraction for the synthetic ML layer (`FEATURE_NAMES`, `extract_features`). Superseded on the real path by `engine/real_ml_pipeline.py`'s own `FEATURE_COLUMNS` / `row_to_feature_dict`. |
| `ml_scorer.py` | The synthetic GradientBoosting risk layer, trained on `synthetic_training_corpus.py`. Superseded by `engine/real_ml_pipeline.py`. |
| `hybrid_scorer.py` | The original `min(rules, ml)` combiner + hand-tuned confidence formula and one-directional escalation. Superseded on the real path by `engine/conformal.py::resolve_acuity()`. |

> **`hybrid_scorer.py` is superseded, not disproven.** The safety invariant it
> encodes — *the ML layer alone can never make the recommendation less urgent
> than the deterministic rules layer* — is still enforced on the live path, by
> `engine/conformal.py::resolve_acuity()` (`base = min(ml_point, prediction_set,
> safety_floor)`, escalation one-directional, floored at ESI 1). The adversarial
> proof of that invariant lives in `tests/test_hybrid_scorer.py` and still runs.
> Do not read "legacy" as "unproven".

## Benchmarks this harness is responsible for

Delete any of this and the following cited evidence becomes unreproducible:

| Benchmark | Produced by |
|---|---|
| **17/18** rules-engine match rate vs hand-labelled ESI | `engine/rules_engine.py` `__main__` over `data/synthetic_patients.py` |
| Hybrid **17/18 never-under-triaged**, ML-alone-can't-downgrade invariant | `hybrid_scorer.py` + `tests/test_hybrid_scorer.py` |
| Synthetic ML layer **~0.70 exact / ~0.98 within-one-level** | `ml_scorer.py` + `features.py` + `synthetic_training_corpus.py` |
| **95.9%** assertion-aware NLP accuracy vs **82.5%** regex baseline (300 notes / 3,000 checks) | `engine/nlp_assertion.py` `__main__` + `text_generation.py` + `red_flag_template_bank.py` |
| Synthetic conformal coverage table (78.5 / 89.2 / 94.1% at 80/90/95% target) | `engine/conformal.py::evaluate_conformal` + `synthetic_training_corpus.py` |
| Synthetic monotonic-constraint validation | `engine/monotonic_check.py` + `features.py` + `synthetic_training_corpus.py` |
| Synthetic cost-threshold comparison (Elkan 149 vs default 300 vs tuned 171) | `engine/cost_threshold.py` + `synthetic_training_corpus.py` |

## Still consumed by (all synthetic-path validation, none of it live)

- `engine/conformal.py::evaluate_conformal` — standalone synthetic conformal evaluation
- `engine/monotonic_check.py`, `engine/cost_threshold.py` — standalone synthetic technique validations
- `engine/nlp_assertion.py` `__main__` self-test
- `engine/queue_surge.py` `__main__` + `simulate_deterioration_trigger()` (lazy import, so the live dashboard never loads this chain)
- `tests/test_hybrid_scorer.py`

## What deliberately stays outside this folder

- **`data/synthetic_patients.py`** — the 18 hand-crafted patients. A permanent qualitative regression/sanity fixture pinned by `tests/`, runs without the CSVs present. Not generation machinery, not legacy.
- **`data/schema.py`** — `AgeBand` / `Vitals` / `PatientRecord` are shared by *both* pipelines (`real_data_loader.py`, `real_ml_pipeline.py`, `real_rules_engine.py`, `engine/validate.py` all import from it).
- **`engine/thresholds.py`**, **`engine/rules_engine.py`** — load-bearing for the real path: `engine/real_rules_engine.py` imports the age-stratified vital classifiers from the former and the red-flag pattern constants from the latter.
- **`engine/nlp_assertion.py`** — live inference component (assertion-aware parsing of nurse free text), wired into `real_rules_engine.py`.
