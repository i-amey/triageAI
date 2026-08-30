# legacy_synthetic — the pre-real-data validation harness

This folder holds the synthetic data **generation** machinery that was
used to build and validate every technique in the engine *before* the
real 80k-encounter dataset existed. It is not dead code — it is the
harness the standalone validation scripts still run against — but it is
**not on the live inference path** and nothing here influenced the
numbers in the evaluation reports (those all come from
`engine/train_and_persist.py` / `engine/validate.py` on the real CSVs).

| File | Role |
|---|---|
| `synthetic_training_corpus.py` | Generates the structural-similarity training corpus (age-banded vitals, severity-linked deviation, 12% label noise) the synthetic ML layer trains on. |
| `text_generation.py` | Composes free-text chief complaints from structured symptom booleans, deliberately injecting negated/uncertain/historical/family mentions. |
| `red_flag_template_bank.py` | The phrasing template bank behind `text_generation.py`. (Its `SYMPTOM_TARGET_PHRASES` map moved to `engine/nlp_assertion.py` — that half is live inference config, not generation machinery.) |

Still consumed by (all synthetic-path validation, none of it live):

- `engine/ml_scorer.py` — the Part 1 synthetic ML layer (kept for the
  18-patient regression fixture and `tests/`)
- `engine/conformal.py::evaluate_conformal` — standalone synthetic
  conformal evaluation
- `engine/monotonic_check.py`, `engine/cost_threshold.py` — standalone
  synthetic technique validations
- `engine/nlp_assertion.py` `__main__` self-test

The 18-patient hand-crafted evaluation set (`data/synthetic_patients.py`)
deliberately stays in `data/` — it is a permanent qualitative
regression/sanity fixture, pinned by `tests/`, not generation machinery.
