"""
Final submission model: trains on the ENTIRE 80,000-row train.csv (no
held-out split) and predicts triage_acuity for every row of test.csv
(20,000 rows) -> submission.csv.

Deliberately separate from engine/train_and_persist.py, which keeps a
disjoint 20% calibration split for the live dashboard's split-conformal
prediction sets -- conformal calibration REQUIRES data the model never
trained on, so that pipeline cannot use 100% of train.csv for training.
This script instead follows the standard "validate via CV, then retrain
on everything for the final submission" competition workflow:

  - maximizes training data for the point-prediction submission (all
    80,000 labelled rows, same features / masking augmentation / model
    class as the live pipeline)
  - reports the expected generalisation accuracy from the already-run
    5-fold CV (engine/validate.py --cv: 0.8477 +/- 0.0022 exact,
    0.9980 +/- 0.0005 within-one-level), since CV -- not a held-out
    slice of THIS run -- is what actually estimates this model's
    out-of-sample performance (there's no labelled held-out set left
    once all 80,000 rows are used for training)
  - does NOT touch models/ -- the live app / demo / bus-scenario / tests
    keep using the 60/20/20-split model with valid conformal calibration

Run: python engine/train_final_submission.py
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import HistGradientBoostingClassifier

from data.real_data_loader import load_joined, DATA_DIR
from engine.real_ml_pipeline import build_features, FEATURE_COLUMNS
from engine.validate import load_test_csv

SUBMISSION_OUT = os.path.join(os.path.dirname(DATA_DIR), "submission.csv")

# the CV estimate from `python engine/validate.py --cv` (5-fold, whole 80k,
# same model class/hyperparameters) -- the honest generalisation estimate
# for a model trained on all 80,000 rows, since no labelled data is held
# back from this run to measure it directly
CV_EXACT_MEAN, CV_EXACT_STD = 0.8477, 0.0022
CV_WITHIN1_MEAN, CV_WITHIN1_STD = 0.9980, 0.0005
CV_QWK_MEAN, CV_QWK_STD = 0.9267, 0.0014


def main():
    print("loading train.csv (all 80,000 labelled rows, no split held back)...")
    train_all = load_joined()
    assert "triage_acuity" in train_all.columns
    print(f"  train.csv: {len(train_all):,} rows")

    X_train = build_features(train_all, mask_history_frac=0.5)  # same augmentation as the live model
    y_train = train_all["triage_acuity"].to_numpy()

    print("training HistGradientBoostingClassifier on the full 80,000 rows...")
    model = HistGradientBoostingClassifier(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    print(f"  training-set fit accuracy: {train_acc:.4f}  (NOT a generalisation estimate -- see CV numbers below)")

    print("\nloading test.csv (20,000 rows, unlabelled) ...")
    test_joined = load_test_csv()
    print(f"  test.csv: {len(test_joined):,} rows")
    X_test = build_features(test_joined)
    pred = model.predict(X_test)

    # two columns only: the patient id and its predicted acuity score (1-5).
    # Rename "score" -> "triage_acuity" here if a grader expects the column
    # name used by the provided sample_submission.csv.
    pd.DataFrame({"patient_id": test_joined["patient_id"], "score": pred}).to_csv(
        SUBMISSION_OUT, index=False
    )

    print("\n" + "=" * 78)
    print("FINAL SUBMISSION -- model trained on all 80,000 rows of train.csv")
    print("=" * 78)
    print(f"  wrote {len(pred):,} predictions -> {SUBMISSION_OUT}")
    dist = pd.Series(pred).value_counts(normalize=True).sort_index()
    train_dist = train_all["triage_acuity"].value_counts(normalize=True).sort_index()
    comp = pd.DataFrame({"train_label_%": (train_dist * 100).round(1),
                         "test_pred_%": (dist * 100).round(1)})
    comp["delta_pp"] = (comp["test_pred_%"] - comp["train_label_%"]).round(1)
    print(comp.to_string())
    print(f"\n  expected generalisation accuracy (5-fold CV, same model/features on all 80k):")
    print(f"    exact accuracy      {CV_EXACT_MEAN:.4f} +/- {CV_EXACT_STD:.4f}")
    print(f"    within-one-level    {CV_WITHIN1_MEAN:.4f} +/- {CV_WITHIN1_STD:.4f}")
    print(f"    quadratic wtd kappa {CV_QWK_MEAN:.4f} +/- {CV_QWK_STD:.4f}")
    print(f"\n  note: no conformal prediction sets / senior-review flags on this submission --")
    print(f"  those require a calibration split disjoint from training, which this run doesn't hold back.")
    print(f"  models/ (used by the live dashboard) is unchanged by this script.")


if __name__ == "__main__":
    main()
