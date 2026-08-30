"""
Real-data version of cost_threshold.py -- derives the cost-minimizing
high-acuity decision threshold on the actual provided 80k-encounter
dataset, making the finding recorded in README.md reproducible (the
original real-data comparison was an ad-hoc run that never landed as a
script).

Binary reduction: is_high_acuity = (triage_acuity <= 2). Uses the SAME
canonical seed-42 stratified 60/20/20 split as train_and_persist.py and
validate.py: the calibration split serves as the threshold-tuning
validation set, the test split for the final comparison. Features are
built exactly as the persisted pipeline builds them (masking augmentation
on train only).

Expected shape of the result (per README): Elkan's closed-form threshold
(p* = 1/11 ~ 0.091 from the 1:10 overtriage:undertriage cost ratio)
assumes near-perfect calibration and underperforms on real data, while
TunedThresholdClassifierCV's empirically learned threshold wins. Deploy
the tuned threshold; keep Elkan's as a logged sanity check.

Run:  python engine/cost_threshold_real.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

from data.real_data_loader import load_joined, three_way_split
from engine.real_ml_pipeline import build_features
from engine.modeling import elkan_threshold, tune_threshold_prefit, report_threshold_costs

# same placeholder clinical cost ratio as the synthetic script -- to be
# replaced with a real hospital's stated risk tolerance before deployment
COST_FALSE_NEGATIVE = 10.0   # missed a truly high-acuity patient (undertriage)
COST_FALSE_POSITIVE = 1.0    # over-flagged a truly low-acuity patient (overtriage)


def run():
    print("loading real dataset (canonical seed-42 stratified 60/20/20 split)...")
    df = load_joined()
    train_df, cal_df, test_df = three_way_split(df)

    X_train = build_features(train_df, mask_history_frac=0.5)  # same training conditions as the persisted model
    X_val = build_features(cal_df)
    X_test = build_features(test_df)
    y_train = (train_df["triage_acuity"].to_numpy() <= 2).astype(int)
    y_val = (cal_df["triage_acuity"].to_numpy() <= 2).astype(int)
    y_test = (test_df["triage_acuity"].to_numpy() <= 2).astype(int)
    print(f"train={len(X_train)}  val(=calibration split)={len(X_val)}  test={len(X_test)}  "
          f"high-acuity rate: train={y_train.mean():.3f} val={y_val.mean():.3f} test={y_test.mean():.3f}")

    print("training calibrated binary high-acuity classifier (sigmoid, cv=3)...")
    base = HistGradientBoostingClassifier(max_iter=200, random_state=42)
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    calibrated.fit(X_train, y_train)

    p_star = elkan_threshold(COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    print(f"\nElkan-derived threshold (cost ratio {COST_FALSE_POSITIVE}:{COST_FALSE_NEGATIVE}): p* = {p_star:.4f}")

    proba_val = calibrated.predict_proba(X_val)[:, 1]
    print("\n-- validation split, default 0.5 threshold vs Elkan-derived threshold --")
    report_threshold_costs("default (p=0.50)", y_val, (proba_val >= 0.5).astype(int),
                           COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    report_threshold_costs(f"Elkan (p={p_star:.3f})", y_val, (proba_val >= p_star).astype(int),
                           COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)

    tuned = tune_threshold_prefit(calibrated, X_val, y_val, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    print(f"\nTunedThresholdClassifierCV learned threshold: {tuned.best_threshold_:.4f}")
    print(f"(Elkan-derived threshold was:                 {p_star:.4f})")

    proba_test = calibrated.predict_proba(X_test)[:, 1]
    print("\n-- held-out test split, final comparison --")
    report_threshold_costs("default (p=0.50)", y_test, (proba_test >= 0.5).astype(int),
                           COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    report_threshold_costs(f"Elkan (p={p_star:.3f})", y_test, (proba_test >= p_star).astype(int),
                           COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    report_threshold_costs("TunedThresholdClassifierCV", y_test, tuned.predict(X_test),
                           COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    return tuned.best_threshold_


if __name__ == "__main__":
    run()
