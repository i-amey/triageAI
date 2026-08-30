"""
Replaces the hand-picked 0.40 / 0.22 confidence thresholds with a
threshold DERIVED from an explicit undertriage/overtriage cost matrix.

Binary reduction: "is this patient high-acuity" (true acuity <= 2) vs not.
Elkan's theorem (2001): for a calibrated classifier, the cost-minimizing
decision threshold is p* = cost_FN / (cost_FN + cost_FP), where a false
negative here means "model said not-high-acuity but patient truly was" --
the undertriage direction. We derive p* directly from a stated cost
ratio, then cross-check it against scikit-learn's TunedThresholdClassifierCV,
which learns the empirically cost-minimizing threshold on held-out data.
Sax et al. (JAMA Network Open 2023) found real-world ED mistriage is
~28.9% overtriage vs ~3.3% undertriage -- i.e. overtriage is far more
common but undertriage is the higher-harm error, which is exactly the
asymmetry a cost matrix should encode rather than a symmetric accuracy
metric.
"""

import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.metrics import make_scorer, confusion_matrix
from data.synthetic_training_corpus import generate_training_data

# cost matrix: undertriage (miss a high-acuity patient) is set far worse
# than overtriage (flag a low-acuity patient as high-acuity). The specific
# ratio is a clinical/policy decision, not a statistical one -- this is
# a placeholder ratio to be replaced with a real hospital's stated risk
# tolerance before any real deployment.
COST_FALSE_NEGATIVE = 10.0   # missed a truly high-acuity patient
COST_FALSE_POSITIVE = 1.0    # over-flagged a truly low-acuity patient


def elkan_threshold(cost_fn=COST_FALSE_NEGATIVE, cost_fp=COST_FALSE_POSITIVE):
    """p* below which we should predict the positive (high-acuity) class."""
    return cost_fp / (cost_fp + cost_fn)


def expected_cost_scorer(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE
    return -total_cost  # sklearn scorers are "higher is better"


def run():
    X, y = generate_training_data(n=6000, seed=42)
    y_binary = (y <= 2).astype(int)

    X_train, X_rest, y_train, y_rest = train_test_split(X, y_binary, test_size=0.4, random_state=42, stratify=y_binary)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest)

    base = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=42)
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    calibrated.fit(X_train, y_train)

    p_star = elkan_threshold()
    print(f"Elkan-derived threshold (cost ratio {COST_FALSE_POSITIVE}:{COST_FALSE_NEGATIVE}): p* = {p_star:.4f}")

    proba_val = calibrated.predict_proba(X_val)[:, 1]
    pred_elkan = (proba_val >= p_star).astype(int)
    pred_default = (proba_val >= 0.5).astype(int)

    def report(name, y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE
        print(f"{name:22} FN={fn:4} FP={fp:4} TN={tn:4} TP={tp:4}  expected_cost={cost:.0f}")

    print("\n-- validation set, default 0.5 threshold vs Elkan-derived threshold --")
    report("default (p=0.50)", y_val, pred_default)
    report(f"Elkan (p={p_star:.3f})", y_val, pred_elkan)

    # cross-check with TunedThresholdClassifierCV, which learns the
    # empirically cost-minimizing threshold directly from data
    cost_scorer = make_scorer(expected_cost_scorer)
    tuned = TunedThresholdClassifierCV(calibrated, scoring=cost_scorer, cv="prefit", refit=False)
    tuned.fit(X_val, y_val)
    print(f"\nTunedThresholdClassifierCV learned threshold: {tuned.best_threshold_:.4f}")
    print(f"(Elkan-derived threshold was:                 {p_star:.4f})")

    pred_tuned_test = tuned.predict(X_test)
    proba_test = calibrated.predict_proba(X_test)[:, 1]
    pred_elkan_test = (proba_test >= p_star).astype(int)
    pred_default_test = (proba_test >= 0.5).astype(int)

    print("\n-- held-out test set, final comparison --")
    report("default (p=0.50)", y_test, pred_default_test)
    report(f"Elkan (p={p_star:.3f})", y_test, pred_elkan_test)
    report("TunedThresholdClassifierCV", y_test, pred_tuned_test)


if __name__ == "__main__":
    run()
