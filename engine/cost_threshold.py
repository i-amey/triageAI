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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from engine.modeling import elkan_threshold, tune_threshold_prefit, report_threshold_costs

# cost matrix: undertriage (miss a high-acuity patient) is set far worse
# than overtriage (flag a low-acuity patient as high-acuity). The specific
# ratio is a clinical/policy decision, not a statistical one -- this is
# a placeholder ratio to be replaced with a real hospital's stated risk
# tolerance before any real deployment.
COST_FALSE_NEGATIVE = 10.0   # missed a truly high-acuity patient
COST_FALSE_POSITIVE = 1.0    # over-flagged a truly low-acuity patient


def run():
    from data.legacy_synthetic.synthetic_training_corpus import generate_training_data

    X, y = generate_training_data(n=6000, seed=42)
    y_binary = (y <= 2).astype(int)

    X_train, X_rest, y_train, y_rest = train_test_split(X, y_binary, test_size=0.4, random_state=42, stratify=y_binary)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest)

    base = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=42)
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    calibrated.fit(X_train, y_train)

    p_star = elkan_threshold(COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    print(f"Elkan-derived threshold (cost ratio {COST_FALSE_POSITIVE}:{COST_FALSE_NEGATIVE}): p* = {p_star:.4f}")

    proba_val = calibrated.predict_proba(X_val)[:, 1]
    pred_elkan = (proba_val >= p_star).astype(int)
    pred_default = (proba_val >= 0.5).astype(int)

    def report(name, y_true, y_pred):
        report_threshold_costs(name, y_true, y_pred, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)

    print("\n-- validation set, default 0.5 threshold vs Elkan-derived threshold --")
    report("default (p=0.50)", y_val, pred_default)
    report(f"Elkan (p={p_star:.3f})", y_val, pred_elkan)

    # cross-check with TunedThresholdClassifierCV, which learns the
    # empirically cost-minimizing threshold directly from data
    tuned = tune_threshold_prefit(calibrated, X_val, y_val, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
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
