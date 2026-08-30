"""
Conformal prediction layer, replacing the hand-tuned confidence formula's
role in "how much do we trust this score" with a statistically
principled, coverage-guaranteed alternative.

Split conformal prediction needs three DISJOINT sets:
  train       -- fits the base classifier
  calibration -- computes nonconformity scores, never seen during training
  test        -- only used to verify empirical coverage matches target

Output is a PREDICTION SET (e.g. {2,3}), not a point estimate. Set size
itself is the uncertainty signal: singleton = confident, multi-element =
"the model doesn't know, defer" -- this is what replaces the old
combined_confidence < 0.40 / < 0.22 hand-picked thresholds.
"""

import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapie.classification import SplitConformalClassifier


# --------------------------------------------------------------------------
# prediction-set uncertainty tiers (Real-Data Addendum STEP 2)
# --------------------------------------------------------------------------
# The conformal prediction set's shape IS the uncertainty signal:
#   exactly one class  -> confident, trust it
#   two or more classes -> ambiguous, escalate one ESI level
#   EMPTY set           -> no class cleared the confidence bar; this is the
#                          maximum-uncertainty case and is treated the same
#                          as the very-low-confidence tier in the original
#                          hybrid_scorer.py design: escalate one level AND
#                          flag requires_senior_review. An empty set must
#                          NEVER fall through with no recommendation shown.
SET_CONFIDENT = "confident"
SET_AMBIGUOUS = "ambiguous"
SET_NO_CONFIDENT_CLASS = "no_confident_class"  # empty set


def classify_prediction_set(set_members) -> str:
    """Map a conformal prediction set to its uncertainty tier by size:
    1 -> confident, >=2 -> ambiguous, 0 -> no_confident_class."""
    n = len(set_members)
    if n == 0:
        return SET_NO_CONFIDENT_CLASS
    if n == 1:
        return SET_CONFIDENT
    return SET_AMBIGUOUS


def resolve_acuity(ml_point_acuity, set_members, safety_floor=None) -> dict:
    """Combine the ML point prediction, its conformal prediction set, and an
    optional deterministic safety floor (e.g. GCS<=8 -> ESI 1) into a final
    acuity plus explicit uncertainty flags.

    Direction is one-directional, exactly as in hybrid_scorer.py: take the
    min() of every signal, then uncertainty only ever escalates further
    (smaller number = more urgent), floored at ESI 1. An empty conformal set
    escalates one level AND sets requires_senior_review; a >=2-class set
    escalates one level; a singleton set is trusted as-is.
    """
    tier = classify_prediction_set(set_members)

    candidates = [int(ml_point_acuity)]
    candidates += [int(c) for c in set_members]  # an empty set contributes nothing
    if safety_floor is not None:
        candidates.append(int(safety_floor))
    base_acuity = min(candidates)

    final_acuity = base_acuity
    escalated_for_uncertainty = False
    requires_senior_review = False

    if tier == SET_AMBIGUOUS and base_acuity > 1:
        final_acuity = base_acuity - 1
        escalated_for_uncertainty = True
    elif tier == SET_NO_CONFIDENT_CLASS:
        if base_acuity > 1:
            final_acuity = base_acuity - 1
            escalated_for_uncertainty = True
        requires_senior_review = True  # regardless of acuity, same as Part 1's P17

    return {
        "final_acuity": final_acuity,
        "base_acuity": base_acuity,
        "set_tier": tier,
        "prediction_set": sorted(int(c) for c in set_members),
        "escalated_for_uncertainty": escalated_for_uncertainty,
        "requires_senior_review": requires_senior_review,
        "safety_floor_applied": safety_floor is not None and int(safety_floor) <= base_acuity,
    }


# --------------------------------------------------------------------------
# shared split-conformal machinery -- the single implementation used by the
# synthetic evaluation below, real_ml_pipeline.run(), and train_and_persist
# --------------------------------------------------------------------------

def fit_split_conformal(estimator, X_cal, y_cal, confidence_level, conformity_score="lac"):
    """Wrap a PREFIT classifier in a MAPIE split-conformal calibrator
    (MAPIE 1.x API: calibrate on a held-out set the model never trained on)."""
    clf = SplitConformalClassifier(
        estimator=estimator, confidence_level=confidence_level,
        prefit=True, conformity_score=conformity_score,
    )
    clf.conformalize(X_cal, y_cal)
    return clf


def prediction_sets(conformal_clf, X):
    """Boolean set-membership matrix, shape (n_samples, n_classes)."""
    _, y_sets = conformal_clf.predict_set(X)
    return y_sets[:, :, 0]


def coverage_stats(y_sets, classes, y_true) -> dict:
    """Empirical coverage (does the set contain the true label?) plus set-size
    stats. empty_set_rate rows route to the SET_NO_CONFIDENT_CLASS tier."""
    cls = list(classes)
    covered = np.array([y_sets[i, cls.index(y_true[i])] for i in range(len(y_true))])
    sizes = y_sets.sum(axis=1)
    return {
        "empirical_coverage": round(float(covered.mean()), 4),
        "avg_set_size": round(float(sizes.mean()), 3),
        "singleton_rate": round(float((sizes == 1).mean()), 3),
        "empty_set_rate": round(float((sizes == 0).mean()), 3),
    }


def _three_way_split_arrays(X, y, seed=42, train_frac=0.6, cal_frac=0.2):
    """Unstratified array split for the synthetic evaluation below only.
    The canonical real-data split (stratified by acuity x age band, on a
    DataFrame) is data/real_data_loader.py::three_way_split."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    n_cal = int(n * cal_frac)
    train_idx = idx[:n_train]
    cal_idx = idx[n_train:n_train + n_cal]
    test_idx = idx[n_train + n_cal:]
    return (X[train_idx], y[train_idx]), (X[cal_idx], y[cal_idx]), (X[test_idx], y[test_idx])


def evaluate_conformal(n=8000, seed=42, confidence_levels=(0.80, 0.90, 0.95)):
    """Standalone evaluation on the synthetic corpus (the pre-real-data
    validation of the technique). Synthetic imports stay function-local so
    the live path (real_scorer -> resolve_acuity) never touches them."""
    from sklearn.ensemble import GradientBoostingClassifier
    from data.legacy_synthetic.synthetic_training_corpus import generate_training_data

    X, y = generate_training_data(n=n, seed=seed)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = _three_way_split_arrays(X, y, seed=seed)
    print(f"train={len(y_tr)}  calibration={len(y_cal)}  test={len(y_te)}")

    base = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=seed)
    base.fit(X_tr, y_tr)

    results = {}
    for conf in confidence_levels:
        mapie_clf = fit_split_conformal(base, X_cal, y_cal, conf)
        stats = coverage_stats(prediction_sets(mapie_clf, X_te), base.classes_, y_te)
        results[conf] = {"target_coverage": conf, **stats}
        print(f"target={conf:.2f}  empirical_coverage={stats['empirical_coverage']:.4f}  "
              f"avg_set_size={stats['avg_set_size']:.3f}  singleton_rate={stats['singleton_rate']:.3f}  "
              f"empty_set_rate={stats['empty_set_rate']:.3f} -> senior-review tier")

    return results


if __name__ == "__main__":
    evaluate_conformal()

    print("\nresolve_acuity() tier behaviour (STEP 2):")
    for label, ml_pt, sset, floor in [
        ("singleton  {3}          ", 3, [3], None),
        ("ambiguous  {3,4}        ", 3, [3, 4], None),
        ("EMPTY set  {}           ", 3, [], None),
        ("EMPTY set + GCS<=8 floor", 3, [], 1),
        ("singleton {2} at ESI 1  ", 1, [1], None),
    ]:
        r = resolve_acuity(ml_pt, sset, safety_floor=floor)
        print(f"  {label} -> final ESI {r['final_acuity']}  tier={r['set_tier']:18} "
              f"escalated={r['escalated_for_uncertainty']!s:5} senior_review={r['requires_senior_review']}")
