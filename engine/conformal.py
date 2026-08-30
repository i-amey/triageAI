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
from sklearn.ensemble import GradientBoostingClassifier
from mapie.classification import SplitConformalClassifier
from data.synthetic_training_corpus import generate_training_data


def three_way_split(X, y, seed=42, train_frac=0.6, cal_frac=0.2):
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
    X, y = generate_training_data(n=n, seed=seed)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = three_way_split(X, y, seed=seed)
    print(f"train={len(y_tr)}  calibration={len(y_cal)}  test={len(y_te)}")

    base = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=seed)
    base.fit(X_tr, y_tr)

    results = {}
    for conf in confidence_levels:
        # MAPIE 1.x API: prefit base estimator, calibrate on held-out cal set
        mapie_clf = SplitConformalClassifier(
            estimator=base, confidence_level=conf, prefit=True, conformity_score="lac"
        )
        mapie_clf.conformalize(X_cal, y_cal)

        y_pred, y_sets = mapie_clf.predict_set(X_te)
        y_sets = y_sets[:, :, 0]  # shape (n_samples, n_classes) boolean membership

        # empirical coverage: does the prediction set contain the true label?
        classes = base.classes_
        covered = np.array([y_sets[i, np.where(classes == y_te[i])[0][0]] for i in range(len(y_te))])
        coverage = covered.mean()

        set_sizes = y_sets.sum(axis=1)
        avg_size = set_sizes.mean()
        singleton_rate = (set_sizes == 1).mean()

        results[conf] = {
            "target_coverage": conf,
            "empirical_coverage": round(coverage, 4),
            "avg_set_size": round(avg_size, 3),
            "singleton_rate": round(singleton_rate, 3),
        }
        print(f"target={conf:.2f}  empirical_coverage={coverage:.4f}  "
              f"avg_set_size={avg_size:.3f}  singleton_rate={singleton_rate:.3f}")

    return results


if __name__ == "__main__":
    evaluate_conformal()
