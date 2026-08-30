"""
Shared model-construction and cost-sensitive decision helpers.

Single home for logic that was first validated standalone on the synthetic
corpus (monotonic_check.py, cost_threshold.py) and later needed again by
the real-data pipeline: building a HistGradientBoostingClassifier
monotonic-constraint vector from a feature list + direction map, and
deriving a cost-minimizing binary decision threshold (Elkan's closed form,
cross-checked against scikit-learn's TunedThresholdClassifierCV). Both the
standalone synthetic scripts AND the real-data path import from here --
one implementation, one place to change.
"""

from sklearn.metrics import make_scorer, confusion_matrix
from sklearn.model_selection import TunedThresholdClassifierCV


def build_monotonic_constraints(feature_names, monotonic_map) -> list:
    """Constraint vector for HistGradientBoostingClassifier(monotonic_cst=...).

    +1 = predicted risk must be non-decreasing as the feature increases,
    -1 = non-increasing, 0 (any feature absent from the map) = unconstrained.
    """
    return [monotonic_map.get(name, 0) for name in feature_names]


def elkan_threshold(cost_fn: float, cost_fp: float) -> float:
    """Elkan (2001): for a calibrated classifier, the cost-minimizing
    decision threshold on P(positive) is p* = cost_FP / (cost_FP + cost_FN).
    Here the positive class is "high-acuity", so a false negative is the
    undertriage direction (the higher-harm error)."""
    return cost_fp / (cost_fp + cost_fn)


def expected_cost(y_true, y_pred, cost_fn: float, cost_fp: float) -> dict:
    """Confusion counts plus total expected cost under the given cost matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "fn": int(fn), "fp": int(fp), "tn": int(tn), "tp": int(tp),
        "cost": float(fp * cost_fp + fn * cost_fn),
    }


def make_cost_scorer(cost_fn: float, cost_fp: float):
    """sklearn scorer (higher is better) = negative total expected cost."""
    def _neg_cost(y_true, y_pred):
        return -expected_cost(y_true, y_pred, cost_fn, cost_fp)["cost"]
    return make_scorer(_neg_cost)


def tune_threshold_prefit(calibrated_estimator, X_val, y_val, cost_fn: float, cost_fp: float):
    """Learn the empirically cost-minimizing threshold on held-out data with
    TunedThresholdClassifierCV (prefit estimator, no refit)."""
    tuned = TunedThresholdClassifierCV(
        calibrated_estimator, scoring=make_cost_scorer(cost_fn, cost_fp), cv="prefit", refit=False
    )
    tuned.fit(X_val, y_val)
    return tuned


def report_threshold_costs(name: str, y_true, y_pred, cost_fn: float, cost_fp: float) -> dict:
    """Print one comparison line (shared by the synthetic and real scripts)
    and return the underlying counts/cost."""
    c = expected_cost(y_true, y_pred, cost_fn, cost_fp)
    print(f"{name:22} FN={c['fn']:4} FP={c['fp']:4} TN={c['tn']:4} TP={c['tp']:4}  expected_cost={c['cost']:.0f}")
    return c
