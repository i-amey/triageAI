"""
Validates that monotonic constraints actually do what they're for: risk
of high acuity should never DECREASE as a vital sign gets worse, holding
everything else fixed. This is a structural guarantee enforced at
split-time by the tree ensemble, not a soft preference -- and it's cheap
to add on top of the existing feature set.

Binary reduction for this check: is_high_acuity = (true acuity <= 2).
"""

import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import HistGradientBoostingClassifier
from data.legacy_synthetic.features import FEATURE_NAMES
from engine import modeling

# +1 = risk must be non-decreasing as feature increases
# -1 = risk must be non-increasing as feature increases
#  0 = no constraint
MONOTONIC_MAP = {
    "heart_rate": +1,       # higher HR -> more risk (deviation from normal, simplification)
    "resp_rate": +1,        # higher RR -> more risk
    "spo2": -1,              # lower SpO2 -> more risk, so risk decreases as SpO2 increases
    "age_years": 0,
    "temp_c": 0,             # non-monotonic in general (both fever AND hypothermia are risk) -- left unconstrained
    "vitals_completeness": -1,  # more complete data -> (all else equal) less unresolved risk
}


def build_monotonic_constraints():
    return modeling.build_monotonic_constraints(FEATURE_NAMES, MONOTONIC_MAP)


def validate_monotonicity(n=6000, seed=42):
    from data.legacy_synthetic.synthetic_training_corpus import generate_training_data

    X, y = generate_training_data(n=n, seed=seed)
    y_binary = (y <= 2).astype(int)  # high-acuity vs not

    cst = build_monotonic_constraints()
    model = HistGradientBoostingClassifier(monotonic_cst=cst, max_iter=150, random_state=seed)
    model.fit(X, y_binary)

    hr_idx = FEATURE_NAMES.index("heart_rate")
    base = X[0].copy()
    hr_sweep = np.linspace(50, 180, 20)
    probs = []
    for hr in hr_sweep:
        row = base.copy()
        row[hr_idx] = hr
        p = model.predict_proba(row.reshape(1, -1))[0, 1]
        probs.append(p)

    probs = np.array(probs)
    is_monotonic = np.all(np.diff(probs) >= -1e-9)
    print("heart_rate sweep 50->180, P(high acuity):")
    for hr, p in zip(hr_sweep, probs):
        print(f"  HR={hr:6.1f}  P(high_acuity)={p:.4f}")
    print(f"monotonic non-decreasing: {is_monotonic}")

    # sanity check: an UNCONSTRAINED model on the same data need not be monotonic
    unconstrained = HistGradientBoostingClassifier(max_iter=150, random_state=seed)
    unconstrained.fit(X, y_binary)
    probs_u = []
    for hr in hr_sweep:
        row = base.copy()
        row[hr_idx] = hr
        probs_u.append(unconstrained.predict_proba(row.reshape(1, -1))[0, 1])
    probs_u = np.array(probs_u)
    is_monotonic_u = np.all(np.diff(probs_u) >= -1e-9)
    print(f"\nunconstrained model monotonic non-decreasing (for comparison): {is_monotonic_u}")
    n_violations_u = np.sum(np.diff(probs_u) < -1e-9)
    print(f"unconstrained model has {n_violations_u} local decreases across the sweep")

    return is_monotonic


if __name__ == "__main__":
    validate_monotonicity()
