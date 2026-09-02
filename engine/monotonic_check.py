"""
Validates that monotonic constraints actually do what they're for: risk
of high acuity should never DECREASE as a vital sign gets worse, holding
everything else fixed. This is a structural guarantee enforced at
split-time by the tree ensemble, not a soft preference.

Runs on the real provided dataset (train.csv joined with patient_history
and chief_complaints), using the same canonical seed-42 stratified
60/20/20 split and the same feature builder as train_and_persist.py, so
the model swept here is built exactly like the auxiliary monotonic model
the pipeline persists to models/mono_model.joblib.

Binary reduction for this check: is_high_acuity = (triage_acuity <= 2).
scikit-learn's monotonic_cst has no multiclass support, which is why the
constraint lives on this binary reduction rather than on the 5-class
model -- see engine/real_ml_pipeline.py.

Run:  python engine/monotonic_check.py
"""

import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import HistGradientBoostingClassifier

from data.real_data_loader import load_joined, three_way_split
from engine.real_ml_pipeline import FEATURE_COLUMNS, build_features, build_monotonic_constraints

# vitals to sweep: (feature, range, expected direction of P(high acuity))
SWEEPS = [
    ("heart_rate", np.linspace(50, 180, 20), +1),
    ("respiratory_rate", np.linspace(8, 40, 20), +1),
    ("spo2", np.linspace(80, 100, 20), -1),
]


def _base_rows(model, X, n=25):
    """Pick sweep starting points near the decision boundary. A row the model
    already scores at P=1.0 is saturated -- moving one vital cannot change it,
    so it would report zero violations no matter what the model does."""
    proba = model.predict_proba(X)[:, 1]
    order = np.argsort(np.abs(proba - 0.5))[:n]
    return X[order], proba[order]


def _sweep(model, base_rows, feature, values, direction):
    """Hold a real encounter fixed, move one feature across its range, and
    check P(high acuity) never moves against the constrained direction.
    Returns (total violations across all base rows, one example curve)."""
    col = FEATURE_COLUMNS.index(feature)
    violations = 0
    example = None
    for i, base in enumerate(base_rows):
        grid = np.repeat(base.reshape(1, -1), len(values), axis=0)
        grid[:, col] = values
        probs = model.predict_proba(grid)[:, 1]
        violations += int(np.sum(np.diff(probs) * direction < -1e-9))
        if i == 0:
            example = probs
    return violations, example


def validate_monotonicity(seed=42, n_base_rows=25):
    print("loading real dataset (canonical seed-42 stratified 60/20/20 split)...")
    df = load_joined()
    train_df, _cal_df, test_df = three_way_split(df, seed=seed)

    X_train = build_features(train_df, mask_history_frac=0.5).to_numpy()
    X_test = build_features(test_df).to_numpy()
    y_train = (train_df["triage_acuity"].to_numpy() <= 2).astype(int)
    y_test = (test_df["triage_acuity"].to_numpy() <= 2).astype(int)
    print(f"train={len(X_train)}  test={len(X_test)}  "
          f"high-acuity rate: train={y_train.mean():.3f} test={y_test.mean():.3f}")

    cst = build_monotonic_constraints()
    constrained = HistGradientBoostingClassifier(monotonic_cst=cst, max_iter=200, random_state=seed)
    constrained.fit(X_train, y_train)
    unconstrained = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    unconstrained.fit(X_train, y_train)

    print(f"\nbinary high-acuity accuracy on held-out test -- "
          f"constrained: {constrained.score(X_test, y_test):.4f}  "
          f"unconstrained: {unconstrained.score(X_test, y_test):.4f}")

    # sweep from rows the model is genuinely undecided about: a saturated row
    # (P ~ 1.0) cannot move, so it would pass every check vacuously
    base_c, proba_c = _base_rows(constrained, X_test, n_base_rows)
    base_u, _ = _base_rows(unconstrained, X_test, n_base_rows)
    print(f"sweeping {n_base_rows} near-boundary test encounters "
          f"(P(high acuity) {proba_c.min():.3f}-{proba_c.max():.3f}), {len(SWEEPS[0][1])} points each")

    all_clean = True
    for feature, values, direction in SWEEPS:
        moves = "rises" if direction > 0 else "falls"
        viol_c, curve_c = _sweep(constrained, base_c, feature, values, direction)
        viol_u, curve_u = _sweep(unconstrained, base_u, feature, values, direction)
        print(f"\n{feature} {values[0]:.0f}->{values[-1]:.0f} "
              f"(P(high acuity) must not fall as {feature} {moves}):")
        print(f"  constrained    violations={viol_c:4}   example curve "
              f"{curve_c.min():.3f}..{curve_c.max():.3f}")
        print(f"  unconstrained  violations={viol_u:4}   example curve "
              f"{curve_u.min():.3f}..{curve_u.max():.3f}   <- no guarantee, for comparison")
        all_clean = all_clean and viol_c == 0

    print(f"\nall constrained sweeps monotonic: {all_clean}")
    return all_clean


if __name__ == "__main__":
    validate_monotonicity()
