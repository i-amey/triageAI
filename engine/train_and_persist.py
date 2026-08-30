"""
Trains the real-data models once and persists them to models/ so the
scorer and the dashboard load in milliseconds instead of retraining a
~90-second pipeline on every launch.

Artifacts (all joblib):
  models/real_model.joblib   primary 5-class HistGradientBoostingClassifier
  models/mono_model.joblib   binary high-acuity model WITH monotonic_cst
                             (multiclass can't carry the constraint -- kept
                             as a monotonic sanity check, not on the path)
  models/conformal.joblib    {0.80|0.90|0.95: fitted SplitConformalClassifier}
  models/metadata.joblib     feature columns, classes, held-out test metrics
                             (accuracy, confusion matrix, coverage table,
                             empty-set rate) for the Model Validation view

Re-run with --force to retrain. The models/ dir is gitignored -- rebuild
it from the CSVs with `python engine/train_and_persist.py`.
"""

import os
import sys
import json
import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from mapie.classification import SplitConformalClassifier

from data.real_data_loader import load_joined, three_way_split
from engine.real_ml_pipeline import build_features, build_monotonic_constraints, FEATURE_COLUMNS

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
CONFIDENCE_LEVELS = (0.80, 0.90, 0.95)
_ARTIFACTS = ("real_model.joblib", "mono_model.joblib", "conformal.joblib", "metadata.joblib")


def artifacts_present(models_dir=MODELS_DIR) -> bool:
    return all(os.path.exists(os.path.join(models_dir, a)) for a in _ARTIFACTS)


def train_and_persist(models_dir=MODELS_DIR, force=False, verbose=True):
    if artifacts_present(models_dir) and not force:
        if verbose:
            print(f"artifacts already present in {models_dir} (use force=True to retrain)")
        return models_dir

    os.makedirs(models_dir, exist_ok=True)
    if verbose:
        print("loading + joining real dataset...")
    df = load_joined()
    train_df, cal_df, test_df = three_way_split(df)

    X_train = build_features(train_df, mask_history_frac=0.5)  # masking augmentation -- TRAIN ONLY
    X_cal = build_features(cal_df)
    X_test = build_features(test_df)
    y_train = train_df["triage_acuity"].to_numpy()
    y_cal = cal_df["triage_acuity"].to_numpy()
    y_test = test_df["triage_acuity"].to_numpy()

    if verbose:
        print(f"train={len(X_train)} cal={len(X_cal)} test={len(X_test)}  -- training 5-class model...")
    model = HistGradientBoostingClassifier(max_iter=200, random_state=42)
    model.fit(X_train, y_train)

    if verbose:
        print("training binary high-acuity model with monotonic constraints...")
    mono_model = HistGradientBoostingClassifier(
        monotonic_cst=build_monotonic_constraints(), max_iter=200, random_state=42
    )
    mono_model.fit(X_train, (y_train <= 2).astype(int))

    if verbose:
        print("fitting split-conformal calibrators at 80 / 90 / 95%...")
    conformal = {}
    coverage_table = {}
    classes = list(model.classes_)
    for tgt in CONFIDENCE_LEVELS:
        clf = SplitConformalClassifier(estimator=model, confidence_level=tgt, prefit=True, conformity_score="lac")
        clf.conformalize(X_cal, y_cal)
        conformal[tgt] = clf
        _, y_sets = clf.predict_set(X_test)
        y_sets = y_sets[:, :, 0]
        covered = np.array([y_sets[i, classes.index(y_test[i])] for i in range(len(y_test))])
        sizes = y_sets.sum(axis=1)
        coverage_table[tgt] = {
            "empirical_coverage": round(float(covered.mean()), 4),
            "avg_set_size": round(float(sizes.mean()), 3),
            "singleton_rate": round(float((sizes == 1).mean()), 3),
            "empty_set_rate": round(float((sizes == 0).mean()), 3),
        }

    y_pred = model.predict(X_test)
    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "classes": [int(c) for c in classes],
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(X_train)), "n_calibration": int(len(X_cal)), "n_test": int(len(X_test)),
        "metrics": {
            "exact_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "within_one_level_accuracy": round(float(np.mean(np.abs(y_test - y_pred) <= 1)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[1, 2, 3, 4, 5]).tolist(),
            "binary_high_acuity_accuracy": round(
                float(accuracy_score((y_test <= 2).astype(int), mono_model.predict(X_test))), 4
            ),
            "coverage_table": coverage_table,
        },
    }

    joblib.dump(model, os.path.join(models_dir, "real_model.joblib"))
    joblib.dump(mono_model, os.path.join(models_dir, "mono_model.joblib"))
    joblib.dump(conformal, os.path.join(models_dir, "conformal.joblib"))
    joblib.dump(metadata, os.path.join(models_dir, "metadata.joblib"))

    if verbose:
        print(f"\npersisted 4 artifacts to {models_dir}")
        print(json.dumps(metadata["metrics"], indent=2))
    return models_dir


if __name__ == "__main__":
    train_and_persist(force="--force" in sys.argv)
