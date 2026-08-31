"""
ML risk layer -- learns vitals/demographic patterns from the synthetic
training corpus. Deliberately blind to free-text complaint/observation
content (see features.py) so it complements, rather than duplicates, the
rules engine's text-pattern matching. Outputs a full class-probability
distribution, not just a point prediction, so confidence is a first-class
output rather than an afterthought.
"""

import os
import sys
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.legacy_synthetic.synthetic_training_corpus import generate_training_data
from data.legacy_synthetic.features import extract_features
from data.schema import PatientRecord

_MODEL = None


def train_model(n=3000, seed=42):
    """Train + Platt-calibrate the synthetic-corpus classifier; returns
    (model, held-out metrics dict)."""
    X, y = generate_training_data(n=n, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)

    base = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=seed)
    # calibrate probabilities so "confidence" actually means something (Platt/sigmoid via CV)
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    within_1 = np.mean(np.abs(y_test - y_pred) <= 1)
    report = classification_report(y_test, y_pred, zero_division=0)
    return model, {"exact_accuracy": acc, "within_one_level_accuracy": within_1, "report": report}


def get_model():
    """Train-once, cached-thereafter accessor for the synthetic model."""
    global _MODEL
    if _MODEL is None:
        _MODEL, _stats = train_model()
    return _MODEL


def ml_score(patient: PatientRecord) -> dict:
    """Score one patient: {'predicted_acuity', 'probabilities', 'confidence'}
    (confidence = max calibrated class probability)."""
    model = get_model()
    x = np.array([extract_features(patient)])
    proba = model.predict_proba(x)[0]  # ordered by model.classes_
    classes = model.classes_
    proba_map = {int(c): float(p) for c, p in zip(classes, proba)}
    predicted_acuity = int(classes[np.argmax(proba)])
    confidence = float(np.max(proba))
    return {
        "predicted_acuity": predicted_acuity,
        "probabilities": proba_map,
        "confidence": confidence,
    }


if __name__ == "__main__":
    model, stats = train_model()
    print(f"held-out exact accuracy: {stats['exact_accuracy']:.3f}")
    print(f"held-out within-1-level accuracy: {stats['within_one_level_accuracy']:.3f}")
    print(stats["report"])

    from data.synthetic_patients import load_patients
    records, meta = load_patients()
    print(f"\n{'ID':4} {'age':>5} {'band':10} {'ML_pred':>7} {'conf':>6} {'expected':>8}")
    for p in records:
        x = np.array([extract_features(p)])
        proba = model.predict_proba(x)[0]
        classes = model.classes_
        r = {
            "predicted_acuity": int(classes[np.argmax(proba)]),
            "confidence": float(np.max(proba)),
        }
        expected = meta[p.patient_id]["expected_acuity"]
        match = "OK" if r["predicted_acuity"] == expected else "diff"
        print(f"{p.patient_id:4} {p.age_years:5.1f} {p.age_band.value:10} "
              f"{r['predicted_acuity']:7} {r['confidence']:6.2f} {expected:8}  [{match}]")
