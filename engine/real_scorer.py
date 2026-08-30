"""
score_real_patient() -- the ONE scoring entry point for the real-data
path. Every recommendation the dashboard, the bus-accident demo, and the
tests show goes through this function; there is no separate or simplified
path (addendum / Part 2 Section 7 constraint).

Chain:
  real-schema row  ->  feature vector (row_to_feature_dict)
                   ->  5-class model: point prediction + class probabilities
                   ->  split-conformal prediction set at the chosen coverage
                   ->  real_rules_acuity(): deterministic safety floor
                       (GCS<=8 -> ESI 1, anticoag Hx + head-strike -> ESI 2, ...)
                   ->  resolve_acuity(): min(point, set, floor), then
                       one-directional tier escalation. EMPTY set = the
                       max-uncertainty tier (escalate + senior review).
                   ->  SHAP: top per-feature drivers for the predicted class
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import joblib
import shap

from engine.real_ml_pipeline import row_to_feature_dict, FEATURE_COLUMNS
from engine.real_rules_engine import real_rules_acuity
from engine.conformal import resolve_acuity
from engine.train_and_persist import train_and_persist, MODELS_DIR, artifacts_present

_ARTIFACTS = None


def load_artifacts(models_dir=MODELS_DIR, retrain_if_missing=True):
    """Load (and cache) the persisted model / conformal calibrators / metadata.
    Trains + persists them first if they are not on disk."""
    global _ARTIFACTS
    if _ARTIFACTS is not None and _ARTIFACTS["_dir"] == models_dir:
        return _ARTIFACTS
    if not artifacts_present(models_dir):
        if not retrain_if_missing:
            raise FileNotFoundError(
                f"no model artifacts in {models_dir}; run `python engine/train_and_persist.py`"
            )
        train_and_persist(models_dir, verbose=True)

    model = joblib.load(os.path.join(models_dir, "real_model.joblib"))
    conformal = joblib.load(os.path.join(models_dir, "conformal.joblib"))
    metadata = joblib.load(os.path.join(models_dir, "metadata.joblib"))
    _ARTIFACTS = {
        "_dir": models_dir,
        "model": model,
        "conformal": conformal,               # {0.80|0.90|0.95: SplitConformalClassifier}
        "metadata": metadata,
        "classes": list(model.classes_),
        "explainer": shap.TreeExplainer(model),
        "feature_columns": metadata["feature_columns"],
    }
    return _ARTIFACTS


def _feature_frame(row, has_history=None) -> pd.DataFrame:
    feats = row_to_feature_dict(row, has_history=has_history)
    return pd.DataFrame([feats])[FEATURE_COLUMNS]


def _shap_top(art, X: pd.DataFrame, predicted_class: int, k: int = 5):
    sv = art["explainer"].shap_values(X)
    ci = art["classes"].index(int(predicted_class))
    if isinstance(sv, list):            # older shap: list[n_classes] of (n, n_feat)
        vals = np.asarray(sv[ci])[0]
    else:
        arr = np.asarray(sv)
        vals = arr[0, :, ci] if arr.ndim == 3 else arr[0]   # (n, n_feat, n_classes) | binary (n, n_feat)
    order = np.argsort(-np.abs(vals))[:k]
    return [
        {"feature": FEATURE_COLUMNS[j], "value": float(X.iloc[0, j]), "shap": round(float(vals[j]), 4)}
        for j in order
    ]


def score_real_patient(row, note: str = "", target_coverage: float = 0.90, has_history=None) -> dict:
    """`row`: mapping with real-schema keys (age, gcs_total, heart_rate,
    mental_status_triage, hx_*, ...). `note`: free-text nurse observation
    (prose -- goes through the assertion-aware ConText pipeline, never
    negation-blind regex). Returns a single result dict; `final_acuity`
    and the uncertainty flags are always present."""
    art = load_artifacts()
    model = art["model"]
    conf = art["conformal"].get(target_coverage) or art["conformal"][0.90]
    classes = art["classes"]

    X = _feature_frame(row, has_history=has_history)  # DataFrame with FEATURE_COLUMNS names
    proba = model.predict_proba(X)[0]
    ml_point = int(classes[int(np.argmax(proba))])

    _, y_sets = conf.predict_set(X)
    y_sets = y_sets[:, :, 0]
    prediction_set = [int(classes[j]) for j in range(len(classes)) if y_sets[0, j]]

    rules = real_rules_acuity(row, note=note)
    res = resolve_acuity(ml_point, prediction_set, safety_floor=rules["acuity"])

    return {
        "final_acuity": res["final_acuity"],
        "ml_point_acuity": ml_point,
        "base_acuity": res["base_acuity"],
        "prediction_set": res["prediction_set"],
        "set_tier": res["set_tier"],
        "escalated_for_uncertainty": res["escalated_for_uncertainty"],
        "requires_senior_review": res["requires_senior_review"],
        "rules_acuity": rules["acuity"],
        "rules_reasons": rules["reasons"],
        "rules_floor_fired": rules["acuity"] < ml_point,
        "safety_floor_applied": res["safety_floor_applied"],
        "class_probabilities": {int(c): round(float(p), 4) for c, p in zip(classes, proba)},
        "shap_top": _shap_top(art, X, ml_point),
        "age_band": rules["age_band"],
        "vitals_status": rules["per_vital"],
        "target_coverage": target_coverage,
    }


if __name__ == "__main__":
    demo = [
        ("BUS03 anticoag + minor head bump, reassuring vitals",
         dict(age=78, gcs_total=15, mental_status_triage="alert", heart_rate=88, respiratory_rate=18,
              systolic_bp=128, diastolic_bp=76, spo2=96, temperature_c=36.6, pain_score=3,
              num_prior_ed_visits_12m=1, num_prior_admissions_12m=0, num_active_medications=4,
              num_comorbidities=3, hx_coagulopathy=1, hx_atrial_fibrillation=1),
         "elderly, anticoagulated, minor head bump -- reassuring vitals, high bleed risk"),
        ("GCS 6 polytrauma",
         dict(age=34, gcs_total=6, mental_status_triage="unresponsive", heart_rate=132, respiratory_rate=28,
              systolic_bp=78, diastolic_bp=48, spo2=88, temperature_c=36.1),
         "ejected from bus, severe polytrauma"),
        ("healthy walk-in",
         dict(age=30, gcs_total=15, mental_status_triage="alert", heart_rate=72, respiratory_rate=14,
              systolic_bp=120, diastolic_bp=78, spo2=99, temperature_c=36.8, pain_score=1),
         "stubbed toe, wants it looked at"),
    ]
    for label, row, note in demo:
        r = score_real_patient(row, note=note)
        print(f"\n{label}")
        print(f"  final ESI {r['final_acuity']}  (ml {r['ml_point_acuity']}, set {r['prediction_set']} "
              f"[{r['set_tier']}], rules {r['rules_acuity']})  "
              f"SR={r['requires_senior_review']}  floor_fired={r['rules_floor_fired']}")
        if r["rules_floor_fired"]:
            print(f"    rules: {r['rules_reasons'][-1]}")
        print(f"    SHAP top: " + ", ".join(f"{d['feature']}={d['shap']:+.2f}" for d in r["shap_top"][:3]))
