"""
STEP 4 -- score_real_patient() is the single entry point for the real-data
path (dashboard + bus demo + these tests all call it). Skipped if the
provided CSVs / trained artifacts are not available.
"""

import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HAVE_DATA = os.path.exists(os.path.join(REPO, "data", "train.csv"))
_HAVE_MODELS = os.path.exists(os.path.join(REPO, "models", "real_model.joblib"))

pytestmark = pytest.mark.skipif(
    not (_HAVE_DATA or _HAVE_MODELS),
    reason="needs data/train.csv (to train) or a prebuilt models/ directory",
)


@pytest.fixture(scope="module")
def score():
    from engine.real_scorer import score_real_patient, load_artifacts
    load_artifacts()  # train+persist once if needed
    return score_real_patient


REQUIRED_KEYS = {
    "final_acuity", "ml_point_acuity", "base_acuity", "prediction_set", "set_tier",
    "escalated_for_uncertainty", "requires_senior_review", "rules_acuity", "rules_reasons",
    "rules_floor_fired", "safety_floor_applied", "class_probabilities", "shap_top",
    "age_band", "vitals_status", "target_coverage",
}

_HEALTHY = dict(age=30, gcs_total=15, mental_status_triage="alert", heart_rate=72,
                respiratory_rate=14, systolic_bp=120, diastolic_bp=78, spo2=99,
                temperature_c=36.8, pain_score=1)

_BUS03 = dict(age=78, gcs_total=15, mental_status_triage="alert", heart_rate=88,
              respiratory_rate=18, systolic_bp=128, diastolic_bp=76, spo2=96,
              temperature_c=36.6, pain_score=3, num_prior_ed_visits_12m=1,
              num_active_medications=4, num_comorbidities=3,
              hx_coagulopathy=1, hx_atrial_fibrillation=1)

_GCS6 = dict(age=34, gcs_total=6, mental_status_triage="unresponsive", heart_rate=132,
             respiratory_rate=28, systolic_bp=78, diastolic_bp=48, spo2=88, temperature_c=36.1)


def test_result_shape_and_ranges(score):
    r = score(_HEALTHY, note="stubbed toe")
    assert set(r) == REQUIRED_KEYS
    assert 1 <= r["final_acuity"] <= 5
    assert 1 <= r["ml_point_acuity"] <= 5
    assert isinstance(r["prediction_set"], list)
    # class_probabilities are rounded to 4dp for display/audit legibility, so
    # the sum drifts a few x1e-4 from exactly 1.0
    assert abs(sum(r["class_probabilities"].values()) - 1.0) < 1e-3
    assert 1 <= len(r["shap_top"]) <= 5
    assert all({"feature", "value", "shap"} <= set(d) for d in r["shap_top"])


def test_healthy_patient_is_low_acuity_and_not_flagged(score):
    r = score(_HEALTHY, note="here to get a form signed")
    assert r["final_acuity"] >= 4
    assert r["requires_senior_review"] is False
    assert r["rules_floor_fired"] is False


def test_bus03_anticoag_head_bump_is_rescued_to_at_least_esi2(score):
    r = score(_BUS03, note="elderly, anticoagulated, minor head bump -- reassuring vitals")
    assert r["ml_point_acuity"] >= 3, "the ML model alone under-triages this (the whole point)"
    assert r["final_acuity"] <= 2, f"rules floor must rescue BUS03, got ESI {r['final_acuity']}"
    assert r["rules_floor_fired"] is True
    assert any("anticoagulant" in reason.lower() for reason in r["rules_reasons"])


def test_gcs6_is_esi1(score):
    r = score(_GCS6, note="ejected from vehicle, unresponsive at scene")
    assert r["final_acuity"] == 1
    assert r["rules_acuity"] == 1


def test_negated_note_symptom_does_not_escalate(score):
    r = score(
        dict(age=40, gcs_total=15, mental_status_triage="alert", heart_rate=76,
             respiratory_rate=14, systolic_bp=122, diastolic_bp=78, spo2=99,
             temperature_c=36.8, pain_score=2),
        note="here for a medication refill. Denies chest pain. No shortness of breath.",
    )
    assert r["rules_acuity"] == 5
    assert r["final_acuity"] >= 4


def test_final_never_less_urgent_than_min_of_ml_set_and_rules(score):
    for row, note in [(_HEALTHY, "toe"), (_BUS03, "minor head bump"), (_GCS6, "unresponsive")]:
        r = score(row, note=note)
        signals = [r["ml_point_acuity"], r["rules_acuity"]] + (r["prediction_set"] or [])
        assert r["final_acuity"] <= min(signals)


def test_target_coverage_is_selectable(score):
    r80 = score(_HEALTHY, note="toe", target_coverage=0.80)
    r95 = score(_HEALTHY, note="toe", target_coverage=0.95)
    # wider target coverage never yields a smaller prediction set
    assert len(r95["prediction_set"]) >= len(r80["prediction_set"]) or r80["set_tier"] == "no_confident_class"
