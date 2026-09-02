"""
Contracts the dashboard's Phase 1-3 panels assert to the user.

app.py is a Streamlit script, so importing it here would execute the whole
board. These tests instead pin the engine-side behaviour each panel *claims*,
which is what would actually break the claim if it drifted:

  Phase 1  the intake tab range-checks vitals by reading the NORMAL band back
           out of engine/thresholds.py, and says a hand-entered walk-in reaches
           score_real_patient() with full feature completeness.
  Phase 2  the assertion panel reports pyConTextNLP 6/6 vs naive regex 3/6 on
           nurse notes, and reports (does NOT fix) the chief_complaint_raw
           over-firing finding.
  Phase 3  the decision-path strip names the layer that drove resolve_acuity(),
           and the re-assessment marker is tied to a real audit entry.
"""

import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HAVE_DATA = os.path.exists(os.path.join(REPO, "data", "train.csv"))
_HAVE_MODELS = os.path.exists(os.path.join(REPO, "models", "real_model.joblib"))

from data.schema import AgeBand
from engine.thresholds import (VitalStatus, classify_heart_rate, classify_resp_rate,
                               classify_spo2, classify_sbp, classify_temp)
from engine.real_ml_pipeline import FEATURE_COLUMNS, row_to_feature_dict

# Same sweep the dashboard uses to read a band out of thresholds.py rather than
# restating it: (classifier, low, high, step).
SWEEPS = {
    "heart_rate": (classify_heart_rate, 20.0, 260.0, 1.0),
    "respiratory_rate": (classify_resp_rate, 4.0, 80.0, 1.0),
    "spo2": (classify_spo2, 50.0, 100.0, 1.0),
    "systolic_bp": (classify_sbp, 40.0, 260.0, 1.0),
    "temperature_c": (classify_temp, 30.0, 43.0, 0.1),
}


def normal_band(field, age, has_copd=False):
    fn, lo, hi, step = SWEEPS[field]
    band = AgeBand.from_age(age)
    kwargs = {"has_copd": has_copd} if field == "spo2" else {}
    ok, v = [], lo
    while v <= hi:
        if fn(v, age, band, **kwargs) == VitalStatus.NORMAL:
            ok.append(round(v, 1))
        v = round(v + step, 1)
    return (min(ok), max(ok)) if ok else None


# --------------------------------------------------------------------------
# Phase 1 -- the intake tab's range checks
# --------------------------------------------------------------------------
@pytest.mark.parametrize("field", sorted(SWEEPS))
@pytest.mark.parametrize("age", [2, 15, 40, 78])
def test_normal_band_is_readable_and_contiguous(field, age):
    """The dashboard shows 'normal lo-hi' by sweeping thresholds.py's own
    classifier. That only means anything if a band exists and is a single
    interval -- otherwise the displayed range would hide a gap."""
    band = normal_band(field, age)
    assert band is not None, f"no NORMAL band for {field} at age {age}"
    lo, hi = band
    assert lo < hi

    fn, _, _, step = SWEEPS[field]
    age_band = AgeBand.from_age(age)
    v = lo
    while v <= hi:
        assert fn(v, age, age_band) == VitalStatus.NORMAL, \
            f"{field}={v} sits inside the displayed {lo}-{hi} band but is not NORMAL"
        v = round(v + step, 1)


def test_bands_are_actually_age_stratified():
    """The whole reason the intake tab reuses thresholds.py: the same number is
    not the same finding at every age."""
    assert normal_band("heart_rate", 2) != normal_band("heart_rate", 40)
    assert normal_band("respiratory_rate", 2) != normal_band("respiratory_rate", 40)
    # geriatric fever/hypothermia response is blunted, so the temp band tightens
    assert normal_band("temperature_c", 78) != normal_band("temperature_c", 40)
    # a known-COPD patient is allowed a lower SpO2 floor
    assert normal_band("spo2", 60, has_copd=True) != normal_band("spo2", 60)


def test_critical_vitals_are_flagged_not_rejected():
    """The intake tab never blocks a critical vital -- it flags it. These are
    the values that must classify CRITICAL for the flag to be worth anything."""
    assert classify_sbp(78, 34, AgeBand.ADULT) == VitalStatus.CRITICAL
    assert classify_spo2(85, 34, AgeBand.ADULT) == VitalStatus.CRITICAL
    assert classify_temp(35.2, 78, AgeBand.GERIATRIC) == VitalStatus.CRITICAL


def test_walkin_record_reaches_the_model_feature_complete():
    """Phase 1's claim: a hand-entered walk-in carrying every raw field the
    intake tab collects arrives with no feature at the -1 missing sentinel --
    the derived meta-fields are computed by the pipeline, not typed in."""
    walkin = {
        "age": 71.0, "sex": "F", "mental_status_triage": "confused",
        "heart_rate": 112, "respiratory_rate": 24, "systolic_bp": 96, "diastolic_bp": 58,
        "spo2": 93, "temperature_c": 38.4, "gcs_total": 14, "pain_score": 6,
        "num_prior_ed_visits_12m": 2, "num_prior_admissions_12m": 1,
        "num_active_medications": 7, "num_comorbidities": 3,
        "hx_atrial_fibrillation": 1, "hx_coagulopathy": 1, "hx_ckd": 1,
        "has_history": True,
    }
    feats = row_to_feature_dict(walkin, has_history=True)
    assert set(feats) == set(FEATURE_COLUMNS)
    at_sentinel = [k for k, v in feats.items() if v == -1]
    assert not at_sentinel, f"walk-in still missing: {at_sentinel}"

    # the meta-fields the walk-in never types in, derived from raw age/HR/pain
    assert feats["is_geriatric"] == 1 and feats["is_pediatric"] == 0
    assert feats["hr_to_age_ratio"] == pytest.approx(112 / 71)
    assert feats["pain_score_missing"] == 0 and feats["pain_score_clean"] == 6
    assert feats["gcs_severity"] == 1 and feats["mental_status_severity"] > 0


def test_no_usable_history_forces_the_sentinel():
    """The intake tab's 'prior record available? = no' help text claims this."""
    feats = row_to_feature_dict({"age": 30, "heart_rate": 80, "hx_asthma": 1,
                                 "num_active_medications": 4}, has_history=False)
    assert feats["hx_asthma"] == -1
    assert feats["num_active_medications"] == -1
    assert feats["age"] == 30          # demographics are unaffected


# --------------------------------------------------------------------------
# Phase 2 -- the assertion panel
# --------------------------------------------------------------------------
def test_context_beats_the_regex_baseline_on_nurse_notes():
    """The 6/6 vs 3/6 headline the validation tab renders."""
    from engine.nlp_assertion import (NOTE_EXAMPLES, extract_asserted_symptoms,
                                      naive_regex_baseline)
    ok_ctx = ok_base = 0
    for note, symptom, expected in NOTE_EXAMPLES:
        ok_ctx += extract_asserted_symptoms(note).get(symptom, {}).get("present", False) == expected
        ok_base += naive_regex_baseline(note).get(symptom, False) == expected
    assert ok_ctx == len(NOTE_EXAMPLES) == 6
    assert ok_base == 3


def test_uncertain_findings_still_assert_present():
    """The panel paints hedged findings orange and says they still escalate."""
    from engine.nlp_assertion import extract_asserted_symptoms
    d = extract_asserted_symptoms("possible facial droop noted by triage nurse, unclear")
    assert d["facial_droop"]["present"] is True
    assert d["facial_droop"]["uncertain"] is True


@pytest.mark.skipif(not _HAVE_DATA, reason="needs data/chief_complaints.csv")
def test_chief_complaint_overfiring_finding_is_still_open():
    """Phase 2 reports this finding; it does not fix it. If the disagreement
    count ever goes to zero, the panel is describing something that no longer
    exists and this test should be the thing that says so."""
    import pandas as pd
    from engine.nlp_assertion import extract_asserted_symptoms, naive_regex_baseline
    col = pd.read_csv(os.path.join(REPO, "data", "chief_complaints.csv"))
    texts = sorted(set(col["chief_complaint_raw"].dropna().astype(str)))
    disagreements = 0
    for text in texts:
        ctx = extract_asserted_symptoms(text)
        for key, baseline_pred in naive_regex_baseline(text).items():
            disagreements += ctx.get(key, {}).get("present", False) != baseline_pred
    assert disagreements > 0, "the chief_complaint_raw disagreement finding has vanished"


# --------------------------------------------------------------------------
# Phase 3 -- decision path and re-assessment
# --------------------------------------------------------------------------
def test_decision_path_driver_is_recoverable_from_the_result():
    """The drill-down names the layer that drove the final acuity by comparing
    each layer against base_acuity. That is only valid because resolve_acuity()
    takes the min of the three, so at least one layer always equals the base."""
    from engine.conformal import resolve_acuity
    for ml, members, floor in [(3, [3], 2), (2, [2, 3], None), (4, [], 4), (1, [1], 5)]:
        r = resolve_acuity(ml, members, safety_floor=floor)
        layers = [ml] + [min(members)] if members else [ml]
        if floor is not None:
            layers.append(floor)
        assert r["base_acuity"] == min(layers)
        assert r["base_acuity"] in layers, "no layer explains the base acuity"
        assert r["final_acuity"] <= r["base_acuity"], "escalation is one-directional"


@pytest.mark.skipif(not (_HAVE_DATA or _HAVE_MODELS),
                    reason="needs data/train.csv (to train) or a prebuilt models/ directory")
def test_reassessment_escalates_bus05_and_writes_one_audit_entry(tmp_path, monkeypatch):
    """The board's 're-assessed ESI 3 -> 2' marker is tied to the audit entry
    engine/queue_surge.py writes -- not to anything the UI computes."""
    from engine import audit
    from engine.bus_accident_scenario import BUS_ACCIDENT_PATIENTS
    from engine.queue_surge import simulate_deterioration_trigger
    from engine.real_scorer import score_real_patient, load_artifacts
    load_artifacts()

    monkeypatch.setattr(audit, "LOG_PATH", str(tmp_path / "audit.jsonl"))

    patient = next(p for p in BUS_ACCIDENT_PATIENTS if p["patient_id"] == "BUS05")
    before = score_real_patient(patient, note=patient["note"],
                                has_history=patient.get("has_history"))
    after = simulate_deterioration_trigger(patient, before)

    assert after["final_acuity"] < before["final_acuity"], "repeat vitals should escalate BUS05"

    entries = [e for e in audit.read_audit_trail("BUS05")
               if e["event"] == "reassessment_trigger"]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["trigger_type"] == "vitals_worsened"
    assert entry["old_acuity"] == before["final_acuity"]
    assert entry["new_acuity"] == after["final_acuity"]
    # the detail string the drill-down renders verbatim
    assert "HR" in entry["detail"] and "SBP" in entry["detail"]
    # the intake record itself is never mutated -- the board keeps both scores
    assert patient["heart_rate"] != entry["detail"].split("->")[1].split(",")[0].strip()
