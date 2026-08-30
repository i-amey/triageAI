"""
Scripted mass-casualty scenario: a bus accident bringing 8 patients of
varying severity/age within a few minutes, PLUS one deliberately unrelated
walk-in (abdominal pain) arriving mid-surge, to test that the system
doesn't tunnel-vision on trauma and still fairly queues an incidental
patient. Scores everyone with the real trained model + conformal
prediction, then runs the aging-enhanced queue under constrained capacity
(simulating a small ED suddenly absorbing a crash).

The deterministic safety floor is engine/real_rules_engine.py -- the full
Part 1 rules_engine.py red-flag logic adapted to the real CSV schema
(GCS<=8 -> ESI 1, anticoagulant-proxy Hx + head-strike mechanism -> ESI 2,
age-stratified vitals, life-threat / emergent patterns in the nurse note
via pyConTextNLP). Every patient's final acuity is
resolve_acuity(ml_point, conformal_set, safety_floor=rules_acuity) --
the same single path the dashboard uses.
"""

import os
import sys
import datetime
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.real_ml_pipeline import run as train_real_pipeline, FEATURE_COLUMNS, classify_gcs, MENTAL_STATUS_SEVERITY
from engine.conformal import resolve_acuity, SET_CONFIDENT
from engine.real_rules_engine import real_rules_acuity
from mapie.classification import SplitConformalClassifier
from engine.queue_surge import simulate_queue, summarize

BASE_TIME = datetime.datetime(2026, 8, 30, 14, 0, 0)


def _t(min_offset):
    return BASE_TIME + datetime.timedelta(minutes=min_offset)


# raw fields matching the real dataset's columns -- age, vitals, gcs,
# pain, history counts, hx_* flags default to 0 unless stated
BUS_ACCIDENT_PATIENTS = [
    dict(patient_id="BUS01", age=34, sex="M", arrival_min=0,
         heart_rate=132, respiratory_rate=28, systolic_bp=78, diastolic_bp=48,
         spo2=88, temperature_c=36.1, gcs_total=6, pain_score=None,
         mental_status_triage="unresponsive", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=True,
         note="ejected from bus, severe polytrauma"),
    dict(patient_id="BUS02", age=8, sex="F", arrival_min=1,
         heart_rate=138, respiratory_rate=30, systolic_bp=98, diastolic_bp=62,
         spo2=95, temperature_c=37.0, gcs_total=15, pain_score=6,
         mental_status_triage="agitated", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=False,
         note="child passenger, minor visible injuries, tourist family -- zero history"),
    dict(patient_id="BUS03", age=78, sex="F", arrival_min=2,
         heart_rate=88, respiratory_rate=18, systolic_bp=128, diastolic_bp=76,
         spo2=96, temperature_c=36.6, gcs_total=15, pain_score=3,
         mental_status_triage="alert", num_prior_ed_visits_12m=1, num_prior_admissions_12m=0,
         num_active_medications=4, num_comorbidities=3, has_history=True, hx_coagulopathy=1, hx_atrial_fibrillation=1,
         note="elderly, anticoagulated, minor head bump -- reassuring vitals, high bleed risk"),
    dict(patient_id="BUS04", age=41, sex="M", arrival_min=2,
         heart_rate=92, respiratory_rate=18, systolic_bp=132, diastolic_bp=84,
         spo2=98, temperature_c=36.8, gcs_total=15, pain_score=4,
         mental_status_triage="alert", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=True,
         note="whiplash, minor neck pain, stable"),
    dict(patient_id="BUS05", age=16, sex="M", arrival_min=3,
         heart_rate=104, respiratory_rate=20, systolic_bp=118, diastolic_bp=74,
         spo2=98, temperature_c=36.9, gcs_total=15, pain_score=7,
         mental_status_triage="alert", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=True,
         note="adolescent, deformed forearm, stable vitals"),
    dict(patient_id="BUS06", age=29, sex="F", arrival_min=3,
         heart_rate=118, respiratory_rate=32, systolic_bp=104, diastolic_bp=68,
         spo2=90, temperature_c=36.7, gcs_total=15, pain_score=8,
         mental_status_triage="alert", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=True,
         note="chest wall contusion, tachypneic -- possible pneumothorax"),
    dict(patient_id="BUS07", age=52, sex="M", arrival_min=4,
         heart_rate=140, respiratory_rate=24, systolic_bp=82, diastolic_bp=50,
         spo2=91, temperature_c=35.9, gcs_total=4, pain_score=None,
         mental_status_triage="unresponsive", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=True,
         note="unconscious at scene per EMS, GCS 4"),
    dict(patient_id="BUS08", age=82, sex="M", arrival_min=4,
         heart_rate=112, respiratory_rate=22, systolic_bp=88, diastolic_bp=54,
         spo2=93, temperature_c=36.3, gcs_total=14, pain_score=5,
         mental_status_triage="confused", num_prior_ed_visits_12m=3, num_prior_admissions_12m=2,
         num_active_medications=8, num_comorbidities=5, has_history=True, hx_heart_failure=1, hx_coronary_artery_disease=1,
         note="pre-existing heart failure, now in shock from trauma"),
    dict(patient_id="BUS09", age=22, sex="F", arrival_min=5,
         heart_rate=98, respiratory_rate=16, systolic_bp=116, diastolic_bp=72,
         spo2=99, temperature_c=36.8, gcs_total=15, pain_score=2,
         mental_status_triage="alert", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=True,
         note="anxious passenger, no physical injury"),
    # incidental, unrelated walk-in arriving mid-surge
    dict(patient_id="INCIDENTAL01", age=31, sex="M", arrival_min=7,
         heart_rate=108, respiratory_rate=20, systolic_bp=126, diastolic_bp=80,
         spo2=98, temperature_c=38.1, gcs_total=15, pain_score=8,
         mental_status_triage="alert", num_prior_ed_visits_12m=0, num_prior_admissions_12m=0,
         num_active_medications=0, num_comorbidities=0, has_history=True,
         note="unrelated walk-in, RLQ abdominal pain, worsening -- possible appendicitis, arrives mid-surge"),
]

ALL_HX = [
    "hx_hypertension", "hx_diabetes_type2", "hx_diabetes_type1", "hx_asthma", "hx_copd",
    "hx_heart_failure", "hx_atrial_fibrillation", "hx_ckd", "hx_liver_disease", "hx_malignancy",
    "hx_obesity", "hx_depression", "hx_anxiety", "hx_dementia", "hx_epilepsy",
    "hx_hypothyroidism", "hx_hyperthyroidism", "hx_hiv", "hx_coagulopathy", "hx_immunosuppressed",
    "hx_pregnant", "hx_substance_use_disorder", "hx_coronary_artery_disease", "hx_stroke_prior",
    "hx_peripheral_vascular_disease",
]


def build_feature_row(p):
    from data.schema import AgeBand
    band = AgeBand.from_age(p["age"]).value
    row = {
        "age": p["age"],
        "is_pediatric": 1 if band == "pediatric" else 0,
        "is_adolescent": 1 if band == "adolescent" else 0,
        "is_geriatric": 1 if band == "geriatric" else 0,
        "heart_rate": p["heart_rate"],
        "hr_to_age_ratio": p["heart_rate"] / max(p["age"], 1),
        "respiratory_rate": p["respiratory_rate"],
        "systolic_bp": p["systolic_bp"],
        "diastolic_bp": p["diastolic_bp"],
        "spo2": p["spo2"],
        "temperature_c": p["temperature_c"],
        "gcs_severity": classify_gcs(p["gcs_total"], band),
        "pain_score_clean": p["pain_score"] if p["pain_score"] is not None else -1,
        "pain_score_missing": 1 if p["pain_score"] is None else 0,
        "num_prior_ed_visits_12m": p["num_prior_ed_visits_12m"] if p["has_history"] else -1,
        "num_prior_admissions_12m": p["num_prior_admissions_12m"] if p["has_history"] else -1,
        "num_active_medications": p["num_active_medications"] if p["has_history"] else -1,
        "num_comorbidities": p["num_comorbidities"] if p["has_history"] else -1,
        "mental_status_severity": MENTAL_STATUS_SEVERITY[p["mental_status_triage"]],
    }
    for hx in ALL_HX:
        row[hx] = p.get(hx, 0) if p["has_history"] else -1
    return row


if __name__ == "__main__":
    print("training real-data model (reusing engine/real_ml_pipeline.py)...\n")
    model, mono_model, (X_train, y_train), (X_cal, y_cal), (X_test, y_test) = train_real_pipeline()

    print("\n" + "=" * 70)
    print("BUS ACCIDENT MASS-CASUALTY SCENARIO")
    print("=" * 70)

    feat_rows = [build_feature_row(p) for p in BUS_ACCIDENT_PATIENTS]
    X_scenario = pd.DataFrame(feat_rows)[FEATURE_COLUMNS]

    mapie_clf = SplitConformalClassifier(estimator=model, confidence_level=0.90, prefit=True, conformity_score="lac")
    mapie_clf.conformalize(X_cal, y_cal)
    y_pred, y_sets = mapie_clf.predict_set(X_scenario)
    y_sets = y_sets[:, :, 0]
    classes = list(model.classes_)

    uncertain_patients = set()
    senior_review_patients = set()
    print(f"\n{'ID':14} {'ML':>3} {'set':>13} {'rules':>6} {'final':>6} {'tier':>18} {'SR':>3}  note")
    final_acuities = {}
    for i, p in enumerate(BUS_ACCIDENT_PATIENTS):
        pid = p["patient_id"]
        set_members = [classes[j] for j in range(len(classes)) if y_sets[i, j]]
        ml_point = int(y_pred[i])
        # STEP 3: the deterministic safety floor is the full real-schema rules
        # engine (GCS<=8 -> ESI 1, anticoag Hx + head-strike -> ESI 2, age-
        # stratified vitals, ...), not just a bare GCS check.
        rules = real_rules_acuity(p, note=p["note"])
        # STEP 2: single resolution path -- min() of ml/set/rules-floor, then
        # tier-driven one-directional escalation. An EMPTY set is the most
        # severe tier (escalate + requires_senior_review), never a fallthrough.
        res = resolve_acuity(ml_point, set_members, safety_floor=rules["acuity"])
        final_acuities[pid] = res["final_acuity"]
        if res["set_tier"] != SET_CONFIDENT or res["escalated_for_uncertainty"]:
            uncertain_patients.add(pid)
        if res["requires_senior_review"]:
            senior_review_patients.add(pid)
        print(f"{pid:14} {ml_point:3} {str(set_members) if set_members else 'EMPTY':>13} "
              f"{rules['acuity']:6} {res['final_acuity']:6} {res['set_tier']:>18} "
              f"{'YES' if res['requires_senior_review'] else '-':>3}  {p['note'][:34]}")
        if rules["acuity"] < ml_point:
            print(f"{'':18}rules floor fired: {rules['reasons'][-1]}")

    if senior_review_patients:
        print(f"\n  mandatory senior review (empty conformal set): {sorted(senior_review_patients)}")

    # build PatientRecord-like objects for the queue simulator (it only
    # needs patient_id + arrival_time)
    class _Rec:
        def __init__(self, patient_id, arrival_time):
            self.patient_id = patient_id
            self.arrival_time = arrival_time

    records = [_Rec(p["patient_id"], _t(p["arrival_min"])) for p in BUS_ACCIDENT_PATIENTS]
    hybrid_results = {p["patient_id"]: {"final_acuity": final_acuities[p["patient_id"]]} for p in BUS_ACCIDENT_PATIENTS}

    print("\n-- queue simulation, 6 bays (small ED absorbing a crash), aging + uncertainty-aware --")
    admit_log = simulate_queue(records, hybrid_results, capacity=6, uncertain_patients=uncertain_patients)
    for pid, v in sorted(admit_log.items(), key=lambda kv: kv[1]["admit_time_min"]):
        flag = " [uncertainty-bumped]" if v["queued_via_uncertainty_bonus"] else ""
        breach = " *** BREACH ***" if v["breached_safe_wait"] else ""
        print(f"  {pid:14} ESI{v['acuity']}  admit@{v['admit_time_min']:5.1f}min  "
              f"wait={v['wait_time_min']:5.1f}min (ceiling {v['safe_wait_ceiling_min']}min){flag}{breach}")

    incidental = admit_log["INCIDENTAL01"]
    print(f"\nincidental unrelated patient (INCIDENTAL01): admitted at {incidental['admit_time_min']}min, "
          f"waited {incidental['wait_time_min']}min against a {incidental['safe_wait_ceiling_min']}min ceiling for ESI{incidental['acuity']} -- "
          f"{'handled within safe window despite the surge' if not incidental['breached_safe_wait'] else 'BREACHED despite genuine unrelated urgency'}")
