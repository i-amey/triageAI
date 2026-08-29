"""
18 simulated patient records for prototype validation.

Covers the brief's minimum expectations:
  - at least one ambiguous presentation      -> P03, P09, P18
  - at least one pediatric case               -> P02, P08, P14
  - at least one geriatric case                -> P03, P07, P13
  - at least one zero-history (first-time) case -> P04, P14

`expected_acuity` is a ground-truth label used only for offline evaluation/
training -- it is never passed into the decision engine at scoring time.
"""

import datetime
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.schema import PatientRecord, Vitals

BASE_TIME = datetime.datetime(2026, 8, 28, 8, 0, 0)


def _t(minutes_offset: int) -> datetime.datetime:
    return BASE_TIME + datetime.timedelta(minutes=minutes_offset)


PATIENTS = [
    dict(
        patient_id="P01", age_years=52, sex="M",
        chief_complaint="crushing chest pain radiating to left arm, diaphoretic",
        vitals=Vitals(heart_rate=118, resp_rate=24, systolic_bp=88, spo2=91, temp_c=36.9, consciousness="alert", pain_score=9),
        arrival_time=_t(0), has_prior_history=True, known_conditions=["hypertension"],
        self_reported_pain=9, observed_distress="diaphoretic, clutching chest",
        expected_acuity=1, tag="clear_critical_adult",
    ),
    dict(
        patient_id="P02", age_years=0.6, sex="F",
        chief_complaint="fever, poor feeding, lethargic per parent",
        vitals=Vitals(heart_rate=170, resp_rate=58, systolic_bp=None, spo2=94, temp_c=38.7, consciousness="voice"),
        arrival_time=_t(4), has_prior_history=False, known_conditions=[],
        self_reported_pain=None, observed_distress="floppy, poor eye contact",
        expected_acuity=1, tag="pediatric_infant_fever",
    ),
    dict(
        patient_id="P03", age_years=81, sex="F",
        chief_complaint="generalized weakness, 'just not herself' per family",
        vitals=Vitals(heart_rate=98, resp_rate=24, systolic_bp=112, spo2=94, temp_c=37.6, consciousness="alert", pain_score=0),
        arrival_time=_t(6), has_prior_history=True, known_conditions=["diabetes", "chronic kidney disease"],
        self_reported_pain=0, observed_distress=None,
        expected_acuity=2, tag="ambiguous_geriatric_sepsis_risk",
        # rationale: no single vital is dramatically abnormal on an adult scale,
        # but RR 24 + mild fever + vague "not herself" in an 81yo with CKD/diabetes
        # is a classic missed-sepsis pattern (Blomaard et al., JAGS 2020).
    ),
    dict(
        patient_id="P04", age_years=29, sex="M",
        chief_complaint="intermittent abdominal pain, 2 days, first visit to this ED",
        vitals=Vitals(heart_rate=92, resp_rate=18, systolic_bp=124, spo2=98, temp_c=37.4, consciousness="alert", pain_score=5),
        arrival_time=_t(10), has_prior_history=False, known_conditions=[],
        self_reported_pain=5, observed_distress="guarding lower right abdomen",
        expected_acuity=3, tag="zero_history_walk_in",
    ),
    dict(
        patient_id="P05", age_years=34, sex="F",
        chief_complaint="twisted ankle playing sports, able to bear some weight",
        vitals=Vitals(heart_rate=78, resp_rate=16, systolic_bp=118, spo2=99, temp_c=36.8, consciousness="alert", pain_score=4),
        arrival_time=_t(12), has_prior_history=True, known_conditions=[],
        self_reported_pain=4, observed_distress=None,
        expected_acuity=4, tag="clear_low_acuity",
    ),
    dict(
        patient_id="P06", age_years=15, sex="M",
        chief_complaint="known asthmatic, shortness of breath after exercise",
        vitals=Vitals(heart_rate=112, resp_rate=28, systolic_bp=118, spo2=93, temp_c=37.0, consciousness="alert", pain_score=2),
        arrival_time=_t(15), has_prior_history=True, known_conditions=["asthma"],
        self_reported_pain=2, observed_distress="audible wheeze, using accessory muscles",
        expected_acuity=2, tag="adolescent_respiratory",
    ),
    dict(
        patient_id="P07", age_years=76, sex="M",
        chief_complaint="mechanical fall at home, no loss of consciousness reported",
        vitals=Vitals(heart_rate=82, resp_rate=18, systolic_bp=132, spo2=97, temp_c=36.7, consciousness="alert", pain_score=3),
        arrival_time=_t(18), has_prior_history=True, known_conditions=["atrial fibrillation"],
        self_reported_pain=3, observed_distress="small scalp laceration",
        expected_acuity=2, tag="geriatric_anticoagulated_fall",
        # rationale: vitals look reassuring, but on anticoagulants a "minor" fall
        # with head strike carries meaningful intracranial bleed risk -- a
        # vitals-only model would silently under-triage this.
    ),
    dict(
        patient_id="P08", age_years=2.5, sex="M",
        chief_complaint="high fever, unusually sleepy, refusing to drink",
        vitals=Vitals(heart_rate=155, resp_rate=34, systolic_bp=None, spo2=96, temp_c=39.6, consciousness="pain"),
        arrival_time=_t(20), has_prior_history=True, known_conditions=[],
        self_reported_pain=None, observed_distress="lethargic, minimal response to voice",
        expected_acuity=1, tag="pediatric_toddler_febrile_lethargy",
    ),
    dict(
        patient_id="P09", age_years=45, sex="F",
        chief_complaint="mild headache", # self-reported low, but observation contradicts
        vitals=Vitals(heart_rate=104, resp_rate=20, systolic_bp=168, spo2=97, temp_c=37.0, consciousness="alert", pain_score=2),
        arrival_time=_t(24), has_prior_history=False, known_conditions=[],
        self_reported_pain=2, observed_distress="visibly wincing, photophobic, slurred first sentence to nurse",
        expected_acuity=2, tag="ambiguous_underreported_pain",
        # rationale: self-reported pain (2/10) undersells this; observed distress
        # + slurred speech + elevated BP tells a different story -- tests whether
        # the engine weighs observed cues over self-report alone.
    ),
    dict(
        patient_id="P10", age_years=38, sex="M",
        chief_complaint="acute agitation, disorganized speech, no physical complaint",
        vitals=Vitals(heart_rate=96, resp_rate=18, systolic_bp=126, spo2=98, temp_c=37.1, consciousness="alert", pain_score=None),
        arrival_time=_t(27), has_prior_history=True, known_conditions=["bipolar disorder"],
        self_reported_pain=None, observed_distress="agitated, pacing, difficult to redirect",
        expected_acuity=3, tag="behavioral_presentation",
    ),
    dict(
        patient_id="P11", age_years=27, sex="F",
        chief_complaint="restrained driver, low-speed MVA, seatbelt sign, denies pain",
        vitals=Vitals(heart_rate=88, resp_rate=16, systolic_bp=122, spo2=99, temp_c=36.9, consciousness="alert", pain_score=1),
        arrival_time=_t(30), has_prior_history=False, known_conditions=[],
        self_reported_pain=1, observed_distress="seatbelt bruising across abdomen",
        expected_acuity=3, tag="trauma_mechanism_vs_reassuring_vitals",
    ),
    dict(
        patient_id="P12", age_years=61, sex="M",
        chief_complaint="known CAD, chest tightness similar to prior MI",
        vitals=Vitals(heart_rate=102, resp_rate=20, systolic_bp=104, spo2=95, temp_c=37.0, consciousness="alert", pain_score=6),
        arrival_time=_t(33), has_prior_history=True, known_conditions=["coronary artery disease", "prior MI"],
        self_reported_pain=6, observed_distress="pale, anxious",
        expected_acuity=2, tag="returning_patient_rich_history",
    ),
    dict(
        patient_id="P13", age_years=84, sex="F",
        chief_complaint="found confused and cold by home health aide",
        vitals=Vitals(heart_rate=58, resp_rate=14, systolic_bp=98, spo2=93, temp_c=35.2, consciousness="voice", pain_score=None),
        arrival_time=_t(36), has_prior_history=True, known_conditions=["hypothyroidism"],
        self_reported_pain=None, observed_distress="confused, skin cool to touch",
        expected_acuity=1, tag="geriatric_hypothermia_masked_infection",
        # rationale: no fever at all -- an adult-only model tuned to detect fever
        # would miss this; hypothermia in an elderly patient is itself a sepsis red flag.
    ),
    dict(
        patient_id="P14", age_years=7, sex="M",
        chief_complaint="fell off bike, arm pain, tourist family, no local records",
        vitals=Vitals(heart_rate=110, resp_rate=None, systolic_bp=None, spo2=None, temp_c=None, consciousness="alert", pain_score=6),
        arrival_time=_t(39), has_prior_history=False, known_conditions=[],
        self_reported_pain=6, observed_distress="visible forearm deformity, crying",
        expected_acuity=3, tag="pediatric_zero_history_missing_vitals",
    ),
    dict(
        patient_id="P15", age_years=55, sex="F",
        chief_complaint="urinary symptoms, feeling generally unwell for 2 days",
        vitals=Vitals(heart_rate=108, resp_rate=23, systolic_bp=96, spo2=95, temp_c=38.4, consciousness="alert", pain_score=4),
        arrival_time=_t(42), has_prior_history=True, known_conditions=["type 2 diabetes"],
        self_reported_pain=4, observed_distress="flushed, mildly confused per triage nurse",
        expected_acuity=2, tag="subtle_sepsis_pattern",
    ),
    dict(
        patient_id="P16", age_years=22, sex="M",
        chief_complaint="small kitchen laceration to finger, bleeding controlled",
        vitals=Vitals(heart_rate=74, resp_rate=14, systolic_bp=120, spo2=99, temp_c=36.7, consciousness="alert", pain_score=2),
        arrival_time=_t(45), has_prior_history=True, known_conditions=[],
        self_reported_pain=2, observed_distress=None,
        expected_acuity=5, tag="clear_lowest_acuity",
    ),
    dict(
        patient_id="P17", age_years=68, sex="M",
        chief_complaint="sudden facial droop and slurred speech, started 20 min ago",
        vitals=Vitals(heart_rate=94, resp_rate=18, systolic_bp=178, spo2=97, temp_c=36.9, consciousness="alert", pain_score=0),
        arrival_time=_t(48), has_prior_history=True, known_conditions=["hypertension"],
        self_reported_pain=0, observed_distress="left facial droop, slurred speech, right arm drift",
        expected_acuity=1, tag="stroke_fast_positive",
    ),
    dict(
        patient_id="P18", age_years=41, sex="F",
        chief_complaint="severe abdominal pain, sudden onset, cause unclear",
        vitals=Vitals(heart_rate=122, resp_rate=22, systolic_bp=100, spo2=97, temp_c=37.8, consciousness="alert", pain_score=9),
        arrival_time=_t(51), has_prior_history=False, known_conditions=[],
        self_reported_pain=9, observed_distress="rigid abdomen, unable to lie still",
        expected_acuity=2, tag="ambiguous_acute_abdomen",
    ),
]


def load_patients():
    records = []
    meta = {}
    for p in PATIENTS:
        d = dict(p)
        expected_acuity = d.pop("expected_acuity")
        tag = d.pop("tag")
        record = PatientRecord(**d)
        records.append(record)
        meta[record.patient_id] = {"expected_acuity": expected_acuity, "tag": tag}
    return records, meta


if __name__ == "__main__":
    records, meta = load_patients()
    print(f"loaded {len(records)} patients")
    tags = [m["tag"] for m in meta.values()]
    print("pediatric cases:", [pid for pid, m in meta.items() if "pediatric" in m["tag"]])
    print("geriatric cases:", [pid for pid, m in meta.items() if "geriatric" in m["tag"]])
    print("ambiguous cases:", [pid for pid, m in meta.items() if "ambiguous" in m["tag"]])
    print("zero-history cases:", [pid for pid, m in meta.items() if "zero_history" in m["tag"]])
