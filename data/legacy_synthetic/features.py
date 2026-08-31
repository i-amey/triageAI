"""
Turns a PatientRecord into a numeric feature vector for the ML risk layer.
Kept separate from rules_engine.py deliberately -- the two layers should
reason independently before being combined, so the hybrid scorer's
"do rules and ML agree" signal is meaningful rather than circular.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.schema import PatientRecord, AgeBand

FEATURE_NAMES = [
    "age_years", "is_pediatric", "is_adolescent", "is_geriatric",
    "heart_rate", "hr_missing", "resp_rate", "rr_missing",
    "spo2", "spo2_missing", "sbp", "sbp_missing", "temp_c", "temp_missing",
    "consciousness_impaired", "pain_score",
    "vitals_completeness", "has_prior_history", "n_known_conditions",
    "self_report_distress_mismatch",
]

# midpoint fill values used only when a vital is missing, paired with the
# corresponding *_missing flag so the model can learn "missing" is itself
# informative rather than silently treating it as a normal value
_FILL = {"heart_rate": 85.0, "resp_rate": 18.0, "spo2": 97.0, "sbp": 118.0, "temp_c": 37.0}


def extract_features(patient: PatientRecord) -> list:
    v = patient.vitals
    band = patient.age_band

    def present(x):
        return 0 if x is None else 1

    def missing(x):
        return 1 - present(x)

    mismatch = 0
    if patient.self_reported_pain is not None and patient.self_reported_pain <= 3 and patient.observed_distress:
        mismatch = 1

    return [
        patient.age_years,
        1 if band == AgeBand.PEDIATRIC else 0,
        1 if band == AgeBand.ADOLESCENT else 0,
        1 if band == AgeBand.GERIATRIC else 0,
        v.heart_rate if v.heart_rate is not None else _FILL["heart_rate"],
        missing(v.heart_rate),
        v.resp_rate if v.resp_rate is not None else _FILL["resp_rate"],
        missing(v.resp_rate),
        v.spo2 if v.spo2 is not None else _FILL["spo2"],
        missing(v.spo2),
        v.systolic_bp if v.systolic_bp is not None else _FILL["sbp"],
        missing(v.systolic_bp),
        v.temp_c if v.temp_c is not None else _FILL["temp_c"],
        missing(v.temp_c),
        1 if v.consciousness in ("voice", "pain", "unresponsive") else 0,
        v.pain_score if v.pain_score is not None else -1,
        v.completeness(),
        1 if patient.has_prior_history else 0,
        len(patient.known_conditions),
        mismatch,
    ]
