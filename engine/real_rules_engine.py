"""
Deterministic safety net for the REAL-schema scoring path.

Adapts the Part 1 engine/rules_engine.py red-flag logic to operate on the
real dataset's column names (age, gcs_total, mental_status_triage, hx_*
flags, heart_rate, ...) instead of the synthetic PatientRecord / AVPU
schema. This is the safety BOUNDARY (Dataset Description Section 26): the
ML model estimates risk, but this deterministic layer can only ever push
acuity MORE urgent -- never less.

Motivated concretely by the BUS03 finding: an anticoagulated elderly
patient with a minor head injury and reassuring vitals that the
84%-accurate ML model alone under-triaged to ESI-4. Step 4c below (Hx of
coagulopathy / atrial fibrillation + a head-strike mechanism in the note
-> at least ESI 2, regardless of vitals) is the fix, ported straight from
Part 1's rules_engine.py.

Free-text handling: the training corpus's chief_complaint_raw is templated
(~5000 short strings) -- addendum Section 2 says the pyConTextNLP pipeline
is NOT the right tool for that field. It IS used here for the nurse's
free-text note (the bus-scenario `note`, or the live intake
`chief_complaint` field at deployment), which is richer prose.
"""

import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.schema import AgeBand
from engine.thresholds import (
    VitalStatus,
    classify_heart_rate,
    classify_resp_rate,
    classify_spo2,
    classify_sbp,
    classify_temp,
)
from engine.rules_engine import (
    MODERATE_CONCERN_PATTERNS,
    HEAD_STRIKE_PATTERNS,
    _text_matches,
)
from engine.nlp_assertion import extract_asserted_symptoms

# For the free-text nurse note, symptom detection goes through the
# assertion-aware ConText pipeline (extract_asserted_symptoms) -- NOT
# negation-blind regex, so "denies chest pain" does not escalate. This
# short list is only for unambiguous life-threats the ConText target bank
# doesn't cover and that are essentially never negated in a triage note.
_NOTE_LIFE_THREAT_EXTRA = [
    r"\bstroke\b", r"slurred speech", r"anaphylax", r"not breathing",
    r"actively seizing", r"cardiac arrest", r"\bagonal\b",
]

GCS_HARD_FLOOR = 8  # GCS <= 8 -> ESI 1, the floor validated in bus_accident_scenario.py

# Hx flags that proxy for anticoagulation -- afib patients are almost always
# anticoagulated, and coagulopathy speaks for itself. Combined with a
# head-strike mechanism, early vitals will not reveal the intracranial
# bleed risk (the BUS03 / Part 1 P07 failure mode).
ANTICOAGULANT_HX = ("hx_coagulopathy", "hx_atrial_fibrillation")

# high-risk chronic Hx -- tightens the margin by one level (mirrors Part 1's
# KNOWN_HIGH_RISK_CONDITIONS, mapped to the real hx_* columns)
HIGH_RISK_HX = (
    "hx_coronary_artery_disease", "hx_heart_failure", "hx_ckd", "hx_copd",
    "hx_stroke_prior", "hx_atrial_fibrillation", "hx_malignancy",
    "hx_immunosuppressed", "hx_liver_disease", "hx_peripheral_vascular_disease",
)

# head-strike / significant-mechanism patterns for the note field -- Part 1's
# set plus phrasings a nurse would actually type at real intake
REAL_HEAD_STRIKE_PATTERNS = HEAD_STRIKE_PATTERNS + [
    r"head bump", r"head injury", r"struck.{0,10}head", r"blow to the head",
    r"\bfell\b", r"\bfall\b", r"\bmvc\b", r"\bmva\b", r"ejected", r"rollover",
]

_LIFE_THREAT_SYMPTOMS = {"facial_droop", "seizure", "active_hemorrhage"}
_EMERGENT_SYMPTOMS = {
    "chest_pain", "shortness_of_breath", "severe_abdominal_pain",
    "new_confusion", "syncope", "severe_headache",
}


def _classify_gcs(gcs, age_band: str) -> VitalStatus:
    """Mirrors engine.real_ml_pipeline.classify_gcs, returned as a VitalStatus
    so it slots into the same critical/abnormal tally as the other vitals.
    Pediatric gets a tighter margin at the 13-14 band."""
    if gcs is None:
        return VitalStatus.MISSING
    if gcs >= 15:
        return VitalStatus.NORMAL
    if gcs >= 13:
        return VitalStatus.CRITICAL if age_band == "pediatric" else VitalStatus.ABNORMAL
    return VitalStatus.CRITICAL


def _missing_aware(x):
    """Real-schema missing conventions: None, NaN, or the -1 sentinel."""
    if x is None:
        return None
    try:
        if x != x:  # NaN
            return None
    except TypeError:
        pass
    if x == -1:
        return None
    return x


def real_rules_acuity(row, note: str = "") -> dict:
    """`row` is any mapping with real-schema keys (a dict or a pandas Series).
    Returns {acuity, reasons, per_vital, critical_count, abnormal_count,
    age_band}. Acuity starts at ESI 5 and only ever escalates."""
    g = row.get if hasattr(row, "get") else (lambda k, d=None: row[k] if k in row else d)

    age = float(_missing_aware(g("age")) or 40.0)
    band_enum = AgeBand.from_age(age)
    band = band_enum.value
    has_copd = bool(g("hx_copd", 0))
    note = note or g("note", "") or g("chief_complaint_raw", "") or ""
    mental = (g("mental_status_triage", "alert") or "alert").lower()
    pain = _missing_aware(g("pain_score"))

    hr = _missing_aware(g("heart_rate"))
    rr = _missing_aware(g("respiratory_rate"))
    sbp = _missing_aware(g("systolic_bp"))
    spo2 = _missing_aware(g("spo2"))
    temp = _missing_aware(g("temperature_c"))
    gcs = _missing_aware(g("gcs_total"))

    statuses = {
        "heart_rate": classify_heart_rate(hr, age, band_enum),
        "resp_rate": classify_resp_rate(rr, age, band_enum),
        "spo2": classify_spo2(spo2, age, band_enum, has_copd),
        "sbp": classify_sbp(sbp, age, band_enum),
        "temp": classify_temp(temp, age, band_enum),
        "gcs": _classify_gcs(gcs, band),
    }
    critical = sum(1 for s in statuses.values() if s == VitalStatus.CRITICAL)
    abnormal = sum(1 for s in statuses.values() if s == VitalStatus.ABNORMAL)

    reasons = ["baseline ESI-5 (no findings yet)"]
    acuity = 5

    # Step 0: GCS hard floor (the validated bus-scenario minimum) / unresponsive
    if gcs is not None and gcs <= GCS_HARD_FLOOR:
        acuity = 1
        reasons.append(f"GCS {int(gcs)} <= {GCS_HARD_FLOOR} -> ESI 1 (deterministic floor)")
    elif mental == "unresponsive":
        acuity = 1
        reasons.append("mental_status_triage 'unresponsive' -> ESI 1")

    if acuity > 1:
        asserted = extract_asserted_symptoms(note) if note else {}
        present = {k for k, v in asserted.items() if v.get("present") or v.get("uncertain")}

        # Step 1: immediate life-threat -- assertion-aware symptoms from the
        # note, a curated non-bank life-threat list, or critical vitals
        if (present & _LIFE_THREAT_SYMPTOMS) or _text_matches(_NOTE_LIFE_THREAT_EXTRA, note):
            acuity = 1
            hit = sorted(present & _LIFE_THREAT_SYMPTOMS) or "text pattern"
            reasons.append(f"immediate life-threat in note ({hit}) -> ESI 1")
        elif critical >= 2:
            acuity = 1
            reasons.append(f"{critical} vital signs at critical threshold -> ESI 1")
        elif critical == 1 and band in ("pediatric", "geriatric"):
            acuity = 1
            reasons.append("single critical vital in a high-vulnerability age band -> ESI 1 (age-adjusted margin)")
        elif critical == 1:
            acuity = 2
            reasons.append("single critical vital -> ESI 2")

        # Step 3: emergent presentation -- assertion-aware symptoms only
        # (the note is prose; negation-blind regex on it re-introduces the
        # "denies chest pain escalates" bug Part 2 removed)
        if acuity > 2 and (present & _EMERGENT_SYMPTOMS):
            acuity = 2
            reasons.append(f"emergent symptom(s) in note {sorted(present & _EMERGENT_SYMPTOMS)} -> at least ESI 2")

        # Step 4: abnormal-vitals accumulation
        if acuity > 3 and abnormal >= 3:
            acuity = 2
            reasons.append(f"{abnormal} abnormal vitals accumulate -> ESI 2")
        elif acuity > 3 and abnormal >= 1:
            acuity = 3
            reasons.append(f"{abnormal} abnormal vital(s) -> at least ESI 3")

        # Step 4b: moderate-concern pattern (mechanism / localized sign / behavioral)
        if acuity > 3 and _text_matches(MODERATE_CONCERN_PATTERNS, note):
            acuity = 3
            reasons.append("moderate-concern pattern in note -> at least ESI 3")

        # Step 4c: anticoagulant-proxy Hx + head-strike mechanism -> at least ESI 2
        # (BUS03 / P07 -- bleed risk is not visible in early vitals)
        anticoag_hits = [k for k in ANTICOAGULANT_HX if g(k, 0)]
        head_strike = _text_matches(REAL_HEAD_STRIKE_PATTERNS, note)
        if anticoag_hits and head_strike and acuity > 2:
            old = acuity
            acuity = 2
            reasons.append(
                f"anticoagulant-proxy Hx {anticoag_hits} + head-strike mechanism -> "
                f"escalated ESI {old} to ESI 2 (intracranial bleed risk not visible in vitals)"
            )

        # Step 5: high-risk chronic Hx tightens the margin by one
        hr_hits = [k for k in HIGH_RISK_HX if g(k, 0)]
        if hr_hits and acuity >= 3:
            old = acuity
            acuity = max(1, acuity - 1)
            if acuity != old:
                reasons.append(f"high-risk chronic Hx {hr_hits} -> tightened ESI {old} to ESI {acuity}")

        # Step 6: low self-reported pain contradicted by a concerning note
        if pain is not None and pain <= 3 and note and acuity >= 3:
            if _text_matches(
                [r"winc", r"guard", r"rigid", r"diaphoretic", r"\bpale\b", r"anxious",
                 r"slurred", r"confus", r"distress"],
                note,
            ):
                old = acuity
                acuity = max(1, acuity - 1)
                reasons.append(
                    f"self-reported pain {int(pain)}/10 contradicted by observed note -> "
                    f"escalated ESI {old} to ESI {acuity}"
                )

    return {
        "acuity": acuity,
        "reasons": reasons,
        "per_vital": {k: v.name for k, v in statuses.items()},
        "critical_count": critical,
        "abnormal_count": abnormal,
        "age_band": band,
    }


if __name__ == "__main__":
    demo = [
        ("BUS03 anticoag + minor head bump, reassuring vitals",
         dict(age=78, gcs_total=15, mental_status_triage="alert", heart_rate=88,
              respiratory_rate=18, systolic_bp=128, spo2=96, temperature_c=36.6, pain_score=3,
              hx_coagulopathy=1, hx_atrial_fibrillation=1),
         "elderly, anticoagulated, minor head bump -- reassuring vitals, high bleed risk"),
        ("BUS01 GCS 6 polytrauma",
         dict(age=34, gcs_total=6, mental_status_triage="unresponsive", heart_rate=132,
              respiratory_rate=28, systolic_bp=78, spo2=88, temperature_c=36.1),
         "ejected from bus, severe polytrauma"),
        ("healthy walk-in",
         dict(age=30, gcs_total=15, mental_status_triage="alert", heart_rate=72,
              respiratory_rate=14, systolic_bp=120, spo2=99, temperature_c=36.8, pain_score=1),
         "stubbed toe"),
    ]
    for label, row, note in demo:
        r = real_rules_acuity(row, note)
        print(f"\n{label}\n  -> ESI {r['acuity']}  (crit={r['critical_count']} abn={r['abnormal_count']} band={r['age_band']})")
        for reason in r["reasons"]:
            print(f"     - {reason}")
