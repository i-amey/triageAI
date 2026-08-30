"""
Rules-based safety net -- the deterministic, explainable half of the hybrid
engine. Mirrors ESI v5's principle: check for immediately life-threatening
presentations and abnormal vitals BEFORE anything resource/ML-based gets a
say. This layer can only push acuity toward more urgent (lower number,
i.e. ESI 1 is most urgent); it never overrides the ML layer downward.
"""

import re
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.schema import PatientRecord
from engine.thresholds import classify_all_vitals, VitalStatus

# Chief-complaint / observed-distress red-flag patterns -> forces ESI 1 (resuscitation-level)
IMMEDIATE_LIFE_THREAT_PATTERNS = [
    r"crushing chest pain", r"facial droop", r"slurred speech", r"unresponsive",
    r"not breathing", r"severe respiratory distress", r"actively seizing",
    r"uncontrolled hemorrhage", r"stroke", r"anaphylax",
]

# Patterns that strongly suggest a level-2 (emergent) presentation
EMERGENT_PATTERNS = [
    r"chest pain", r"chest tightness", r"shortness of breath", r"difficulty breathing",
    r"wheeze", r"severe abdominal pain", r"rigid abdomen", r"high fever",
    r"confus", r"lethargic", r"altered", r"suicidal", r"overdose",
]

# Patterns that don't hit hard vitals thresholds but still warrant prompt
# (not deferrable) evaluation -- localized peritoneal signs, trauma mechanism
# that outpaces reassuring vitals, behavioral/safety risk, suspected fracture
MODERATE_CONCERN_PATTERNS = [
    r"guard", r"agitat", r"disorganized speech", r"seatbelt", r"deformity",
    r"suspected fracture", r"unable to bear weight", r"self.?harm",
]

KNOWN_HIGH_RISK_CONDITIONS = {
    "coronary artery disease", "prior mi", "copd", "chronic kidney disease",
    "atrial fibrillation", "asthma",
}

# Proxy conditions implying anticoagulation -- combined with a head-strike
# mechanism, vitals alone will not flag the intracranial bleed risk
ANTICOAGULANT_PROXY_CONDITIONS = {"atrial fibrillation", "on warfarin", "on eliquis", "anticoagulated"}
HEAD_STRIKE_PATTERNS = [r"scalp", r"head strike", r"\bloc\b", r"loss of consciousness", r"hit.{0,10}head"]


def _text_matches(patterns, *texts) -> bool:
    blob = " ".join(t for t in texts if t).lower()
    return any(re.search(p, blob) for p in patterns)


def rules_based_acuity(patient: PatientRecord) -> dict:
    """Deterministic ESI recommendation from red-flag text patterns +
    age-stratified vitals. Returns {'acuity', 'reasons', 'vitals_summary',
    'data_completeness'}; escalation-only by construction (starts at ESI 5,
    every step can only lower the number)."""
    has_copd = any("copd" in c.lower() for c in patient.known_conditions)
    vitals_summary = classify_all_vitals(patient.vitals, patient.age_years, has_copd=has_copd)

    reasons = []
    complaint_text = patient.chief_complaint or ""
    distress_text = patient.observed_distress or ""
    flag_text = patient.red_flag_notes or ""

    critical_vitals = vitals_summary["critical_count"]
    abnormal_vitals = vitals_summary["abnormal_count"]
    consciousness_critical = vitals_summary["per_vital"]["consciousness"] == VitalStatus.CRITICAL

    acuity = 5  # start optimistic, escalate as evidence accumulates
    reasons.append(f"baseline ESI-5 (no findings yet)")

    # Step 1: immediate life threat by complaint/observation text or unresponsive consciousness
    if _text_matches(IMMEDIATE_LIFE_THREAT_PATTERNS, complaint_text, distress_text, flag_text) or consciousness_critical:
        acuity = 1
        reasons.append("immediate life-threat pattern in complaint/observation or critical consciousness level -> ESI 1")

    # Step 2: any 2+ critical vitals, or 1 critical vital in pediatric/geriatric -> ESI 1
    elif critical_vitals >= 2:
        acuity = 1
        reasons.append(f"{critical_vitals} vital signs at critical threshold -> ESI 1")
    elif critical_vitals == 1 and vitals_summary["age_band"] in ("pediatric", "geriatric"):
        acuity = 1
        reasons.append("single critical vital in a high-vulnerability age band -> ESI 1 (age-adjusted safety margin)")
    elif critical_vitals == 1:
        acuity = 2
        reasons.append("single critical vital -> ESI 2")

    # Step 3: emergent complaint patterns -> at least ESI 2
    if acuity > 2 and _text_matches(EMERGENT_PATTERNS, complaint_text, distress_text):
        acuity = 2
        reasons.append("emergent complaint/observation pattern matched -> at least ESI 2")

    # Step 4: multiple abnormal (not critical) vitals -> at least ESI 2/3
    if acuity > 3 and abnormal_vitals >= 3:
        acuity = 2
        reasons.append(f"{abnormal_vitals} abnormal vitals accumulate to ESI 2")
    elif acuity > 3 and abnormal_vitals >= 1:
        acuity = 3
        reasons.append(f"{abnormal_vitals} abnormal vital(s) -> at least ESI 3")

    # Step 4b: moderate-concern pattern (localized signs, trauma mechanism,
    # behavioral risk) not otherwise caught by vitals -> at least ESI 3
    if acuity > 3 and _text_matches(MODERATE_CONCERN_PATTERNS, complaint_text, distress_text):
        acuity = 3
        reasons.append("moderate-concern pattern (localized sign / mechanism / behavioral risk) -> at least ESI 3")

    # Step 4c: anticoagulant-proxy condition + head-strike mechanism -> at least
    # ESI 2 regardless of vitals (bleed risk is not visible in vitals early)
    is_anticoagulated = any(c.lower() in ANTICOAGULANT_PROXY_CONDITIONS for c in patient.known_conditions)
    head_strike = _text_matches(HEAD_STRIKE_PATTERNS, complaint_text, distress_text, flag_text)
    if is_anticoagulated and head_strike and acuity > 2:
        old = acuity
        acuity = 2
        reasons.append(f"anticoagulant-proxy condition + head-strike mechanism -> escalated ESI {old} to ESI 2 (bleed risk not visible in vitals)")

    # Step 5: known high-risk chronic conditions tighten the margin by one level
    # (never worsens past ESI 1, only nudges 4->3 or 3->2, matching the geriatric
    # anticoagulated-fall and known-CAD scenarios in the dataset)
    high_risk_condition = any(c.lower() in KNOWN_HIGH_RISK_CONDITIONS for c in patient.known_conditions)
    if high_risk_condition and acuity >= 3:
        old = acuity
        acuity = max(1, acuity - 1)
        if acuity != old:
            reasons.append(f"known high-risk chronic condition present -> tightened ESI {old} to ESI {acuity}")

    # Step 6: significant self-report vs. observed-distress mismatch -> tighten by one
    # (the under-reporting scenario the brief explicitly calls out)
    if patient.self_reported_pain is not None and patient.self_reported_pain <= 3 and distress_text:
        distress_is_significant = _text_matches(
            [r"winc", r"guard", r"rigid", r"diaphoretic", r"pale", r"anxious", r"slurred", r"confus"],
            distress_text,
        )
        if distress_is_significant and acuity >= 3:
            old = acuity
            acuity = max(1, acuity - 1)
            reasons.append(
                f"self-reported pain ({patient.self_reported_pain}/10) contradicted by observed distress "
                f"'{distress_text}' -> escalated ESI {old} to ESI {acuity} (observed cues weighted over self-report)"
            )

    return {
        "acuity": acuity,
        "reasons": reasons,
        "vitals_summary": vitals_summary,
        "data_completeness": patient.vitals.completeness(),
    }


if __name__ == "__main__":
    from data.synthetic_patients import load_patients
    records, meta = load_patients()
    print(f"{'ID':4} {'age':>5} {'band':10} {'rules_ESI':>9} {'expected':>8}  reasons")
    mismatches = 0
    for p in records:
        result = rules_based_acuity(p)
        expected = meta[p.patient_id]["expected_acuity"]
        match = "OK" if result["acuity"] == expected else "DIFF"
        if match == "DIFF":
            mismatches += 1
        print(f"{p.patient_id:4} {p.age_years:5.1f} {result['vitals_summary']['age_band']:10} "
              f"{result['acuity']:9} {expected:8}  [{match}] {result['reasons'][-1]}")
    print(f"\n{mismatches}/{len(records)} differ from expected label (rules-only layer, ML layer added next)")
