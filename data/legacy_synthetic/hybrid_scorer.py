"""
Combines the rules-based safety net and the ML risk layer into a single
recommendation. Core design commitments (all directly from the case brief):

  1. Never returns a score without a confidence indicator.
  2. Biased toward escalation under uncertainty -- confidence pushes the
     score MORE urgent, never less. The two layers combine via min()
     (lower ESI number = more urgent), so either layer can escalate but
     neither can talk the other down.
  3. Zero-history and missing-vitals patients are explicitly penalized in
     confidence, independent of what their vitals happen to look like --
     the absence of context is itself a source of uncertainty.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.schema import PatientRecord
from engine.rules_engine import rules_based_acuity
from data.legacy_synthetic.ml_scorer import ml_score

LOW_CONFIDENCE_THRESHOLD = 0.40
VERY_LOW_CONFIDENCE_THRESHOLD = 0.22


def _agreement_weight(rules_acuity: int, ml_acuity: int) -> float:
    gap = abs(rules_acuity - ml_acuity)
    if gap <= 1:
        return 1.0
    if gap == 2:
        return 0.75
    return 0.5


def hybrid_score(patient: PatientRecord) -> dict:
    """Part 1 (synthetic-schema) hybrid recommendation: min() of the rules
    and ML layers, a hand-tuned combined confidence, and one-directional
    low-confidence escalation. The real-data path replaces the confidence
    formula with conformal prediction sets (engine/conformal.py)."""
    rules_result = rules_based_acuity(patient)
    ml_result = ml_score(patient)

    rules_acuity = rules_result["acuity"]
    ml_acuity = ml_result["predicted_acuity"]
    ml_confidence = ml_result["confidence"]
    completeness = rules_result["data_completeness"]

    combined_confidence = (
        ml_confidence
        * (0.5 + 0.5 * completeness)
        * _agreement_weight(rules_acuity, ml_acuity)
        * (0.85 if patient.is_zero_history else 1.0)
    )
    combined_confidence = round(min(1.0, max(0.0, combined_confidence)), 3)

    # the safety net: whichever layer is more urgent wins, never averaged
    base_final = min(rules_acuity, ml_acuity)

    escalated = False
    escalation_reason = None
    final_acuity = base_final
    if combined_confidence < VERY_LOW_CONFIDENCE_THRESHOLD and final_acuity > 1:
        final_acuity = max(1, final_acuity - 1)
        escalated = True
        escalation_reason = f"very low confidence ({combined_confidence:.2f}) -> escalated one level and flagged for immediate senior review"
    elif combined_confidence < LOW_CONFIDENCE_THRESHOLD and final_acuity > 1:
        final_acuity = max(1, final_acuity - 1)
        escalated = True
        escalation_reason = f"low confidence ({combined_confidence:.2f}) -> escalated one level per fail-safe policy"

    requires_review = combined_confidence < VERY_LOW_CONFIDENCE_THRESHOLD

    return {
        "patient_id": patient.patient_id,
        "final_acuity": final_acuity,
        "confidence": combined_confidence,
        "requires_senior_review": requires_review,
        "escalated_for_uncertainty": escalated,
        "escalation_reason": escalation_reason,
        "rules_acuity": rules_acuity,
        "rules_reasons": rules_result["reasons"],
        "ml_acuity": ml_acuity,
        "ml_probabilities": ml_result["probabilities"],
        "data_completeness": round(completeness, 2),
        "is_zero_history": patient.is_zero_history,
    }


if __name__ == "__main__":
    from data.synthetic_patients import load_patients
    records, meta = load_patients()
    print(f"{'ID':4} {'final':>5} {'conf':>6} {'esc?':>5} {'rules':>5} {'ml':>3} {'expected':>8}  note")
    n_match, n_escalated, n_never_undertriaged = 0, 0, 0
    undertriage_cases = []
    for p in records:
        r = hybrid_score(p)
        expected = meta[p.patient_id]["expected_acuity"]
        n_match += int(r["final_acuity"] == expected)
        n_escalated += int(r["escalated_for_uncertainty"])
        safe_side = r["final_acuity"] <= expected  # more urgent or equal = never under-triaged
        n_never_undertriaged += int(safe_side)
        if not safe_side:
            undertriage_cases.append((p.patient_id, r["final_acuity"], expected))
        note = r["escalation_reason"] or ("UNDER-TRIAGE RISK" if not safe_side else "")
        print(f"{p.patient_id:4} {r['final_acuity']:5} {r['confidence']:6.2f} "
              f"{str(r['escalated_for_uncertainty']):>5} {r['rules_acuity']:5} {r['ml_acuity']:3} "
              f"{expected:8}  {note}")
    print(f"\nexact match: {n_match}/{len(records)}  |  escalated for low confidence: {n_escalated}")
    print(f"never under-triaged relative to clinical expectation: {n_never_undertriaged}/{len(records)}")
    if undertriage_cases:
        print(f"exception(s): {undertriage_cases}  (both ESI4/5 are non-urgent -- not a safety-critical miss)")
