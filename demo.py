"""
PatientTriage.ai -- end-to-end prototype demo.

Run: python3 demo.py

Walks through every minimum prototype expectation from the case brief in
one script: scores 18 simulated patients (rules + ML + confidence),
simulates a normal shift and a 3x surge, triggers an automatic
re-assessment from worsening vitals, captures a clinician override, and
prints the resulting audit trail.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.synthetic_patients import load_patients
from engine.hybrid_scorer import hybrid_score
from engine.queue_surge import simulate_queue, summarize, simulate_deterioration_trigger
from engine import audit

ESI_LABEL = {1: "Resuscitation", 2: "Emergent", 3: "Urgent", 4: "Less Urgent", 5: "Non-Urgent"}


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    audit.reset_log()
    records, meta = load_patients()

    section("1. TRIAGE SCORING -- 18 simulated patients (rules + ML + confidence)")
    hybrid_results = {}
    print(f"{'ID':4} {'age':>5} {'band':10} {'ESI':>3} {'label':13} {'conf':>5} {'esc?':>5}  tag")
    for p in records:
        r = hybrid_score(p)
        hybrid_results[p.patient_id] = r
        audit.record_recommendation(r)
        print(f"{p.patient_id:4} {p.age_years:5.1f} {p.age_band.value:10} "
              f"{r['final_acuity']:3} {ESI_LABEL[r['final_acuity']]:13} {r['confidence']:5.2f} "
              f"{str(r['escalated_for_uncertainty']):>5}  {meta[p.patient_id]['tag']}")

    n_escalated = sum(1 for r in hybrid_results.values() if r["escalated_for_uncertainty"])
    n_review = sum(1 for r in hybrid_results.values() if r["requires_senior_review"])
    print(f"\nescalated for low confidence: {n_escalated}/18  |  flagged for immediate senior review: {n_review}/18")

    section("2. QUEUE SIMULATION -- normal shift vs. 3x surge (same capacity)")
    normal_log = simulate_queue(records, hybrid_results, capacity=10, time_compression=1.0)
    normal_breaches = summarize(normal_log, "Normal shift (10 bays)")
    surge_log = simulate_queue(records, hybrid_results, capacity=10, time_compression=1.0 / 3.0)
    surge_breaches = summarize(surge_log, "3x SURGE (same 10 bays)")

    for pid in normal_breaches:
        r = hybrid_results[pid]
        audit.record_reassessment_trigger(
            pid, "wait_time_exceeded",
            f"waited {normal_log[pid]['wait_time_min']}min vs {normal_log[pid]['safe_wait_ceiling_min']}min ceiling for ESI{normal_log[pid]['acuity']}",
            r["final_acuity"], r["final_acuity"],
        )
    for pid in surge_breaches:
        r = hybrid_results[pid]
        audit.record_reassessment_trigger(
            pid, "wait_time_exceeded",
            f"waited {surge_log[pid]['wait_time_min']}min vs {surge_log[pid]['safe_wait_ceiling_min']}min ceiling for ESI{surge_log[pid]['acuity']}",
            r["final_acuity"], r["final_acuity"],
        )

    section("3. DETERIORATION-TRIGGERED RE-ASSESSMENT (P04, zero-history, waiting)")
    p04 = next(p for p in records if p.patient_id == "P04")
    print(f"  original recommendation: ESI{hybrid_results['P04']['final_acuity']} "
          f"(confidence {hybrid_results['P04']['confidence']})")
    new_result = simulate_deterioration_trigger(p04, hybrid_results["P04"])
    print(f"  repeat vitals come back worse -> automatic re-score: "
          f"ESI{new_result['final_acuity']} (confidence {new_result['confidence']})")
    print(f"  system rationale: {new_result['rules_reasons'][-1]}")

    section("4. CLINICIAN OVERRIDE CAPTURE (P09)")
    # P09: system escalated ESI3->ESI2 on the self-report/observed-distress mismatch.
    # A senior clinician who has now examined the patient decides it's a tension
    # headache after all and downgrades it -- this is exactly the case that must
    # be captured with a reason, since a downgrade is the higher-liability direction.
    system_rec = hybrid_results["P09"]["final_acuity"]
    override_entry = audit.record_override(
        patient_id="P09",
        system_acuity=system_rec,
        override_acuity=3,
        clinician_id="RN-4471",
        reason_code="clinical_judgment",
        free_text_reason="Bedside exam: no photophobia on formal exam, no focal neuro deficit, "
                          "consistent with tension headache. Downgrading from system-recommended ESI2 to ESI3.",
    )
    print("  override recorded:")
    for k, v in override_entry.items():
        print(f"    {k}: {v}")

    section("5. AUDIT TRAIL -- what the system actually logged for P09")
    for entry in audit.read_audit_trail("P09"):
        print(f"  [{entry['timestamp']}] {entry['event']}: "
              + ", ".join(f"{k}={v}" for k, v in entry.items() if k not in ("event", "timestamp", "patient_id")))

    total = len(audit.read_audit_trail())
    print(f"\ntotal audit log entries this session: {total} (written to {audit.LOG_PATH})")


if __name__ == "__main__":
    main()
