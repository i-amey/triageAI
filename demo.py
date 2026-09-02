"""
PatientTriage.ai -- real-data end-to-end CLI walkthrough.

Run:  python engine/train_and_persist.py   (once, builds models/)
      python demo.py

Everything below goes through engine.real_scorer.score_real_patient():
the 5-class ML model, split-conformal prediction sets, the deterministic
real-schema safety net (real_rules_engine.py), one-directional resolution,
SHAP drivers, the priority/aging queue, a clinician override, and the
append-only HIPAA-shaped audit trail.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.real_scorer import score_real_patient, load_artifacts
from engine.bus_accident_scenario import BUS_ACCIDENT_PATIENTS, _t
from engine.queue_surge import (simulate_queue, summarize,
                                simulate_deterioration_trigger, SAFE_WAIT_MINUTES)
from engine import audit

ESI_LABEL = {1: "Resuscitation", 2: "Emergent", 3: "Urgent", 4: "Less urgent", 5: "Non-urgent"}


def section(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


ILLUSTRATIVE = [
    ("clear critical -- GCS 6, hypotensive",
     dict(patient_id="D1", age=52, gcs_total=6, mental_status_triage="unresponsive", heart_rate=138,
          respiratory_rate=26, systolic_bp=80, diastolic_bp=48, spo2=89, temperature_c=36.0),
     "found unresponsive at scene, GCS 6", 0.90),
    ("BUS03 pattern -- anticoag + minor head bump, reassuring vitals",
     dict(patient_id="D2", age=79, gcs_total=15, mental_status_triage="alert", heart_rate=86,
          respiratory_rate=17, systolic_bp=130, diastolic_bp=78, spo2=97, temperature_c=36.5,
          pain_score=3, hx_atrial_fibrillation=1, hx_coagulopathy=1),
     "on a blood thinner, tripped and hit head on cabinet, no LOC, feels ok", 0.90),
    ("negated red flags in the note",
     dict(patient_id="D3", age=44, gcs_total=15, mental_status_triage="alert", heart_rate=76,
          respiratory_rate=14, systolic_bp=122, diastolic_bp=78, spo2=99, temperature_c=36.7, pain_score=2),
     "here for a form. Denies chest pain. No shortness of breath. No headache.", 0.90),
    ("healthy walk-in",
     dict(patient_id="D4", age=27, gcs_total=15, mental_status_triage="alert", heart_rate=70,
          respiratory_rate=13, systolic_bp=118, diastolic_bp=74, spo2=100, temperature_c=36.8, pain_score=1),
     "wants a tetanus shot", 0.90),
    ("borderline geriatric-ish, scored at the 80% coverage target",
     dict(patient_id="D5", age=63, gcs_total=15, mental_status_triage="confused", heart_rate=101,
          respiratory_rate=21, systolic_bp=112, diastolic_bp=70, spo2=95, temperature_c=37.9, pain_score=4),
     "generally unwell, mildly confused per family", 0.80),
]


def main():
    audit.reset_log()

    section("0. MODEL -- trained on the provided 80k-encounter dataset")
    md = load_artifacts()["metadata"]
    m = md["metrics"]
    print(f"  {md['n_train']:,} train / {md['n_calibration']:,} calibration / {md['n_test']:,} test")
    print(f"  exact accuracy {m['exact_accuracy']:.1%} | within-one-level {m['within_one_level_accuracy']:.1%} "
          f"| binary high-acuity (monotonic aux) {m['binary_high_acuity_accuracy']:.1%}")
    for tgt, cov in m["coverage_table"].items():
        print(f"  conformal target {float(tgt):.0%}: empirical {cov['empirical_coverage']:.1%}  "
              f"avg set {cov['avg_set_size']}  empty-set {cov['empty_set_rate']:.1%}")

    section("1. SCORING -- illustrative patients (all via score_real_patient)")
    scored = {}
    for label, row, note, cov in ILLUSTRATIVE:
        r = score_real_patient(row, note=note, target_coverage=cov)
        scored[row["patient_id"]] = r
        audit.record_real_recommendation(row["patient_id"], r)
        flags = []
        if r["rules_floor_fired"]:
            flags.append("RULES-FLOOR")
        if r["escalated_for_uncertainty"]:
            flags.append("ESCALATED")
        if r["requires_senior_review"]:
            flags.append("SENIOR-REVIEW")
        print(f"\n  {row['patient_id']}: {label}")
        print(f"    final ESI {r['final_acuity']} ({ESI_LABEL[r['final_acuity']]})  "
              f"[ml {r['ml_point_acuity']} | set {{{', '.join(map(str, r['prediction_set'])) or 'EMPTY'}}} "
              f"({r['set_tier']}) | rules {r['rules_acuity']}]  {' '.join(flags)}")
        if r["rules_floor_fired"]:
            print(f"    rules: {r['rules_reasons'][-1]}")
        print(f"    SHAP: " + ", ".join(f"{d['feature']}={d['shap']:+.2f}" for d in r["shap_top"][:3]))

    section("2. QUEUE -- bus-accident mass-casualty, 6 bays, aging + uncertainty-aware")
    bus = {p["patient_id"]: score_real_patient(p, note=p["note"], has_history=p.get("has_history"))
           for p in BUS_ACCIDENT_PATIENTS}
    for pid, r in bus.items():
        audit.record_real_recommendation(pid, r)
    uncertain = {pid for pid, r in bus.items() if r["set_tier"] != "confident"}

    class _Rec:
        def __init__(self, pid, t):
            self.patient_id, self.arrival_time = pid, t

    recs = [_Rec(p["patient_id"], _t(p["arrival_min"])) for p in BUS_ACCIDENT_PATIENTS]
    hres = {pid: {"final_acuity": r["final_acuity"]} for pid, r in bus.items()}
    log = simulate_queue(recs, hres, capacity=6, uncertain_patients=uncertain)
    breaches = summarize(log, "bus accident, 6 bays")
    for pid in breaches:
        audit.record_reassessment_trigger(
            pid, "wait_time_exceeded",
            f"waited {log[pid]['wait_time_min']}min vs {log[pid]['safe_wait_ceiling_min']}min ceiling "
            f"for ESI{log[pid]['acuity']}",
            bus[pid]["final_acuity"], bus[pid]["final_acuity"],
        )
    print(f"  BUS03 (anticoag + head bump): ml ESI {bus['BUS03']['ml_point_acuity']} -> "
          f"final ESI {bus['BUS03']['final_acuity']} via the rules floor")

    # re-assessment trigger #2: a repeat vitals check partway through the wait
    # comes back worse than intake -- the patient is automatically re-scored.
    det_id = "BUS05"
    det = next(p for p in BUS_ACCIDENT_PATIENTS if p["patient_id"] == det_id)
    print(f"\n  deterioration re-assessment trigger ({det_id}: {det['note']}):")
    print(f"    at intake:           ESI {bus[det_id]['final_acuity']} "
          f"(HR {det['heart_rate']}, SBP {det['systolic_bp']}, temp {det['temperature_c']})")
    redone = simulate_deterioration_trigger(det, bus[det_id])
    print(f"    after repeat vitals: ESI {redone['final_acuity']} "
          f"-- safe-wait ceiling drops {SAFE_WAIT_MINUTES[bus[det_id]['final_acuity']]}min "
          f"-> {SAFE_WAIT_MINUTES[redone['final_acuity']]}min, re-assessment logged to the audit trail")

    section("3. CLINICIAN OVERRIDE + AUDIT TRAIL")
    d5 = scored["D5"]
    override_to = max(1, d5["final_acuity"] - 1)
    entry = audit.record_override(
        patient_id="D5", system_acuity=d5["final_acuity"], override_acuity=override_to,
        clinician_id="RN-4471", reason_code="clinical_judgment",
        free_text_reason="Bedside: febrile, confused, meets sepsis screen -- upgrading acuity.",
    )
    print(f"  override recorded: {entry['direction']} (system ESI {d5['final_acuity']} -> clinician ESI {override_to})")
    print("\n  audit trail for D5:")
    for e in audit.read_audit_trail("D5"):
        print(f"    [{e['timestamp']}] {e['event']}: "
              + ", ".join(f"{k}={v}" for k, v in e.items() if k not in ("event", "timestamp", "patient_id")))

    print(f"\n  total audit entries this session: {len(audit.read_audit_trail())} -> {audit.LOG_PATH}")


if __name__ == "__main__":
    main()
