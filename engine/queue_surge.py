"""
Simulates the waiting queue: priority admission (most urgent first, FIFO
within a level), fixed treatment-bay capacity, and safe-wait-time ceilings
per acuity level (CTAS/ATS-style max time-to-physician). Two things the
brief specifically requires live here: (1) surge behavior at 3x normal
arrival volume with the same fixed capacity, and (2) automatic
re-assessment triggers -- either the patient waits past the safe ceiling
for their level, or a repeat vital sign comes back worse than intake.
"""

import heapq
import copy
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import audit

# max safe wait before mandatory re-assessment, in minutes (CTAS/ATS-style ceilings)
SAFE_WAIT_MINUTES = {1: 0, 2: 10, 3: 30, 4: 60, 5: 120}
SERVICE_MINUTES = {1: 45, 2: 35, 3: 25, 4: 15, 5: 10}

# aging: every AGING_MINUTES_PER_STEP waited, effective priority improves by
# one AGING_STEP (fraction of an ESI level), capped at AGING_MAX_STEPS so a
# long-waiting low-acuity patient can eventually queue-jump a same-tier
# patient who just arrived, but can never out-rank a genuinely more urgent
# level -- prevents starvation without ever overriding true acuity.
AGING_MINUTES_PER_STEP = 20
AGING_STEP = 0.3
AGING_MAX_STEPS = 3  # caps aging's effect at 0.9 of one ESI level

# a patient whose ML/rules layers disagree widely (wide or empty conformal
# set) gets queued sooner without changing the ACUITY LABEL that gets
# charted/audited -- keeps "what we believe" (the label) separate from
# "how we prioritize" (queue order)
UNCERTAINTY_QUEUE_BONUS = 0.5


def _effective_priority(acuity: int, arrival_min: float, now: float, is_uncertain: bool = False) -> float:
    wait = max(0.0, now - arrival_min)
    aging = min(wait / AGING_MINUTES_PER_STEP, AGING_MAX_STEPS) * AGING_STEP
    uncertainty = UNCERTAINTY_QUEUE_BONUS if is_uncertain else 0.0
    return acuity - aging - uncertainty


def simulate_queue(records, hybrid_results, capacity=10, time_compression=1.0, uncertain_patients=None):
    """time_compression < 1 compresses arrival spacing to simulate higher volume
    over the same window (e.g. 1/3 for 3x surge). uncertain_patients is an
    optional set of patient_ids whose conformal prediction set was wide or
    empty -- they get queued sooner via UNCERTAINTY_QUEUE_BONUS without
    their charted acuity label changing."""
    uncertain_patients = uncertain_patients or set()
    base = min(r.arrival_time for r in records)
    arrivals = sorted(
        ((r.arrival_time - base).total_seconds() / 60.0 * time_compression, r.patient_id)
        for r in records
    )
    acuity_map = {pid: hybrid_results[pid]["final_acuity"] for pid in hybrid_results}

    events = []
    for t, pid in arrivals:
        heapq.heappush(events, (t, 0, pid))

    server_free_at = [0.0] * capacity
    waiting = []  # (acuity, arrival_time_min, patient_id)
    admit_log = {}

    def try_admit(now):
        while waiting:
            free_idx = next((i for i, ft in enumerate(server_free_at) if ft <= now + 1e-9), None)
            if free_idx is None:
                break
            waiting.sort(key=lambda w: (
                _effective_priority(w[0], w[1], now, w[2] in uncertain_patients), w[1]
            ))
            acuity, arr_t, pid = waiting.pop(0)
            wait_time = now - arr_t
            svc = SERVICE_MINUTES[acuity]
            server_free_at[free_idx] = now + svc
            admit_log[pid] = {
                "admit_time_min": round(now, 1),
                "wait_time_min": round(wait_time, 1),
                "acuity": acuity,
                "safe_wait_ceiling_min": SAFE_WAIT_MINUTES[acuity],
                "breached_safe_wait": wait_time > SAFE_WAIT_MINUTES[acuity],
                "queued_via_uncertainty_bonus": pid in uncertain_patients,
            }

    while events:
        t, _, pid = heapq.heappop(events)
        waiting.append((acuity_map[pid], t, pid))
        try_admit(t)

    while waiting:
        next_free_time = min(server_free_at)
        before = len(waiting)
        try_admit(next_free_time)
        if len(waiting) == before:  # shouldn't happen with capacity >= 1, safety valve
            break

    return admit_log


def summarize(admit_log, label):
    waits = [v["wait_time_min"] for v in admit_log.values()]
    breaches = [pid for pid, v in admit_log.items() if v["breached_safe_wait"]]
    print(f"\n-- {label} --")
    print(f"  patients processed: {len(admit_log)}")
    print(f"  avg wait: {sum(waits)/len(waits):.1f} min | max wait: {max(waits):.1f} min")
    print(f"  safe-wait-ceiling breaches (trigger re-assessment): {len(breaches)} -> {breaches}")
    return breaches


def simulate_deterioration_trigger(patient, original_result):
    """Simulate a repeat vitals check partway through the wait showing worsening,
    and demonstrate the automatic re-assessment this triggers.

    hybrid_score is imported lazily: it is only needed by this synthetic-path
    demo and __main__, so the live dashboard path (app.py -> simulate_queue)
    never pulls in the synthetic scorer chain."""
    from data.legacy_synthetic.hybrid_scorer import hybrid_score

    worsened = copy.deepcopy(patient)
    # simulate a repeat check ~20 min into the wait: tachycardic, hypotensive drift, fever climbing
    worsened.vitals.heart_rate = (worsened.vitals.heart_rate or 90) + 28
    worsened.vitals.systolic_bp = max(80, (worsened.vitals.systolic_bp or 120) - 22)
    worsened.vitals.temp_c = (worsened.vitals.temp_c or 37.0) + 1.1
    worsened.observed_distress = (worsened.observed_distress or "") + "; repeat check: more uncomfortable, skin cooler"

    new_result = hybrid_score(worsened)
    if new_result["final_acuity"] < original_result["final_acuity"]:
        detail = (
            f"repeat vitals at ~20min: HR {patient.vitals.heart_rate}->{worsened.vitals.heart_rate}, "
            f"SBP {patient.vitals.systolic_bp}->{worsened.vitals.systolic_bp}, "
            f"temp {patient.vitals.temp_c}->{worsened.vitals.temp_c}"
        )
        audit.record_reassessment_trigger(
            patient.patient_id, "vitals_worsened", detail,
            original_result["final_acuity"], new_result["final_acuity"],
        )
    return new_result


if __name__ == "__main__":
    from data.synthetic_patients import load_patients
    from data.legacy_synthetic.hybrid_scorer import hybrid_score

    audit.reset_log()
    records, meta = load_patients()
    hybrid_results = {}
    for p in records:
        r = hybrid_score(p)
        hybrid_results[p.patient_id] = r
        audit.record_recommendation(r)

    normal_log = simulate_queue(records, hybrid_results, capacity=10, time_compression=1.0)
    normal_breaches = summarize(normal_log, "Normal shift (18 patients / ~51 min window, 10 bays)")

    for pid in normal_breaches:
        r = hybrid_results[pid]
        audit.record_reassessment_trigger(
            pid, "wait_time_exceeded",
            f"waited {normal_log[pid]['wait_time_min']}min, ceiling {normal_log[pid]['safe_wait_ceiling_min']}min for ESI{normal_log[pid]['acuity']}",
            r["final_acuity"], r["final_acuity"],
        )

    surge_log = simulate_queue(records, hybrid_results, capacity=10, time_compression=1.0 / 3.0)
    surge_breaches = summarize(surge_log, "3x SURGE (same 18 patients compressed into ~17 min window, same 10 bays)")

    for pid in surge_breaches:
        r = hybrid_results[pid]
        audit.record_reassessment_trigger(
            pid, "wait_time_exceeded",
            f"waited {surge_log[pid]['wait_time_min']}min, ceiling {surge_log[pid]['safe_wait_ceiling_min']}min for ESI{surge_log[pid]['acuity']}",
            r["final_acuity"], r["final_acuity"],
        )

    # deterioration-triggered re-assessment demo on P04 (zero-history abdominal pain, ESI3)
    p04 = next(p for p in records if p.patient_id == "P04")
    print("\n-- Deterioration re-assessment trigger demo (P04) --")
    print(f"  original: ESI{hybrid_results['P04']['final_acuity']} (confidence {hybrid_results['P04']['confidence']})")
    new_result = simulate_deterioration_trigger(p04, hybrid_results["P04"])
    print(f"  after repeat vitals: ESI{new_result['final_acuity']} (confidence {new_result['confidence']})")
    print(f"  rules reasons: {new_result['rules_reasons'][-1]}")

    print(f"\naudit log entries written: {len(audit.read_audit_trail())} -> {audit.LOG_PATH}")
