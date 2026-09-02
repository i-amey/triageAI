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
import itertools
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


def simulate_queue(records, scored_results, capacity=10, time_compression=1.0, uncertain_patients=None):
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
    acuity_map = {pid: scored_results[pid]["final_acuity"] for pid in scored_results}

    # Events are (time, seq, pid). pid None = a service completion: a bay just
    # freed, so re-try admission at that moment. Without completion events a
    # bay freeing between arrivals sat idle until the next arrival, which
    # systematically overstated waits (the flaw simulation/ed_shift_simulation.py
    # documented and worked around; fixed here 2026-09-02). seq keeps heap
    # ordering total without ever comparing pids.
    _seq = itertools.count()
    events = []
    for t, pid in arrivals:
        heapq.heappush(events, (t, next(_seq), pid))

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
            heapq.heappush(events, (now + svc, next(_seq), None))  # bay frees -> re-admit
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
        if pid is not None:
            waiting.append((acuity_map[pid], t, pid))
        try_admit(t)

    while waiting:  # safety valve -- completion events should have drained it
        next_free_time = min(server_free_at)
        before = len(waiting)
        try_admit(next_free_time)
        if len(waiting) == before:  # shouldn't happen with capacity >= 1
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


def simulate_deterioration_trigger(patient: dict, original_result: dict) -> dict:
    """Simulate a repeat vitals check partway through the wait showing
    worsening, and demonstrate the automatic re-assessment it triggers.

    `patient` is a real-schema encounter dict -- the same shape
    score_real_patient() consumes. That import is function-local so the
    dashboard's queue path (app.py -> simulate_queue) never loads the model
    artifacts just to project wait times."""
    from engine.real_scorer import score_real_patient

    worsened = copy.deepcopy(patient)
    # repeat check ~20 min into the wait: tachycardic, hypotensive drift, fever
    # climbing. The SBP drop is -30 (was -22, retuned 2026-09-02): the round-2
    # floor retune removed the merely-abnormal accumulation rung this recipe
    # used to cross, so the scripted deterioration now does what real
    # deterioration does -- crosses a CRITICAL threshold (SBP < 90).
    worsened["heart_rate"] = (worsened.get("heart_rate") or 90) + 28
    worsened["systolic_bp"] = max(80, (worsened.get("systolic_bp") or 120) - 30)
    worsened["temperature_c"] = (worsened.get("temperature_c") or 37.0) + 1.1
    worsened["note"] = (worsened.get("note") or "") + "; repeat check: more uncomfortable, skin cooler"

    new_result = score_real_patient(
        worsened, note=worsened["note"], has_history=worsened.get("has_history")
    )
    if new_result["final_acuity"] < original_result["final_acuity"]:
        detail = (
            f"repeat vitals at ~20min: HR {patient.get('heart_rate')}->{worsened['heart_rate']}, "
            f"SBP {patient.get('systolic_bp')}->{worsened['systolic_bp']}, "
            f"temp {patient.get('temperature_c')}->{worsened['temperature_c']}"
        )
        audit.record_reassessment_trigger(
            patient["patient_id"], "vitals_worsened", detail,
            original_result["final_acuity"], new_result["final_acuity"],
        )
    return new_result


if __name__ == "__main__":
    # Queue mechanics only -- aging, capacity and the surge comparison are
    # independent of how a patient was scored, so this self-test needs no
    # patient data at all: just arrival times and an acuity per id.
    import datetime

    base = datetime.datetime(2026, 8, 28, 8, 0, 0)

    class _Rec:
        def __init__(self, pid, minute):
            self.patient_id, self.arrival_time = pid, base + datetime.timedelta(minutes=minute)

    acuities = [3, 1, 4, 3, 2, 5, 3, 4, 2, 3, 5, 4, 3, 2, 4, 3, 5, 1]
    records = [_Rec(f"Q{i+1:02d}", i * 3) for i in range(len(acuities))]
    results = {r.patient_id: {"final_acuity": a} for r, a in zip(records, acuities)}

    BAYS = 3
    normal = simulate_queue(records, results, capacity=BAYS, time_compression=1.0)
    summarize(normal, f"Normal shift ({len(records)} arrivals over ~51 min, {BAYS} bays)")

    surge = simulate_queue(records, results, capacity=BAYS, time_compression=1.0 / 3.0)
    summarize(surge, f"3x SURGE (same {len(records)} arrivals compressed into ~17 min, same {BAYS} bays)")

    # one low-acuity patient whose conformal set came back wide/empty: the
    # bonus lets them overtake same-tier peers without changing their label
    uncertain = {"Q11"}
    bumped = simulate_queue(records, results, capacity=BAYS, time_compression=1.0 / 3.0,
                            uncertain_patients=uncertain)
    print("")
    print(f"uncertainty queue bonus applied to {sorted(uncertain)} (all three below are ESI 5):")
    for pid in ["Q06", "Q11", "Q17"]:
        flag = "  <- uncertain" if pid in uncertain else ""
        print(f"  {pid}: wait {surge[pid]['wait_time_min']:6.1f}min -> {bumped[pid]['wait_time_min']:6.1f}min "
              f"(charted ESI unchanged at {bumped[pid]['acuity']}){flag}")
