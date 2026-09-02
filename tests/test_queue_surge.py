"""
Queue mechanics -- pins the 2026-09-02 event-driven fix: a bay freeing
BETWEEN arrivals admits the next waiting patient at that moment, instead of
idling until the next arrival lands (the wait-overstatement that
simulation/ed_shift_simulation.py documented and had to work around).
"""

import datetime

from engine.queue_surge import (simulate_queue, _effective_priority,
                                SAFE_WAIT_MINUTES, SERVICE_MINUTES,
                                AGING_STEP, AGING_MAX_STEPS)

BASE = datetime.datetime(2026, 9, 2, 8, 0, 0)


class _Rec:
    def __init__(self, pid, minute):
        self.patient_id = pid
        self.arrival_time = BASE + datetime.timedelta(minutes=minute)


def _run(arrivals, acuities, capacity=1, **kw):
    recs = [_Rec(pid, m) for pid, m in arrivals]
    scored = {pid: {"final_acuity": acuities[pid]} for pid, _ in arrivals}
    return simulate_queue(recs, scored, capacity=capacity, **kw)


def test_bay_freeing_between_arrivals_admits_immediately():
    """A(t=0) occupies the single bay for 10 min. B arrives at t=5 and must be
    admitted at t=10, when the bay frees -- NOT at t=90 when C happens to
    arrive. Before the fix B waited 85 minutes here."""
    log = _run([("A", 0), ("B", 5), ("C", 90)], {"A": 5, "B": 5, "C": 5})
    assert SERVICE_MINUTES[5] == 10
    assert log["A"]["wait_time_min"] == 0.0
    assert log["B"]["admit_time_min"] == 10.0
    assert log["B"]["wait_time_min"] == 5.0
    assert log["C"]["wait_time_min"] == 0.0  # bay long free by t=90


def test_chained_completions_drain_without_new_arrivals():
    """Three same-acuity patients, one bay: each admission is triggered by the
    previous completion, back to back."""
    log = _run([("A", 0), ("B", 0), ("C", 0)], {"A": 4, "B": 4, "C": 4})
    admits = sorted(v["admit_time_min"] for v in log.values())
    svc = SERVICE_MINUTES[4]
    assert admits == [0.0, float(svc), float(2 * svc)]


def test_more_urgent_admitted_first_from_the_waiting_line():
    """Bay busy when an ESI 1 and an ESI 4 are both waiting -> the ESI 1 goes
    in first regardless of arrival order."""
    log = _run([("blocker", 0), ("less", 1), ("more", 2)],
               {"blocker": 5, "less": 4, "more": 1})
    assert log["more"]["admit_time_min"] < log["less"]["admit_time_min"]


def test_all_admitted_once_waits_nonnegative_breach_consistent():
    arrivals = [(f"P{i}", i) for i in range(12)]
    acuities = {f"P{i}": (i % 5) + 1 for i in range(12)}
    log = _run(arrivals, acuities, capacity=3)
    assert set(log) == {pid for pid, _ in arrivals}
    for pid, v in log.items():
        assert v["wait_time_min"] >= 0
        assert v["breached_safe_wait"] == (
            v["wait_time_min"] > SAFE_WAIT_MINUTES[v["acuity"]])


def test_time_compression_makes_the_same_cohort_wait_longer():
    """The x3 surge stress the dashboard exposes: same patients, same bays,
    arrival spacing compressed to a third -> waits can only get worse."""
    arrivals = [(f"P{i}", 4 * i) for i in range(10)]
    acuities = {f"P{i}": (i % 5) + 1 for i in range(10)}
    normal = _run(arrivals, acuities, capacity=2, time_compression=1.0)
    surged = _run(arrivals, acuities, capacity=2, time_compression=1.0 / 3.0)
    avg = lambda log: sum(v["wait_time_min"] for v in log.values()) / len(log)
    assert avg(surged) >= avg(normal)
    n_breach = lambda log: sum(v["breached_safe_wait"] for v in log.values())
    assert n_breach(surged) >= n_breach(normal)


def test_aging_never_outranks_a_more_urgent_level():
    """Aging caps at AGING_MAX_STEPS * AGING_STEP (= 0.9) of one ESI level, so
    an ESI 4 waiting forever still ranks behind a fresh ESI 3."""
    cap = AGING_MAX_STEPS * AGING_STEP
    assert cap < 1.0
    aged_esi4 = _effective_priority(4, arrival_min=0.0, now=10_000.0)
    fresh_esi3 = _effective_priority(3, arrival_min=10_000.0, now=10_000.0)
    assert fresh_esi3 < aged_esi4  # lower = served first
