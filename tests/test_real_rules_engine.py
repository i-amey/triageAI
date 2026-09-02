"""
STEP 3 -- the real-schema deterministic safety net. The one that must be
airtight is the BUS03 / P07 failure mode: an anticoagulated patient with a
head-strike mechanism and reassuring vitals must be forced to at least
ESI 2, because the ML model (84% accurate) demonstrably under-triages it.
"""

import pytest

from engine.real_rules_engine import real_rules_acuity


def _reassuring_vitals(**over):
    row = dict(
        age=78, gcs_total=15, mental_status_triage="alert",
        heart_rate=88, respiratory_rate=18, systolic_bp=128, spo2=96,
        temperature_c=36.6, pain_score=3,
    )
    row.update(over)
    return row


# --- the BUS03 fix ---------------------------------------------------------
def test_anticoag_hx_plus_head_strike_forces_at_least_esi2_despite_reassuring_vitals():
    row = _reassuring_vitals(hx_coagulopathy=1, hx_atrial_fibrillation=1)
    r = real_rules_acuity(row, note="elderly, anticoagulated, minor head bump -- reassuring vitals")
    assert r["critical_count"] == 0 and r["abnormal_count"] == 0, "vitals really are reassuring here"
    assert r["acuity"] <= 2, f"anticoag + head bump must escalate to <=2, got ESI {r['acuity']}"
    assert any("head-strike" in reason for reason in r["reasons"])


@pytest.mark.parametrize("mechanism_note", [
    "minor head bump, no LOC",
    "fell and hit head on pavement",
    "struck the head, small scalp lac",
    "ejected from vehicle",
])
def test_head_strike_phrasings_all_trigger_with_anticoag(mechanism_note):
    r = real_rules_acuity(_reassuring_vitals(hx_atrial_fibrillation=1), note=mechanism_note)
    assert r["acuity"] <= 2, f"{mechanism_note!r} -> ESI {r['acuity']}"


def test_head_strike_without_anticoag_is_not_forced_to_esi2_by_step4c():
    r = real_rules_acuity(_reassuring_vitals(), note="minor head bump, no LOC, feels fine")
    # may still be ESI 3 from the moderate-concern / mechanism path, but NOT
    # the anticoag-specific escalation
    assert not any("anticoagulant-proxy" in reason for reason in r["reasons"])


def test_anticoag_without_head_strike_is_not_forced_to_esi2_by_step4c():
    r = real_rules_acuity(_reassuring_vitals(hx_coagulopathy=1), note="sore throat for two days")
    assert not any("head-strike" in reason for reason in r["reasons"])
    assert r["acuity"] >= 3


# --- GCS / mental-status floor -------------------------------------------
@pytest.mark.parametrize("gcs", [3, 6, 8])
def test_gcs_at_or_below_floor_is_esi1(gcs):
    r = real_rules_acuity(_reassuring_vitals(gcs_total=gcs, mental_status_triage="drowsy"))
    assert r["acuity"] == 1
    assert f"GCS {gcs}" in r["reasons"][-1] or "GCS" in " ".join(r["reasons"])


def test_gcs_9_is_not_auto_esi1():
    r = real_rules_acuity(_reassuring_vitals(gcs_total=9))
    # GCS 9 is abnormal (not <=8) -- escalates via the vitals path, not the hard floor
    assert not any("deterministic floor" in reason for reason in r["reasons"])


def test_unresponsive_mental_status_is_esi1():
    r = real_rules_acuity(_reassuring_vitals(gcs_total=15, mental_status_triage="unresponsive"))
    assert r["acuity"] == 1


# --- baseline + invariants ---------------------------------------------
def test_healthy_walk_in_stays_esi5():
    row = dict(age=30, gcs_total=15, mental_status_triage="alert", heart_rate=72,
               respiratory_rate=14, systolic_bp=120, spo2=99, temperature_c=36.8, pain_score=1)
    r = real_rules_acuity(row, note="stubbed toe, wants it looked at")
    assert r["acuity"] == 5


def test_geriatric_single_critical_vital_is_esi1():
    # SBP 82 is critical (<90); in a geriatric patient a single critical vital -> ESI 1
    r = real_rules_acuity(_reassuring_vitals(age=82, systolic_bp=82))
    assert r["acuity"] == 1


def test_facial_droop_in_note_is_esi1():
    r = real_rules_acuity(_reassuring_vitals(age=68), note="sudden facial droop and slurred speech 30 min ago")
    assert r["acuity"] == 1


def test_negated_red_flag_in_note_does_not_escalate():
    # ConText: "denies chest pain" must not be read as chest pain present
    r = real_rules_acuity(
        dict(age=40, gcs_total=15, mental_status_triage="alert", heart_rate=76,
             respiratory_rate=14, systolic_bp=122, spo2=99, temperature_c=36.8, pain_score=2),
        note="here for med refill. Denies chest pain. No shortness of breath.",
    )
    assert r["acuity"] == 5


def test_acuity_always_in_range_and_missing_values_do_not_crash():
    for row in [
        {},
        dict(age=50, gcs_total=None, heart_rate=-1, respiratory_rate=float("nan"), systolic_bp=None,
             spo2=None, temperature_c=None, pain_score=-1),
        dict(age=5, gcs_total=15, mental_status_triage="agitated", heart_rate=180,
             respiratory_rate=45, systolic_bp=70, spo2=85, temperature_c=39.9),
    ]:
        r = real_rules_acuity(row, note="")
        assert 1 <= r["acuity"] <= 5


# --- the 2026-09-02 round-2 retune ----------------------------------------
def test_chronic_hx_no_longer_tightens_the_margin():
    """Step 5 removed: chronic history plus a single soft finding must not
    escalate on its own -- the ML prices hx_* flags and num_comorbidities
    (monotonic +1) already, and the binding diagnostic measured 257 of its
    276 floor-binding rows as pure over-triage."""
    row = _reassuring_vitals(age=60, heart_rate=105,  # one abnormal vital
                             hx_heart_failure=1, hx_ckd=1, hx_copd=1)
    r = real_rules_acuity(row, note="routine medication review")
    assert not any("chronic Hx" in reason for reason in r["reasons"])
    assert r["acuity"] == 5


def test_two_abnormal_vitals_no_longer_pull_to_esi3():
    row = _reassuring_vitals(age=40, heart_rate=105, respiratory_rate=22)
    r = real_rules_acuity(row, note="")
    assert r["abnormal_count"] == 2
    assert r["acuity"] == 5, "the >=2 accumulation rung was removed"


def test_three_abnormal_vitals_still_floor_at_esi3_never_esi2():
    row = _reassuring_vitals(age=40, heart_rate=105, respiratory_rate=22,
                             temperature_c=38.4)
    r = real_rules_acuity(row, note="")
    assert r["abnormal_count"] >= 3
    assert r["acuity"] == 3, "merely-abnormal accumulation caps at ESI 3"


def test_anxious_alone_no_longer_triggers_the_pain_contradiction_rule():
    """The BUS09 fix: anxiety is an emotional state, not an observed physical
    sign contradicting a low pain score."""
    row = dict(age=22, gcs_total=15, mental_status_triage="alert", heart_rate=98,
               respiratory_rate=16, systolic_bp=116, spo2=99,
               temperature_c=36.8, pain_score=2)
    r = real_rules_acuity(row, note="anxious passenger, no physical injury")
    assert not any("self-reported pain" in reason for reason in r["reasons"])
    assert r["acuity"] == 5


def test_observed_physical_distress_still_contradicts_low_pain():
    row = dict(age=50, gcs_total=15, mental_status_triage="alert", heart_rate=88,
               respiratory_rate=16, systolic_bp=124, spo2=98,
               temperature_c=36.9, pain_score=2)
    r = real_rules_acuity(row, note="pale and diaphoretic, guarding the abdomen")
    assert any("self-reported pain" in reason for reason in r["reasons"])
    assert r["acuity"] < 5
