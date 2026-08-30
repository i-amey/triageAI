"""
The rules-only safety net must keep matching the hand-labelled expected ESI
for 17 of the 18 validation patients. The one documented, non-safety-critical
discrepancy is P05 (minor ankle sprain: engine ESI5 vs hand label ESI4 --
both non-urgent). If a future edit breaks a different case, these tests fail
loudly and name the patient(s).
"""

import pytest

from data.synthetic_patients import load_patients
from engine.rules_engine import rules_based_acuity

RECORDS, META = load_patients()
KNOWN_DISCREPANCY = {"P05"}


@pytest.fixture(scope="module")
def rules_by_patient():
    return {p.patient_id: rules_based_acuity(p) for p in RECORDS}


def test_rules_layer_matches_17_of_18_expected_labels(rules_by_patient):
    mismatches = {
        pid: (rules_by_patient[pid]["acuity"], META[pid]["expected_acuity"])
        for pid in rules_by_patient
        if rules_by_patient[pid]["acuity"] != META[pid]["expected_acuity"]
    }
    assert len(mismatches) == 1, f"expected exactly 1 mismatch (P05); got {mismatches}"
    assert set(mismatches) == KNOWN_DISCREPANCY, (
        f"the mismatching patient changed -- now {set(mismatches)} "
        f"(details engine/expected: {mismatches})"
    )


def test_the_only_discrepancy_stays_non_safety_critical(rules_by_patient):
    got = rules_by_patient["P05"]["acuity"]
    expected = META["P05"]["expected_acuity"]
    assert got != expected
    assert got >= 4 and expected >= 4, (
        f"P05 discrepancy moved into urgent territory (engine {got}, expected {expected}) -- "
        "this is no longer a harmless low-acuity disagreement"
    )


def test_rules_layer_never_under_triages_the_18(rules_by_patient):
    under = {
        pid: (rules_by_patient[pid]["acuity"], META[pid]["expected_acuity"])
        for pid in rules_by_patient
        if rules_by_patient[pid]["acuity"] > META[pid]["expected_acuity"]
    }
    # P05 is the sole allowed exception (ESI5 vs ESI4, both non-urgent)
    assert set(under).issubset(KNOWN_DISCREPANCY), f"new under-triage case(s): {under}"


def test_every_result_carries_reasons_and_completeness(rules_by_patient):
    for pid, result in rules_by_patient.items():
        assert result["reasons"], f"{pid}: no reasons emitted"
        assert 1 <= result["acuity"] <= 5, f"{pid}: acuity {result['acuity']} out of range"
        assert 0.0 <= result["data_completeness"] <= 1.0, f"{pid}: bad completeness"


def test_stroke_and_masked_sepsis_cases_are_caught_by_rules(rules_by_patient):
    # the two cases the spec says the ML layer alone missed (P13, P17)
    assert rules_by_patient["P17"]["acuity"] == 1, "rules layer must catch the stroke (P17)"
    assert rules_by_patient["P13"]["acuity"] == 1, "rules layer must catch geriatric hypothermia/sepsis (P13)"
