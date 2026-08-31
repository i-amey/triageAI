"""
Core safety invariants of the hybrid design. The most important one, called
out explicitly in the build spec (Section 6c / Section 7):

    the ML layer, on its own, can never make the final recommendation LESS
    urgent than the rules safety net would have been.

Escalation is one-directional -- either layer can pull the score toward more
urgent, neither can talk the other down; low confidence only ever escalates
further. These tests check that structurally (adversarial monkeypatch of the
ML layer), not just on the happy-path validation data.
"""

import math

import pytest

from data.synthetic_patients import load_patients
from engine.rules_engine import rules_based_acuity
from data.legacy_synthetic import hybrid_scorer
from data.legacy_synthetic.hybrid_scorer import (
    hybrid_score,
    VERY_LOW_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
)

RECORDS, META = load_patients()
KNOWN_UNDER_TRIAGE = {"P05"}  # ESI5 vs expected ESI4, both non-urgent


@pytest.fixture(scope="module")
def scored():
    return {p.patient_id: hybrid_score(p) for p in RECORDS}


# ---------------------------------------------------------------------------
# 1. never returns a score without a confidence value
# ---------------------------------------------------------------------------
def test_every_patient_gets_a_usable_confidence(scored):
    for pid, r in scored.items():
        assert "confidence" in r, f"{pid}: no confidence key in result"
        conf = r["confidence"]
        assert conf is not None, f"{pid}: confidence is None"
        assert isinstance(conf, float) and not math.isnan(conf), f"{pid}: confidence not a real number ({conf!r})"
        assert 0.0 <= conf <= 1.0, f"{pid}: confidence {conf} outside [0, 1]"


# ---------------------------------------------------------------------------
# 2. THE core invariant: ML alone can never be less urgent than the final /
#    than the rules layer. Checked on the data AND adversarially.
# ---------------------------------------------------------------------------
def test_final_is_never_less_urgent_than_rules_layer_on_the_18(scored):
    offenders = {
        pid: (r["final_acuity"], r["rules_acuity"])
        for pid, r in scored.items()
        if r["final_acuity"] > r["rules_acuity"]
    }
    assert not offenders, f"ML/hybrid pulled the score LESS urgent than rules alone for: {offenders}"


def test_final_never_exceeds_min_of_the_two_layers_on_the_18(scored):
    for pid, r in scored.items():
        assert r["final_acuity"] <= min(r["rules_acuity"], r["ml_acuity"]), (
            f"{pid}: final {r['final_acuity']} is less urgent than min(rules {r['rules_acuity']}, "
            f"ml {r['ml_acuity']}) -- combiner or escalation is not one-directional"
        )


def _fake_ml(acuity: int, confidence: float = 0.95):
    probs = {c: 0.0 for c in range(1, 6)}
    probs[acuity] = confidence
    return lambda patient: {"predicted_acuity": acuity, "probabilities": probs, "confidence": confidence}


def test_ml_cannot_talk_the_score_down_even_when_maximally_wrong(monkeypatch):
    """Force the ML layer to insist every patient is ESI 5 (non-urgent) with high
    confidence. The final acuity must still never exceed what the rules layer said."""
    monkeypatch.setattr(hybrid_scorer, "ml_score", _fake_ml(5, 0.95))
    for p in RECORDS:
        rules_only = rules_based_acuity(p)["acuity"]
        r = hybrid_score(p)
        assert r["ml_acuity"] == 5  # sanity: the patch is in effect
        assert r["final_acuity"] <= rules_only, (
            f"{p.patient_id}: ML said ESI 5 and the hybrid drifted to {r['final_acuity']} "
            f"> rules-only {rules_only}"
        )


def test_ml_can_still_escalate_toward_more_urgent(monkeypatch):
    """The invariant is one-directional, not 'ignore ML'. When ML says ESI 1 for a
    patient the rules layer scored 3+, the hybrid must follow ML down to ESI 1."""
    monkeypatch.setattr(hybrid_scorer, "ml_score", _fake_ml(1, 0.95))
    non_urgent_by_rules = [p for p in RECORDS if rules_based_acuity(p)["acuity"] >= 3]
    assert non_urgent_by_rules, "expected some patients the rules layer scores >= 3"
    for p in non_urgent_by_rules:
        assert hybrid_score(p)["final_acuity"] == 1, (
            f"{p.patient_id}: ML said ESI 1 but hybrid stayed at "
            f"{hybrid_score(p)['final_acuity']}"
        )


# ---------------------------------------------------------------------------
# 3. never under-triaged relative to clinical expectation (17/18)
# ---------------------------------------------------------------------------
def test_hybrid_never_under_triages_except_the_known_low_acuity_case(scored):
    under = {
        pid: (r["final_acuity"], META[pid]["expected_acuity"])
        for pid, r in scored.items()
        if r["final_acuity"] > META[pid]["expected_acuity"]
    }
    assert set(under).issubset(KNOWN_UNDER_TRIAGE), f"new under-triage case(s): {under}"
    assert len(scored) - len(under) == 17, f"never-under-triage count dropped below 17/18: under={under}"
    # and the sole exception stays non-urgent on both sides
    got, exp = scored["P05"]["final_acuity"], META["P05"]["expected_acuity"]
    assert got >= 4 and exp >= 4


# ---------------------------------------------------------------------------
# 4. escalation direction + low-confidence semantics
# ---------------------------------------------------------------------------
def test_escalation_only_ever_makes_the_number_smaller(scored):
    for pid, r in scored.items():
        base = min(r["rules_acuity"], r["ml_acuity"])
        assert 1 <= r["final_acuity"] <= base, f"{pid}: final {r['final_acuity']} not in [1, {base}]"
        if r["escalated_for_uncertainty"]:
            assert r["final_acuity"] < base or base == 1, (
                f"{pid}: flagged escalated but final {r['final_acuity']} == base {base}"
            )


def test_senior_review_flag_implies_very_low_confidence(scored):
    for pid, r in scored.items():
        if r["requires_senior_review"]:
            assert r["confidence"] < VERY_LOW_CONFIDENCE_THRESHOLD, (
                f"{pid}: requires_senior_review set but confidence {r['confidence']} "
                f">= {VERY_LOW_CONFIDENCE_THRESHOLD}"
            )


def test_low_confidence_patients_are_escalated(scored):
    for pid, r in scored.items():
        if r["confidence"] < LOW_CONFIDENCE_THRESHOLD and min(r["rules_acuity"], r["ml_acuity"]) > 1:
            assert r["escalated_for_uncertainty"], (
                f"{pid}: confidence {r['confidence']} < {LOW_CONFIDENCE_THRESHOLD} but not escalated"
            )


# ---------------------------------------------------------------------------
# 5. regression guard: the two cases ML alone missed are caught by the hybrid
# ---------------------------------------------------------------------------
def test_hybrid_catches_the_cases_ml_alone_missed(scored):
    assert scored["P17"]["final_acuity"] == 1, "hybrid must land the stroke (P17) at ESI 1"
    assert scored["P13"]["final_acuity"] == 1, "hybrid must land geriatric hypothermia (P13) at ESI 1"
