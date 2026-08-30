"""
STEP 2 -- an EMPTY conformal prediction set is the maximum-uncertainty case
and must route to the same tier as very-low-confidence in the original
hybrid_scorer.py design: escalate one ESI level AND require senior review.
It must never fall through with no recommendation.
"""

import pytest

from engine.conformal import (
    classify_prediction_set,
    resolve_acuity,
    SET_CONFIDENT,
    SET_AMBIGUOUS,
    SET_NO_CONFIDENT_CLASS,
)


def test_set_tier_classification():
    assert classify_prediction_set([3]) == SET_CONFIDENT
    assert classify_prediction_set([3, 4]) == SET_AMBIGUOUS
    assert classify_prediction_set([2, 3, 4]) == SET_AMBIGUOUS
    assert classify_prediction_set([]) == SET_NO_CONFIDENT_CLASS


def test_singleton_set_is_trusted_as_is():
    r = resolve_acuity(3, [3])
    assert r["final_acuity"] == 3
    assert r["set_tier"] == SET_CONFIDENT
    assert r["escalated_for_uncertainty"] is False
    assert r["requires_senior_review"] is False


def test_ambiguous_set_escalates_one_level_no_senior_review():
    r = resolve_acuity(3, [3, 4])
    assert r["final_acuity"] == 2
    assert r["set_tier"] == SET_AMBIGUOUS
    assert r["escalated_for_uncertainty"] is True
    assert r["requires_senior_review"] is False


def test_empty_set_escalates_AND_requires_senior_review():
    r = resolve_acuity(3, [])
    assert r["set_tier"] == SET_NO_CONFIDENT_CLASS
    assert r["final_acuity"] == 2, "empty set must escalate one level"
    assert r["escalated_for_uncertainty"] is True
    assert r["requires_senior_review"] is True, "empty set is the mandatory-senior-review tier"


def test_empty_set_never_returns_without_a_recommendation():
    # even with a maximally non-urgent point prediction, an empty set still
    # yields a concrete final_acuity and the senior-review flag
    r = resolve_acuity(5, [])
    assert isinstance(r["final_acuity"], int) and 1 <= r["final_acuity"] <= 5
    assert r["final_acuity"] == 4
    assert r["requires_senior_review"] is True


def test_deterministic_safety_floor_still_wins_under_an_empty_set():
    # GCS<=8 -> floor 1; an empty set can't make it less urgent than the floor
    r = resolve_acuity(2, [], safety_floor=1)
    assert r["base_acuity"] == 1
    assert r["final_acuity"] == 1  # already ESI 1, escalation floored
    assert r["safety_floor_applied"] is True
    assert r["requires_senior_review"] is True


def test_escalation_is_one_directional_and_floored_at_1():
    for ml_pt in range(1, 6):
        for sset in ([], [ml_pt], [ml_pt, min(5, ml_pt + 1)], [1, 2, 3, 4, 5]):
            r = resolve_acuity(ml_pt, sset)
            assert 1 <= r["final_acuity"] <= r["base_acuity"], (
                f"ml={ml_pt} set={sset}: final {r['final_acuity']} not in [1, base {r['base_acuity']}]"
            )


def test_senior_review_flag_set_even_when_already_esi_1():
    # mirrors Part 1's P17: requires_senior_review is independent of whether
    # the acuity could still be escalated
    r = resolve_acuity(1, [])
    assert r["final_acuity"] == 1
    assert r["escalated_for_uncertainty"] is False  # already at the floor
    assert r["requires_senior_review"] is True
