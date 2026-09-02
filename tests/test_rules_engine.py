"""
The shared red-flag text patterns and their matcher. These are what the
real-schema safety net (engine/real_rules_engine.py) imports for the cues
ConText does not cover: head-strike mechanism -- the BUS03 floor -- and
moderate-concern mechanism/behavioral phrasings.

The end-to-end behaviour of the floor is covered in test_real_rules_engine.py;
these tests pin the matcher itself so a pattern edit can't silently stop
firing (or start firing on everything).
"""

import pytest

from engine.rules_engine import (
    HEAD_STRIKE_PATTERNS,
    MODERATE_CONCERN_PATTERNS,
    _text_matches,
)


@pytest.mark.parametrize("note", [
    "minor head bump, no LOC",
    "fell and hit head on pavement",
    "struck the head, small scalp lac",
    "brief loss of consciousness at scene",
    "hit her head on the dashboard",
])
def test_head_strike_phrasings_match(note):
    assert _text_matches(HEAD_STRIKE_PATTERNS, note), f"{note!r} should read as a head strike"


@pytest.mark.parametrize("note", [
    "sore throat for two days",
    "medication refill, feels well",
    "ankle pain after twisting it stepping off a kerb",
])
def test_unrelated_notes_are_not_head_strikes(note):
    assert not _text_matches(HEAD_STRIKE_PATTERNS, note), f"{note!r} should not read as a head strike"


@pytest.mark.parametrize("note", [
    "guarding the right lower quadrant",
    "agitated, pacing the waiting room",
    "seatbelt bruising across the chest",
    "obvious deformity of the forearm",
    "unable to bear weight on the left leg",
    "self-harm ideation disclosed at triage",
])
def test_moderate_concern_phrasings_match(note):
    assert _text_matches(MODERATE_CONCERN_PATTERNS, note), f"{note!r} should read as moderate concern"


def test_matcher_searches_every_text_field_it_is_given():
    # real_rules_engine passes the note plus the raw chief complaint
    assert _text_matches(HEAD_STRIKE_PATTERNS, "vitals stable", "fell and hit head")
    assert _text_matches(HEAD_STRIKE_PATTERNS, None, "", "scalp laceration")


def test_matcher_is_case_insensitive_and_tolerates_missing_text():
    assert _text_matches(HEAD_STRIKE_PATTERNS, "HIT HEAD ON KERB")
    assert not _text_matches(HEAD_STRIKE_PATTERNS)
    assert not _text_matches(HEAD_STRIKE_PATTERNS, None, "")


def test_loc_pattern_is_word_bounded_and_does_not_match_local():
    # \bloc\b must not fire on "local anaesthetic" / "localised"
    assert not _text_matches(HEAD_STRIKE_PATTERNS, "localised tenderness, local anaesthetic given")
    assert _text_matches(HEAD_STRIKE_PATTERNS, "witnessed LOC at scene")
