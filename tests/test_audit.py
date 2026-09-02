"""
The audit log is the HIPAA 45 CFR 164.312(b) surface: who / when / what,
append-only. These tests pin the record shape the UI and demo depend on,
and check that new writes never mutate existing lines.
"""

import datetime
import json

import pytest

from engine import audit


@pytest.fixture
def temp_log(tmp_path, monkeypatch):
    path = tmp_path / "audit_log.jsonl"
    monkeypatch.setattr(audit, "LOG_PATH", str(path))
    return path


def test_read_trail_is_empty_when_no_log_exists(temp_log):
    assert not temp_log.exists()
    assert audit.read_audit_trail() == []
    assert audit.read_audit_trail("P01") == []


def test_write_an_override_and_read_it_back(temp_log):
    returned = audit.record_override(
        patient_id="P99",
        system_acuity=2,
        override_acuity=3,
        clinician_id="RN-TEST",
        reason_code="clinical_judgment",
        free_text_reason="Bedside exam benign; downgrading with documented rationale.",
    )

    trail = audit.read_audit_trail("P99")
    assert len(trail) == 1
    entry = trail[0]
    assert entry == returned  # what we got back is exactly what was persisted

    expected_keys = {
        "event", "timestamp", "patient_id",
        "system_recommended_acuity", "clinician_override_acuity", "direction",
        "clinician_id", "reason_code", "free_text_reason",
    }
    assert set(entry) == expected_keys, f"override entry shape changed: {set(entry) ^ expected_keys}"

    assert entry["event"] == "clinician_override"
    assert entry["patient_id"] == "P99"
    assert entry["system_recommended_acuity"] == 2
    assert entry["clinician_override_acuity"] == 3
    assert entry["direction"] == "less_urgent"          # 3 is a less-urgent ESI than 2
    assert entry["clinician_id"] == "RN-TEST"
    assert entry["reason_code"] == "clinical_judgment"
    assert entry["free_text_reason"].startswith("Bedside exam")
    # timestamp is ISO-8601 and parseable
    datetime.datetime.fromisoformat(entry["timestamp"])


@pytest.mark.parametrize(
    "system, override, direction",
    [(3, 1, "more_urgent"), (2, 4, "less_urgent"), (2, 2, "no_change")],
)
def test_override_direction_is_derived_correctly(temp_log, system, override, direction):
    entry = audit.record_override("PID", system, override, "RN-1", "clinical_judgment")
    assert entry["direction"] == direction


def test_log_is_append_only(temp_log):
    audit.record_override("A1", 2, 3, "RN-1", "clinical_judgment", "first")
    first_line_after_write_1 = temp_log.read_text().splitlines()[0]

    audit.record_real_recommendation(
        "B2",
        {
            "final_acuity": 1, "ml_point_acuity": 2, "prediction_set": [1, 2],
            "set_tier": "ambiguous", "rules_acuity": 1, "rules_floor_fired": True,
            "escalated_for_uncertainty": True, "requires_senior_review": False,
            "target_coverage": 0.9,
        },
    )
    audit.record_override("A1", 3, 2, "RN-2", "additional_history", "third")

    lines = temp_log.read_text().splitlines()
    assert len(lines) == 3, "expected exactly 3 appended lines"
    assert lines[0] == first_line_after_write_1, "an earlier audit line was mutated by a later write"

    # every line is independently valid JSON, in write order
    events = [json.loads(line)["event"] for line in lines]
    assert events == ["clinician_override", "real_recommendation", "clinician_override"]

    a1 = audit.read_audit_trail("A1")
    assert [e["free_text_reason"] for e in a1] == ["first", "third"]
    assert len(audit.read_audit_trail()) == 3


def test_recommendation_entry_shape(temp_log):
    entry = audit.record_real_recommendation(
        "BUS03",
        {
            "final_acuity": 2, "ml_point_acuity": 4, "prediction_set": [3, 4],
            "set_tier": "ambiguous", "rules_acuity": 2, "rules_floor_fired": True,
            "escalated_for_uncertainty": True, "requires_senior_review": False,
            "target_coverage": 0.9,
        },
    )
    assert entry["event"] == "real_recommendation"
    assert set(entry) == {
        "event", "timestamp", "patient_id", "final_acuity", "ml_point_acuity",
        "prediction_set", "set_tier", "rules_acuity", "rules_floor_fired",
        "escalated_for_uncertainty", "requires_senior_review", "target_coverage",
    }
    assert entry["patient_id"] == "BUS03"
    assert entry["escalated_for_uncertainty"] is True
    # the BUS03 shape: the rules floor pulled the ML point prediction more urgent
    assert entry["rules_floor_fired"] is True
    assert entry["final_acuity"] < entry["ml_point_acuity"]
