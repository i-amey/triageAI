"""
Append-only audit trail. Every automated recommendation and every clinician
override gets logged with who/when/what -- the minimum a US/HIPAA audit-
control implementation needs (45 CFR 164.312(b): mechanisms to record and
examine activity in systems touching ePHI; 45 CFR 164.316(b)(2)(i): 6-year
retention). This prototype writes JSON-lines to disk instead of a real
retained data store, but the record shape is what would carry over.
"""

import json
import datetime
import os

LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audit_log.jsonl")


def _now_iso():
    return datetime.datetime.now().isoformat()


def _append(entry: dict):
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def record_recommendation(hybrid_result: dict) -> dict:
    """Log a Part 1 (synthetic-path) hybrid_score() recommendation."""
    entry = {
        "event": "recommendation",
        "timestamp": _now_iso(),
        "patient_id": hybrid_result["patient_id"],
        "final_acuity": hybrid_result["final_acuity"],
        "confidence": hybrid_result["confidence"],
        "rules_acuity": hybrid_result["rules_acuity"],
        "ml_acuity": hybrid_result["ml_acuity"],
        "escalated_for_uncertainty": hybrid_result["escalated_for_uncertainty"],
        "requires_senior_review": hybrid_result["requires_senior_review"],
    }
    _append(entry)
    return entry


def record_real_recommendation(patient_id: str, result: dict):
    """Log a real-data score (engine.real_scorer.score_real_patient output).
    The real path replaces the single confidence float with a conformal
    prediction set + tier, so the record shape differs from
    record_recommendation() -- the log is append-only JSON-lines, so both
    shapes coexist and each line is self-describing via its `event` field."""
    entry = {
        "event": "real_recommendation",
        "timestamp": _now_iso(),
        "patient_id": patient_id,
        "final_acuity": result["final_acuity"],
        "ml_point_acuity": result["ml_point_acuity"],
        "prediction_set": result["prediction_set"],
        "set_tier": result["set_tier"],
        "rules_acuity": result["rules_acuity"],
        "rules_floor_fired": result["rules_floor_fired"],
        "escalated_for_uncertainty": result["escalated_for_uncertainty"],
        "requires_senior_review": result["requires_senior_review"],
        "target_coverage": result["target_coverage"],
    }
    _append(entry)
    return entry


def record_override(patient_id: str, system_acuity: int, override_acuity: int,
                     clinician_id: str, reason_code: str, free_text_reason: str = "") -> dict:
    """Log a clinician override of the system recommendation, with the
    override direction derived (more_urgent / less_urgent / no_change)."""
    entry = {
        "event": "clinician_override",
        "timestamp": _now_iso(),
        "patient_id": patient_id,
        "system_recommended_acuity": system_acuity,
        "clinician_override_acuity": override_acuity,
        "direction": "more_urgent" if override_acuity < system_acuity else
                     ("less_urgent" if override_acuity > system_acuity else "no_change"),
        "clinician_id": clinician_id,
        "reason_code": reason_code,   # e.g. "clinical_judgment", "additional_history", "system_error"
        "free_text_reason": free_text_reason,
    }
    _append(entry)
    return entry


def record_reassessment_trigger(patient_id: str, trigger_type: str, detail: str,
                                 old_acuity: int, new_acuity: int) -> dict:
    """Log an automatic re-assessment (wait_time_exceeded | vitals_worsened)."""
    entry = {
        "event": "reassessment_trigger",
        "timestamp": _now_iso(),
        "patient_id": patient_id,
        "trigger_type": trigger_type,  # "wait_time_exceeded" | "vitals_worsened"
        "detail": detail,
        "old_acuity": old_acuity,
        "new_acuity": new_acuity,
    }
    _append(entry)
    return entry


def read_audit_trail(patient_id: str = None) -> list:
    """All log entries, or just one patient's when patient_id is given."""
    if not os.path.exists(LOG_PATH):
        return []
    entries = []
    with open(LOG_PATH) as f:
        for line in f:
            e = json.loads(line)
            if patient_id is None or e.get("patient_id") == patient_id:
                entries.append(e)
    return entries


def reset_log():
    """Delete the demo log file (demo/test setup only -- a real deployment
    never deletes audit records; see the 6-year-retention note above)."""
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)
