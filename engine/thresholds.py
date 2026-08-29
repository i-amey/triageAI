"""
Age-stratified vital sign classification.

This is the module the case brief calls out directly: "a single adult-calibrated
scoring model across all age groups introduces silent safety risk." Ranges below
are simplified/illustrative (prototype-appropriate per the brief), but the
age-branching logic mirrors real practice -- PALS-style pediatric HR/RR bands,
adult NEWS2-style bands, and geriatric adjustments (blunted fever/tachycardia
response, RR as an underused but highly sensitive elderly-sepsis signal).
"""

from enum import IntEnum
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.schema import Vitals, AgeBand


class VitalStatus(IntEnum):
    MISSING = -1
    NORMAL = 0
    ABNORMAL = 1
    CRITICAL = 2


def _pediatric_hr_range(age_years: float):
    if age_years < 1:
        return (100, 160)
    if age_years < 3:
        return (90, 150)
    if age_years < 6:
        return (80, 140)
    return (70, 120)  # 6-12


def _pediatric_rr_range(age_years: float):
    if age_years < 1:
        return (30, 53)
    if age_years < 3:
        return (22, 37)
    if age_years < 6:
        return (20, 28)
    return (18, 25)  # 6-12


def _pediatric_sbp_floor(age_years: float) -> float:
    # Simplified hypotension floor: 70 + (2 x age in years), floor at ~70
    return max(70.0, 70.0 + 2.0 * age_years) if age_years >= 1 else 70.0


def classify_heart_rate(hr, age_years: float, age_band: AgeBand) -> VitalStatus:
    if hr is None:
        return VitalStatus.MISSING
    if age_band == AgeBand.PEDIATRIC:
        low, high = _pediatric_hr_range(age_years)
    elif age_band == AgeBand.ADOLESCENT:
        low, high = (60, 110)
    else:  # adult, geriatric
        low, high = (60, 100)

    if low <= hr <= high:
        return VitalStatus.NORMAL
    # critical bands
    if age_band == AgeBand.GERIATRIC:
        # blunted tachycardic response -- even moderate elevation is more concerning
        if hr > high + 20 or hr < 45:
            return VitalStatus.CRITICAL
    else:
        if hr > high + 30 or hr < low - 15:
            return VitalStatus.CRITICAL
    return VitalStatus.ABNORMAL


def classify_resp_rate(rr, age_years: float, age_band: AgeBand) -> VitalStatus:
    if rr is None:
        return VitalStatus.MISSING
    if age_band == AgeBand.PEDIATRIC:
        low, high = _pediatric_rr_range(age_years)
    elif age_band == AgeBand.ADOLESCENT:
        low, high = (12, 20)
    else:
        low, high = (12, 20)

    if low <= rr <= high:
        return VitalStatus.NORMAL
    if age_band == AgeBand.GERIATRIC and rr > high:
        # RR elevation is one of the most sensitive, most under-recorded signals
        # of deterioration/sepsis in older adults -- treat conservatively
        if rr >= high + 6:
            return VitalStatus.CRITICAL
        return VitalStatus.ABNORMAL
    if rr > high + 10 or rr < max(low - 6, 5):
        return VitalStatus.CRITICAL
    return VitalStatus.ABNORMAL


def classify_spo2(spo2, age_years: float, age_band: AgeBand, has_copd: bool = False) -> VitalStatus:
    if spo2 is None:
        return VitalStatus.MISSING
    floor = 88 if has_copd else 92  # allow lower baseline for known COPD patients
    if spo2 >= floor:
        return VitalStatus.NORMAL
    if spo2 < floor - 4:
        return VitalStatus.CRITICAL
    return VitalStatus.ABNORMAL


def classify_sbp(sbp, age_years: float, age_band: AgeBand) -> VitalStatus:
    if sbp is None:
        return VitalStatus.MISSING
    if age_band == AgeBand.PEDIATRIC:
        floor = _pediatric_sbp_floor(age_years)
        if sbp < floor:
            return VitalStatus.CRITICAL if sbp < floor - 10 else VitalStatus.ABNORMAL
        if sbp > 140:
            return VitalStatus.ABNORMAL
        return VitalStatus.NORMAL
    # adult / adolescent / geriatric
    if sbp < 90:
        return VitalStatus.CRITICAL
    if sbp < 100 or sbp > 180:
        return VitalStatus.ABNORMAL
    return VitalStatus.NORMAL


def classify_temp(temp_c, age_years: float, age_band: AgeBand) -> VitalStatus:
    if temp_c is None:
        return VitalStatus.MISSING
    if age_band == AgeBand.PEDIATRIC and age_years < 0.25:
        # any fever in a neonate/very young infant is a red flag regardless of magnitude
        if temp_c >= 38.0:
            return VitalStatus.CRITICAL
    if age_band == AgeBand.GERIATRIC:
        # blunted febrile response: lower fever threshold AND hypothermia is itself a red flag
        if temp_c <= 35.5:
            return VitalStatus.CRITICAL
        if temp_c >= 38.3:
            return VitalStatus.CRITICAL
        if temp_c >= 37.8:
            return VitalStatus.ABNORMAL
        return VitalStatus.NORMAL
    if temp_c >= 39.5 or temp_c <= 35.0:
        return VitalStatus.CRITICAL
    if temp_c >= 38.0:
        return VitalStatus.ABNORMAL
    return VitalStatus.NORMAL


def classify_consciousness(level: str, age_band: AgeBand = None) -> VitalStatus:
    level = (level or "alert").lower()
    if level == "alert":
        return VitalStatus.NORMAL
    if level == "voice":
        # a pediatric patient who only responds to voice (not spontaneously alert)
        # is a stronger red flag than the same finding in an adult -- infants and
        # young children don't "look sick" the same way, so reduced responsiveness
        # is weighted more heavily
        if age_band == AgeBand.PEDIATRIC:
            return VitalStatus.CRITICAL
        return VitalStatus.ABNORMAL
    return VitalStatus.CRITICAL  # pain / unresponsive


def classify_all_vitals(vitals: Vitals, age_years: float, has_copd: bool = False) -> dict:
    """Returns per-vital VitalStatus plus summary counts."""
    band = AgeBand.from_age(age_years)
    statuses = {
        "heart_rate": classify_heart_rate(vitals.heart_rate, age_years, band),
        "resp_rate": classify_resp_rate(vitals.resp_rate, age_years, band),
        "spo2": classify_spo2(vitals.spo2, age_years, band, has_copd),
        "sbp": classify_sbp(vitals.systolic_bp, age_years, band),
        "temp": classify_temp(vitals.temp_c, age_years, band),
        "consciousness": classify_consciousness(vitals.consciousness, band),
    }
    critical_count = sum(1 for s in statuses.values() if s == VitalStatus.CRITICAL)
    abnormal_count = sum(1 for s in statuses.values() if s == VitalStatus.ABNORMAL)
    missing_count = sum(1 for s in statuses.values() if s == VitalStatus.MISSING)
    return {
        "age_band": band.value,
        "per_vital": statuses,
        "critical_count": critical_count,
        "abnormal_count": abnormal_count,
        "missing_count": missing_count,
    }


if __name__ == "__main__":
    # quick sanity check across age bands with an identical borderline HR/temp
    from data.schema import Vitals
    test_vitals = Vitals(heart_rate=115, resp_rate=22, systolic_bp=110, spo2=95, temp_c=38.5, consciousness="alert")
    for age in [2, 15, 40, 78]:
        result = classify_all_vitals(test_vitals, age)
        print(age, result["age_band"], {k: v.name for k, v in result["per_vital"].items()})
