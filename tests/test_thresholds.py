"""
Age-stratification is the safety property the case brief calls out by name:
"a single adult-calibrated scoring model across all age groups introduces
silent safety risk." These tests turn Section 4's printed sanity check into
hard assertions -- identical vitals must classify differently by age band.
"""

from data.schema import Vitals, AgeBand
from engine.thresholds import (
    VitalStatus,
    classify_all_vitals,
    classify_consciousness,
    classify_heart_rate,
    classify_temp,
)

# One borderline vitals set, scored at four ages spanning every band.
BORDERLINE = Vitals(heart_rate=115, resp_rate=22, systolic_bp=110, spo2=95, temp_c=38.5, consciousness="alert")
AGES = [2, 15, 40, 78]


def test_identical_vitals_classify_differently_across_age_bands():
    per_age = {age: classify_all_vitals(BORDERLINE, age)["per_vital"] for age in AGES}
    distinct = {tuple(sorted((k, int(v)) for k, v in statuses.items())) for statuses in per_age.values()}
    assert len(distinct) > 1, (
        "identical vitals produced identical classifications at every age -- "
        "age stratification is not being applied"
    )


def test_heart_rate_115_normal_for_toddler_but_abnormal_for_adult():
    peds = classify_heart_rate(115, 2, AgeBand.PEDIATRIC)
    adult = classify_heart_rate(115, 40, AgeBand.ADULT)
    assert peds == VitalStatus.NORMAL, f"HR 115 in a 2yo should be NORMAL, got {peds.name}"
    assert adult == VitalStatus.ABNORMAL, f"HR 115 in a 40yo should be ABNORMAL, got {adult.name}"
    assert adult > peds


def test_low_grade_temp_is_critical_for_geriatric_only():
    adult = classify_temp(38.5, 40, AgeBand.ADULT)
    geri = classify_temp(38.5, 78, AgeBand.GERIATRIC)
    assert adult == VitalStatus.ABNORMAL, f"temp 38.5 in a 40yo should be ABNORMAL, got {adult.name}"
    assert geri == VitalStatus.CRITICAL, f"temp 38.5 in a 78yo should be CRITICAL, got {geri.name}"


def test_hypothermia_is_a_geriatric_red_flag_but_normal_range_for_adult():
    # mirrors P13: 84yo found "confused and cold", temp 35.2, no fever at all
    adult = classify_temp(35.2, 40, AgeBand.ADULT)
    geri = classify_temp(35.2, 84, AgeBand.GERIATRIC)
    assert adult == VitalStatus.NORMAL, f"temp 35.2 in a 40yo is within the adult band, got {adult.name}"
    assert geri == VitalStatus.CRITICAL, f"temp 35.2 in an 84yo should be CRITICAL, got {geri.name}"


def test_responds_only_to_voice_is_weighted_harder_in_children():
    child = classify_consciousness("voice", AgeBand.PEDIATRIC)
    adult = classify_consciousness("voice", AgeBand.ADULT)
    assert child == VitalStatus.CRITICAL
    assert adult == VitalStatus.ABNORMAL
    assert child > adult


def test_missing_vital_reports_missing_not_normal():
    statuses = classify_all_vitals(
        Vitals(heart_rate=None, resp_rate=None, systolic_bp=None, spo2=None, temp_c=None),
        40,
    )
    assert statuses["per_vital"]["heart_rate"] == VitalStatus.MISSING
    assert statuses["missing_count"] == 5
