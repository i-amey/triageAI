"""
Core data structures for PatientTriage.ai.

`AgeBand` is the age-stratification used everywhere (the real loader
rebins raw age through it rather than trusting the dataset's own
age_group). `Vitals` is the small structured vitals holder the
age-stratified threshold classifiers in engine/thresholds.py operate on.

The real scoring path works directly on the provided CSV schema (flat
dict / DataFrame row) -- see engine/real_ml_pipeline.py and
engine/real_rules_engine.py -- so there is no per-patient record class
here beyond `Vitals`.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class AgeBand(str, Enum):
    PEDIATRIC = "pediatric"     # 0-12
    ADOLESCENT = "adolescent"   # 13-17
    ADULT = "adult"             # 18-64
    GERIATRIC = "geriatric"     # 65+

    @staticmethod
    def from_age(age_years: float) -> "AgeBand":
        if age_years < 13:
            return AgeBand.PEDIATRIC
        if age_years < 18:
            return AgeBand.ADOLESCENT
        if age_years < 65:
            return AgeBand.ADULT
        return AgeBand.GERIATRIC


@dataclass
class Vitals:
    heart_rate: Optional[float] = None          # bpm
    resp_rate: Optional[float] = None            # breaths/min
    systolic_bp: Optional[float] = None          # mmHg
    diastolic_bp: Optional[float] = None         # mmHg
    spo2: Optional[float] = None                 # %
    temp_c: Optional[float] = None                # Celsius
    consciousness: str = "alert"                  # alert/voice/pain/unresponsive (AVPU)
    pain_score: Optional[int] = None               # 0-10 self-reported

    def completeness(self) -> float:
        """Fraction of core vitals actually recorded (0-1). Used as a data-quality signal."""
        core = [self.heart_rate, self.resp_rate, self.systolic_bp, self.spo2, self.temp_c]
        recorded = sum(1 for v in core if v is not None)
        return recorded / len(core)
