"""
Core data structures for PatientTriage.ai.

A PatientRecord captures everything available at intake. Most fields are
Optional because real intake data is incomplete -- a first-time patient
may have almost nothing beyond observed vitals and chief complaint.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import datetime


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


@dataclass
class PatientRecord:
    patient_id: str
    age_years: float
    sex: str
    chief_complaint: str
    vitals: Vitals
    arrival_time: datetime.datetime
    has_prior_history: bool = False               # returning patient with EHR record on file
    known_conditions: list = field(default_factory=list)   # e.g. ["diabetes", "COPD"]
    self_reported_pain: Optional[int] = None       # patient's own 0-10 rating, may under-report
    observed_distress: Optional[str] = None        # nurse's free-text observation, e.g. "diaphoretic, guarding abdomen"
    red_flag_notes: Optional[str] = None            # anything the nurse explicitly flags

    @property
    def age_band(self) -> AgeBand:
        return AgeBand.from_age(self.age_years)

    @property
    def is_zero_history(self) -> bool:
        return not self.has_prior_history and not self.known_conditions
