"""
Generates a large synthetic training corpus for the ML risk layer.

This is NOT the 18-patient evaluation set (data/synthetic_patients.py) --
that set stays held out for testing. This corpus exists because no
credentialed MIMIC-IV-ED access is available in this environment; it is
built to be *structurally* similar (age-banded vitals, severity-linked
deviation, missingness, label noise) so the ML layer has something
non-trivial to learn, not to claim clinical validity. A real deployment
would retrain this layer on the target hospital's own historical triage
data before go-live (see roadmap: Phase 1 shadow-mode validation).

Label noise rate (12%) is set in the ballpark of published ESI inter-rater
reliability (kappa 0.7-0.95) and the ~60% baseline nurse-vs-gold-standard
accuracy reported in the KATE validation study (Ivanov et al. 2020) --
i.e. even the "ground truth" acuity label a real system trains on is
itself imperfect, which is part of why the hybrid design never lets the
ML layer downgrade a rules-engine escalation.
"""

import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.legacy_synthetic.features import FEATURE_NAMES

AGE_BAND_MIX = [
    ("pediatric", 0.15, (0.1, 12.9)),
    ("adolescent", 0.08, (13, 17.9)),
    ("adult", 0.50, (18, 64.9)),
    ("geriatric", 0.27, (65, 95)),
]

BASELINES = {
    # band: (hr, rr, spo2, sbp, temp)
    "pediatric": (110, 24, 98, 100, 37.0),
    "adolescent": (78, 16, 98, 118, 37.0),
    "adult": (76, 15, 98, 120, 37.0),
    "geriatric": (74, 16, 97, 128, 36.6),
}


def _sample_age_band(rng):
    r = rng.random()
    cum = 0.0
    for name, p, rng_range in AGE_BAND_MIX:
        cum += p
        if r <= cum:
            return name, rng.uniform(*rng_range)
    return AGE_BAND_MIX[-1][0], rng.uniform(*AGE_BAND_MIX[-1][2])


def generate_training_data(n=3000, seed=42, label_noise_rate=0.12):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, len(FEATURE_NAMES)))
    y = np.zeros(n, dtype=int)

    for i in range(n):
        band, age = _sample_age_band(rng)
        base_hr, base_rr, base_spo2, base_sbp, base_temp = BASELINES[band]

        # latent severity: skewed toward low (most ED visits are non-critical)
        severity = rng.beta(1.5, 4.0) * 5.0  # 0 (well) - 5 (critical)

        hr = base_hr + severity * 14 + rng.normal(0, 6)
        rr = base_rr + severity * 2.6 + rng.normal(0, 1.8)
        spo2 = np.clip(base_spo2 - severity * 1.6 + rng.normal(0, 1.2), 78, 100)
        # pain/anxiety can transiently raise BP even at low severity; true shock lowers it sharply at high severity
        sbp = base_sbp + rng.normal(0, 8) + (severity * 4 if severity < 2.5 else -(severity - 2.5) * 22)
        temp = base_temp + max(0, severity - 1.0) * 0.55 + rng.normal(0, 0.35)
        consciousness_impaired = 1 if rng.random() < (1 / (1 + np.exp(-(severity - 3.6)))) else 0
        pain = np.clip(severity * 1.8 + rng.normal(0, 1.3), 0, 10)

        has_prior_history = 1 if rng.random() < 0.5 else 0
        n_conditions = rng.poisson(0.3 if band != "geriatric" else 1.4)

        # returning patients w/ history tend to have more complete intake data
        miss_p = 0.05 if has_prior_history else 0.20
        hr_missing = 1 if rng.random() < miss_p else 0
        rr_missing = 1 if rng.random() < miss_p else 0
        spo2_missing = 1 if rng.random() < miss_p else 0
        sbp_missing = 1 if rng.random() < miss_p else 0
        temp_missing = 1 if rng.random() < miss_p else 0
        n_missing = hr_missing + rr_missing + spo2_missing + sbp_missing + temp_missing
        completeness = 1 - (n_missing / 5.0)

        # self-report vs. distress mismatch: more common in geriatric (under-reporting is
        # well documented) and independent of severity, to avoid leaking the label
        mismatch = 1 if (band == "geriatric" and rng.random() < 0.18) or rng.random() < 0.06 else 0

        # --- ground-truth acuity from severity, with age-adjusted escalation and label noise ---
        # base severity -> acuity bins (1 = most urgent)
        if severity >= 4.0 or consciousness_impaired and severity >= 3.0:
            true_acuity = 1
        elif severity >= 3.0:
            true_acuity = 2
        elif severity >= 1.8:
            true_acuity = 3
        elif severity >= 0.8:
            true_acuity = 4
        else:
            true_acuity = 5

        # age-adjusted safety margin: pediatric/geriatric patients at a given
        # severity are escalated one level tighter, mirroring the rules engine
        if band in ("pediatric", "geriatric") and true_acuity > 1:
            if severity >= 2.4:
                true_acuity -= 1

        # label noise: simulate imperfect human-assigned training labels
        if rng.random() < label_noise_rate:
            true_acuity = int(np.clip(true_acuity + rng.choice([-1, 1]), 1, 5))

        feat_map = {
            "age_years": age,
            "is_pediatric": 1 if band == "pediatric" else 0,
            "is_adolescent": 1 if band == "adolescent" else 0,
            "is_geriatric": 1 if band == "geriatric" else 0,
            "heart_rate": hr if not hr_missing else 85.0,
            "hr_missing": hr_missing,
            "resp_rate": rr if not rr_missing else 18.0,
            "rr_missing": rr_missing,
            "spo2": spo2 if not spo2_missing else 97.0,
            "spo2_missing": spo2_missing,
            "sbp": sbp if not sbp_missing else 118.0,
            "sbp_missing": sbp_missing,
            "temp_c": temp if not temp_missing else 37.0,
            "temp_missing": temp_missing,
            "consciousness_impaired": consciousness_impaired,
            "pain_score": pain,
            "vitals_completeness": completeness,
            "has_prior_history": has_prior_history,
            "n_known_conditions": n_conditions,
            "self_report_distress_mismatch": mismatch,
        }
        X[i] = [feat_map[name] for name in FEATURE_NAMES]
        y[i] = true_acuity

    return X, y


if __name__ == "__main__":
    X, y = generate_training_data(n=3000)
    import collections
    print("class distribution:", dict(sorted(collections.Counter(y).items())))
    print("feature matrix shape:", X.shape)
