"""
Loads the real provided dataset (train.csv + patient_history.csv +
chief_complaints.csv), joins on patient_id, and produces a clean feature
frame. Deliberately does NOT trust their pre-computed age_group (its
"pediatric" bucket is 1-15, no adolescent split -- see the earlier data
review) -- age band is rebinned from the raw age column using our own
AgeBand logic.

Only rows present in train.csv (the ones with a triage_acuity label) are
used for supervised training -- patient_history.csv and chief_complaints.csv
carry ~20,000 extra patient_ids with no encounter/label, which stay
unused here (they'd be a reasonable source for unsupervised/population
statistics later, not for this pipeline).
"""

import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.schema import AgeBand

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

HX_COLUMNS = [
    "hx_hypertension", "hx_diabetes_type2", "hx_diabetes_type1", "hx_asthma", "hx_copd",
    "hx_heart_failure", "hx_atrial_fibrillation", "hx_ckd", "hx_liver_disease", "hx_malignancy",
    "hx_obesity", "hx_depression", "hx_anxiety", "hx_dementia", "hx_epilepsy",
    "hx_hypothyroidism", "hx_hyperthyroidism", "hx_hiv", "hx_coagulopathy", "hx_immunosuppressed",
    "hx_pregnant", "hx_substance_use_disorder", "hx_coronary_artery_disease", "hx_stroke_prior",
    "hx_peripheral_vascular_disease",
]

# leakage-risk columns per the earlier data review -- never enter the model
LEAKAGE_COLUMNS = ["disposition", "ed_los_hours"]
EXCLUDE_ALWAYS = ["patient_id", "site_id", "triage_nurse_id"] + LEAKAGE_COLUMNS


def load_joined(n_rows=None) -> pd.DataFrame:
    """Join train.csv + patient_history.csv + chief_complaints.csv on
    patient_id, rebin age_band from raw age, and split pain_score's -1
    missingness sentinel into pain_score_clean / pain_score_missing."""
    train = pd.read_csv(f"{DATA_DIR}/train.csv", nrows=n_rows)
    hist = pd.read_csv(f"{DATA_DIR}/patient_history.csv")
    cc = pd.read_csv(f"{DATA_DIR}/chief_complaints.csv")

    df = train.merge(hist, on="patient_id", how="left").merge(cc, on="patient_id", how="left")

    # rebin age ourselves -- don't trust their age_group (see docstring)
    df["age_band"] = df["age"].apply(lambda a: AgeBand.from_age(a).value)

    # pain_score == -1 is a missingness sentinel, not a real value (confirmed:
    # 70% of -1 rows are mental_status_triage == alert, not "can't self-report")
    df["pain_score_missing"] = (df["pain_score"] == -1).astype(int)
    df["pain_score_clean"] = df["pain_score"].where(df["pain_score"] != -1, np.nan)

    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hr_to_age_ratio and the age-band indicator columns."""
    df = df.copy()
    # heart rate relative to age -- same intuition as the age-banded
    # threshold logic, expressed as a continuous ratio the tree model can
    # split on directly instead of relying only on the discrete bands
    df["hr_to_age_ratio"] = df["heart_rate"] / df["age"].clip(lower=1)
    df["is_pediatric"] = (df["age_band"] == "pediatric").astype(int)
    df["is_adolescent"] = (df["age_band"] == "adolescent").astype(int)
    df["is_geriatric"] = (df["age_band"] == "geriatric").astype(int)
    # shock index is already provided (hr / sbp) -- keep it but see the
    # leakage/redundancy note in real_ml_pipeline.py before using both it
    # and the raw vitals it's derived from without justification
    return df


def three_way_split(df: pd.DataFrame, seed=42, train_frac=0.6, cal_frac=0.2):
    """Disjoint train/calibration/test split, stratified by triage_acuity
    and age_band so every stratum has support in all three splits --
    required for the calibration set to be exchangeable with test, and
    for Mondrian (per-age-band) conformal coverage to mean anything."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["_strata"] = df["triage_acuity"].astype(str) + "_" + df["age_band"]

    train_idx, cal_idx, test_idx = [], [], []
    for _, group in df.groupby("_strata"):
        idx = rng.permutation(group.index.to_numpy())
        n = len(idx)
        n_train = int(n * train_frac)
        n_cal = int(n * cal_frac)
        train_idx.extend(idx[:n_train])
        cal_idx.extend(idx[n_train:n_train + n_cal])
        test_idx.extend(idx[n_train + n_cal:])

    return (
        df.loc[train_idx].drop(columns="_strata"),
        df.loc[cal_idx].drop(columns="_strata"),
        df.loc[test_idx].drop(columns="_strata"),
    )


if __name__ == "__main__":
    df = load_joined()
    df = add_interaction_features(df)
    print(f"joined shape: {df.shape}")
    print(f"age_band distribution (ours, rebinned from raw age):")
    print(df["age_band"].value_counts(normalize=True))
    print()
    train, cal, test = three_way_split(df)
    print(f"train={len(train)}  calibration={len(cal)}  test={len(test)}")
    print()
    print("stratum support check (age_band x triage_acuity, calibration split):")
    print(cal.groupby(["age_band", "triage_acuity"]).size().unstack(fill_value=0))
