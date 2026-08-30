"""
Freezes a small, reproducible slice of the Kaggle test.csv (unlabelled --
no triage_acuity) for the dashboard's "Live queue" view: 50 patients that
show up when you launch the app, scored live by the real model. Joined
with patient_history.csv (hx_*) and chief_complaints.csv so each row is a
complete real-schema record.

Deterministic (random_state=42). The output data/dashboard_sample.csv is
committed so the dashboard runs without the full ~36 MB dataset present.

    python data/make_dashboard_sample.py
"""

import os
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
N = 50
SEED = 42
OUT = os.path.join(DATA_DIR, "dashboard_sample.csv")


def build():
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    hist = pd.read_csv(os.path.join(DATA_DIR, "patient_history.csv"))
    cc = pd.read_csv(os.path.join(DATA_DIR, "chief_complaints.csv"))

    sample = test.sample(n=N, random_state=SEED).reset_index(drop=True)
    joined = sample.merge(hist, on="patient_id", how="left").merge(cc, on="patient_id", how="left")

    # stable, review-friendly order: most-abnormal-looking first is nice but
    # keep it simple and deterministic -- sort by patient_id
    joined = joined.sort_values("patient_id").reset_index(drop=True)
    joined.to_csv(OUT, index=False)
    return joined


if __name__ == "__main__":
    df = build()
    print(f"wrote {len(df)} rows x {df.shape[1]} cols -> {OUT}")
    print("age band spread:", df["age"].apply(lambda a: "peds" if a < 13 else "adol" if a < 18 else "adult" if a < 65 else "geri").value_counts().to_dict())
    print("mental status:", df["mental_status_triage"].value_counts().to_dict())
    print("has any hx_* flag:", int((df[[c for c in df.columns if c.startswith('hx_')]].sum(axis=1) > 0).sum()), "of", len(df))
