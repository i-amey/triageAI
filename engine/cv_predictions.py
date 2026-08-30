"""
Out-of-fold (OOF) cross-validation predictions for every labelled patient.

Why this file exists: the provided test.csv has NO triage_acuity column, so
predictions on it cannot be scored locally -- submission.csv is unverifiable
by construction until the competition reveals its labels. OOF cross-validation
is the honest substitute: 5-fold stratified CV over all 80,000 labelled rows,
where each row is predicted by a model that never saw it during training. The
result is a per-patient prediction that CAN be checked against the true label.

Fold protocol mirrors production exactly:
  - fit on the training folds WITH history-masking augmentation (mask_history_frac=0.5)
  - predict the held-out fold WITHOUT masking (a real patient's history is
    either available or not; we don't corrupt it at inference)
  - same HistGradientBoostingClassifier(max_iter=200, random_state=42) and the
    same FEATURE_COLUMNS as engine/train_and_persist.py

Outputs (repo root):
  cv_predictions.csv           patient_id, score            <- the 2-column deliverable
  cv_predictions_detailed.csv  + true_acuity, correct, confidence, fold

Run:  python engine/cv_predictions.py
      python engine/cv_predictions.py --folds 10
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from data.real_data_loader import load_joined, DATA_DIR
from engine.real_ml_pipeline import build_features

REPO_ROOT = os.path.dirname(DATA_DIR)
OUT_SIMPLE = os.path.join(REPO_ROOT, "cv_predictions.csv")
OUT_DETAILED = os.path.join(REPO_ROOT, "cv_predictions_detailed.csv")
LABELS = [1, 2, 3, 4, 5]


def run(folds: int = 5, seed: int = 42):
    print(f"loading train.csv (all labelled rows)...")
    df = load_joined().reset_index(drop=True)
    y = df["triage_acuity"].to_numpy()
    pid = df["patient_id"].to_numpy()
    print(f"  {len(df):,} labelled patients")

    # two feature matrices: masked for fitting (as production trains), clean for
    # predicting (as production infers). Built once, indexed per fold.
    print("building features (masked for fitting, clean for predicting)...")
    X_fit = build_features(df, mask_history_frac=0.5, seed=seed)
    X_pred = build_features(df)

    oof_pred = np.zeros(len(df), dtype=int)
    oof_conf = np.zeros(len(df), dtype=float)
    oof_fold = np.zeros(len(df), dtype=int)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    print(f"\nrunning {folds}-fold stratified CV (each row predicted by a model that never saw it)...")
    for k, (tr, te) in enumerate(skf.split(X_fit, y), start=1):
        model = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
        model.fit(X_fit.iloc[tr], y[tr])
        proba = model.predict_proba(X_pred.iloc[te])
        classes = model.classes_
        idx = np.argmax(proba, axis=1)
        oof_pred[te] = classes[idx]
        oof_conf[te] = proba[np.arange(len(te)), idx]
        oof_fold[te] = k
        acc = accuracy_score(y[te], oof_pred[te])
        w1 = float(np.mean(np.abs(y[te] - oof_pred[te]) <= 1))
        print(f"  fold {k}: n={len(te):,}  exact {acc:.4f}  within-1 {w1:.4f}")

    assert (oof_fold > 0).all(), "every row must receive an out-of-fold prediction"

    # ---- overall OOF metrics (honest: no row scored by a model that trained on it) ----
    exact = accuracy_score(y, oof_pred)
    within1 = float(np.mean(np.abs(y - oof_pred) <= 1))
    qwk = cohen_kappa_score(y, oof_pred, weights="quadratic")
    mae = float(np.mean(np.abs(y - oof_pred)))
    diff = oof_pred - y  # > 0 => predicted LESS urgent than truth == under-triage

    print("\n" + "=" * 70)
    print(f"OUT-OF-FOLD RESULTS over all {len(df):,} labelled patients")
    print("=" * 70)
    print(f"  exact accuracy        {exact:.4f}")
    print(f"  within-one-level      {within1:.4f}")
    print(f"  mean abs error (ESI)  {mae:.4f}")
    print(f"  quadratic weighted k  {qwk:.4f}")
    print(f"  under-triaged         {np.mean(diff > 0):.4f}  ({int(np.sum(diff > 0)):,})")
    print(f"  under-triaged >=2 lvl {np.mean(diff >= 2):.4f}  ({int(np.sum(diff >= 2)):,})")
    print(f"  over-triaged          {np.mean(diff < 0):.4f}  ({int(np.sum(diff < 0)):,})")

    cm = confusion_matrix(y, oof_pred, labels=LABELS)
    print("\n  confusion matrix (rows = true ESI 1..5, cols = predicted):")
    print(pd.DataFrame(cm, index=[f"t{l}" for l in LABELS],
                       columns=[f"p{l}" for l in LABELS]).to_string().replace("\n", "\n  "))

    # ---- write the outputs ----
    pd.DataFrame({"patient_id": pid, "score": oof_pred}).to_csv(OUT_SIMPLE, index=False)
    pd.DataFrame({
        "patient_id": pid,
        "score": oof_pred,
        "true_acuity": y,
        "correct": (oof_pred == y).astype(int),
        "confidence": np.round(oof_conf, 4),
        "fold": oof_fold,
    }).to_csv(OUT_DETAILED, index=False)

    print(f"\n  wrote {len(df):,} rows -> {OUT_SIMPLE}   (patient_id, score)")
    print(f"  wrote {len(df):,} rows -> {OUT_DETAILED}   (+ true_acuity, correct, confidence, fold)")
    print(f"\n  score distribution: {pd.Series(oof_pred).value_counts().sort_index().to_dict()}")
    print(f"  true  distribution: {pd.Series(y).value_counts().sort_index().to_dict()}")
    return exact, within1, qwk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Out-of-fold CV predictions for every labelled patient.")
    ap.add_argument("--folds", type=int, default=5, help="number of CV folds (default 5)")
    ap.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    run(folds=ap.parse_args().folds, seed=ap.parse_args().seed)
