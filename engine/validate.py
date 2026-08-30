"""
Model validation report.

Two halves, because the provided test.csv has NO triage_acuity label:

  A. LABELLED  -- the held-out 20% split of train.csv (seed 42, identical to
     what train_and_persist.py used). Real error metrics: confusion matrix,
     per-class precision/recall/F1, quadratic-weighted kappa, the
     safety-critical under-/over-triage asymmetry, per-age-band accuracy,
     per-age-band + per-class conformal coverage (Mondrian check), and
     5-fold stratified cross-validation.

  B. UNLABELLED test.csv (20,000 rows) -- validation methods that need no
     ground truth: predicted-acuity distribution vs the training labels,
     conformal set-size / empty-set behaviour vs the labelled split
     (a coverage-drift / distribution-shift signal), adversarial
     validation (train-vs-test AUC), population-stability index per
     feature, and the deterministic-safety-net firing rate.

Also writes submission.csv (test.csv patient_id -> final pipeline acuity).

    python engine/validate.py            # A + B, no CV
    python engine/validate.py --cv       # also 5-fold CV (slower, ~3 min)
    python engine/validate.py --full-pipeline   # rules floor on ALL labelled
                                                # rows (slow); default samples
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, cohen_kappa_score,
    accuracy_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from data.real_data_loader import load_joined, three_way_split, DATA_DIR
from data.schema import AgeBand
from engine.real_ml_pipeline import build_features, FEATURE_COLUMNS
from engine.real_rules_engine import real_rules_acuity
from engine.conformal import resolve_acuity
from engine.train_and_persist import MODELS_DIR, train_and_persist, artifacts_present

LABELS = [1, 2, 3, 4, 5]


def _rule(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def load_test_csv() -> pd.DataFrame:
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    hist = pd.read_csv(os.path.join(DATA_DIR, "patient_history.csv"))
    cc = pd.read_csv(os.path.join(DATA_DIR, "chief_complaints.csv"))
    df = test.merge(hist, on="patient_id", how="left").merge(cc, on="patient_id", how="left")
    df["age_band"] = df["age"].apply(lambda a: AgeBand.from_age(a).value)
    df["pain_score_missing"] = (df["pain_score"] == -1).astype(int)
    df["pain_score_clean"] = df["pain_score"].where(df["pain_score"] != -1, np.nan)
    return df


# --------------------------------------------------------------------------
# A. labelled validation (held-out split of train.csv)
# --------------------------------------------------------------------------
def labelled_validation(model, conformal, df, cal_df, test_df, full_pipeline=False):
    X_test = build_features(test_df)
    y_test = test_df["triage_acuity"].to_numpy()
    bands = test_df["age_band"].to_numpy()
    y_pred = model.predict(X_test)

    _rule("A1. HELD-OUT ERROR METRICS  (ML point prediction, n = %d)" % len(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    print("confusion matrix (rows = true ESI 1..5, cols = predicted):")
    print(pd.DataFrame(cm, index=[f"t{l}" for l in LABELS], columns=[f"p{l}" for l in LABELS]))
    print("\nrow-normalised (recall per true class):")
    print(pd.DataFrame(np.round(cm / cm.sum(axis=1, keepdims=True), 3),
                       index=[f"t{l}" for l in LABELS], columns=[f"p{l}" for l in LABELS]))
    print("\n" + classification_report(y_test, y_pred, labels=LABELS, digits=3, zero_division=0))
    exact = accuracy_score(y_test, y_pred)
    within1 = np.mean(np.abs(y_test - y_pred) <= 1)
    qwk = cohen_kappa_score(y_test, y_pred, weights="quadratic")
    lin_kappa = cohen_kappa_score(y_test, y_pred, weights="linear")
    mae = np.mean(np.abs(y_test - y_pred))
    print(f"exact accuracy        {exact:.4f}")
    print(f"within-one-level      {within1:.4f}")
    print(f"mean abs error (ESI)  {mae:.4f}")
    print(f"quadratic weighted k  {qwk:.4f}   (ordinal agreement; >0.8 = strong)")
    print(f"linear weighted kappa {lin_kappa:.4f}")

    _rule("A2. SAFETY ASYMMETRY  --  under-triage is the dangerous error")
    diff = y_pred - y_test  # >0 => predicted LESS urgent than truth (under-triage)
    print(f"under-triaged (pred less urgent), any amount : {np.mean(diff > 0):.4f}  ({np.sum(diff > 0)})")
    print(f"under-triaged by >= 2 ESI levels (dangerous) : {np.mean(diff >= 2):.4f}  ({np.sum(diff >= 2)})")
    print(f"over-triaged  (pred more urgent), any amount : {np.mean(diff < 0):.4f}  ({np.sum(diff < 0)})")
    print(f"exact                                        : {np.mean(diff == 0):.4f}")
    print(f"under:over ratio                             : {np.sum(diff > 0) / max(np.sum(diff < 0), 1):.2f}")
    print("true ESI-1/2 patients predicted ESI 3+ (missed high-acuity):",
          int(np.sum((y_test <= 2) & (y_pred >= 3))), "of", int(np.sum(y_test <= 2)))

    _rule("A3. PER AGE BAND  (validates the age-stratification claim)")
    rows = []
    for b in ["pediatric", "adolescent", "adult", "geriatric"]:
        m = bands == b
        if m.sum() == 0:
            continue
        d = y_pred[m] - y_test[m]
        rows.append({
            "age_band": b, "n": int(m.sum()),
            "exact": round(accuracy_score(y_test[m], y_pred[m]), 3),
            "within1": round(float(np.mean(np.abs(y_test[m] - y_pred[m]) <= 1)), 3),
            "qwk": round(cohen_kappa_score(y_test[m], y_pred[m], weights="quadratic"), 3),
            "under_triage": round(float(np.mean(d > 0)), 3),
            "under_ge2": round(float(np.mean(d >= 2)), 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    _rule("A4. CONFORMAL COVERAGE  --  overall / per class / per age band (Mondrian)")
    X_cal = build_features(cal_df)
    y_cal = cal_df["triage_acuity"].to_numpy()
    classes = list(model.classes_)
    for tgt in (0.80, 0.90, 0.95):
        clf = conformal[tgt]
        _, y_sets = clf.predict_set(X_test)
        y_sets = y_sets[:, :, 0]
        covered = np.array([y_sets[i, classes.index(y_test[i])] for i in range(len(y_test))])
        sizes = y_sets.sum(axis=1)
        print(f"\ntarget {tgt:.0%}: overall coverage {covered.mean():.4f}  "
              f"avg set {sizes.mean():.3f}  singleton {np.mean(sizes == 1):.3f}  empty {np.mean(sizes == 0):.3f}")
        per_class = {l: round(float(covered[y_test == l].mean()), 3) for l in LABELS if (y_test == l).any()}
        print(f"  per-true-class coverage : {per_class}")
        per_band = {b: round(float(covered[bands == b].mean()), 3)
                    for b in ["pediatric", "adolescent", "adult", "geriatric"] if (bands == b).any()}
        print(f"  per-age-band coverage   : {per_band}")

    _rule("A5. FULL PIPELINE  --  ML + conformal + deterministic rules floor + resolve_acuity")
    if full_pipeline:
        sub = test_df
    else:
        sub = test_df.groupby("triage_acuity", group_keys=False).sample(frac=0.20, random_state=42)
        print(f"(stratified sample of {len(sub)} rows -- the pyConText rules layer is per-row; "
              f"use --full-pipeline for all {len(test_df)})")
    Xs = build_features(sub)
    ys = sub["triage_acuity"].to_numpy()
    bs = sub["age_band"].to_numpy()
    ml_s = model.predict(Xs)
    clf90 = conformal[0.90]
    _, sets90 = clf90.predict_set(Xs)
    sets90 = sets90[:, :, 0]
    finals, ml_only = [], []
    for i, (_, row) in enumerate(sub.iterrows()):
        pset = [int(classes[j]) for j in range(len(classes)) if sets90[i, j]]
        rules = real_rules_acuity(row, note=str(row.get("chief_complaint_raw") or ""))
        res = resolve_acuity(int(ml_s[i]), pset, safety_floor=rules["acuity"])
        finals.append(res["final_acuity"])
        ml_only.append(int(ml_s[i]))
    finals = np.array(finals)
    ml_only = np.array(ml_only)
    for name, pred in [("ML point only", ml_only), ("full pipeline (with rules floor)", finals)]:
        d = pred - ys
        print(f"  {name:34}  exact {accuracy_score(ys, pred):.3f}  within1 "
              f"{np.mean(np.abs(ys - pred) <= 1):.3f}  qwk {cohen_kappa_score(ys, pred, weights='quadratic'):.3f}  "
              f"under-triage {np.mean(d > 0):.3f}  under>=2 {np.mean(d >= 2):.3f}  over {np.mean(d < 0):.3f}")
    print(f"  rules floor changed the final acuity for {np.mean(finals != ml_only):.1%} of the sample "
          f"(all moves toward more urgent: {np.all(finals <= ml_only)})")


# --------------------------------------------------------------------------
# 5-fold CV
# --------------------------------------------------------------------------
def cross_validation(df, k=5):
    _rule(f"A6. {k}-FOLD STRATIFIED CROSS-VALIDATION  (whole {len(df):,}-row labelled set)")
    X = build_features(df)
    y = df["triage_acuity"].to_numpy()
    band = df["age_band"].to_numpy()
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    accs, w1s, qwks, unders, under2s = [], [], [], [], []
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        m = HistGradientBoostingClassifier(max_iter=200, random_state=42)
        m.fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[te])
        d = p - y[te]
        accs.append(accuracy_score(y[te], p))
        w1s.append(float(np.mean(np.abs(y[te] - p) <= 1)))
        qwks.append(cohen_kappa_score(y[te], p, weights="quadratic"))
        unders.append(float(np.mean(d > 0)))
        under2s.append(float(np.mean(d >= 2)))
        print(f"  fold {fold}: exact {accs[-1]:.4f}  within1 {w1s[-1]:.4f}  qwk {qwks[-1]:.4f}  "
              f"under {unders[-1]:.4f}  under>=2 {under2s[-1]:.4f}")
    for name, v in [("exact", accs), ("within1", w1s), ("qwk", qwks),
                    ("under-triage", unders), ("under>=2", under2s)]:
        print(f"  {name:14} mean {np.mean(v):.4f}  std {np.std(v):.4f}")


# --------------------------------------------------------------------------
# B. unlabelled test.csv
# --------------------------------------------------------------------------
def _psi(expected, actual, bins=10):
    qs = np.unique(np.quantile(expected[~np.isnan(expected)], np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    e = np.histogram(expected[~np.isnan(expected)], bins=qs)[0] / np.sum(~np.isnan(expected))
    a = np.histogram(actual[~np.isnan(actual)], bins=qs)[0] / np.sum(~np.isnan(actual))
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def unlabelled_validation(model, conformal, train_joined, test_joined):
    _rule("B1. test.csv  --  PREDICTED ACUITY DISTRIBUTION vs TRAINING LABELS")
    Xte = build_features(test_joined)
    pred = model.predict(Xte)
    train_dist = train_joined["triage_acuity"].value_counts(normalize=True).sort_index()
    pred_dist = pd.Series(pred).value_counts(normalize=True).sort_index()
    comp = pd.DataFrame({"train_label_%": (train_dist * 100).round(1),
                         "test_pred_%": (pred_dist * 100).round(1)})
    comp["delta_pp"] = (comp["test_pred_%"] - comp["train_label_%"]).round(1)
    print(comp.to_string())
    chi = float(np.sum((pred_dist - train_dist) ** 2 / train_dist))
    print(f"sum of squared relative deviation: {chi:.4f}  (near 0 = distributions match)")

    _rule("B2. test.csv  --  CONFORMAL BEHAVIOUR vs the labelled split (coverage-drift signal)")
    classes = list(model.classes_)
    for tgt in (0.80, 0.90, 0.95):
        _, s = conformal[tgt].predict_set(Xte)
        s = s[:, :, 0]
        sizes = s.sum(axis=1)
        print(f"  target {tgt:.0%}: avg set {sizes.mean():.3f}  singleton {np.mean(sizes == 1):.3f}  "
              f"empty {np.mean(sizes == 0):.3f}  (labelled-split empty @80% was 0.088)")
    print("  -> if empty-set rate / set sizes match the labelled split, test.csv is exchangeable")
    print("     with training data (no meaningful covariate shift for the conformal guarantee).")

    _rule("B3. ADVERSARIAL VALIDATION  --  can a classifier tell train from test.csv?")
    Xtr = build_features(train_joined)
    X = pd.concat([Xtr, Xte], ignore_index=True)
    y = np.r_[np.zeros(len(Xtr)), np.ones(len(Xte))]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []
    for tr, te in skf.split(X, y):
        m = HistGradientBoostingClassifier(max_iter=120, random_state=42)
        m.fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
    print(f"  train-vs-test AUC: {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
    print("  0.50 = indistinguishable (no shift) | 0.55-0.65 = mild | >0.70 = strong covariate shift")

    _rule("B4. POPULATION STABILITY INDEX  (train vs test.csv, per feature)")
    watch = ["age", "heart_rate", "respiratory_rate", "systolic_bp", "diastolic_bp",
             "spo2", "temperature_c", "gcs_severity", "pain_score_clean", "num_comorbidities"]
    for f in watch:
        p = _psi(Xtr[f].to_numpy(dtype=float), Xte[f].to_numpy(dtype=float))
        tag = "stable" if p < 0.1 else ("minor shift" if p < 0.25 else "MAJOR SHIFT")
        print(f"  {f:20} PSI {p:.4f}   {tag}")
    print("  (PSI < 0.10 stable, 0.10-0.25 minor, > 0.25 significant population shift)")

    _rule("B5. DETERMINISTIC SAFETY NET  --  firing rate on a test.csv sample")
    sample = test_joined.sample(min(len(test_joined), 2000), random_state=42)
    Xs = build_features(sample)
    ml_s = model.predict(Xs)
    _, s90 = conformal[0.90].predict_set(Xs)
    s90 = s90[:, :, 0]
    fired = floored = sr = escalated = 0
    for i, (_, row) in enumerate(sample.iterrows()):
        pset = [int(classes[j]) for j in range(len(classes)) if s90[i, j]]
        rules = real_rules_acuity(row, note=str(row.get("chief_complaint_raw") or ""))
        res = resolve_acuity(int(ml_s[i]), pset, safety_floor=rules["acuity"])
        fired += rules["acuity"] < int(ml_s[i])
        floored += res["final_acuity"] < int(ml_s[i])
        sr += res["requires_senior_review"]
        escalated += res["escalated_for_uncertainty"]
    n = len(sample)
    print(f"  n = {n} sampled test.csv patients (full pipeline)")
    print(f"  rules layer more urgent than ML : {fired/n:.1%}")
    print(f"  final acuity < ML point         : {floored/n:.1%}  (all toward more urgent)")
    print(f"  escalated for uncertainty       : {escalated/n:.1%}")
    print(f"  flagged requires_senior_review  : {sr/n:.1%}")


def write_submission(model, test_joined, out=None):
    """test.csv patient_id -> predicted triage_acuity. Uses the ML point
    prediction: on the labelled split it is the most accurate estimator
    (0.845 exact), and A5 shows the deterministic rules floor, as tuned,
    over-fires on the templated chief_complaint_raw field and should not
    be applied in bulk to this dataset."""
    out = out or os.path.join(os.path.dirname(DATA_DIR), "submission.csv")
    Xte = build_features(test_joined)
    ml = model.predict(Xte)
    pd.DataFrame({"patient_id": test_joined["patient_id"], "triage_acuity": ml}).to_csv(out, index=False)
    _rule("SUBMISSION  (test.csv patient_id -> predicted triage_acuity, ML point)")
    print(f"  wrote {len(ml)} predictions -> {out}")
    print(f"  distribution: {pd.Series(ml).value_counts().sort_index().to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="also run 5-fold cross-validation (~3 min)")
    ap.add_argument("--full-pipeline", action="store_true", help="rules floor on ALL labelled test rows (slow)")
    args = ap.parse_args()

    if not artifacts_present(MODELS_DIR):
        print("no persisted model -- training first...")
        train_and_persist(MODELS_DIR)
    model = joblib.load(os.path.join(MODELS_DIR, "real_model.joblib"))
    conformal = joblib.load(os.path.join(MODELS_DIR, "conformal.joblib"))

    print("loading + joining train.csv (labelled) ...")
    df = load_joined()
    _, cal_df, test_df = three_way_split(df)
    print(f"  held-out labelled test split: {len(test_df):,} rows")
    print("loading + joining test.csv (unlabelled) ...")
    test_joined = load_test_csv()
    print(f"  test.csv: {len(test_joined):,} rows")

    labelled_validation(model, conformal, df, cal_df, test_df, full_pipeline=args.full_pipeline)
    if args.cv:
        cross_validation(df, k=5)
    unlabelled_validation(model, conformal, df, test_joined)
    write_submission(model, test_joined)


if __name__ == "__main__":
    main()
