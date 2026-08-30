"""
The real-data training pipeline, replacing the synthetic corpus used to
validate the individual technique modules earlier. Every technique below
(monotonic constraints, conformal prediction) was already validated
standalone on synthetic data -- this proves the same techniques hold on
the actual provided 80K-row dataset, and adds the two new pieces agreed
on: masking augmentation for zero-history robustness, and SHAP in place
of a hand-wavy "top drivers" explanation.
"""

import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix
from mapie.classification import SplitConformalClassifier
import shap

from data.real_data_loader import load_joined, add_interaction_features, three_way_split, HX_COLUMNS, EXCLUDE_ALWAYS
from data.schema import AgeBand

MENTAL_STATUS_SEVERITY = {"alert": 0, "confused": 1, "agitated": 1, "drowsy": 2, "unresponsive": 3}


def classify_gcs(gcs, age_band: str) -> int:
    """0=normal 1=abnormal 2=critical. Pediatric gets a tighter margin --
    same philosophy as the AVPU 'voice' tightening in the synthetic
    engine: reduced responsiveness is a stronger red flag in a child."""
    if pd.isna(gcs):
        return -1  # missing
    if gcs >= 15:
        return 0
    if gcs >= 13:
        return 2 if age_band == "pediatric" else 1
    return 2  # gcs <= 12


FEATURE_COLUMNS = [
    "age", "is_pediatric", "is_adolescent", "is_geriatric",
    "heart_rate", "hr_to_age_ratio", "respiratory_rate", "systolic_bp", "diastolic_bp",
    "spo2", "temperature_c", "gcs_severity",
    "pain_score_clean", "pain_score_missing",
    "num_prior_ed_visits_12m", "num_prior_admissions_12m",
    "num_active_medications", "num_comorbidities",
    "mental_status_severity",
] + HX_COLUMNS


def build_features(df: pd.DataFrame, mask_history_frac: float = 0.0, seed: int = 42) -> pd.DataFrame:
    """mask_history_frac > 0 randomly nulls hx_*/utilization features on
    that fraction of rows -- TRAINING ONLY. Teaches the model not to
    over-rely on history being present, reinforcing (not replacing) the
    is_zero_history confidence penalty already in the hybrid scorer."""
    df = add_interaction_features(df)
    df = df.copy()
    df["gcs_severity"] = df.apply(lambda r: classify_gcs(r["gcs_total"], r["age_band"]), axis=1)
    df["mental_status_severity"] = df["mental_status_triage"].map(MENTAL_STATUS_SEVERITY)

    if mask_history_frac > 0:
        rng = np.random.default_rng(seed)
        mask_rows = rng.random(len(df)) < mask_history_frac
        history_cols = HX_COLUMNS + ["num_prior_ed_visits_12m", "num_prior_admissions_12m", "num_active_medications"]
        df.loc[mask_rows, history_cols] = 0  # "no history available" state, not "confirmed no history"
        df.loc[mask_rows, "num_comorbidities"] = 0

    X = df[FEATURE_COLUMNS].copy()
    X = X.fillna(-1)  # explicit missing sentinel, consistent with pain_score's own -1 convention
    return X


def _num(x):
    """None / NaN -> None; otherwise the value unchanged (does NOT treat -1 as
    missing -- only pain_score uses the -1 sentinel in the real data)."""
    if x is None:
        return None
    try:
        if x != x:  # NaN
            return None
    except TypeError:
        return x
    return x


def row_to_feature_dict(row, has_history=None) -> dict:
    """One real-schema row (dict or pandas Series) -> {FEATURE_COLUMNS: value},
    the single-patient equivalent of build_features(). Missing / NaN -> the
    -1 sentinel (same as build_features' fillna(-1)); pain_score's own -1 is
    honoured as missing.

    has_history: None -> use the row's values as-is; False -> force hx_* and
    prior-utilisation features to -1 ("no usable prior history available",
    Dataset Description Section 23) -- distinct from a confirmed absence of
    history, which the confidence layer treats differently.
    """
    g = row.get if hasattr(row, "get") else (lambda k, d=None: row[k] if k in row else d)

    hh = g("has_history") if has_history is None else has_history
    hist_known = hh is None or bool(hh)

    def hist(v):
        return v if hist_known else -1

    age = float(_num(g("age")) or 40.0)
    band = AgeBand.from_age(age).value
    hr = _num(g("heart_rate"))
    pain = g("pain_score")
    pain = None if (pain is None or pain == -1 or (isinstance(pain, float) and pain != pain)) else pain

    feats = {
        "age": age,
        "is_pediatric": 1 if band == "pediatric" else 0,
        "is_adolescent": 1 if band == "adolescent" else 0,
        "is_geriatric": 1 if band == "geriatric" else 0,
        "heart_rate": hr,
        "hr_to_age_ratio": (hr / max(age, 1)) if hr is not None else None,
        "respiratory_rate": _num(g("respiratory_rate")),
        "systolic_bp": _num(g("systolic_bp")),
        "diastolic_bp": _num(g("diastolic_bp")),
        "spo2": _num(g("spo2")),
        "temperature_c": _num(g("temperature_c")),
        "gcs_severity": classify_gcs(_num(g("gcs_total")), band),
        "pain_score_clean": pain,
        "pain_score_missing": 1 if pain is None else 0,
        "num_prior_ed_visits_12m": hist(_num(g("num_prior_ed_visits_12m"))),
        "num_prior_admissions_12m": hist(_num(g("num_prior_admissions_12m"))),
        "num_active_medications": hist(_num(g("num_active_medications"))),
        "num_comorbidities": hist(_num(g("num_comorbidities"))),
        "mental_status_severity": MENTAL_STATUS_SEVERITY.get(
            str(g("mental_status_triage", "alert") or "alert").lower(), 0
        ),
    }
    for hx in HX_COLUMNS:
        feats[hx] = hist(1 if g(hx, 0) else 0)

    return {k: (-1 if v is None else v) for k, v in feats.items()}


# monotonic constraints for the binary high-acuity (ESI<=2) reduction --
# +1 = risk rises as feature rises, -1 = risk falls as feature rises
MONOTONIC_MAP = {
    "heart_rate": +1, "hr_to_age_ratio": +1, "respiratory_rate": +1,
    "spo2": -1, "gcs_severity": +1, "mental_status_severity": +1,
    "num_comorbidities": +1,
}


def build_monotonic_constraints():
    return [MONOTONIC_MAP.get(c, 0) for c in FEATURE_COLUMNS]


def run():
    print("loading and joining real dataset...")
    df = load_joined()
    train_df, cal_df, test_df = three_way_split(df)
    print(f"train={len(train_df)}  calibration={len(cal_df)}  test={len(test_df)}")

    X_train = build_features(train_df, mask_history_frac=0.5)  # masking augmentation, training only
    X_cal = build_features(cal_df)
    X_test = build_features(test_df)
    y_train = train_df["triage_acuity"].to_numpy()
    y_cal = cal_df["triage_acuity"].to_numpy()
    y_test = test_df["triage_acuity"].to_numpy()

    print("\ntraining primary 5-class risk model (unconstrained -- sklearn does not")
    print("support monotonic_cst for multiclass, only binary/regression)...")
    model = HistGradientBoostingClassifier(max_iter=200, random_state=42)
    model.fit(X_train, y_train)

    print("training auxiliary binary high-acuity model WITH monotonic constraints")
    print("(same role as the synthetic-data validation: a monotonic sanity check,")
    print("not the primary predictor -- multiclass can't carry the constraint itself)...")
    cst = build_monotonic_constraints()
    y_train_binary = (y_train <= 2).astype(int)
    mono_model = HistGradientBoostingClassifier(monotonic_cst=cst, max_iter=200, random_state=42)
    mono_model.fit(X_train, y_train_binary)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    within1 = np.mean(np.abs(y_test - y_pred) <= 1)
    print(f"held-out real test set: exact accuracy={acc:.4f}  within-1-level accuracy={within1:.4f}")
    print("confusion matrix (rows=true, cols=pred, labels 1..5):")
    print(confusion_matrix(y_test, y_pred, labels=[1, 2, 3, 4, 5]))

    print("\nconformal prediction on real calibration/test split...")
    for conf in (0.80, 0.90, 0.95):
        mapie_clf = SplitConformalClassifier(estimator=model, confidence_level=conf, prefit=True, conformity_score="lac")
        mapie_clf.conformalize(X_cal, y_cal)
        _, y_sets = mapie_clf.predict_set(X_test)
        y_sets = y_sets[:, :, 0]
        classes = model.classes_
        covered = np.array([y_sets[i, np.where(classes == y_test[i])[0][0]] for i in range(len(y_test))])
        set_sizes = y_sets.sum(axis=1)
        empty_rate = (set_sizes == 0).mean()  # STEP 2: these route to the senior-review tier
        print(f"  target={conf:.2f}  empirical_coverage={covered.mean():.4f}  "
              f"avg_set_size={set_sizes.mean():.3f}  singleton_rate={(set_sizes==1).mean():.3f}  "
              f"empty_set_rate={empty_rate:.3f} (-> escalate + mandatory senior review)")

    print("\nSHAP values on 3 real test patients...")
    explainer = shap.TreeExplainer(model)
    sample_idx = [0, 1, 2]
    sample = X_test.iloc[sample_idx]
    sv = explainer.shap_values(sample)
    # HistGradientBoostingClassifier multiclass -> shap_values shape (n_classes, n_samples, n_features) or list
    for i, idx in enumerate(sample_idx):
        true_acuity = y_test[idx]
        pred_acuity = y_pred[idx]
        print(f"\n  patient test-row {idx}: true_acuity={true_acuity} pred_acuity={pred_acuity}")
        class_idx = list(model.classes_).index(pred_acuity)
        vals = sv[class_idx][i] if isinstance(sv, list) else sv[i, :, class_idx]
        top = sorted(zip(FEATURE_COLUMNS, vals), key=lambda t: -abs(t[1]))[:5]
        for feat, v in top:
            print(f"    {feat:28} shap={v:+.4f}  value={sample.iloc[i][feat]}")

    print(f"\nauxiliary monotonic model: binary high-acuity accuracy on test = "
          f"{accuracy_score((y_test<=2).astype(int), mono_model.predict(X_test)):.4f}")

    return model, mono_model, (X_train, y_train), (X_cal, y_cal), (X_test, y_test)


if __name__ == "__main__":
    run()
