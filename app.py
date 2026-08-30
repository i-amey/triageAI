"""
PatientTriage.ai -- real-data triage dashboard (Streamlit).

Runs entirely on the model trained from the provided 80k-encounter dataset
(engine/train_and_persist.py). Every recommendation shown -- the bus-accident
product-review demo, the live 50-patient queue, and the manual-entry form --
is produced by engine.real_scorer.score_real_patient(); there is no separate
or simplified scoring path. Escalation is one-directional: the only way the
displayed acuity moves toward less urgent is a logged clinician override.

Run:  python engine/train_and_persist.py   (once, builds models/)
      streamlit run app.py
"""

import os
import sys
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import altair as alt
import pandas as pd
import streamlit as st

from engine.real_scorer import score_real_patient, load_artifacts
from engine.real_ml_pipeline import HX_COLUMNS
from engine.queue_surge import simulate_queue, SAFE_WAIT_MINUTES
from engine.bus_accident_scenario import BUS_ACCIDENT_PATIENTS, _t
from engine import audit

DASHBOARD_SAMPLE = os.path.join(os.path.dirname(__file__), "data", "dashboard_sample.csv")

ESI_LABEL = {1: "Resuscitation", 2: "Emergent", 3: "Urgent", 4: "Less urgent", 5: "Non-urgent"}
ESI_COLOR = {1: "red", 2: "orange", 3: "yellow", 4: "green", 5: "blue"}  # Manchester-style
ESI_HEX = {1: "#c62828", 2: "#ef6c00", 3: "#f9a825", 4: "#2e7d32", 5: "#1e88e5"}
MENTAL_STATES = ["alert", "confused", "drowsy", "agitated", "unresponsive"]
REASON_CODES = ["clinical_judgment", "additional_history", "system_error", "other"]
COMMON_HX = [c.replace("hx_", "").replace("_", " ") for c in HX_COLUMNS]

st.set_page_config(page_title="PatientTriage.ai", page_icon=":material/emergency:", layout="wide")


# --------------------------------------------------------------------------
# cached model + scoring
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the real-data model (trains once if models/ is missing)...")
def _artifacts():
    return load_artifacts()


@st.cache_data(show_spinner="Scoring patients...")
def _score_rows(_records: list, cache_key: str, target_coverage: float) -> pd.DataFrame:
    out = []
    for rec in _records:
        note = str(rec.get("note") or rec.get("chief_complaint_raw") or "")
        r = score_real_patient(rec, note=note, target_coverage=target_coverage,
                               has_history=rec.get("has_history"))
        out.append({
            "patient_id": rec.get("patient_id", "?"),
            "age": rec.get("age"),
            "age_band": r["age_band"],
            "mental_status": rec.get("mental_status_triage", "alert"),
            "chief_complaint": note[:70],
            "ML": r["ml_point_acuity"],
            "set": "{" + ", ".join(map(str, r["prediction_set"])) + "}" if r["prediction_set"] else "{}",
            "tier": r["set_tier"],
            "rules": r["rules_acuity"],
            "final_acuity": r["final_acuity"],
            "senior_review": r["requires_senior_review"],
            "floor_fired": r["rules_floor_fired"],
        })
    return pd.DataFrame(out)


@st.cache_data(show_spinner=False)
def _load_sample() -> list:
    if not os.path.exists(DASHBOARD_SAMPLE):
        return []
    return pd.read_csv(DASHBOARD_SAMPLE).to_dict("records")


def _score_one(rec: dict, target_coverage: float) -> dict:
    note = str(rec.get("note") or rec.get("chief_complaint_raw") or "")
    return score_real_patient(rec, note=note, target_coverage=target_coverage,
                              has_history=rec.get("has_history"))


# --------------------------------------------------------------------------
# shared render helpers
# --------------------------------------------------------------------------
def esi_badge(n: int) -> str:
    return f":{ESI_COLOR[n]}-badge[ESI {n} · {ESI_LABEL[n]}]"


def render_result(rec: dict, r: dict, *, key: str):
    """Full drill-down for one score_real_patient() result."""
    if r["escalated_for_uncertainty"]:
        st.warning(
            f"Auto-escalated one ESI level for uncertainty — conformal set "
            f"`{{{', '.join(map(str, r['prediction_set'])) or 'empty'}}}` at "
            f"{r['target_coverage']:.0%} target coverage.",
            icon=":material/keyboard_double_arrow_up:",
        )
    if r["requires_senior_review"]:
        st.error(
            "Mandatory senior clinician review — the conformal prediction set is "
            "**empty**: no acuity class cleared the confidence bar. Maximum-uncertainty tier.",
            icon=":material/gpp_maybe:",
        )

    with st.container(border=True):
        left, right = st.columns([2, 3], vertical_alignment="center")
        with left:
            st.markdown(f"## {esi_badge(r['final_acuity'])}")
            st.markdown(
                f"ML point: **ESI {r['ml_point_acuity']}** · rules floor: **ESI {r['rules_acuity']}** · "
                f"set tier: **{r['set_tier']}**"
            )
            if r["rules_floor_fired"]:
                st.markdown(f":orange-badge[deterministic floor applied]")
        with right:
            st.markdown("**Conformal prediction set** "
                        f"(coverage target {r['target_coverage']:.0%})")
            if r["prediction_set"]:
                st.markdown("  ".join(esi_badge(n) for n in r["prediction_set"]))
            else:
                st.markdown(":red-badge[empty set — model not confident in any class]")
            probs = pd.DataFrame(
                {"ESI": [str(k) for k in sorted(r["class_probabilities"])],
                 "probability": [r["class_probabilities"][k] for k in sorted(r["class_probabilities"])]}
            )
            st.bar_chart(probs, x="ESI", y="probability", height=170, color=alt.value("#1e88e5"))

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Deterministic safety net** — `real_rules_engine.py`")
            for reason in r["rules_reasons"]:
                st.markdown(f"- {reason}")
            st.caption("vitals: " + ", ".join(f"{k}={v}" for k, v in r["vitals_status"].items()))
    with c2:
        with st.container(border=True):
            st.markdown(f"**SHAP drivers** — top features for the ML prediction (ESI {r['ml_point_acuity']})")
            sh = pd.DataFrame(r["shap_top"])
            st.dataframe(
                sh, hide_index=True, width="stretch",
                column_config={
                    "feature": st.column_config.TextColumn("feature"),
                    "value": st.column_config.NumberColumn("value", format="%.2f"),
                    "shap": st.column_config.NumberColumn("SHAP", format="%.3f"),
                },
            )

    _decision_form(rec.get("patient_id", "MANUAL"), r, key=key)


def _decision_form(patient_id: str, r: dict, *, key: str):
    st.markdown("#### Clinician decision")
    clinician = (st.session_state.get("clinician_id") or "RN-DEMO").strip() or "RN-DEMO"
    with st.form(f"decision_{key}", border=True):
        decision = st.segmented_control(
            "Disposition", ["Accept recommendation", "Override"],
            default="Accept recommendation", key=f"dec_{key}",
        )
        oc1, oc2 = st.columns(2)
        with oc1:
            override_to = st.selectbox(
                "Override to", [1, 2, 3, 4, 5], index=r["final_acuity"] - 1,
                format_func=lambda n: f"ESI {n} — {ESI_LABEL[n]}", key=f"ovr_{key}",
            )
        with oc2:
            reason_code = st.selectbox("Reason code", REASON_CODES, key=f"rc_{key}")
        free_text = st.text_area(
            "Reason (required for any override that reduces urgency)",
            key=f"ft_{key}", placeholder="Bedside findings, additional history, why the model is wrong here...",
        )
        submitted = st.form_submit_button("Record triage decision", icon=":material/save:", type="primary")

    if not submitted:
        return
    is_override = decision == "Override"
    clinician_acuity = int(override_to) if is_override else r["final_acuity"]
    if clinician_acuity > r["final_acuity"] and (not is_override or not free_text.strip()):
        st.error("Reducing urgency below the system recommendation requires an explicit override with a "
                 "documented reason. Nothing was written to the audit log.", icon=":material/block:")
        return
    audit.record_real_recommendation(patient_id, r)
    entry = audit.record_override(
        patient_id=patient_id, system_acuity=r["final_acuity"], override_acuity=clinician_acuity,
        clinician_id=clinician, reason_code=reason_code if is_override else "accepted_recommendation",
        free_text_reason=free_text.strip(),
    )
    st.success(
        f"Appended to the append-only audit trail — system ESI {r['final_acuity']} · "
        f"clinician ESI {clinician_acuity} · **{entry['direction']}** · by {clinician}. See the Audit trail tab.",
        icon=":material/verified:",
    )
    st.toast("Audit entry written", icon=":material/check_circle:")


def _queue_view(records_for_queue: list, scored: pd.DataFrame, capacity: int, label: str):
    acuity_map = dict(zip(scored["patient_id"], scored["final_acuity"]))
    uncertain = set(scored.loc[scored["tier"] != "confident", "patient_id"])

    class _Rec:
        def __init__(self, pid, t):
            self.patient_id, self.arrival_time = pid, t

    recs = [_Rec(rec["patient_id"], _t(rec.get("arrival_min", i * 3)))
            for i, rec in enumerate(records_for_queue)]
    hybrid_results = {pid: {"final_acuity": int(a)} for pid, a in acuity_map.items()}
    log = simulate_queue(recs, hybrid_results, capacity=capacity, uncertain_patients=uncertain)

    waits = [v["wait_time_min"] for v in log.values()]
    breaches = [pid for pid, v in log.items() if v["breached_safe_wait"]]
    k1, k2, k3 = st.columns(3)
    k1.metric("avg wait", f"{sum(waits) / len(waits):.1f} min")
    k2.metric("max wait", f"{max(waits):.0f} min")
    k3.metric("safe-wait breaches", len(breaches))

    frame = pd.DataFrame([
        {"patient": pid, "wait_min": v["wait_time_min"], "acuity": v["acuity"],
         "status": "breach" if v["breached_safe_wait"] else "within ceiling"}
        for pid, v in log.items()
    ]).sort_values(["acuity", "patient"])
    chart = (
        alt.Chart(frame, title=label)
        .mark_bar()
        .encode(
            x=alt.X("patient:N", sort=frame["patient"].tolist(), title="patient (sorted by acuity)"),
            y=alt.Y("wait_min:Q", title="wait to treatment bay (min)"),
            color=alt.Color("status:N", scale=alt.Scale(domain=["within ceiling", "breach"],
                            range=["#2e7d32", "#c62828"]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["patient", "acuity", "wait_min", "status"],
        ).properties(height=280)
    )
    st.altair_chart(chart)
    st.caption("Safe-wait ceilings (CTAS/ATS style): " +
               ", ".join(f"ESI{k}={v}m" for k, v in SAFE_WAIT_MINUTES.items()))


# --------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### PatientTriage.ai")
    st.caption("Real-data ED triage — model trained on 80k encounters")
    st.text_input("Clinician ID", value="RN-DEMO", key="clinician_id")
    target_coverage = st.select_slider(
        "Conformal target coverage", options=[0.80, 0.90, 0.95], value=0.90,
        format_func=lambda x: f"{x:.0%}",
        help="Lower coverage = tighter (sometimes empty) prediction sets; empty sets escalate + require senior review.",
    )
    st.divider()
    st.markdown("**Jurisdiction:** US / HIPAA")
    st.caption("Audit log follows 45 CFR 164.312(b) (who / when / what, append-only); "
               "6-year retention per 45 CFR 164.316(b)(2)(i) in a real deployment.")
    st.divider()
    st.markdown(":red[**Prototype — not a medical device.**] `triage_acuity` is a dataset label, "
                "not clinically validated ground truth.")

try:
    _md = _artifacts()["metadata"]
except Exception as exc:  # models/ missing and no data to train from
    st.error(f"Could not load the model: {exc}\n\nRun `python engine/train_and_persist.py` first.")
    st.stop()

st.title("PatientTriage.ai")
st.caption("5-class ML risk model + split-conformal prediction sets + a deterministic real-schema "
           "safety net (`real_rules_engine.py`), combined one-directionally. All scores via `score_real_patient()`.")

tab_bus, tab_queue, tab_new, tab_val, tab_audit = st.tabs(
    ["Bus accident (demo)", "Live queue", "New patient", "Model validation", "Audit trail"]
)


# --------------------------------------------------------------------------
# tab: bus accident (product-review demo)
# --------------------------------------------------------------------------
with tab_bus:
    st.subheader("Mass-casualty scenario — bus accident + one unrelated walk-in")
    st.caption("9 crash victims arriving within 5 minutes, plus INCIDENTAL01 (unrelated abdominal pain) "
               "mid-surge. Small ED: 6 bays.")
    bus_scored = _score_rows(BUS_ACCIDENT_PATIENTS, "bus", target_coverage)
    st.dataframe(
        bus_scored, hide_index=True, width="stretch",
        column_config={
            "final_acuity": st.column_config.NumberColumn("final ESI"),
            "senior_review": st.column_config.CheckboxColumn("SR"),
            "floor_fired": st.column_config.CheckboxColumn("floor"),
        },
    )
    bus03 = bus_scored.set_index("patient_id").loc["BUS03"]
    st.info(
        f"**BUS03** (78F, anticoagulated, minor head bump, reassuring vitals): the ML model alone predicts "
        f"**ESI {bus03['ML']}** — the deterministic rules floor rescues it to **ESI {bus03['final_acuity']}** "
        f"(anticoagulant-proxy Hx + head-strike → intracranial-bleed risk not visible in vitals). "
        f"The exact under-triage failure mode reproduced on real data.",
        icon=":material/health_and_safety:",
    )
    st.divider()
    _queue_view(BUS_ACCIDENT_PATIENTS, bus_scored, capacity=6, label="Bus accident — 6 bays")
    st.caption("Under constrained capacity, ESI-1/2 patients with tight safe-wait ceilings breach — "
               "the concrete 'surge is a safety event' finding.")


# --------------------------------------------------------------------------
# tab: live queue (50 real unlabelled patients)
# --------------------------------------------------------------------------
with tab_queue:
    st.subheader("Live queue — 50 patients from the held-out Kaggle test set")
    sample = _load_sample()
    if not sample:
        st.warning("`data/dashboard_sample.csv` not found. Run `python data/make_dashboard_sample.py`.")
    else:
        scored = _score_rows(sample, "sample50", target_coverage)
        a, b, c, d = st.columns(4)
        a.metric("patients", len(scored))
        b.metric("ESI 1–2", int((scored["final_acuity"] <= 2).sum()))
        c.metric("rules floor fired", int(scored["floor_fired"].sum()))
        d.metric("senior review", int(scored["senior_review"].sum()))

        event = st.dataframe(
            scored, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
            column_config={
                "final_acuity": st.column_config.NumberColumn("final ESI"),
                "senior_review": st.column_config.CheckboxColumn("SR"),
                "floor_fired": st.column_config.CheckboxColumn("floor"),
                "chief_complaint": st.column_config.TextColumn("chief complaint", width="large"),
            },
        )
        rows = event.selection.rows
        if rows:
            rec = sample[[i for i, s in enumerate(sample)
                          if s["patient_id"] == scored.iloc[rows[0]]["patient_id"]][0]]
            st.divider()
            st.markdown(f"### Patient `{rec['patient_id']}`")
            with st.expander("Intake record (what the engine receives)"):
                st.json({k: v for k, v in rec.items() if pd.notna(v)})
            render_result(rec, _score_one(rec, target_coverage), key=f"queue_{rec['patient_id']}")
        else:
            st.caption("Select a row to see the full recommendation, conformal set, SHAP drivers, and "
                       "the clinician override form.")
        st.divider()
        _queue_view(sample, scored, capacity=10, label="Live queue — 10 bays")


# --------------------------------------------------------------------------
# tab: new patient (manual intake)
# --------------------------------------------------------------------------
with tab_new:
    st.subheader("New patient — manual intake")
    st.caption("Required: age, sex, mental status, chief complaint. Every vital is individually optional "
               "(blank = not recorded). Routes through the same `score_real_patient()`.")
    with st.form("manual_intake", border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=45.0, step=1.0)
            sex = st.selectbox("Sex", ["M", "F", "other / unknown"])
            mental = st.selectbox("Mental status", MENTAL_STATES)
            history = st.selectbox("Prior record available?", ["unknown", "yes", "no"])
        with c2:
            hr = st.number_input("Heart rate (bpm)", min_value=0, max_value=350, value=None)
            rr = st.number_input("Resp rate (/min)", min_value=0, max_value=90, value=None)
            spo2 = st.number_input("SpO2 (%)", min_value=0, max_value=100, value=None)
            gcs = st.number_input("GCS total", min_value=3, max_value=15, value=None)
        with c3:
            sbp = st.number_input("Systolic BP", min_value=0, max_value=300, value=None)
            dbp = st.number_input("Diastolic BP", min_value=0, max_value=200, value=None)
            temp = st.number_input("Temp (°C)", min_value=25.0, max_value=45.0, value=None, step=0.1)
            pain_na = st.checkbox("Pain: unable to assess")
            pain = st.number_input("Pain score (0–10)", min_value=0, max_value=10, value=None,
                                   disabled=pain_na)
        complaint = st.text_input("Chief complaint (free text)",
                                  placeholder="e.g. anticoagulated, fell and hit head, no LOC")
        conditions = st.multiselect("Known conditions", COMMON_HX)
        submitted = st.form_submit_button("Score patient", icon=":material/vital_signs:", type="primary")

    if submitted:
        rec = {
            "patient_id": "MANUAL", "age": float(age), "sex": sex,
            "mental_status_triage": mental, "heart_rate": hr, "respiratory_rate": rr,
            "systolic_bp": sbp, "diastolic_bp": dbp, "spo2": spo2, "temperature_c": temp,
            "gcs_total": gcs, "pain_score": (-1 if pain_na or pain is None else pain),
            "note": complaint, "chief_complaint_raw": complaint,
            "has_history": {"yes": True, "no": False, "unknown": None}[history],
        }
        for cond in conditions:
            rec["hx_" + cond.replace(" ", "_")] = 1
        st.session_state["manual_rec"] = rec

    if st.session_state.get("manual_rec"):
        rec = st.session_state["manual_rec"]
        st.divider()
        render_result(rec, _score_one(rec, target_coverage), key="manual")


# --------------------------------------------------------------------------
# tab: model validation
# --------------------------------------------------------------------------
with tab_val:
    st.subheader("Model validation — held-out real test set")
    m = _md["metrics"]
    st.caption(f"Trained {_md['trained_at']} · {_md['n_train']:,} train / {_md['n_calibration']:,} "
               f"calibration / {_md['n_test']:,} test (stratified by acuity × age band).")
    k1, k2, k3 = st.columns(3)
    k1.metric("exact accuracy", f"{m['exact_accuracy']:.1%}")
    k2.metric("within one ESI level", f"{m['within_one_level_accuracy']:.1%}")
    k3.metric("binary high-acuity (monotonic aux)", f"{m['binary_high_acuity_accuracy']:.1%}")

    st.markdown("**Confusion matrix** (rows = true, cols = predicted)")
    cm = pd.DataFrame(m["confusion_matrix"],
                      index=[f"true ESI {i}" for i in range(1, 6)],
                      columns=[f"pred ESI {i}" for i in range(1, 6)])
    st.dataframe(cm, width="content")
    st.caption("Errors are almost entirely between adjacent classes (within-one-level ≈ 99.8%).")

    st.markdown("**Split-conformal coverage** (empirical vs. target on the test set)")
    ct = pd.DataFrame(m["coverage_table"]).T
    ct.index = [f"{float(i):.0%} target" for i in ct.index]
    st.dataframe(ct, width="stretch")
    st.info("At the 80% target ≈ 9% of predictions are an **empty set** — no class clears the bar. "
            "Those route to escalate + mandatory senior review, never a silent fall-through.",
            icon=":material/info:")


# --------------------------------------------------------------------------
# tab: audit trail
# --------------------------------------------------------------------------
with tab_audit:
    st.subheader("Audit trail")
    st.caption(f"Append-only JSON-lines — 45 CFR 164.312(b) shape. File: `{os.path.basename(audit.LOG_PATH)}`")
    entries = audit.read_audit_trail()
    top = st.columns([1, 2, 4], vertical_alignment="bottom")
    if top[0].button("Refresh", icon=":material/refresh:"):
        st.rerun()
    if not entries:
        st.info("No audit entries yet. Record a triage decision on the Bus accident, Live queue, or "
                "New patient tab.", icon=":material/inbox:")
    else:
        pids = sorted({e.get("patient_id", "") for e in entries if e.get("patient_id")})
        pick = top[1].selectbox("Filter by patient", ["All patients"] + pids)
        df = pd.DataFrame(entries)
        if pick != "All patients":
            df = df[df["patient_id"] == pick]
        front = [c for c in ("timestamp", "event", "patient_id") if c in df.columns]
        df = df[front + [c for c in df.columns if c not in front]].iloc[::-1]
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(f"{len(df)} of {len(entries)} entries shown.")
