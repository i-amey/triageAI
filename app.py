"""
PatientTriage.ai -- real-data triage dashboard (Streamlit), single screen.

The dashboard is fed by a live arrival stream: any producer that appends
JSON lines to data/live_feed.jsonl (one patient per line, real-schema
fields + an `arrived_at` timestamp). Every new arrival is scored through
engine.real_scorer.score_real_patient() the moment the board's polling
fragment sees it -- there is no separate or simplified scoring path.
Escalation is one-directional: the only way the displayed acuity moves
toward less urgent is a logged clinician override.

Run:  python engine/train_and_persist.py    (once, builds models/)
      streamlit run app.py
      python feed_bus_accident.py           (second terminal -- streams the
                                             mass-casualty scenario into the
                                             live queue in real time)
"""

import datetime
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import altair as alt
import pandas as pd
import streamlit as st

from engine.real_scorer import score_real_patient, load_artifacts
from engine.real_ml_pipeline import HX_COLUMNS
from engine.queue_surge import simulate_queue, SAFE_WAIT_MINUTES
from engine.bus_accident_scenario import BUS_ACCIDENT_PATIENTS
from engine import audit

FEED_PATH = os.path.join(os.path.dirname(__file__), "data", "live_feed.jsonl")
DASHBOARD_SAMPLE = os.path.join(os.path.dirname(__file__), "data", "dashboard_sample.csv")

ESI_LABEL = {1: "Resuscitation", 2: "Emergent", 3: "Urgent", 4: "Less urgent", 5: "Non-urgent"}
ESI_COLOR = {1: "red", 2: "orange", 3: "yellow", 4: "green", 5: "blue"}  # Manchester-style
MENTAL_STATES = ["alert", "confused", "drowsy", "agitated", "unresponsive"]
REASON_CODES = ["clinical_judgment", "additional_history", "system_error", "other"]
COMMON_HX = [c.replace("hx_", "").replace("_", " ") for c in HX_COLUMNS]

st.set_page_config(page_title="PatientTriage.ai", page_icon=":material/emergency:", layout="wide")


# --------------------------------------------------------------------------
# cached model
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the real-data model (trains once if models/ is missing)...")
def _artifacts():
    return load_artifacts()


# --------------------------------------------------------------------------
# live feed I/O
# --------------------------------------------------------------------------
def read_feed() -> list:
    """All arrivals currently in the feed file (tolerant of a partial last
    line while a producer is mid-write)."""
    if not os.path.exists(FEED_PATH):
        return []
    rows = []
    with open(FEED_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def append_to_feed(rec: dict):
    os.makedirs(os.path.dirname(FEED_PATH), exist_ok=True)
    with open(FEED_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def clear_feed():
    if os.path.exists(FEED_PATH):
        open(FEED_PATH, "w").close()
    st.session_state["scores"] = {}
    st.session_state["audited"] = set()
    st.session_state["demo"] = None


# --------------------------------------------------------------------------
# in-app mass-casualty replay
#
# The board polls the feed every 2s; this releases the scripted bus-accident
# patients into that feed one at a time as their scenario minute comes due,
# so arrivals genuinely appear live and the queue/scores recalculate on each
# one -- rather than the whole cohort being present the moment the page opens.
#
# `arrived_at` carries SCENARIO time (demo start + arrival_min minutes), not
# replay wall-clock, so the queue projection reproduces the validated waits
# and breaches from engine/bus_accident_scenario.py at any replay speed.
# --------------------------------------------------------------------------
def start_demo(seconds_per_scenario_minute: float):
    clear_feed()
    st.session_state["demo"] = {
        "scenario_start": datetime.datetime.now(),
        "t0": time.monotonic(),
        "speed": float(seconds_per_scenario_minute),
        "released": [],
        "done": False,
    }


def release_due_arrivals():
    """Append any scripted patients whose arrival time has come. Called at the
    top of every board refresh; cheap and idempotent."""
    demo = st.session_state.get("demo")
    if not demo or demo["done"]:
        return
    elapsed = time.monotonic() - demo["t0"]
    released = set(demo["released"])
    for p in sorted(BUS_ACCIDENT_PATIENTS, key=lambda x: x["arrival_min"]):
        if p["patient_id"] in released:
            continue
        if p["arrival_min"] * demo["speed"] <= elapsed:
            rec = dict(p)
            rec["arrived_at"] = (
                demo["scenario_start"] + datetime.timedelta(minutes=p["arrival_min"])
            ).isoformat()
            append_to_feed(rec)
            released.add(p["patient_id"])
    demo["released"] = sorted(released)
    demo["done"] = len(released) == len(BUS_ACCIDENT_PATIENTS)
    st.session_state["demo"] = demo


def get_score(rec: dict, coverage: float) -> dict:
    """Score-once cache per (patient, coverage); logs the automated
    recommendation to the audit trail the first time it is produced."""
    key = (str(rec.get("patient_id", "?")), coverage)
    scores = st.session_state.setdefault("scores", {})
    if key not in scores:
        note = str(rec.get("note") or rec.get("chief_complaint_raw") or "")
        r = score_real_patient(rec, note=note, target_coverage=coverage,
                               has_history=rec.get("has_history"))
        scores[key] = r
        audited = st.session_state.setdefault("audited", set())
        if key not in audited:
            audit.record_real_recommendation(key[0], r)
            audited.add(key)
    return scores[key]


# --------------------------------------------------------------------------
# render helpers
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
                st.markdown(":orange-badge[deterministic floor applied]")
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
            st.bar_chart(probs, x="ESI", y="probability", height=170, color="#1e88e5")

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
    entry = audit.record_override(
        patient_id=patient_id, system_acuity=r["final_acuity"], override_acuity=clinician_acuity,
        clinician_id=clinician, reason_code=reason_code if is_override else "accepted_recommendation",
        free_text_reason=free_text.strip(),
    )
    st.success(
        f"Appended to the append-only audit trail — system ESI {r['final_acuity']} · "
        f"clinician ESI {clinician_acuity} · **{entry['direction']}** · by {clinician}.",
        icon=":material/verified:",
    )
    st.toast("Audit entry written", icon=":material/check_circle:")


# --------------------------------------------------------------------------
# sidebar -- controls for the whole board
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### PatientTriage.ai")
    st.caption("Real-data ED triage — model trained on 80k encounters")
    st.text_input("Clinician ID", value="RN-DEMO", key="clinician_id")
    st.select_slider(
        "Conformal target coverage", options=[0.80, 0.90, 0.95], value=0.90, key="coverage",
        format_func=lambda x: f"{x:.0%}",
        help="Lower coverage = tighter (sometimes empty) prediction sets; empty sets escalate + require senior review.",
    )
    st.slider("Treatment bays", min_value=2, max_value=20, value=6, key="capacity",
              help="Fixed ED capacity used by the wait/breach projection.")
    st.divider()
    st.markdown("**Mass-casualty demo**")
    _demo = st.session_state.get("demo")
    _total = len(BUS_ACCIDENT_PATIENTS)
    if _demo and not _demo["done"]:
        _n = len(_demo["released"])
        st.progress(_n / _total, text=f"Arriving live — {_n} of {_total}")
        if st.button("Stop replay", icon=":material/stop:", width="stretch"):
            st.session_state["demo"] = None
            st.rerun()
    else:
        if _demo and _demo["done"]:
            st.caption(f"Replay complete — all {_total} arrived. Start again to replay.")
        st.select_slider(
            "Replay speed", options=[2.0, 4.0, 6.0, 10.0], value=4.0, key="demo_speed",
            format_func=lambda s: f"{s:g}s per scenario minute",
            help="Scenario spans 7 minutes of arrivals; at 4s/min the surge builds over ~28s.",
        )
        if st.button("Start bus-accident replay", icon=":material/play_arrow:",
                     width="stretch", type="primary"):
            start_demo(st.session_state["demo_speed"])
            st.rerun()
    st.caption("Clears the queue, then streams the 10 scripted arrivals in one at a time — "
               "each scored on arrival, queue re-projected every 2s.")
    st.divider()
    st.markdown("**Other input**")
    if st.button("Inject 50-patient sample", icon=":material/group_add:", width="stretch"):
        if os.path.exists(DASHBOARD_SAMPLE):
            base = datetime.datetime.now()
            for i, rec in enumerate(pd.read_csv(DASHBOARD_SAMPLE).to_dict("records")):
                rec = {k: v for k, v in rec.items() if pd.notna(v)}
                rec["arrived_at"] = (base + datetime.timedelta(minutes=i)).isoformat()
                append_to_feed(rec)
            st.toast("50 sample patients queued", icon=":material/check_circle:")
        else:
            st.warning("`data/dashboard_sample.csv` not found. Run `python data/make_dashboard_sample.py`.")
    if st.button("Clear queue", icon=":material/delete_sweep:", width="stretch"):
        clear_feed()
        st.toast("Feed cleared", icon=":material/check_circle:")
    st.divider()
    st.markdown("**Jurisdiction:** US / HIPAA")
    st.caption("Audit log follows 45 CFR 164.312(b) (who / when / what, append-only); "
               "6-year retention per 45 CFR 164.316(b)(2)(i) in a real deployment.")
    st.markdown(":red[**Prototype — not a medical device.**]")

try:
    _md = _artifacts()["metadata"]
except Exception as exc:  # models/ missing and no data to train from
    st.error(f"Could not load the model: {exc}\n\nRun `python engine/train_and_persist.py` first.")
    st.stop()


# --------------------------------------------------------------------------
# header + walk-in intake
# --------------------------------------------------------------------------
title_col, intake_col = st.columns([4, 1], vertical_alignment="bottom")
with title_col:
    st.title("PatientTriage.ai — live board")
with intake_col:
    with st.popover(":material/person_add: Add walk-in"):
        with st.form("manual_intake", border=False):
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
                pain = st.number_input("Pain score (0–10)", min_value=0, max_value=10, value=None)
            complaint = st.text_input("Chief complaint (free text)",
                                      placeholder="e.g. anticoagulated, fell and hit head, no LOC")
            conditions = st.multiselect("Known conditions", COMMON_HX)
            if st.form_submit_button("Add to queue", icon=":material/vital_signs:", type="primary"):
                now = datetime.datetime.now()
                rec = {
                    "patient_id": f"WALKIN-{now:%H%M%S}", "age": float(age), "sex": sex,
                    "mental_status_triage": mental, "heart_rate": hr, "respiratory_rate": rr,
                    "systolic_bp": sbp, "diastolic_bp": dbp, "spo2": spo2, "temperature_c": temp,
                    "gcs_total": gcs, "pain_score": (-1 if pain is None else pain),
                    "note": complaint, "chief_complaint_raw": complaint,
                    "has_history": {"yes": True, "no": False, "unknown": None}[history],
                    "arrived_at": now.isoformat(),
                }
                for cond in conditions:
                    rec["hx_" + cond.replace(" ", "_")] = 1
                append_to_feed(rec)
                st.toast(f"{rec['patient_id']} added to the live queue", icon=":material/check_circle:")

st.caption("Arrivals stream in from `data/live_feed.jsonl` and are scored live via `score_real_patient()` — "
           "5-class ML + split-conformal prediction sets + the deterministic safety net, combined one-directionally.")


# --------------------------------------------------------------------------
# the live board -- polls the feed, scores new arrivals, projects the queue
# --------------------------------------------------------------------------
@st.fragment(run_every="2s")
def live_board():
    release_due_arrivals()   # let any scripted arrival whose minute has come into the feed
    feed = read_feed()
    coverage = st.session_state["coverage"]
    capacity = st.session_state["capacity"]

    demo = st.session_state.get("demo")
    if demo and not demo["done"]:
        st.info(f"**Mass-casualty replay running** — {len(demo['released'])} of "
                f"{len(BUS_ACCIDENT_PATIENTS)} arrived. Each new patient is scored on arrival and "
                f"the queue is re-projected every 2 seconds.", icon=":material/emergency:")

    if not feed:
        st.info("Queue is empty. Press **Start bus-accident replay** in the sidebar to watch the "
                "mass-casualty scenario arrive live, add a walk-in above, or inject the "
                "50-patient sample.", icon=":material/airline_seat_flat:")
        return

    new = [rec for rec in feed
           if (str(rec.get("patient_id", "?")), coverage) not in st.session_state.get("scores", {})]
    if new:
        with st.spinner(f"Scoring {len(new)} new arrival(s)..."):
            for rec in new:
                get_score(rec, coverage)
    results = {str(rec["patient_id"]): get_score(rec, coverage) for rec in feed}

    # queue projection under fixed capacity (aging + uncertainty bump)
    class _Rec:
        def __init__(self, pid, t):
            self.patient_id, self.arrival_time = pid, t

    recs = [_Rec(str(rec["patient_id"]),
                 datetime.datetime.fromisoformat(rec["arrived_at"]))
            for rec in feed]
    uncertain = {pid for pid, r in results.items() if r["set_tier"] != "confident"}
    log = simulate_queue(recs, {pid: {"final_acuity": r["final_acuity"]} for pid, r in results.items()},
                         capacity=capacity, uncertain_patients=uncertain)

    waits = [v["wait_time_min"] for v in log.values()]
    breaches = [pid for pid, v in log.items() if v["breached_safe_wait"]]

    with st.container(horizontal=True):
        st.metric("In queue", len(feed), border=True)
        st.metric("ESI 1–2", sum(r["final_acuity"] <= 2 for r in results.values()), border=True)
        st.metric("Rules floor fired", sum(r["rules_floor_fired"] for r in results.values()), border=True)
        st.metric("Senior review", sum(r["requires_senior_review"] for r in results.values()), border=True)
        st.metric("Avg wait", f"{sum(waits) / len(waits):.1f} min", border=True)
        st.metric("Safe-wait breaches", len(breaches), border=True,
                  delta=len(breaches) or None, delta_color="inverse")

    by_pid = {str(rec["patient_id"]): rec for rec in feed}
    frame = pd.DataFrame([{
        "patient_id": pid,
        "arrived": datetime.datetime.fromisoformat(by_pid[pid]["arrived_at"]).strftime("%H:%M"),
        "age": by_pid[pid].get("age"),
        "complaint": str(by_pid[pid].get("note") or by_pid[pid].get("chief_complaint_raw") or "")[:60],
        "ML": r["ml_point_acuity"],
        "set": "{" + ", ".join(map(str, r["prediction_set"])) + "}" if r["prediction_set"] else "{}",
        "tier": r["set_tier"],
        "final ESI": r["final_acuity"],
        "wait (min)": log[pid]["wait_time_min"],
        "breach": log[pid]["breached_safe_wait"],
        "SR": r["requires_senior_review"],
        "floor": r["rules_floor_fired"],
    } for pid, r in results.items()]).sort_values(["final ESI", "arrived"]).reset_index(drop=True)

    table_col, chart_col = st.columns([3, 2])
    with table_col:
        st.markdown("**Live queue** — select a row for the full recommendation")
        event = st.dataframe(
            frame, hide_index=True, width="stretch", height=390,
            on_select="rerun", selection_mode="single-row", key="live_queue_table",
            column_config={
                "final ESI": st.column_config.NumberColumn("final ESI"),
                "SR": st.column_config.CheckboxColumn("SR", help="mandatory senior review"),
                "floor": st.column_config.CheckboxColumn("floor", help="deterministic rules floor fired"),
                "breach": st.column_config.CheckboxColumn("breach", help="projected wait exceeds the safe ceiling"),
            },
        )
    with chart_col:
        st.markdown(f"**Projected waits** — {capacity} bays, aging + uncertainty-aware")
        chart_frame = frame[["patient_id", "wait (min)", "final ESI", "breach"]].copy()
        chart_frame["status"] = chart_frame["breach"].map({True: "breach", False: "within ceiling"})
        chart = (
            alt.Chart(chart_frame)
            .mark_bar()
            .encode(
                x=alt.X("patient_id:N", sort=chart_frame["patient_id"].tolist(), title=None),
                y=alt.Y("wait (min):Q", title="wait to treatment bay (min)"),
                color=alt.Color("status:N", scale=alt.Scale(domain=["within ceiling", "breach"],
                                range=["#2e7d32", "#c62828"]), legend=alt.Legend(title=None, orient="top")),
                tooltip=["patient_id", "final ESI", "wait (min)", "status"],
            ).properties(height=330)
        )
        st.altair_chart(chart)
        st.caption("Safe-wait ceilings (CTAS/ATS style): " +
                   ", ".join(f"ESI{k}={v}m" for k, v in SAFE_WAIT_MINUTES.items()))

    rows = event.selection.rows
    if rows:
        pid = frame.iloc[rows[0]]["patient_id"]
        rec = by_pid[pid]
        st.divider()
        st.markdown(f"### Patient `{pid}`")
        with st.expander("Intake record (what the engine receives)"):
            st.json({k: v for k, v in rec.items() if v is not None})
        render_result(rec, results[pid], key=f"live_{pid}")


live_board()


# --------------------------------------------------------------------------
# secondary panels -- collapsed, off the live path
# --------------------------------------------------------------------------
val_exp = st.expander("Model validation — held-out real test set", icon=":material/analytics:",
                      on_change="rerun")
if val_exp.open:
    with val_exp:
        m = _md["metrics"]
        st.caption(f"Trained {_md['trained_at']} · {_md['n_train']:,} train / {_md['n_calibration']:,} "
                   f"calibration / {_md['n_test']:,} test (stratified by acuity × age band).")
        k1, k2, k3 = st.columns(3)
        k1.metric("exact accuracy", f"{m['exact_accuracy']:.1%}")
        k2.metric("within one ESI level", f"{m['within_one_level_accuracy']:.1%}")
        k3.metric("binary high-acuity (monotonic aux)", f"{m['binary_high_acuity_accuracy']:.1%}")
        left, right = st.columns(2)
        with left:
            st.markdown("**Confusion matrix** (rows = true, cols = predicted)")
            cm = pd.DataFrame(m["confusion_matrix"],
                              index=[f"true ESI {i}" for i in range(1, 6)],
                              columns=[f"pred ESI {i}" for i in range(1, 6)])
            st.dataframe(cm, width="content")
        with right:
            st.markdown("**Split-conformal coverage** (empirical vs. target)")
            ct = pd.DataFrame(m["coverage_table"]).T
            ct.index = [f"{float(i):.0%} target" for i in ct.index]
            st.dataframe(ct, width="stretch")
            st.caption("Empty sets escalate + require senior review, never a silent fall-through.")

audit_exp = st.expander("Audit trail — append-only, 45 CFR 164.312(b) shape", icon=":material/receipt_long:",
                        on_change="rerun")
if audit_exp.open:
    with audit_exp:
        entries = audit.read_audit_trail()
        if not entries:
            st.info("No audit entries yet. Score arrivals or record a triage decision.", icon=":material/inbox:")
        else:
            pids = sorted({e.get("patient_id", "") for e in entries if e.get("patient_id")})
            pick = st.selectbox("Filter by patient", ["All patients"] + pids)
            df = pd.DataFrame(entries)
            if pick != "All patients":
                df = df[df["patient_id"] == pick]
            front = [c for c in ("timestamp", "event", "patient_id") if c in df.columns]
            df = df[front + [c for c in df.columns if c not in front]].iloc[::-1]
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption(f"{len(df)} of {len(entries)} entries shown · file: `{os.path.basename(audit.LOG_PATH)}`")
