"""
PatientTriage.ai -- nurse-facing prototype UI (Streamlit).

Single-file demo front end for the hybrid triage engine. Every recommendation
shown here is produced by engine.hybrid_scorer.hybrid_score() -- there is no
separate or simplified scoring path in the UI (build spec Section 7). Escalation
is one-directional: the only way the displayed acuity moves toward *less* urgent
is an explicit clinician override, written through engine.audit.record_override()
into the append-only audit log. This UI never calls audit.reset_log().

Run:  streamlit run app.py
"""

import os
import sys
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import altair as alt
import pandas as pd
import streamlit as st

from data.schema import PatientRecord, Vitals
from data.synthetic_patients import load_patients
from engine.hybrid_scorer import hybrid_score
from engine.queue_surge import simulate_queue, SAFE_WAIT_MINUTES
from engine import audit

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------
ESI_LABEL = {1: "Resuscitation", 2: "Emergent", 3: "Urgent", 4: "Less urgent", 5: "Non-urgent"}
ESI_COLOR = {1: "red", 2: "orange", 3: "yellow", 4: "green", 5: "green"}  # spec 6b palette
CONSCIOUSNESS_LEVELS = ["alert", "voice", "pain", "unresponsive"]
COMMON_CONDITIONS = [
    "hypertension", "diabetes", "type 2 diabetes", "COPD", "asthma",
    "coronary artery disease", "prior MI", "atrial fibrillation",
    "chronic kidney disease", "hypothyroidism", "bipolar disorder",
]
REASON_CODES = ["clinical_judgment", "additional_history", "system_error", "other"]

st.set_page_config(page_title="PatientTriage.ai", page_icon=":material/emergency:", layout="wide")


# --------------------------------------------------------------------------
# model warm-up + cached bulk scoring
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the ML risk layer (one-time, ~20s)...")
def _warm_model():
    from engine.ml_scorer import get_model
    get_model()
    return True


@st.cache_resource
def _patients():
    records, meta = load_patients()
    return records, meta


@st.cache_data(show_spinner="Scoring the 18-patient validation set...")
def _score_all():
    records, _meta = _patients()
    return {p.patient_id: hybrid_score(p) for p in records}


_warm_model()
RECORDS, META = _patients()
BY_ID = {p.patient_id: p for p in RECORDS}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _esi_heading(acuity: int) -> str:
    return f":{ESI_COLOR[acuity]}[**ESI {acuity} &mdash; {ESI_LABEL[acuity]}**]"


def _patient_to_dict(p: PatientRecord) -> dict:
    return {
        "patient_id": p.patient_id,
        "age_years": p.age_years,
        "age_band": p.age_band.value,
        "sex": p.sex,
        "chief_complaint": p.chief_complaint,
        "vitals": vars(p.vitals),
        "has_prior_history": p.has_prior_history,
        "known_conditions": list(p.known_conditions),
        "self_reported_pain": p.self_reported_pain,
        "observed_distress": p.observed_distress,
        "red_flag_notes": p.red_flag_notes,
        "is_zero_history": p.is_zero_history,
    }


def render_recommendation(patient: PatientRecord, *, context: str) -> dict:
    """The single rendering path for a hybrid_score() result. `context` keeps
    widget keys distinct between the synthetic and manual intake tabs."""
    result = hybrid_score(patient)  # <-- the ONLY scoring call in the whole UI

    # ---- escalation / senior-review banners (reserved for genuinely low confidence) ----
    if result["escalated_for_uncertainty"]:
        st.warning(
            f"**Auto-escalated one ESI level for uncertainty.** {result['escalation_reason']}",
            icon=":material/keyboard_double_arrow_up:",
        )
    if result["requires_senior_review"]:
        st.error(
            f"**Senior clinician review required before disposition.** Combined confidence "
            f"{result['confidence']:.0%} is below the review threshold &mdash; the system is "
            f"signalling that it does not know.",
            icon=":material/gpp_maybe:",
        )

    # ---- headline: acuity + confidence (confidence is never hidden) ----
    with st.container(border=True):
        left, right = st.columns([2, 3], vertical_alignment="center")
        with left:
            st.markdown(f"## {_esi_heading(result['final_acuity'])}")
            st.markdown(
                f":{ESI_COLOR[result['final_acuity']]}-badge[ESI {result['final_acuity']}] "
                f":gray-badge[patient {patient.patient_id}]"
                + (" :violet-badge[zero prior history]" if result["is_zero_history"] else "")
            )
        with right:
            st.metric("Combined confidence", f"{result['confidence']:.0%}")
            st.progress(
                result["confidence"],
                text="ml confidence x data completeness x layer agreement x history penalty",
            )
            st.caption(
                f"rules layer &rarr; ESI {result['rules_acuity']} &nbsp;|&nbsp; "
                f"ML layer &rarr; ESI {result['ml_acuity']} &nbsp;|&nbsp; "
                f"final = min(rules, ml), then one-directional uncertainty escalation"
            )

    # ---- side-by-side rationale ----
    with st.expander("Decision rationale &mdash; both layers, side by side", expanded=False):
        rcol, mcol = st.columns(2)
        with rcol:
            st.markdown("**Rules safety net** &mdash; deterministic, ESI-v5 style")
            st.markdown(f"&rarr; ESI **{result['rules_acuity']}**")
            for reason in result["rules_reasons"]:
                st.markdown(f"- {reason}")
        with mcol:
            st.markdown("**ML risk layer** &mdash; vitals / demographics / completeness, blind to free text")
            peak = max(result["ml_probabilities"].values())
            st.markdown(f"&rarr; ESI **{result['ml_acuity']}** &nbsp; (peak class probability {peak:.0%})")
            prob_df = pd.DataFrame(
                {
                    "ESI": [str(k) for k in sorted(result["ml_probabilities"])],
                    "probability": [result["ml_probabilities"][k] for k in sorted(result["ml_probabilities"])],
                }
            )
            st.bar_chart(prob_df, x="ESI", y="probability", height=220)
        st.caption(
            "The two layers are computed independently (build spec Section 7). Neither can talk the "
            "other *down*: the combiner takes the more urgent of the two, and low confidence only ever "
            "escalates further."
        )

    _render_decision_form(patient, result, context=context)
    return result


def _render_decision_form(patient: PatientRecord, result: dict, *, context: str) -> None:
    st.markdown("#### Clinician decision")
    clinician_id = (st.session_state.get("clinician_id") or "RN-DEMO").strip() or "RN-DEMO"

    with st.form(f"decision_{context}", border=True):
        decision = st.segmented_control(
            "Disposition",
            ["Accept recommendation", "Override"],
            default="Accept recommendation",
            key=f"dec_{context}",
        )
        c1, c2 = st.columns(2)
        with c1:
            override_acuity = st.selectbox(
                "Override to",
                [1, 2, 3, 4, 5],
                index=result["final_acuity"] - 1,
                format_func=lambda n: f"ESI {n} — {ESI_LABEL[n]}",
                key=f"ovr_{context}",
            )
        with c2:
            reason_code = st.selectbox("Reason code", REASON_CODES, key=f"rc_{context}")
        free_text = st.text_area(
            "Reason (free text &mdash; required for any override that reduces urgency)",
            key=f"ft_{context}",
            placeholder="Bedside findings, additional history, why the model is wrong here...",
        )
        submitted = st.form_submit_button("Record triage decision", icon=":material/save:", type="primary")

    if not submitted:
        return

    is_override = decision == "Override"
    clinician_acuity = int(override_acuity) if is_override else result["final_acuity"]

    # one-directional guard: moving toward LESS urgent must be an explicit, reasoned override
    if clinician_acuity > result["final_acuity"] and (not is_override or not free_text.strip()):
        st.error(
            "Reducing urgency below the system recommendation requires an explicit override "
            "with a documented reason. Nothing was written to the audit log.",
            icon=":material/block:",
        )
        return

    audit.record_recommendation(result)  # the system's recommendation, logged as a pair with the decision
    entry = audit.record_override(
        patient_id=patient.patient_id,
        system_acuity=result["final_acuity"],
        override_acuity=clinician_acuity,
        clinician_id=clinician_id,
        reason_code=reason_code if is_override else "accepted_recommendation",
        free_text_reason=free_text.strip(),
    )
    st.toast(f"Audit entry written: {entry['direction']} for {patient.patient_id}", icon=":material/check_circle:")
    st.success(
        f"Appended to the audit trail &mdash; system ESI {result['final_acuity']} - "
        f"clinician ESI {clinician_acuity} - direction **{entry['direction']}** - by {clinician_id}. "
        f"See the **Audit trail** tab.",
        icon=":material/verified:",
    )


# --------------------------------------------------------------------------
# tab: triage assistant
# --------------------------------------------------------------------------
def _manual_entry_form():
    with st.form("manual_entry", border=True):
        st.markdown("**Intake &mdash; manual entry**")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=40.0, step=1.0)
            sex = st.selectbox("Sex", ["M", "F", "other / unknown"])
            has_hx = st.checkbox("Has prior EHR history on file")
        with c2:
            hr = st.number_input("Heart rate (bpm)", min_value=0, max_value=350, value=None,
                                 help="leave blank if not recorded at intake")
            rr = st.number_input("Resp rate (/min)", min_value=0, max_value=90, value=None,
                                 help="leave blank if not recorded at intake")
            spo2 = st.number_input("SpO2 (%)", min_value=0, max_value=100, value=None,
                                   help="leave blank if not recorded at intake")
        with c3:
            sbp = st.number_input("Systolic BP (mmHg)", min_value=0, max_value=300, value=None,
                                  help="leave blank if not recorded at intake")
            temp = st.number_input("Temp (C)", min_value=25.0, max_value=45.0, value=None, step=0.1,
                                   help="leave blank if not recorded at intake")
            consciousness = st.selectbox("Consciousness (AVPU)", CONSCIOUSNESS_LEVELS)
        complaint = st.text_input("Chief complaint", placeholder="e.g. crushing chest pain radiating to left arm")
        conditions = st.multiselect("Known conditions", COMMON_CONDITIONS, accept_new_options=True)
        p1, p2 = st.columns(2)
        with p1:
            self_pain = st.number_input("Self-reported pain (0-10)", min_value=0, max_value=10, value=None,
                                        help="leave blank if the patient gave no rating")
        with p2:
            distress = st.text_input("Observed distress (nurse free text)",
                                     placeholder="e.g. diaphoretic, guarding abdomen")
        red_flags = st.text_input("Explicit red-flag notes", placeholder="anything the nurse flags outright")
        submitted = st.form_submit_button("Score patient", icon=":material/vital_signs:", type="primary")

    if submitted:
        st.session_state["manual_patient"] = PatientRecord(
            patient_id="MANUAL",
            age_years=float(age),
            sex=sex,
            chief_complaint=complaint or "",
            vitals=Vitals(
                heart_rate=hr,
                resp_rate=rr,
                systolic_bp=sbp,
                spo2=spo2,
                temp_c=temp,
                consciousness=consciousness,
                pain_score=self_pain,
            ),
            arrival_time=datetime.datetime.now(),
            has_prior_history=bool(has_hx),
            known_conditions=list(conditions),
            self_reported_pain=self_pain,
            observed_distress=distress or None,
            red_flag_notes=red_flags or None,
        )
    return st.session_state.get("manual_patient")


def tab_triage():
    st.subheader("Triage assistant")
    source = st.segmented_control(
        "Intake source",
        ["Synthetic patient", "Manual entry"],
        default="Synthetic patient",
        key="intake_source",
    ) or "Synthetic patient"

    if source == "Manual entry":
        patient = _manual_entry_form()
        if patient is None:
            st.info("Fill in the intake form and submit to generate a recommendation.")
            return
        context = "manual"
    else:
        pid = st.selectbox(
            "Synthetic validation patient",
            [p.patient_id for p in RECORDS],
            format_func=lambda i: (
                f"{i}  -  {BY_ID[i].age_years:g}y {BY_ID[i].age_band.value}  -  "
                f"{BY_ID[i].chief_complaint[:64]}"
            ),
            key="syn_pick",
        )
        patient = BY_ID[pid]
        context = "synthetic"
        with st.expander("Intake record (what the engine receives)", expanded=False):
            st.json(_patient_to_dict(patient))

    st.divider()
    render_recommendation(patient, context=context)


# --------------------------------------------------------------------------
# tab: queue & surge
# --------------------------------------------------------------------------
def _queue_kpis(container, label: str, log: dict) -> None:
    waits = [v["wait_time_min"] for v in log.values()]
    breaches = [pid for pid, v in log.items() if v["breached_safe_wait"]]
    with container, st.container(border=True):
        st.markdown(f"**{label}**")
        a, b, c = st.columns(3)
        a.metric("avg wait", f"{sum(waits) / len(waits):.1f} min")
        b.metric("max wait", f"{max(waits):.0f} min")
        c.metric("ceiling breaches", len(breaches))
        st.caption("breached safe wait: " + (", ".join(breaches) if breaches else "none"))


def _wait_frame(log: dict, scenario: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "patient": pid,
                "wait_min": v["wait_time_min"],
                "acuity": v["acuity"],
                "status": "breach" if v["breached_safe_wait"] else "within ceiling",
                "scenario": scenario,
            }
            for pid, v in log.items()
        ]
    )


def _wait_chart(df: pd.DataFrame, title: str):
    order = df.sort_values(["acuity", "patient"])["patient"].tolist()
    return (
        alt.Chart(df, title=title)
        .mark_bar()
        .encode(
            x=alt.X("patient:N", sort=order, title="patient (sorted by acuity)"),
            y=alt.Y("wait_min:Q", title="wait to treatment bay (min)"),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["within ceiling", "breach"], range=["#2e7d32", "#c62828"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["patient", "acuity", "wait_min", "status"],
        )
        .properties(height=300)
    )


def tab_queue():
    results = _score_all()
    st.subheader("Queue & surge simulation")
    st.caption(
        "Same 18 patients, same 10 treatment bays. Surge compresses every arrival into a "
        "one-third-length window (3x arrival rate). Safe-wait ceilings (CTAS/ATS style): "
        + ", ".join(f"ESI{k} = {v} min" for k, v in SAFE_WAIT_MINUTES.items()) + "."
    )

    normal = simulate_queue(RECORDS, results, capacity=10, time_compression=1.0)
    surge = simulate_queue(RECORDS, results, capacity=10, time_compression=1.0 / 3.0)

    k1, k2 = st.columns(2)
    _queue_kpis(k1, "Normal shift (10 bays)", normal)
    _queue_kpis(k2, "3x surge (same 10 bays)", surge)

    ch1, ch2 = st.columns(2)
    ch1.altair_chart(_wait_chart(_wait_frame(normal, "normal"), "Normal shift"))
    ch2.altair_chart(_wait_chart(_wait_frame(surge, "3x surge"), "3x surge"))

    surge_breaches = [pid for pid, v in surge.items() if v["breached_safe_wait"]]
    if "P17" in surge_breaches:
        st.info(
            "Under surge, the ESI-1 stroke patient **P17** (0-minute wait ceiling) breaches its safe "
            "wait. That is the clearest evidence that surge mode is a genuine safety event, not just a "
            "throughput problem &mdash; the strongest single data point for the business proposal.",
            icon=":material/full_stacked_bar_chart:",
        )

    if st.button("Write all 18 recommendations to the audit trail", icon=":material/playlist_add_check:"):
        for r in results.values():
            audit.record_recommendation(r)
        st.toast("18 recommendation entries appended", icon=":material/check:")


# --------------------------------------------------------------------------
# tab: audit trail
# --------------------------------------------------------------------------
def tab_audit():
    st.subheader("Audit trail")
    st.caption(
        "Append-only JSON-lines log &mdash; 45 CFR 164.312(b) audit-control shape (who / when / what). "
        f"A real deployment retains it 6 years per 45 CFR 164.316(b)(2)(i). File: `{os.path.basename(audit.LOG_PATH)}`"
    )

    entries = audit.read_audit_trail()
    top = st.columns([1, 2, 3], vertical_alignment="bottom")
    if top[0].button("Refresh", icon=":material/refresh:"):
        st.rerun()

    if not entries:
        st.info(
            "No audit entries yet. Record a triage decision on the **Triage assistant** tab, or use "
            "the bulk button on the **Queue & surge** tab.",
            icon=":material/inbox:",
        )
        return

    pids = sorted({e.get("patient_id", "") for e in entries if e.get("patient_id")})
    pick = top[1].selectbox("Filter by patient", ["All patients"] + pids)

    df = pd.DataFrame(entries)
    if pick != "All patients":
        df = df[df["patient_id"] == pick]
    df = df.iloc[::-1]  # newest first

    front = [c for c in ("timestamp", "event", "patient_id") if c in df.columns]
    df = df[front + [c for c in df.columns if c not in front]]

    st.dataframe(df, hide_index=True)
    st.caption(f"{len(df)} of {len(entries)} total entr{'y' if len(entries) == 1 else 'ies'} shown.")


# --------------------------------------------------------------------------
# sidebar + layout
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### PatientTriage.ai")
    st.caption("Hybrid ED triage assistant &mdash; working prototype")
    st.text_input("Clinician ID", value="RN-DEMO", key="clinician_id")
    st.divider()
    st.markdown("**Jurisdiction:** US / HIPAA")
    st.caption(
        "Audit log follows 45 CFR 164.312(b) (who / when / what, append-only); 6-year retention "
        "per 45 CFR 164.316(b)(2)(i) in a real deployment."
    )
    st.divider()
    st.markdown(
        ":red[**Prototype &mdash; not a medical device.**] The ML layer is trained on synthetic data "
        "and is not clinically validated. This demonstrates the scoring mechanism only."
    )

st.title("PatientTriage.ai")
st.caption(
    "Rules safety net + ML risk layer, combined by min() with a confidence-driven, one-directional "
    "escalation. Deliberately biased toward escalation under uncertainty."
)

tab1, tab2, tab3 = st.tabs(["Triage assistant", "Queue & surge", "Audit trail"])
with tab1:
    tab_triage()
with tab2:
    tab_queue()
with tab3:
    tab_audit()
