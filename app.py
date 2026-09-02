"""
PatientTriage.ai -- real-data triage dashboard (Streamlit).

The dashboard is fed by a live arrival stream: any producer that appends
JSON lines to data/live_feed.jsonl (one patient per line, real-schema
fields + an `arrived_at` timestamp). Every new arrival is scored through
engine.real_scorer.score_real_patient() the moment the board's polling
fragment sees it -- there is no separate or simplified scoring path.
Escalation is one-directional: the only way the displayed acuity moves
toward less urgent is a logged clinician override.

Five tabs, one job each:
  Live board          the curated queue -- one row per patient, features + score
  New patient         intake for every field the engine actually reads
  Mass-casualty demo  the bus-accident replay, 10 to 40 casualties
  Model & validation  held-out test-set metrics, confusion matrix, coverage
  Audit trail         the append-only log

Run:  python engine/train_and_persist.py    (once, builds models/)
      streamlit run app.py
      python feed_bus_accident.py           (optional second terminal -- streams
                                             the scripted scenario from outside)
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

from data.schema import AgeBand
from engine.real_scorer import score_real_patient, load_artifacts
from engine.real_ml_pipeline import (HX_COLUMNS, FEATURE_COLUMNS, row_to_feature_dict,
                                     classify_gcs)
from engine.thresholds import (VitalStatus, classify_heart_rate, classify_resp_rate,
                               classify_spo2, classify_sbp, classify_temp)
from engine.nlp_assertion import (SYMPTOM_TARGET_PHRASES, NOTE_EXAMPLES,
                                  extract_asserted_symptoms, naive_regex_baseline)
from engine.queue_surge import (simulate_queue, simulate_deterioration_trigger,
                                SAFE_WAIT_MINUTES)
from engine.bus_accident_scenario import BUS_ACCIDENT_PATIENTS
from engine import audit

FEED_PATH = os.path.join(os.path.dirname(__file__), "data", "live_feed.jsonl")
DASHBOARD_SAMPLE = os.path.join(os.path.dirname(__file__), "data", "dashboard_sample.csv")

ESI_LABEL = {1: "Resuscitation", 2: "Emergent", 3: "Urgent", 4: "Less urgent", 5: "Non-urgent"}

# The standard triage tag code (Manchester / START), which ED staff already read
# off a board without thinking. One rule governs colour on this page: these five
# hues encode CLINICAL SEVERITY and nothing else. The ESI band is the canonical
# scale; the only other things allowed to borrow the ramp are statements that
# feed it -- a per-vital classification from engine/thresholds.py (the same
# age-stratified bands that drive the deterministic floor) and an asserted
# red flag in the note. Anything that is not a severity statement -- primary
# buttons, the deterministic-floor marker, "decision recorded", replay status --
# is violet (the system acted) or gray (neutral). The same hexes are declared in
# .streamlit/config.toml so badges, alerts and charts agree.
ESI_COLOR = {1: "red", 2: "orange", 3: "yellow", 4: "green", 5: "blue"}
ESI_HEX = {1: "#E8102F", 2: "#FF7A00", 3: "#FFD500", 4: "#00B140", 5: "#0072CE"}
VIOLET = "#7C1FFF"        # "the system acted" -- never an acuity
INK = "#170A38"           # near-black, used for chart rules and breach outlines

MENTAL_STATES = ["alert", "confused", "drowsy", "agitated", "unresponsive"]
REASON_CODES = ["clinical_judgment", "additional_history", "system_error", "other"]
COMMON_HX = [c.replace("hx_", "").replace("_", " ") for c in HX_COLUMNS]

# Utilisation / comorbidity counts the model reads (real_ml_pipeline.FEATURE_COLUMNS).
UTILISATION_FIELDS = [
    ("num_prior_ed_visits_12m", "Prior ED visits (12 mo)"),
    ("num_prior_admissions_12m", "Prior admissions (12 mo)"),
    ("num_active_medications", "Active medications"),
    ("num_comorbidities", "Recorded comorbidities"),
]

MAX_CASUALTIES = 40       # ceiling for the mass-casualty replay
SURGE_WINDOW_MIN = 25     # scenario minutes the full surge arrives over

# Column widths for the curated queue table -- header and rows share them so
# the board reads as a table rather than a stack of cards.
QUEUE_COLS = [1.7, 1.6, 3.1, 3.3, 2.4, 1.9, 1.1]
QUEUE_HEADERS = ["acuity", "patient", "presentation", "vitals at triage",
                 "model", "projected wait", ""]
QUEUE_FILTERS = ["All", "ESI 1-2", "Breaching", "Senior review", "Rules floor", "Re-assessed"]

# Vitals the age-stratified bands in engine/thresholds.py can classify, with the
# sweep bounds used to read each band back out of the module (see normal_band).
# The ranges themselves are NOT restated here -- that is the whole point.
VITAL_CLASSIFIERS = {
    "heart_rate": (classify_heart_rate, "bpm", 20.0, 260.0, 1.0),
    "respiratory_rate": (classify_resp_rate, "/min", 4.0, 80.0, 1.0),
    "spo2": (classify_spo2, "%", 50.0, 100.0, 1.0),
    "systolic_bp": (classify_sbp, "mmHg", 40.0, 260.0, 1.0),
    "temperature_c": (classify_temp, "°C", 30.0, 43.0, 0.1),
}

# Features row_to_feature_dict() computes rather than reads straight off the
# record -- the ones a hand-entered walk-in would otherwise be missing.
DERIVED_FEATURES = {
    "is_pediatric", "is_adolescent", "is_geriatric", "hr_to_age_ratio",
    "gcs_severity", "pain_score_clean", "pain_score_missing", "mental_status_severity",
}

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
    st.session_state["selected_pid"] = None
    # Session bookkeeping keyed by patient_id must die with the queue --
    # otherwise a fresh replay re-uses BUS05's old re-assessment, and breaches
    # for re-used ids would never be logged again.
    st.session_state["reassessed"] = {}
    st.session_state["breach_logged"] = set()


# --------------------------------------------------------------------------
# in-app mass-casualty replay
#
# The board polls the feed every 2s; this releases the roster's patients into
# that feed one at a time as their scenario minute comes due, so arrivals
# genuinely appear live and the queue/scores recalculate on each one -- rather
# than the whole cohort being present the moment the page opens.
#
# `arrived_at` carries SCENARIO time (demo start + arrival_min minutes), not
# replay wall-clock, so the queue projection reproduces the validated waits
# and breaches from engine/bus_accident_scenario.py at any replay speed.
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def surge_pool() -> list:
    """Real encounters used to scale the replay past the 10 scripted
    casualties: rows of data/dashboard_sample.csv, the same real schema, scored
    through the same score_real_patient(). Nothing here is synthetic and
    nothing bypasses the engine."""
    if not os.path.exists(DASHBOARD_SAMPLE):
        return []
    df = pd.read_csv(DASHBOARD_SAMPLE)
    return [{k: v for k, v in rec.items() if pd.notna(v)} for rec in df.to_dict("records")]


def build_roster(total: int) -> list:
    """Replay roster: the scripted cohort first (minutes 0-7, exactly as
    engine/bus_accident_scenario.py defines it -- 9 bus casualties plus the
    deliberate incidental walk-in), then real sample encounters spread across
    the rest of the window, up to `total` patients."""
    roster = [dict(p) for p in sorted(BUS_ACCIDENT_PATIENTS, key=lambda p: p["arrival_min"])]
    pool = surge_pool()[:max(0, total - len(roster))]
    wave_end = roster[-1]["arrival_min"]
    span = max(1, SURGE_WINDOW_MIN - wave_end)
    for i, src in enumerate(pool):
        rec = dict(src)
        rec["source_patient_id"] = rec.get("patient_id")
        rec["patient_id"] = f"SURGE-{i + 1:02d}"
        rec["arrival_min"] = wave_end + 1 + round(i * span / max(1, len(pool)))
        roster.append(rec)
    return roster


def start_demo(seconds_per_scenario_minute: float, roster: list):
    clear_feed()
    st.session_state["demo"] = {
        "scenario_start": datetime.datetime.now(),
        "t0": time.monotonic(),
        "speed": float(seconds_per_scenario_minute),
        "roster": roster,
        "released": [],
        "done": False,
    }


def release_due_arrivals():
    """Append any rostered patient whose arrival time has come. Called at the
    top of every board refresh; cheap and idempotent."""
    demo = st.session_state.get("demo")
    if not demo or demo["done"]:
        return
    elapsed = time.monotonic() - demo["t0"]
    released = set(demo["released"])
    for p in demo["roster"]:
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
    demo["done"] = len(released) == len(demo["roster"])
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


def esi_tag(n: int) -> str:
    """Short form for the queue table, where the row is already narrow."""
    return f":{ESI_COLOR[n]}-badge[**ESI {n}**]"


def triage_key():
    """The colour key, rendered wherever the board needs to state its code."""
    for n in range(1, 6):
        st.markdown(f"{esi_badge(n)} &nbsp;:gray-badge[≤ {SAFE_WAIT_MINUTES[n]} min]")


# --------------------------------------------------------------------------
# Phase 1 -- vitals range checking, straight out of engine/thresholds.py
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def normal_band(field: str, age: float, has_copd: bool = False):
    """The NORMAL range for one vital at this age, read back out of
    engine/thresholds.py by sweeping its own classifier. The bands are never
    restated in the UI, so they cannot drift from the module the deterministic
    safety floor actually uses."""
    fn, _, lo, hi, step = VITAL_CLASSIFIERS[field]
    band = AgeBand.from_age(age)
    kwargs = {"has_copd": has_copd} if field == "spo2" else {}
    ok, v = [], lo
    while v <= hi:
        if fn(v, age, band, **kwargs) == VitalStatus.NORMAL:
            ok.append(round(v, 1))
        v = round(v + step, 1)
    return (min(ok), max(ok)) if ok else None


def vital_status(field: str, value, age: float, has_copd: bool = False) -> VitalStatus:
    fn, _, _, _, _ = VITAL_CLASSIFIERS[field]
    kwargs = {"has_copd": has_copd} if field == "spo2" else {}
    return fn(value, age, AgeBand.from_age(age), **kwargs)


def vital_flag(container, field: str, value, age: float, has_copd: bool = False):
    """Inline, per-field range feedback rendered directly under the input it
    belongs to. Never blocking: a genuinely critical vital is out of range by
    definition, and refusing the entry would be the unsafe behaviour."""
    if value is None:
        return
    status = vital_status(field, value, age, has_copd)
    if status in (VitalStatus.NORMAL, VitalStatus.MISSING):
        return
    band_name = AgeBand.from_age(age).value
    rng = normal_band(field, age, has_copd)
    unit = VITAL_CLASSIFIERS[field][1]
    if status == VitalStatus.CRITICAL:
        container.markdown(f":red-badge[:material/priority_high: critical for {band_name}]")
    else:
        container.markdown(f":orange-badge[:material/warning: outside {band_name} band]")
    if rng:
        container.caption(f"{band_name} normal {rng[0]:g}–{rng[1]:g} {unit}")


def gcs_flag(container, gcs, age: float):
    """GCS has its own severity mapping in real_ml_pipeline.classify_gcs (it is
    a model feature, not a threshold band) -- reuse that rather than a second
    rule."""
    if gcs is None:
        return
    sev = classify_gcs(float(gcs), AgeBand.from_age(age).value)
    if sev >= 2:
        container.markdown(":red-badge[:material/priority_high: GCS severity 2]")
        container.caption("critical GCS for this age band — the floor sends GCS ≤ 8 "
                          "straight to ESI 1")
    elif sev == 1:
        container.markdown(":orange-badge[:material/warning: GCS severity 1]")


# --------------------------------------------------------------------------
# Phase 2 -- span highlighting for the regex-vs-ConText comparison
#
# Only the LOCATION of a span is computed here. Whether a phrase counts as
# clinically present is decided entirely by engine/nlp_assertion.py --
# extract_asserted_symptoms() and naive_regex_baseline() -- which this panel
# calls directly. No matching logic is reimplemented in the UI layer.
# --------------------------------------------------------------------------
def _phrase_styles(text: str, style_for) -> dict:
    """{phrase: style} for every target phrase that occurs in `text`, where
    style_for(symptom_key) returns a badge colour or None to leave it plain."""
    low = text.lower()
    out = {}
    for symptom, phrases in SYMPTOM_TARGET_PHRASES.items():
        style = style_for(symptom)
        if not style:
            continue
        for phrase in phrases:
            if phrase in low:
                out[phrase] = style
    return out


def highlight_spans(text: str, styles: dict) -> str:
    """Wrap each styled phrase as an inline badge. Longest phrase first so
    'suicidal ideation' is not shredded by 'suicidal'."""
    low = text.lower()
    taken = [False] * len(low)
    marks = []
    for phrase in sorted(styles, key=len, reverse=True):
        start = low.find(phrase)
        while start != -1:
            end = start + len(phrase)
            if not any(taken[start:end]):
                taken[start:end] = [True] * (end - start)
                marks.append((start, end, styles[phrase]))
            start = low.find(phrase, end)
    out, cursor = [], 0
    for start, end, style in sorted(marks):
        out.append(text[cursor:start].replace("[", "(").replace("]", ")"))
        out.append(f":{style}-badge[{text[start:end]}]")
        cursor = end
    out.append(text[cursor:].replace("[", "(").replace("]", ")"))
    return "".join(out)


@st.cache_data(show_spinner="Re-running the chief_complaint_raw comparison...")
def corpus_disagreements():
    """The chief_complaint_raw analysis engine/nlp_assertion.py's __main__ already
    produces, run here over the same corpus so the panel shows the real finding
    rather than a retelling of it."""
    from collections import Counter
    col = pd.read_csv(os.path.join(os.path.dirname(__file__), "data", "chief_complaints.csv"))
    col = col["chief_complaint_raw"].dropna().astype(str)
    texts = sorted(set(col))
    counts, examples = Counter(), {}
    for text in texts:
        ctx = extract_asserted_symptoms(text)
        for key, baseline_pred in naive_regex_baseline(text).items():
            if ctx.get(key, {}).get("present", False) != baseline_pred:
                kind = "ConText suppresses" if baseline_pred else "ConText adds"
                counts[(key, kind)] += 1
                examples.setdefault((key, kind), text)
    rows = [{"symptom": k, "disagreement": kind, "n": n, "example": examples[(k, kind)][:90]}
            for (k, kind), n in counts.most_common()]
    return {"n_rows": len(col), "n_distinct": len(texts),
            "total": sum(counts.values()), "rows": rows}


@st.cache_data(show_spinner=False)
def note_example_scores():
    """The 6/6 vs 3/6 nurse-note comparison from the same __main__, over
    engine/nlp_assertion.py's own NOTE_EXAMPLES."""
    rows, ok_ctx, ok_base = [], 0, 0
    for note, symptom, expected in NOTE_EXAMPLES:
        c = extract_asserted_symptoms(note).get(symptom, {}).get("present", False)
        b = naive_regex_baseline(note).get(symptom, False)
        ok_ctx += c == expected
        ok_base += b == expected
        rows.append({"nurse note": note, "symptom": symptom, "clinically present": expected,
                     "pyConTextNLP": c, "naive regex": b})
    return rows, ok_ctx, ok_base, len(NOTE_EXAMPLES)


def assertion_panel(rec: dict, *, key: str):
    """Side by side: the spans a naive regex baseline calls positive, against the
    spans pyConTextNLP still asserts after negation / historical / family
    handling. Both sides call engine/nlp_assertion.py directly."""
    candidates = [("nurse note", str(rec.get("note") or "")),
                  ("chief_complaint_raw", str(rec.get("chief_complaint_raw") or ""))]
    candidates = [(lbl, txt) for lbl, txt in candidates if txt.strip()]
    if not candidates:
        st.caption("No free text recorded for this patient.")
        return
    labels = [lbl for lbl, _ in candidates]
    pick = st.segmented_control("Text field", labels, default=labels[0],
                                key=f"assert_field_{key}", label_visibility="collapsed")
    text = dict(candidates)[pick or labels[0]]

    ctx = extract_asserted_symptoms(text)
    base = naive_regex_baseline(text)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Naive regex baseline** — phrase appears anywhere")
            st.markdown(highlight_spans(text, _phrase_styles(
                text, lambda s: "red" if base.get(s) else None)))
            hits = [s for s, v in base.items() if v]
            st.caption(f"{len(hits)} red flag(s) asserted: " + (", ".join(hits) or "none"))
    with right:
        with st.container(border=True):
            st.markdown("**pyConTextNLP** — after negation / historical / family scope")
            def ctx_style(symptom):
                if symptom not in ctx:
                    return "gray" if base.get(symptom) else None
                d = ctx[symptom]
                if not d["present"]:
                    return "gray"
                return "orange" if d["uncertain"] else "red"
            st.markdown(highlight_spans(text, _phrase_styles(text, ctx_style)))
            kept = [s for s, d in ctx.items() if d["present"]]
            st.caption(f"{len(kept)} red flag(s) asserted: " + (", ".join(kept) or "none"))

    rows = []
    for symptom in sorted(set(base) | set(ctx)):
        b = bool(base.get(symptom))
        c = bool(ctx.get(symptom, {}).get("present", False))
        if not (b or c):
            continue
        rows.append({"symptom": symptom, "naive regex": b, "pyConTextNLP": c,
                     "uncertain (still escalates)": bool(ctx.get(symptom, {}).get("uncertain", False)),
                     "agree": b == c})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Red = asserted present · orange = hedged, which still escalates by design · "
        "gray = matched but scoped out by negation, history or family. This panel reports "
        "the disagreement; it does not change what the rules engine fires on."
    )


# --------------------------------------------------------------------------
# Phase 3 -- which layer drove resolve_acuity(), and re-assessment
# --------------------------------------------------------------------------
def decision_path(r: dict):
    """Reconstruct, from score_real_patient()'s own return values, which layer
    actually set the final acuity. resolve_acuity() takes min(ml point, set
    members, rules floor) as the base, then uncertainty escalates one further
    level -- so the driving layer is whichever one equals the base."""
    base = r["base_acuity"]
    set_min = min(r["prediction_set"]) if r["prediction_set"] else None
    drivers = []
    if r["ml_point_acuity"] == base:
        drivers.append("ML point")
    if set_min == base:
        drivers.append("conformal set")
    if r["rules_acuity"] == base:
        drivers.append("rules floor")

    steps = [
        ("ML point prediction", f"ESI {r['ml_point_acuity']}", "ML point" in drivers),
        (f"Conformal set ({r['set_tier']})",
         "{" + ", ".join(map(str, r["prediction_set"])) + "}" if r["prediction_set"] else "empty",
         "conformal set" in drivers),
        ("Deterministic rules floor", f"ESI {r['rules_acuity']}", "rules floor" in drivers),
        ("Uncertainty escalation",
         f"ESI {base} → {r['final_acuity']}" if r["escalated_for_uncertainty"] else "not applied",
         bool(r["escalated_for_uncertainty"])),
    ]
    with st.container(border=True):
        st.markdown("**Decision path** — `resolve_acuity()` takes the most urgent of the three "
                    "layers, then uncertainty may escalate one level further. Never the reverse.")
        cols = st.columns(len(steps) + 1)
        for col, (label, value, drove) in zip(cols, steps):
            col.caption(label)
            col.markdown(f"**{value}**")
            col.markdown(":violet-badge[:material/arrow_forward: drove the result]" if drove
                         else ":gray-badge[no effect]")
        cols[-1].caption("Final acuity")
        cols[-1].markdown(f"## {esi_tag(r['final_acuity'])}")
        cols[-1].markdown(f":gray[{ESI_LABEL[r['final_acuity']]}]")
        if r["requires_senior_review"]:
            cols[-1].markdown(":red-badge[:material/gpp_maybe: senior review]")


def log_wait_breaches(log: dict, capacity: int):
    """demo.py writes a wait_time_exceeded reassessment trigger for every
    safe-wait breach; the live board now does the same, so a breach shown on
    screen is also a record in the trail. Once per patient per queue -- the
    fragment reruns every 2 seconds and the trail is append-only. The acuity
    does not change (old == new): the entry records that a mandatory
    re-assessment came due, not a re-score."""
    logged = st.session_state.setdefault("breach_logged", set())
    for pid, v in log.items():
        if v["breached_safe_wait"] and pid not in logged:
            audit.record_reassessment_trigger(
                pid, "wait_time_exceeded",
                f"projected wait {v['wait_time_min']}min vs "
                f"{v['safe_wait_ceiling_min']}min ceiling for ESI{v['acuity']} "
                f"at {capacity} bays",
                v["acuity"], v["acuity"],
            )
            logged.add(pid)


def _reassess(pid: str, rec: dict, result: dict):
    """Fire the repeat-vitals re-assessment already wired to BUS05 in demo.py.
    engine.queue_surge.simulate_deterioration_trigger() worsens the vitals,
    re-scores through score_real_patient(), and writes its own
    reassessment_trigger entry via audit.py when the acuity worsens. Nothing is
    recomputed here; only an escalation is ever adopted."""
    before = len(audit.read_audit_trail(pid))
    new = simulate_deterioration_trigger(rec, result)
    logged = [e for e in audit.read_audit_trail(pid)[before:]
              if e.get("event") == "reassessment_trigger"]
    escalated = new["final_acuity"] < result["final_acuity"]
    store = st.session_state.setdefault("reassessed", {})
    # a second re-check compares against the already-escalated score, so keep
    # the acuity this patient actually arrived at
    old = store.get(pid, {}).get("old", result["final_acuity"])
    store[pid] = {
        "old": old, "new": new["final_acuity"], "escalated": escalated or pid in store,
        "result": new if escalated else None,
        "detail": logged[-1]["detail"] if logged else "",
        "at": logged[-1]["timestamp"] if logged else "",
    }


def _num(value, fmt="{:.0f}"):
    try:
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return None


def vitals_line(rec: dict) -> str:
    """The vitals a triage nurse reads off first, in one line."""
    hr = _num(rec.get("heart_rate"))
    sbp, dbp = _num(rec.get("systolic_bp")), _num(rec.get("diastolic_bp"))
    spo2, rr = _num(rec.get("spo2")), _num(rec.get("respiratory_rate"))
    gcs = _num(rec.get("gcs_total"))
    bits = []
    if hr:
        bits.append(f"HR {hr}")
    if sbp:
        bits.append(f"BP {sbp}/{dbp}" if dbp else f"SBP {sbp}")
    if spo2:
        bits.append(f"SpO₂ {spo2}")
    if rr:
        bits.append(f"RR {rr}")
    if gcs:
        bits.append(f"GCS {gcs}")
    return " · ".join(bits) or "no vitals recorded"


def vitals_secondary(rec: dict) -> str:
    temp = _num(rec.get("temperature_c"), "{:.1f}")
    pain = rec.get("pain_score")
    bits = []
    if temp:
        bits.append(f"T {temp} °C")
    if pain is not None and float(pain) >= 0:
        bits.append(f"pain {float(pain):.0f}/10")
    else:
        bits.append("pain not recorded")
    bits.append(str(rec.get("mental_status_triage") or "mental status unknown"))
    return " · ".join(bits)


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

    decision_path(r)

    with st.container(border=True):
        left, right = st.columns([2, 3], vertical_alignment="center")
        with left:
            st.markdown(f"## {esi_badge(r['final_acuity'])}")
            st.markdown(
                f"ML point: **ESI {r['ml_point_acuity']}** · rules floor: **ESI {r['rules_acuity']}** · "
                f"set tier: **{r['set_tier']}**"
            )
            if r["rules_floor_fired"]:
                st.markdown(":violet-badge[:material/gavel: deterministic floor applied]")
        with right:
            st.markdown("**Conformal prediction set** "
                        f"(coverage target {r['target_coverage']:.0%})")
            if r["prediction_set"]:
                st.markdown("  ".join(esi_badge(n) for n in r["prediction_set"]))
            else:
                st.markdown(":gray-badge[empty set — no acuity class cleared the confidence bar]")
            probs = pd.DataFrame(
                {"ESI": [str(k) for k in sorted(r["class_probabilities"])],
                 "probability": [r["class_probabilities"][k] for k in sorted(r["class_probabilities"])]}
            )
            # Each bar carries its own band's tag colour, so the shape of the
            # distribution and the acuity it points at are one read, not two.
            st.altair_chart(
                alt.Chart(probs)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("ESI:N", title=None, sort=[str(n) for n in range(1, 6)]),
                    y=alt.Y("probability:Q", title=None, axis=alt.Axis(format="%")),
                    color=alt.Color("ESI:N", legend=None, scale=alt.Scale(
                        domain=[str(n) for n in range(1, 6)],
                        range=[ESI_HEX[n] for n in range(1, 6)])),
                    tooltip=[alt.Tooltip("ESI:N"),
                             alt.Tooltip("probability:Q", format=".1%")],
                ).properties(height=170)
            )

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

    st.markdown("##### Assertion check — naive regex vs. pyConTextNLP")
    assertion_panel(rec, key=key)

    _reassessment_block(rec, r, key=key)
    _decision_form(rec.get("patient_id", "MANUAL"), r, key=key)


def _reassessment_block(rec: dict, r: dict, *, key: str):
    """Re-assessment reads visibly differently from an initial arrival: the
    old -> new acuity, the repeat-vitals detail, and the audit entry that
    engine/queue_surge.py wrote when it fired."""
    pid = str(rec.get("patient_id", "MANUAL"))
    ra = st.session_state.get("reassessed", {}).get(pid)
    st.markdown("##### Re-assessment")
    with st.container(border=True):
        if ra is None:
            st.markdown(
                "No repeat observation yet. A re-check runs the same "
                "`queue_surge.simulate_deterioration_trigger()` that `demo.py` fires for "
                "BUS05 — worsened repeat vitals at ~20 min, re-scored through "
                "`score_real_patient()`, and logged by `audit.py` if the acuity moves."
            )
        elif ra["escalated"]:
            st.markdown(f":violet-badge[:material/replay: re-assessed] &nbsp; "
                        f"{esi_badge(ra['old'])} &nbsp;→&nbsp; {esi_badge(ra['new'])}")
            if ra["detail"]:
                st.markdown(f"`{ra['detail']}`")
            st.caption(
                f"Logged as `reassessment_trigger` at {ra['at']} — safe-wait ceiling "
                f"{SAFE_WAIT_MINUTES[ra['old']]} min → {SAFE_WAIT_MINUTES[ra['new']]} min. "
                "The board, the queue projection and the wait chart all now use the "
                "re-assessed acuity. Note: the trigger re-scores at the engine's default "
                "90% coverage — the sidebar coverage slider does not re-run a recorded "
                "re-assessment."
            )
        else:
            st.markdown(f":gray-badge[:material/replay: re-checked, no change] &nbsp; repeat "
                        f"vitals did not move this patient off {esi_badge(ra['old'])}.")
            st.caption("Nothing was written to the audit trail: the trigger logs only a "
                       "genuine escalation, and nothing on this board moves a patient "
                       "toward less urgent without a clinician override.")
        st.button("Simulate repeat vitals", key=f"reassess_{key}", icon=":material/replay:",
                  on_click=_reassess, args=(pid, rec, r))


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
    # Violet, not green: recording a decision is the system acting, not an
    # acuity statement -- green on this page always means ESI 4.
    with st.container(border=True):
        st.markdown(
            ":violet-badge[:material/verified: recorded] &nbsp;Appended to the "
            f"append-only audit trail — by **{clinician}**, **{entry['direction']}**."
        )
        st.markdown(f"system {esi_badge(r['final_acuity'])} &nbsp;→&nbsp; "
                    f"clinician {esi_badge(clinician_acuity)}")
    st.toast("Audit entry written", icon=":material/check_circle:")


# --------------------------------------------------------------------------
# sidebar -- controls that apply to every tab
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### PatientTriage.ai")
    st.caption("Real-data ED triage — model trained on 80k encounters")
    with st.expander("Triage colour code", icon=":material/palette:"):
        triage_key()
        st.caption("Standard Manchester/START tag colours, with each band's "
                   "safe-wait ceiling. On this board these five hues mean acuity "
                   "and nothing else — violet marks a system action, gray a "
                   "neutral note.")
    st.text_input("Clinician ID", value="RN-DEMO", key="clinician_id")
    st.select_slider(
        "Conformal target coverage", options=[0.80, 0.90, 0.95], value=0.90, key="coverage",
        format_func=lambda x: f"{x:.0%}",
        help="Lower coverage = tighter (sometimes empty) prediction sets; empty sets escalate + require senior review.",
    )
    st.slider("Treatment bays", min_value=2, max_value=20, value=6, key="capacity",
              help="Fixed ED capacity used by the wait/breach projection.")
    st.select_slider(
        "Arrival volume stress", options=[1, 2, 3], value=1, key="surge_mult",
        format_func=lambda x: f"×{x}",
        help="Compresses arrival spacing (queue_surge time_compression) so the same "
             "patients hit the same fixed bays 2×/3× faster — the brief's 3× "
             "surge stress. Projection only; charted acuities and arrival times are untouched.",
    )
    st.divider()
    st.markdown("**Queue**")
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
    st.badge("Prototype — not a medical device", color="gray",
             icon=":material/science:", width="stretch")

try:
    _md = _artifacts()["metadata"]
except Exception as exc:  # models/ missing and no data to train from
    st.error(f"Could not load the model: {exc}\n\nRun `python engine/train_and_persist.py` first.")
    st.stop()

st.title("PatientTriage.ai")
st.caption("Arrivals stream in from `data/live_feed.jsonl` and are scored live via `score_real_patient()` — "
           "5-class ML + split-conformal prediction sets + the deterministic safety net, combined one-directionally.")

tab_board, tab_new, tab_demo, tab_val, tab_audit = st.tabs([
    ":material/monitor_heart: Live board",
    ":material/person_add: New patient",
    ":material/emergency: Mass-casualty demo",
    ":material/analytics: Model & validation",
    ":material/receipt_long: Audit trail",
])


# --------------------------------------------------------------------------
# the curated queue table
#
# Deliberately not st.dataframe: a spreadsheet grid makes every cell look
# equally important, which is exactly wrong for a triage board. Each row is a
# patient -- acuity tag, who they are, what they came in with, the vitals that
# drove it, what the model said, and how long they will wait -- laid out on one
# shared column grid so it still scans down the page as a table.
# --------------------------------------------------------------------------
def queue_header():
    # Bordered like the rows so the two share identical padding and the columns
    # line up; the scroller below is borderless for the same reason.
    with st.container(border=True):
        cols = st.columns(QUEUE_COLS, vertical_alignment="center")
        for col, title in zip(cols, QUEUE_HEADERS):
            if title:
                col.markdown(f":gray[**{title}**]")


def _select_patient(pid: str):
    st.session_state["selected_pid"] = pid


def queue_row(row: dict, *, selected: bool):
    n = row["final_acuity"]
    ceiling = SAFE_WAIT_MINUTES[n]
    wait = row["wait"]
    frac = (1.0 if wait > 0 else 0.0) if ceiling == 0 else min(wait / ceiling, 1.0)

    with st.container(border=True):
        c = st.columns(QUEUE_COLS, vertical_alignment="center")
        acuity_cell = f"{esi_tag(n)}  \n:gray[{ESI_LABEL[n]}]"
        ra = row.get("reassessed")
        if ra and ra.get("escalated"):
            acuity_cell += (f"  \n:violet-badge[:material/replay: re-assessed "
                            f"ESI {ra['old']}→{ra['new']}]")
        c[0].markdown(acuity_cell)
        c[1].markdown(f"`{row['patient_id']}`  \n:gray[{row['who']}]")
        c[2].markdown(f"{row['complaint']}  \n:gray[arrived {row['arrived']}]")
        c[3].markdown(f"{row['vitals']}  \n:gray[{row['vitals2']}]")

        model_line = (f"ML **ESI {row['ml']}** → final **ESI {n}**"
                      if row["ml"] != n else f"ML **ESI {n}**")
        chips = []
        if row["floor"]:
            chips.append(":violet-badge[:material/gavel: floor]")
        if row["senior_review"]:
            chips.append(":gray-badge[:material/gpp_maybe: senior review]")
        c[4].markdown(f"{model_line}  \n:gray[set {row['pred_set']} · {row['tier']}] "
                      + " ".join(chips))

        with c[5]:
            st.markdown(f"**{wait:.0f} min**" + (
                " :gray-badge[:material/timer_off: breach]" if row["breach"] else ""))
            st.progress(frac)
            note = f"ceiling {ceiling} min" if ceiling else "no safe wait — immediate"
            if row["unc_bonus"]:
                note += " · queued sooner (uncertain)"
            st.caption(note)

        c[6].button(
            "Open", key=f"open_{row['patient_id']}", icon=":material/chevron_right:",
            type="primary" if selected else "tertiary",
            on_click=_select_patient, args=(row["patient_id"],),
        )


# --------------------------------------------------------------------------
# the live board -- polls the feed, scores new arrivals, projects the queue
# --------------------------------------------------------------------------
@st.fragment(run_every="2s")
def live_board():
    release_due_arrivals()   # let any rostered arrival whose minute has come into the feed
    feed = read_feed()
    # The feed is append-only, so injecting the sample twice appends the same
    # patient_ids again. Everything downstream keys by patient_id; keep the
    # first (true arrival) record so the counters agree with the board.
    seen = set()
    feed = [rec for rec in feed
            if not (str(rec.get("patient_id")) in seen or seen.add(str(rec.get("patient_id"))))]
    coverage = st.session_state["coverage"]
    capacity = st.session_state["capacity"]
    surge_mult = int(st.session_state.get("surge_mult", 1))

    demo = st.session_state.get("demo")
    if demo and not demo["done"]:
        # Violet, not blue: replay state is a system fact, and blue is ESI 5.
        with st.container(border=True):
            st.markdown(
                ":violet-badge[:material/emergency: replay running] &nbsp; "
                f"**{len(demo['released'])} of {len(demo['roster'])} arrived** — each "
                "new patient is scored on arrival and the queue is re-projected every 2 seconds."
            )

    if not feed:
        with st.container(border=True):
            st.markdown(
                ":gray-badge[:material/airline_seat_flat: queue empty] &nbsp; Start the "
                "**mass-casualty demo**, add a patient on the **new patient** tab, or "
                "inject the 50-patient sample from the sidebar."
            )
        return

    new = [rec for rec in feed
           if (str(rec.get("patient_id", "?")), coverage) not in st.session_state.get("scores", {})]
    if new:
        with st.spinner(f"Scoring {len(new)} new arrival(s)..."):
            for rec in new:
                get_score(rec, coverage)
    results = {str(rec["patient_id"]): get_score(rec, coverage) for rec in feed}

    # A logged re-assessment replaces the intake score. Escalation only -- the
    # trigger stores a result solely when the repeat vitals worsened the acuity
    # -- and applied here, before the projection, so the tightened safe-wait
    # ceiling is what the queue and the wait chart are actually computed from.
    reassessed = st.session_state.get("reassessed", {})
    for pid, ra in reassessed.items():
        if pid in results and ra.get("result") is not None:
            results[pid] = ra["result"]

    # queue projection under fixed capacity (aging + uncertainty bump)
    class _Rec:
        def __init__(self, pid, t):
            self.patient_id, self.arrival_time = pid, t

    recs = [_Rec(str(rec["patient_id"]),
                 datetime.datetime.fromisoformat(rec["arrived_at"]))
            for rec in feed]
    uncertain = {pid for pid, r in results.items() if r["set_tier"] != "confident"}
    log = simulate_queue(recs, {pid: {"final_acuity": r["final_acuity"]} for pid, r in results.items()},
                         capacity=capacity, uncertain_patients=uncertain,
                         time_compression=1.0 / surge_mult)

    waits = [v["wait_time_min"] for v in log.values()]
    breaches = [pid for pid, v in log.items() if v["breached_safe_wait"]]
    if surge_mult == 1:
        # the stress view is a what-if -- only real-cadence breaches are audited
        log_wait_breaches(log, capacity)

    # Operational counters stay deliberately uncoloured -- they are throughput,
    # not acuity, and colouring them would dilute the tag code in the table.
    with st.container(horizontal=True):
        st.metric("In queue", len(feed), border=True)
        st.metric("ESI 1-2", sum(r["final_acuity"] <= 2 for r in results.values()), border=True)
        st.metric("Rules floor fired", sum(r["rules_floor_fired"] for r in results.values()), border=True)
        st.metric("Senior review", sum(r["requires_senior_review"] for r in results.values()), border=True)
        st.metric("Re-assessed", sum(1 for pid in results
                                     if reassessed.get(pid, {}).get("escalated")), border=True)
        st.metric("Avg wait", f"{sum(waits) / len(waits):.1f} min", border=True)
        st.metric("Safe-wait breaches", len(breaches), border=True,
                  delta=len(breaches) or None, delta_color="off")

    by_pid = {str(rec["patient_id"]): rec for rec in feed}
    rows = []
    for pid, r in results.items():
        rec = by_pid[pid]
        age = _num(rec.get("age"))
        rows.append({
            "patient_id": pid,
            "final_acuity": r["final_acuity"],
            "arrived": datetime.datetime.fromisoformat(rec["arrived_at"]).strftime("%H:%M"),
            "who": " · ".join(x for x in [f"{age} y" if age else None, rec.get("sex")] if x)
                   or "demographics unknown",
            "complaint": (str(rec.get("note") or rec.get("chief_complaint_raw") or "no complaint recorded")[:72]),
            "vitals": vitals_line(rec),
            "vitals2": vitals_secondary(rec),
            "ml": r["ml_point_acuity"],
            "pred_set": "{" + ", ".join(map(str, r["prediction_set"])) + "}" if r["prediction_set"] else "{}",
            "tier": r["set_tier"],
            "floor": r["rules_floor_fired"],
            "senior_review": r["requires_senior_review"],
            "wait": log[pid]["wait_time_min"],
            "breach": log[pid]["breached_safe_wait"],
            "unc_bonus": log[pid]["queued_via_uncertainty_bonus"],
            "reassessed": reassessed.get(pid),
        })
    rows.sort(key=lambda x: (x["final_acuity"], x["arrived"]))

    head, filt = st.columns([2, 3], vertical_alignment="bottom")
    head.markdown("#### Live queue")
    with filt:
        picked = st.segmented_control("Filter", QUEUE_FILTERS, default="All",
                                      key="queue_filter", label_visibility="collapsed")
    picked = picked or "All"
    shown = [r for r in rows if (
        picked == "All"
        or (picked == "ESI 1-2" and r["final_acuity"] <= 2)
        or (picked == "Breaching" and r["breach"])
        or (picked == "Senior review" and r["senior_review"])
        or (picked == "Rules floor" and r["floor"])
        or (picked == "Re-assessed" and (r["reassessed"] or {}).get("escalated"))
    )]

    selected_pid = st.session_state.get("selected_pid")
    queue_header()
    if not shown:
        st.caption(f"No patient in the queue matches “{picked}”.")
    with st.container(height=min(560, 132 * max(1, len(shown))), border=False):
        for row in shown:
            queue_row(row, selected=row["patient_id"] == selected_pid)
    st.caption(f"{len(shown)} of {len(rows)} in the queue · sorted by acuity, then arrival time · "
               "**Open** shows the full recommendation, its evidence and the decision form.")

    if selected_pid and selected_pid in results:
        rec = by_pid[selected_pid]
        st.markdown(f"#### Patient `{selected_pid}` — full recommendation")
        with st.expander("Intake record (what the engine receives)"):
            st.json({k: v for k, v in rec.items() if v is not None})
        render_result(rec, results[selected_pid], key=f"live_{selected_pid}")

    st.markdown(f"#### Projected waits — {capacity} bays, aging + uncertainty-aware"
                + (f" — :violet-badge[×{surge_mult} arrival-volume stress]" if surge_mult > 1 else ""))
    # Bar colour is the patient's acuity, not their breach status: a red bar
    # here is the same red as the ESI 1 tag beside it. Breach is carried by a
    # black outline plus the per-patient ceiling tick, so the one thing colour
    # says anywhere on this page stays "how sick".
    chart_frame = pd.DataFrame([{
        "patient_id": r["patient_id"], "wait (min)": r["wait"], "breach": r["breach"],
        "acuity": f"ESI {r['final_acuity']} · {ESI_LABEL[r['final_acuity']]}",
        "ceiling": SAFE_WAIT_MINUTES[r["final_acuity"]],
    } for r in rows])
    order = chart_frame["patient_id"].tolist()
    bands = [f"ESI {n} · {ESI_LABEL[n]}" for n in range(1, 6)]
    bars = (
        alt.Chart(chart_frame)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("patient_id:N", sort=order, title=None),
            y=alt.Y("wait (min):Q", title="wait to treatment bay (min)"),
            color=alt.Color("acuity:N", sort=bands, legend=alt.Legend(
                title=None, orient="top", columns=5, symbolType="square"),
                scale=alt.Scale(domain=bands, range=[ESI_HEX[n] for n in range(1, 6)])),
            stroke=alt.condition("datum.breach", alt.value(INK), alt.value(None)),
            strokeWidth=alt.condition("datum.breach", alt.value(2), alt.value(0)),
            tooltip=["patient_id", "acuity", "wait (min)", "ceiling", "breach"],
        )
    )
    ceilings = (
        alt.Chart(chart_frame)
        .mark_tick(color=INK, thickness=2, size=20, opacity=0.85)
        .encode(x=alt.X("patient_id:N", sort=order, title=None),
                y=alt.Y("ceiling:Q", title="wait to treatment bay (min)"))
    )
    st.altair_chart((bars + ceilings).properties(height=300))
    st.caption("Black tick = that patient's own safe-wait ceiling (CTAS/ATS style: " +
               ", ".join(f"ESI{k} {v}m" for k, v in SAFE_WAIT_MINUTES.items()) +
               "). A bar past its tick is outlined in black — a projected breach.")


with tab_board:
    live_board()


# --------------------------------------------------------------------------
# new patient -- every raw field that reaches the engine
# --------------------------------------------------------------------------
with tab_new:
    st.markdown("#### New patient")
    st.caption(
        "Every raw field the engine actually reads: the vitals and demographics behind "
        "`real_ml_pipeline.FEATURE_COLUMNS`, the utilisation counts, the 25 history flags, and "
        "the free-text complaint `nlp_assertion.py` parses. Vitals are range-checked live "
        "against the age-stratified bands in `engine/thresholds.py` — the same bands the "
        "deterministic floor uses. A flag never blocks entry: a genuinely critical vital is "
        "out of range by definition, and refusing it would be the unsafe behaviour."
    )

    # Not an st.form: range feedback has to appear as the value is entered, so
    # the widgets rerun the script and the checks render under the field.
    with st.container(border=True):
        st.markdown("**Demographics and presentation**")
        d1, d2, d3, d4 = st.columns(4)
        age = d1.number_input("Age (years)", min_value=0.0, max_value=120.0, value=45.0,
                              step=1.0, key="in_age")
        d1.caption(f"age band **{AgeBand.from_age(age).value}** — sets every band below")
        sex = d2.selectbox("Sex", ["M", "F", "other / unknown"], key="in_sex")
        mental = d3.selectbox("Mental status at triage", MENTAL_STATES, key="in_mental")
        history = d4.selectbox("Prior record available?", ["unknown", "yes", "no"],
                               key="in_history",
                               help="`no` forces every hx_* and utilisation feature to the "
                                    "-1 'no usable history' sentinel, which the confidence "
                                    "layer treats differently from a confirmed absence.")

        # COPD raises the SpO2 floor from 92 to 88 in thresholds.classify_spo2, so
        # the flag has to be known before the vitals are checked. The multiselect
        # lives further down the form, so read its stored value from the last run.
        has_copd = "copd" in st.session_state.get("in_conditions", [])

        st.markdown("**Vitals**")
        v1, v2, v3, v4 = st.columns(4)
        hr = v1.number_input("Heart rate (bpm)", min_value=0, max_value=350, value=None, key="in_hr")
        vital_flag(v1, "heart_rate", hr, age)
        rr = v2.number_input("Resp rate (/min)", min_value=0, max_value=90, value=None, key="in_rr")
        vital_flag(v2, "respiratory_rate", rr, age)
        spo2 = v3.number_input("SpO2 (%)", min_value=0, max_value=100, value=None, key="in_spo2")
        vital_flag(v3, "spo2", spo2, age, has_copd)
        if has_copd:
            v3.caption("known COPD — floor relaxed to 88%")
        gcs = v4.number_input("GCS total", min_value=3, max_value=15, value=None, key="in_gcs")
        gcs_flag(v4, gcs, age)

        w1, w2, w3, w4 = st.columns(4)
        sbp = w1.number_input("Systolic BP", min_value=0, max_value=300, value=None, key="in_sbp")
        vital_flag(w1, "systolic_bp", sbp, age)
        dbp = w2.number_input("Diastolic BP", min_value=0, max_value=200, value=None, key="in_dbp")
        temp = w3.number_input("Temp (°C)", min_value=25.0, max_value=45.0, value=None,
                               step=0.1, key="in_temp")
        vital_flag(w3, "temperature_c", temp, age)
        pain = w4.number_input("Pain score (0–10)", min_value=0, max_value=10, value=None,
                               key="in_pain")
        w4.caption("blank is recorded as the -1 missingness sentinel, not as 0")

        st.markdown("**Utilisation and comorbidity counts**")
        util_cols = st.columns(len(UTILISATION_FIELDS))
        util = {}
        for col, (field, label) in zip(util_cols, UTILISATION_FIELDS):
            util[field] = col.number_input(label, min_value=0, max_value=60, value=0,
                                           step=1, key=f"in_{field}")

        st.markdown("**Chief complaint**")
        complaint = st.text_area(
            "Free text as the nurse recorded it", height=80, key="in_complaint",
            placeholder="e.g. anticoagulated, fell and hit head, no LOC",
            help="Parsed by pyConTextNLP for negation and context before any red flag fires.",
        )

        st.markdown("**Known conditions**")
        conditions = st.multiselect("History flags (`hx_*`)", COMMON_HX, key="in_conditions",
                                    help="All 25 history columns the model was trained on.")

    # The record exactly as it will be appended to the feed, built outside the
    # submit branch so the derived-feature preview below reflects live entry.
    has_history = {"yes": True, "no": False, "unknown": None}[history]
    draft = {
        "age": float(age), "sex": sex, "mental_status_triage": mental,
        "heart_rate": hr, "respiratory_rate": rr, "systolic_bp": sbp, "diastolic_bp": dbp,
        "spo2": spo2, "temperature_c": temp, "gcs_total": gcs,
        "pain_score": (-1 if pain is None else pain),
        "note": complaint, "chief_complaint_raw": complaint, "has_history": has_history,
    }
    draft.update(util)
    # Three history flags with zero recorded comorbidities is internally
    # inconsistent; take whichever count is higher.
    draft["num_comorbidities"] = max(int(util["num_comorbidities"]), len(conditions))
    for cond in conditions:
        draft["hx_" + cond.replace(" ", "_")] = 1

    live_note = complaint.strip()
    if live_note:
        with st.expander("Assertion check on this complaint — before it is queued",
                         icon=":material/spellcheck:"):
            assertion_panel(draft, key="intake")

    with st.expander("Derived feature vector — exactly what `score_real_patient()` receives",
                     icon=":material/function:"):
        feats = row_to_feature_dict(draft, has_history=has_history)
        fv = pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "value": [feats[c] for c in FEATURE_COLUMNS],
            "origin": ["derived by the pipeline" if c in DERIVED_FEATURES else "as entered"
                       for c in FEATURE_COLUMNS],
            "missing sentinel": [feats[c] == -1 for c in FEATURE_COLUMNS],
        })
        st.dataframe(fv, hide_index=True, width="stretch", height=280,
                     column_config={"missing sentinel": st.column_config.CheckboxColumn(
                         "at -1", help="the pipeline's missing/unknown sentinel")})
        n_missing = int(fv["missing sentinel"].sum())
        st.caption(
            f"{len(FEATURE_COLUMNS) - n_missing} of {len(FEATURE_COLUMNS)} features populated · "
            f"{n_missing} at the -1 sentinel. `row_to_feature_dict()` derives `age_band`, the "
            "three age indicators, `hr_to_age_ratio`, `gcs_severity`, "
            "`pain_score_clean`/`pain_score_missing` and `mental_status_severity` from the raw "
            "fields above, so a walk-in reaches the model with the same feature completeness "
            "as a CSV-sourced encounter — this table is that vector, not a description of it."
        )

    if st.button("Add to live queue", icon=":material/vital_signs:", type="primary",
                 key="in_submit"):
        now = datetime.datetime.now()
        rec = dict(draft)
        rec["patient_id"] = f"WALKIN-{now:%H%M%S}"
        rec["arrived_at"] = now.isoformat()
        append_to_feed(rec)
        st.session_state["selected_pid"] = rec["patient_id"]
        with st.container(border=True):
            st.markdown(f":violet-badge[:material/check: queued] &nbsp; `{rec['patient_id']}` "
                        "is on the **live board** tab, already scored and opened for review.")
        st.toast(f"{rec['patient_id']} added to the live queue", icon=":material/check_circle:")


# --------------------------------------------------------------------------
# mass-casualty demo -- 10 scripted casualties, scaled with real encounters
# --------------------------------------------------------------------------
with tab_demo:
    st.markdown("#### Mass-casualty replay")
    demo = st.session_state.get("demo")
    pool_size = len(surge_pool())
    ceiling_total = min(MAX_CASUALTIES, len(BUS_ACCIDENT_PATIENTS) + pool_size)

    ctrl, detail = st.columns([2, 3])
    with ctrl:
        with st.container(border=True):
            if demo and not demo["done"]:
                arrived, total = len(demo["released"]), len(demo["roster"])
                st.progress(arrived / total, text=f"Arriving live — {arrived} of {total}")
                if st.button("Stop replay", icon=":material/stop:", width="stretch"):
                    st.session_state["demo"] = None
                    st.rerun()
            else:
                if demo and demo["done"]:
                    st.markdown(":violet-badge[:material/check: replay complete] &nbsp; all "
                                f"{len(demo['roster'])} arrived. Start again to replay.")
                if ceiling_total > len(BUS_ACCIDENT_PATIENTS):
                    total = st.slider(
                        "Casualties", min_value=len(BUS_ACCIDENT_PATIENTS), max_value=ceiling_total,
                        value=min(20, ceiling_total), step=1, key="demo_total",
                        help=f"{len(BUS_ACCIDENT_PATIENTS)} scripted arrivals, then real "
                             "sample encounters through the rest of the window.",
                    )
                else:
                    total = len(BUS_ACCIDENT_PATIENTS)
                    st.caption("`data/dashboard_sample.csv` is missing, so only the "
                               f"{total} scripted arrivals are available. Run "
                               "`python data/make_dashboard_sample.py` to scale the replay "
                               f"up to {MAX_CASUALTIES}.")
                st.select_slider(
                    "Replay speed", options=[2.0, 4.0, 6.0, 10.0], value=4.0, key="demo_speed",
                    format_func=lambda s: f"{s:g}s per scenario minute",
                )
                if st.button("Start replay", icon=":material/play_arrow:",
                             width="stretch", type="primary"):
                    start_demo(st.session_state["demo_speed"], build_roster(total))
                    st.rerun()
            st.caption("Starting clears the queue, then releases each patient into "
                       "`data/live_feed.jsonl` as their scenario minute comes due — scored on "
                       "arrival, queue re-projected every 2s on the live board.")

    with detail:
        with st.container(border=True):
            roster = (demo["roster"] if demo and not demo["done"]
                      else build_roster(st.session_state.get("demo_total", 20)))
            sched = (pd.DataFrame({"minute": [p["arrival_min"] for p in roster]})
                     .groupby("minute").size().reset_index(name="arrivals"))
            st.markdown("**Arrival schedule** — scenario minutes, not wall-clock")
            st.altair_chart(
                alt.Chart(sched)
                .mark_bar(cornerRadiusEnd=3, color=VIOLET)
                .encode(x=alt.X("minute:O", title="scenario minute"),
                        y=alt.Y("arrivals:Q", title="arrivals"),
                        tooltip=["minute", "arrivals"])
                .properties(height=170)
            )
            scripted = len(BUS_ACCIDENT_PATIENTS)
            wave_end = max(p["arrival_min"] for p in BUS_ACCIDENT_PATIENTS)
            st.caption(
                f"**{len(roster)} patients.** The first {scripted} are the scripted cohort from "
                "`engine/bus_accident_scenario.py` — 9 bus casualties (`BUS01`–`BUS09`) plus the "
                "deliberate unrelated walk-in (`INCIDENTAL01`) that tests the board does not "
                f"tunnel-vision on trauma — arriving over minutes 0–{wave_end}. Any beyond that "
                "(`SURGE-nn`) are real encounters from `data/dashboard_sample.csv` released across "
                f"the rest of the {SURGE_WINDOW_MIN}-minute window: real rows on the real schema, "
                "scored through the same `score_real_patient()`, not synthetic casualties."
            )

    st.caption("Watch it on the **live board** tab while it runs — the replay keeps releasing "
               "arrivals whichever tab is open.")


# --------------------------------------------------------------------------
# model & validation -- held-out real test set
# --------------------------------------------------------------------------
with tab_val:
    m = _md["metrics"]
    st.markdown("#### Model validation — held-out real test set")
    st.caption(f"Trained {_md['trained_at']} · {_md['n_train']:,} train / {_md['n_calibration']:,} "
               f"calibration / {_md['n_test']:,} test (stratified by acuity × age band).")
    k1, k2, k3 = st.columns(3)
    k1.metric("Exact accuracy", f"{m['exact_accuracy']:.1%}", border=True)
    k2.metric("Within one ESI level", f"{m['within_one_level_accuracy']:.1%}", border=True)
    k3.metric("Binary high-acuity (monotonic aux)", f"{m['binary_high_acuity_accuracy']:.1%}", border=True)

    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.markdown("**Confusion matrix** — rows are true acuity, columns predicted")
            cm = pd.DataFrame(m["confusion_matrix"],
                              index=list(range(1, 6)), columns=list(range(1, 6)))
            cm_long = cm.stack().reset_index()
            cm_long.columns = ["true", "pred", "n"]
            # Violet, not a triage hue: this is model behaviour, not a patient's
            # acuity -- the axes already carry the ESI labels.
            mid = max(1, int(cm_long["n"].max()) // 2)
            base = alt.Chart(cm_long).encode(
                x=alt.X("pred:O", title="predicted ESI"),
                y=alt.Y("true:O", title="true ESI"),
            )
            st.altair_chart(
                (base.mark_rect().encode(
                    color=alt.Color("n:Q", title=None, scale=alt.Scale(
                        range=["#F6F2FF", VIOLET]), legend=alt.Legend(orient="right")),
                    tooltip=["true", "pred", "n"])
                 + base.mark_text(fontSize=13, fontWeight=600).encode(
                     text=alt.Text("n:Q"),
                     color=alt.condition(alt.datum.n > mid, alt.value("white"), alt.value(INK)))
                 ).properties(height=300)
            )
            st.caption("The diagonal is correct classification; everything one step off the "
                       "diagonal is caught by the within-one-level metric above.")
    with right:
        with st.container(border=True):
            st.markdown("**Split-conformal coverage** — empirical vs. target")
            ct = pd.DataFrame(m["coverage_table"]).T
            ct.index = [f"{float(i):.0%} target" for i in ct.index]
            st.dataframe(ct, width="stretch")
            st.caption("Empty sets escalate + require senior review, never a silent fall-through.")
        with st.container(border=True):
            st.markdown("**Safe-wait ceilings in force**")
            triage_key()

    st.markdown("#### Assertion handling — pyConTextNLP vs. a naive regex baseline")
    st.caption("Both panels below are produced by calling `engine/nlp_assertion.py` directly, "
               "over the same two corpora its own `__main__` reports on.")

    n1, n2 = st.columns([2, 3])
    with n1:
        with st.container(border=True):
            st.markdown("**Nurse-note phrasings** — the live ConText path")
            rows, ok_ctx, ok_base, n_total = note_example_scores()
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={
                             "clinically present": st.column_config.CheckboxColumn("truth"),
                             "pyConTextNLP": st.column_config.CheckboxColumn("ConText"),
                             "naive regex": st.column_config.CheckboxColumn("regex"),
                         })
            b1, b2 = st.columns(2)
            b1.metric("pyConTextNLP", f"{ok_ctx}/{n_total}", border=True)
            b2.metric("naive regex", f"{ok_base}/{n_total}", border=True)
            st.caption("Negation, history and family scope are the entire difference. This is "
                       "the field `real_rules_engine.py` actually runs ConText on.")
    with n2:
        with st.container(border=True):
            st.markdown("**`chief_complaint_raw`** — why ConText is *not* scoped to this field")
            if st.toggle("Run the corpus comparison", key="run_corpus",
                         help="Scores every distinct complaint string in "
                              "data/chief_complaints.csv both ways."):
                d = corpus_disagreements()
                m1, m2, m3 = st.columns(3)
                m1.metric("rows", f"{d['n_rows']:,}", border=True)
                m2.metric("distinct strings", f"{d['n_distinct']:,}", border=True)
                m3.metric("disagreements", f"{d['total']:,}", border=True)
                st.dataframe(pd.DataFrame(d["rows"]).head(8), hide_index=True, width="stretch")
                st.caption(
                    "Almost every disagreement is the templated trailing clause "
                    "(\"no prior history of this\"), not real clinical negation — a ConText "
                    "historical/negation trigger legitimately reads it as scope. That is why "
                    "`real_rules_engine.py` runs ConText on the nurse **note** only and matches "
                    "this templated field with plain patterns."
                )
                st.markdown(
                    ":gray-badge[:material/flag: open finding] &nbsp; The rules floor still "
                    "over-fires on `chief_complaint_raw`. This panel reports the disagreement; "
                    "fixing it is a decision for the project owner and is deliberately not "
                    "made here."
                )
            else:
                st.caption("Off by default — the sweep re-scores ~5k distinct strings.")


# --------------------------------------------------------------------------
# audit trail
# --------------------------------------------------------------------------
with tab_audit:
    st.markdown("#### Audit trail — append-only, 45 CFR 164.312(b) shape")
    entries = audit.read_audit_trail()
    if not entries:
        st.markdown(":gray-badge[:material/inbox: empty] &nbsp; No audit entries yet. "
                    "Score arrivals or record a triage decision.")
    else:
        pids = sorted({e.get("patient_id", "") for e in entries if e.get("patient_id")})
        kinds = sorted({e.get("event", "") for e in entries if e.get("event")})
        f1, f2 = st.columns(2)
        pick = f1.selectbox("Filter by patient", ["All patients"] + pids)
        kind = f2.selectbox("Filter by event", ["All events"] + kinds)
        df = pd.DataFrame(entries)
        if pick != "All patients":
            df = df[df["patient_id"] == pick]
        if kind != "All events":
            df = df[df["event"] == kind]
        front = [c for c in ("timestamp", "event", "patient_id") if c in df.columns]
        df = df[front + [c for c in df.columns if c not in front]].iloc[::-1]
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(f"{len(df)} of {len(entries)} entries shown · file: `{os.path.basename(audit.LOG_PATH)}`")
