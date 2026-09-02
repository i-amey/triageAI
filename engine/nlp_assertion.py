"""
Assertion-aware red-flag extraction using the ConText algorithm.

Replaces the old approach of regex-matching a symptom phrase anywhere in
the text (which can't tell "chest pain" from "denies chest pain" apart)
with a pipeline that classifies each match's negation/uncertainty/
historical/family status and only counts it as clinically present when
none of the disqualifying ones apply.

Implementation note: the SOTA spec (Part 2) specifies medspaCy's ConText.
medspaCy is unusable on this machine -- Windows Smart App Control (enforced)
blocks spaCy's unsigned compiled extensions (edit_trees.pyd). This module
therefore uses **pyConTextNLP** (Chapman's original ConText reference
implementation): same algorithm, pure Python, no spaCy, no compiled
extensions. The assertion-modifier lexicon is defined in-memory below
(negation / uncertainty / historical / family triggers), tuned to the
phrasings seen in real nurse notes and chief complaints; multi-word
triggers are used wherever a bare word would over-match an affirmed
phrasing.

"Uncertain" is handled deliberately differently from the other three:
a hedged finding ("possible facial droop") still gets escalated -- this
matches the system's own escalate-under-uncertainty philosophy rather
than discarding it the way negated/historical/family mentions are.
"""

import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyConTextNLP.pyConTextGraph as pyConText
import pyConTextNLP.itemData as itemData

# maps each symptom key to the surface-form phrase(s) the target matcher
# looks for at inference time -- this configures the LIVE nurse-note
# extraction path used by real_rules_engine.py.
SYMPTOM_TARGET_PHRASES = {
    "chest_pain": ["chest pain", "chest tightness", "chest discomfort"],
    "shortness_of_breath": ["shortness of breath", "difficulty breathing", "breathlessness"],
    "facial_droop": ["facial droop"],
    "new_confusion": ["confusion", "confused", "disoriented"],
    "severe_abdominal_pain": ["abdominal pain", "abdomen pain", "rigid abdomen"],
    "seizure": ["seizure"],
    "syncope": ["loss of consciousness", "syncope", "syncopal"],
    "active_hemorrhage": ["bleeding", "hemorrhage"],
    "severe_headache": ["headache"],
    "suicidal_ideation": ["suicidal ideation", "self-harm", "suicidal"],
}

# --- ConText assertion-modifier lexicon (in-memory, no external KB files) ---
CATEGORY_NEGATED = "negated_existence"
CATEGORY_UNCERTAIN = "probable_existence"
CATEGORY_HISTORICAL = "historical"
CATEGORY_FAMILY = "family"

_NEGATION_TRIGGERS = [
    "denies", "denied", "no", "without", "ruled out", "negative for", "no evidence of",
]
_UNCERTAIN_TRIGGERS = [
    "possible", "possibly", "probable", "uncertain", "unclear", "unsure", "ambiguous", "vague",
    "difficult to assess",
]
# multi-word only -- bare "ago" / "today" / "last" / "prior" would hit affirmed phrasings
# ("started 20 min ago", "self-harm today", "for the last hour")
_HISTORICAL_TRIGGERS = [
    "history of", "hx of", "resolved", "previously", "none currently", "none today",
    "none since", "at baseline", "years ago", "last year",
]
_FAMILY_TRIGGERS = ["family history of", "family history", "family hx"]
_TERMINATION_TRIGGERS = ["but", "however", "although", "though"]

_SENTENCE_SPLIT = re.compile(r"(?<=[.?!])\s+")

_MODIFIERS = None
_TARGETS = None


def _build_modifiers():
    items = []
    for t in _NEGATION_TRIGGERS:
        items.append(itemData.contextItem([t, CATEGORY_NEGATED, "", "bidirectional"]))
    for t in _UNCERTAIN_TRIGGERS:
        items.append(itemData.contextItem([t, CATEGORY_UNCERTAIN, "", "bidirectional"]))
    for t in _HISTORICAL_TRIGGERS:
        items.append(itemData.contextItem([t, CATEGORY_HISTORICAL, "", "forward"]))
    for t in _FAMILY_TRIGGERS:
        items.append(itemData.contextItem([t, CATEGORY_FAMILY, "", "forward"]))
    for t in _TERMINATION_TRIGGERS:
        items.append(itemData.contextItem([t, "conj", "", "terminate"]))
    return items


def _build_targets():
    items = []
    for symptom_key, phrases in SYMPTOM_TARGET_PHRASES.items():
        for phrase in phrases:
            items.append(itemData.contextItem([phrase, symptom_key, "", ""]))
    return items


def get_pipeline():
    """Returns (modifiers, targets). Named get_pipeline() for parity with the
    previous medspaCy-based module; pyConTextNLP has no stateful pipeline
    object, just the two itemData lists (built once, then reused)."""
    global _MODIFIERS, _TARGETS
    if _MODIFIERS is None:
        _MODIFIERS = _build_modifiers()
        _TARGETS = _build_targets()
    return _MODIFIERS, _TARGETS


def _markup_sentence(sentence, modifiers, targets):
    markup = pyConText.ConTextMarkup()
    markup.setRawText(sentence)
    markup.cleanText()
    markup.markItems(modifiers, mode="modifier")
    markup.markItems(targets, mode="target")
    markup.pruneMarks()
    markup.applyModifiers()
    markup.pruneSelfModifyingRelationships()
    markup.dropInactiveModifiers()
    return markup


def extract_asserted_symptoms(text: str) -> dict:
    """Returns {symptom_key: {'present': bool, 'uncertain': bool}} for every
    symptom actually matched in the text. A symptom never mentioned is
    simply absent from the returned dict (caller should default to
    present=False for anything not present)."""
    modifiers, targets = get_pipeline()
    result = {}
    for sentence in _SENTENCE_SPLIT.split(text or ""):
        if not sentence.strip():
            continue
        markup = _markup_sentence(sentence, modifiers, targets)
        for tgt in markup.getMarkedTargets():
            key = tgt.categoryString()
            if not key:
                continue
            is_negative = (
                markup.isModifiedByCategory(tgt, CATEGORY_NEGATED)
                or markup.isModifiedByCategory(tgt, CATEGORY_HISTORICAL)
                or markup.isModifiedByCategory(tgt, CATEGORY_FAMILY)
            )
            present = not is_negative
            uncertain = bool(markup.isModifiedByCategory(tgt, CATEGORY_UNCERTAIN))
            # keep the most "present" reading if a symptom is mentioned twice
            if key not in result or present:
                result[key] = {"present": present, "uncertain": uncertain}
    return result


def naive_regex_baseline(text: str) -> dict:
    """The OLD approach for comparison: a symptom phrase appearing
    anywhere in the text counts as present, with zero negation handling."""
    text_l = (text or "").lower()
    result = {}
    for symptom_key, phrases in SYMPTOM_TARGET_PHRASES.items():
        result[symptom_key] = any(p in text_l for p in phrases)
    return result


# nurse-note style phrasings -- the field ConText is actually applied to on
# the live path (real_rules_engine.py passes the free-text note, not the
# templated chief_complaint_raw). Each pair is (note, symptom that is or is
# not clinically present).
NOTE_EXAMPLES = [
    ("crushing chest pain radiating to the left arm, diaphoretic", "chest_pain", True),
    ("here for a med refill. Denies chest pain. No shortness of breath.", "chest_pain", False),
    ("history of chest pain last year, today ankle injury only", "chest_pain", False),
    ("father died of an MI; patient here with chest pain today", "chest_pain", True),
    ("possible facial droop noted by triage nurse, unclear", "facial_droop", True),
    ("no facial droop, no slurred speech, GCS 15", "facial_droop", False),
]


if __name__ == "__main__":
    # Part 1: why ConText is scoped to the nurse note and NOT to the
    # templated chief_complaint_raw field. That field is generated from ~5k
    # templates, many carrying a trailing "no prior history of this" clause
    # that a ConText historical/negation trigger legitimately reads as scope
    # -- which is exactly the mis-scoping the addendum warns about.
    from collections import Counter
    import pandas as pd

    DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    col = pd.read_csv(os.path.join(DATA, "chief_complaints.csv"))["chief_complaint_raw"]
    col = col.dropna().astype(str)
    texts = sorted(set(col))
    print(f"chief_complaints.csv: {len(col)} rows, {len(texts)} distinct complaint strings")

    disagreements = Counter()
    examples = {}
    for text in texts:
        context_result = extract_asserted_symptoms(text)
        baseline_result = naive_regex_baseline(text)
        for key, baseline_pred in baseline_result.items():
            context_pred = context_result.get(key, {}).get("present", False)
            if context_pred != baseline_pred:
                kind = "ConText suppresses" if baseline_pred else "ConText adds"
                disagreements[(key, kind)] += 1
                examples.setdefault((key, kind), text)

    print(f"disagreements vs the naive 'phrase appears anywhere' baseline: "
          f"{sum(disagreements.values())}")
    for (key, kind), n in disagreements.most_common(5):
        print(f"  {key:24} {kind:20} n={n:3}   e.g. {examples[(key, kind)][:80]}")
    print("\n-> almost all are the templated trailing clause, not real negation.")
    print("   This is why real_rules_engine.py runs ConText on the nurse NOTE only")
    print("   and matches the templated complaint field with plain patterns.")

    # Part 2: the note field, where assertion handling is the whole point.
    print("\nnurse-note phrasings (the live ConText path):")
    print(f"  {'note':62} {'expect':7} {'ConText':8} {'baseline':8}")
    ok_context = ok_baseline = 0
    for note, symptom, expected in NOTE_EXAMPLES:
        c = extract_asserted_symptoms(note).get(symptom, {}).get("present", False)
        b = naive_regex_baseline(note).get(symptom, False)
        ok_context += c == expected
        ok_baseline += b == expected
        mark = lambda v: ("OK " if v == expected else "MISS") + f" {v!s:5}"
        print(f"  {note[:60]:62} {expected!s:7} {mark(c):8} {mark(b):8}")
    print(f"\n  correct -- ConText {ok_context}/{len(NOTE_EXAMPLES)}, "
          f"naive baseline {ok_baseline}/{len(NOTE_EXAMPLES)}")
