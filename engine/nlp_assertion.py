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
phrasings in data/legacy_synthetic/red_flag_template_bank.py; multi-word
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
# looks for at inference time. Lives here (not with the legacy synthetic
# template bank) because it configures the LIVE nurse-note extraction.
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


if __name__ == "__main__":
    from data.legacy_synthetic.text_generation import generate_symptom_flags, compose_complaint_text
    import numpy as np

    rng = np.random.default_rng(42)
    n_patients = 300
    nlp_correct, regex_correct, total_checks = 0, 0, 0
    nlp_errors, regex_errors = [], []

    for i in range(n_patients):
        severity = rng.uniform(0, 5)
        true_flags = generate_symptom_flags(rng, severity)
        text, trace = compose_complaint_text(true_flags, rng)

        nlp_result = extract_asserted_symptoms(text)
        regex_result = naive_regex_baseline(text)

        for key, true_val in true_flags.items():
            total_checks += 1
            nlp_pred = nlp_result.get(key, {}).get("present", False)
            regex_pred = regex_result.get(key, False)

            if nlp_pred == true_val:
                nlp_correct += 1
            else:
                nlp_errors.append((i, key, trace[key], "true=" + str(true_val), "nlp=" + str(nlp_pred)))

            if regex_pred == true_val:
                regex_correct += 1
            else:
                regex_errors.append((i, key, trace[key], "true=" + str(true_val), "regex=" + str(regex_pred)))

    print(f"n_patients={n_patients}  total symptom checks={total_checks}")
    print(f"NLP (pyConTextNLP) accuracy: {nlp_correct/total_checks:.4f}  ({len(nlp_errors)} errors)")
    print(f"Regex baseline accuracy:    {regex_correct/total_checks:.4f}  ({len(regex_errors)} errors)")

    print("\nsample NLP errors (should be rare, ideally only 'uncertain'-related):")
    for e in nlp_errors[:8]:
        print(" ", e)

    print("\nsample regex errors (should mostly be negated/historical/family cases):")
    from collections import Counter
    nlp_error_trace_types = Counter(e[2] for e in nlp_errors)
    regex_error_trace_types = Counter(e[2] for e in regex_errors)
    print(" NLP error breakdown by assertion type:  ", dict(nlp_error_trace_types))
    print(" regex error breakdown by assertion type:", dict(regex_error_trace_types))
    for e in regex_errors[:8]:
        print(" ", e)
