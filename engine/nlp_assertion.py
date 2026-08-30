"""
Assertion-aware red-flag extraction using medspaCy (ConText algorithm).
Replaces the old approach of regex-matching a symptom phrase anywhere in
the text (which can't tell "chest pain" from "denies chest pain" apart)
with a pipeline that classifies each match's negation/uncertainty/
historical/family status and only counts it as clinically present when
none of those apply.

"Uncertain" is handled deliberately differently from the other three:
a hedged finding ("possible facial droop") still gets escalated -- this
matches the system's own escalate-under-uncertainty philosophy rather
than discarding it the way negated/historical/family mentions are.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import medspacy
from medspacy.ner import TargetRule
from data.red_flag_template_bank import SYMPTOM_TARGET_PHRASES

_NLP = None


def get_pipeline():
    global _NLP
    if _NLP is None:
        nlp = medspacy.load()
        target_matcher = nlp.get_pipe("medspacy_target_matcher")
        rules = []
        for symptom_key, phrases in SYMPTOM_TARGET_PHRASES.items():
            for phrase in phrases:
                rules.append(TargetRule(phrase, symptom_key.upper()))
        target_matcher.add(rules)
        _NLP = nlp
    return _NLP


def extract_asserted_symptoms(text: str) -> dict:
    """Returns {symptom_key: {'present': bool, 'uncertain': bool}} for every
    symptom actually matched in the text. A symptom never mentioned is
    simply absent from the returned dict (caller should default to
    present=False for anything not present)."""
    nlp = get_pipeline()
    doc = nlp(text)
    result = {}
    for ent in doc.ents:
        key = ent.label_.lower()
        is_negative = ent._.is_negated or ent._.is_historical or ent._.is_family
        present = not is_negative
        # keep the most "present" reading if a symptom is mentioned twice
        if key not in result or present:
            result[key] = {"present": present, "uncertain": bool(ent._.is_uncertain)}
    return result


def naive_regex_baseline(text: str) -> dict:
    """The OLD approach for comparison: a symptom phrase appearing
    anywhere in the text counts as present, with zero negation handling."""
    text_l = text.lower()
    result = {}
    for symptom_key, phrases in SYMPTOM_TARGET_PHRASES.items():
        result[symptom_key] = any(p in text_l for p in phrases)
    return result


if __name__ == "__main__":
    from data.text_generation import generate_symptom_flags, compose_complaint_text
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
    print(f"NLP (medspaCy) accuracy:   {nlp_correct/total_checks:.4f}  ({len(nlp_errors)} errors)")
    print(f"Regex baseline accuracy:   {regex_correct/total_checks:.4f}  ({len(regex_errors)} errors)")

    print("\nsample NLP errors (should be rare, ideally only 'uncertain'-related):")
    for e in nlp_errors[:8]:
        print(" ", e)

    print("\nsample regex errors (should mostly be negated/historical/family cases):")
    from collections import Counter
    regex_error_trace_types = Counter(e[2] for e in regex_errors)
    print(" error breakdown by assertion type:", dict(regex_error_trace_types))
    for e in regex_errors[:8]:
        print(" ", e)
