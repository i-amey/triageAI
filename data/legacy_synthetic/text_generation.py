"""
Turns a dict of structured symptom booleans into free-text chief-complaint
text -- and, critically, deliberately injects negated/uncertain/
historical/family mentions for a fraction of the FALSE symptoms, so the
generated corpus actually contains enough of the cases that break naive
regex matching to be worth testing against.

Ground truth (the structured boolean) is untouched by any of this --
"denies chest pain" in the text does not make chest_pain=True. The text
is a noisy, sometimes-misleading-if-you-don't-parse-it-properly
observation layer on top of the true structured state, same as real
triage narratives are.
"""

import os
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.legacy_synthetic.red_flag_template_bank import TEMPLATE_BANK, SYMPTOM_KEYS

# probability that a FALSE symptom still gets an explicit (negated/
# uncertain/historical/family) mention in the text, vs. being omitted
# entirely (the realistic majority case -- most charting doesn't mention
# every symptom the patient doesn't have)
P_EXPLICIT_NEGATIVE_MENTION = 0.30

# relative weights across the four non-affirmed assertion types, given
# that an explicit mention happens
NEGATIVE_ASSERTION_WEIGHTS = {"negated": 0.55, "uncertain": 0.20, "historical": 0.15, "family": 0.10}


def generate_symptom_flags(rng: np.random.Generator, severity: float) -> dict:
    """Decide which symptoms are truly present, loosely coupled to severity
    so higher-severity synthetic patients have a higher (not certain)
    chance of a matching red flag -- avoids every red flag being
    independent of the rest of the case."""
    flags = {}
    base_p = np.clip(severity / 6.0, 0.02, 0.6)
    for key in SYMPTOM_KEYS:
        flags[key] = bool(rng.random() < base_p * rng.uniform(0.3, 1.3))
    return flags


def compose_complaint_text(flags: dict, rng: np.random.Generator) -> tuple:
    """Returns (text, assertion_trace) where assertion_trace maps each
    symptom key to the assertion type actually used in the text
    ("affirmed" | "negated" | "uncertain" | "historical" | "family" |
    "omitted"), independent of the ground-truth flags dict itself."""
    snippets = []
    trace = {}

    for key in SYMPTOM_KEYS:
        bank = TEMPLATE_BANK[key]
        if flags[key]:
            snippet = rng.choice(bank["affirmed"])
            trace[key] = "affirmed"
            snippets.append(snippet)
        else:
            if rng.random() < P_EXPLICIT_NEGATIVE_MENTION:
                types = list(NEGATIVE_ASSERTION_WEIGHTS.keys())
                weights = list(NEGATIVE_ASSERTION_WEIGHTS.values())
                assertion_type = rng.choice(types, p=weights)
                # some symptoms may not have every bucket populated; fall back to negated
                options = bank.get(assertion_type) or bank["negated"]
                snippet = rng.choice(options)
                trace[key] = assertion_type
                snippets.append(snippet)
            else:
                trace[key] = "omitted"

    rng.shuffle(snippets) if len(snippets) > 1 else None
    if not snippets:
        return "no specific complaints volunteered", trace
    # join as separate sentences (capitalized, period-terminated) -- NOT
    # semicolons. medspaCy's sentencizer does not reliably split on
    # semicolons, so a negation trigger in one clause ("denies X") can
    # bleed its scope into an unrelated affirmed clause ("chest pain")
    # joined by a semicolon. Proper sentence boundaries keep each
    # clause's assertion status independent, which is the entire point
    # of switching from regex to a ConText-based pipeline in the first
    # place -- confirmed by direct test, see build spec Section on NLP.
    sentences = [s[0].upper() + s[1:] + "." for s in snippets]
    text = " ".join(sentences)
    return text, trace


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    for severity in [0.5, 2.0, 4.5]:
        flags = generate_symptom_flags(rng, severity)
        text, trace = compose_complaint_text(flags, rng)
        print(f"\nseverity={severity}")
        print(" true flags:", {k: v for k, v in flags.items() if v})
        print(" text:", text)
        print(" trace:", {k: v for k, v in trace.items() if v != "omitted"})
