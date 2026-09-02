"""
Shared red-flag text patterns for the deterministic safety net.

The safety net itself lives in engine/real_rules_engine.py, which works on
the real CSV schema and gets its life-threat / emergent symptom detection
from the assertion-aware ConText pipeline (engine/nlp_assertion.py) rather
than from bare regex. What stays here is the small set of patterns that
ConText does not cover -- mechanism-of-injury and behavioral cues that are
matched as plain text -- plus the matcher they share.

Kept as its own module so the pattern lists are edited in one place and
`real_rules_engine` imports them rather than redefining them.
"""

import re

# Patterns that don't hit hard vitals thresholds but still warrant prompt
# (not deferrable) evaluation -- localized peritoneal signs, trauma mechanism
# that outpaces reassuring vitals, behavioral/safety risk, suspected fracture
MODERATE_CONCERN_PATTERNS = [
    r"guard", r"agitat", r"disorganized speech", r"seatbelt", r"deformity",
    r"suspected fracture", r"unable to bear weight", r"self.?harm",
]

# Head-strike mechanism. Combined with an anticoagulation-proxy history
# (hx_coagulopathy / hx_atrial_fibrillation), vitals alone will not flag the
# intracranial bleed risk -- this is the BUS03 floor in real_rules_engine.py.
HEAD_STRIKE_PATTERNS = [r"scalp", r"head strike", r"\bloc\b", r"loss of consciousness", r"hit.{0,10}head"]


def _text_matches(patterns, *texts) -> bool:
    blob = " ".join(t for t in texts if t).lower()
    return any(re.search(p, blob) for p in patterns)
