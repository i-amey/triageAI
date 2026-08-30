"""
Starter template bank mapping structured red-flag/symptom booleans to
free-text phrasings, by assertion type. This is what makes the negation
problem real in synthetic data -- generating random text alone won't
produce enough negation/uncertainty/family-history cases to matter, so
we inject them deliberately, on purpose, at a controlled rate.

Each symptom has 5 assertion-type buckets:
  affirmed   -- symptom is genuinely present (ground truth = True)
  negated    -- explicitly denied ("denies X", "no X")
  uncertain  -- hedged ("possible X", "uncertain")
  historical -- past, not current ("history of X, none now")
  family     -- someone else's history, not the patient's

Ground truth is True only for "affirmed". All other buckets are
deliberately-injected TEXT that a naive regex would misread as positive,
but which medspaCy's ConText should correctly classify as not-currently-
present. This is a starter set (10 symptoms x ~10 phrasings) -- extend
with more symptoms and more phrasing variety as the corpus grows; keep
new entries reviewed for clinical plausibility rather than LLM-generated
at record-generation time, so the bank stays a fixed, auditable artifact.
"""

TEMPLATE_BANK = {
    "chest_pain": {
        "affirmed": [
            "crushing chest pain radiating to left arm",
            "sharp chest pain for the last hour, 8 out of 10",
            "chest tightness with exertion, ongoing",
        ],
        "negated": [
            "denies chest pain",
            "no chest pain reported",
            "chest pain ruled out on exam",
        ],
        "uncertain": [
            "vague chest discomfort, patient unsure if it's pain",
            "possible chest tightness, uncertain onset",
        ],
        "historical": [
            "history of chest pain last year, none currently",
        ],
        "family": [
            "family history of cardiac chest pain, patient asymptomatic",
        ],
    },
    "shortness_of_breath": {
        "affirmed": [
            "severe shortness of breath, unable to finish sentences",
            "shortness of breath at rest, worsening over the day",
            "difficulty breathing since this morning",
        ],
        "negated": [
            "no shortness of breath noted",
            "denies difficulty breathing",
            "breathing comfortably on exam",
        ],
        "uncertain": [
            "possible mild breathlessness, patient uncertain",
        ],
        "historical": [
            "history of shortness of breath with prior pneumonia, resolved",
        ],
        "family": [
            "family history of shortness of breath / lung disease",
        ],
    },
    "facial_droop": {
        "affirmed": [
            "facial droop and slurred speech, started 20 min ago",
            "left-sided facial droop noted on exam",
        ],
        "negated": [
            "no facial droop",
            "facial symmetry intact, droop denied",
        ],
        "uncertain": [
            "possible facial droop, uncertain exam findings",
        ],
        "historical": [
            "history of facial droop from prior stroke, fully resolved",
        ],
        "family": [
            "family history of stroke, patient reports no droop",
        ],
    },
    "new_confusion": {
        "affirmed": [
            "new confusion, disoriented to place and time",
            "increasingly confused since arrival per bedside assessment",
        ],
        "negated": [
            "denies confusion, alert and oriented",
            "no new confusion noted",
        ],
        "uncertain": [
            "possible mild confusion, difficult to assess reliably",
        ],
        "historical": [
            "history of confusion during prior UTI, resolved with treatment",
        ],
        "family": [
            "family history of dementia, patient currently oriented",
        ],
    },
    "severe_abdominal_pain": {
        "affirmed": [
            "severe abdominal pain, sudden onset, 9 out of 10",
            "rigid abdomen, unable to lie still from pain",
        ],
        "negated": [
            "denies abdominal pain",
            "abdomen soft and non-tender, no pain reported",
        ],
        "uncertain": [
            "vague abdominal discomfort, severity unclear",
        ],
        "historical": [
            "history of severe abdominal pain from prior gallstones, resolved",
        ],
        "family": [
            "family history of abdominal conditions, patient denies current pain",
        ],
    },
    "seizure": {
        "affirmed": [
            "witnessed seizure activity on arrival",
            "active seizure lasting several minutes per EMS",
        ],
        "negated": [
            "no seizure activity observed",
            "denies any seizure-like episodes",
        ],
        "uncertain": [
            "possible seizure per bystander, unwitnessed by staff",
        ],
        "historical": [
            "history of seizure disorder, none today, at baseline",
        ],
        "family": [
            "family history of epilepsy, patient has no seizure activity",
        ],
    },
    "syncope": {
        "affirmed": [
            "witnessed loss of consciousness with fall",
            "syncopal episode reported by bystanders",
        ],
        "negated": [
            "denies loss of consciousness",
            "no syncope, remained conscious throughout",
        ],
        "uncertain": [
            "possible brief loss of consciousness, unclear per patient",
        ],
        "historical": [
            "history of syncope years ago, none since",
        ],
        "family": [
            "family history of fainting spells, patient reports none",
        ],
    },
    "active_hemorrhage": {
        "affirmed": [
            "active uncontrolled bleeding from laceration",
            "visible hemorrhage, pressure dressing applied by EMS",
        ],
        "negated": [
            "no active bleeding noted",
            "hemorrhage denied on exam, no bleeding observed",
        ],
        "uncertain": [
            "possible minor bleeding, difficult to assess under clothing",
        ],
        "historical": [
            "history of GI bleed last year, none currently",
        ],
        "family": [
            "family history of bleeding disorder, patient has no active bleeding",
        ],
    },
    "severe_headache": {
        "affirmed": [
            "worst headache of life, sudden onset",
            "severe headache, 10 out of 10, with photophobia",
        ],
        "negated": [
            "denies headache",
            "no headache reported",
        ],
        "uncertain": [
            "mild-to-moderate headache, severity uncertain",
        ],
        "historical": [
            "history of migraines, none today",
        ],
        "family": [
            "family history of aneurysm, patient denies headache",
        ],
    },
    "suicidal_ideation": {
        "affirmed": [
            "reports active suicidal ideation with a plan",
            "expresses thoughts of self-harm today",
        ],
        "negated": [
            "denies suicidal ideation",
            "no thoughts of self-harm reported",
        ],
        "uncertain": [
            "ambiguous statements, unclear if suicidal intent present",
        ],
        "historical": [
            "history of suicidal ideation two years ago, denies current thoughts",
        ],
        "family": [
            "family history of suicide, patient denies current ideation",
        ],
    },
}

# maps each symptom key to the surface-form phrase(s) a target matcher
# should look for -- used by engine/nlp_assertion.py to build TargetRules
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

SYMPTOM_KEYS = list(TEMPLATE_BANK.keys())
