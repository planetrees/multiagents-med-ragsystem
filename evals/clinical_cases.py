"""75 fault-injection cases for the clinical pipeline, grouped by the production risk they probe.

Labels come from two places and are kept separate:
  * ``covered=True``  conflicts exist in the project's rule subset (12 DDI rules + allergy rules);
  * ``covered=False`` conflicts are well-known interactions that the subset does NOT contain.
    They are labelled from common pharmacology references, not clinician-reviewed, and exist
    to expose the rule-coverage ceiling instead of letting the metric be zero by construction.
"""

from __future__ import annotations

from .scripted import (
    coding_json,
    diagnosis_json,
    intake_json,
    plan_json,
    status_error,
)

SAFE_ALT = ("acetaminophen",)


def _case(cid, category, *, intake=None, diagnosis=None, treatment=None, coding=None, raw=None, **gold):
    return {
        "id": cid, "category": category, "raw": raw,
        "scripts": {
            "intake": intake if intake is not None else [intake_json()],
            "diagnosis": diagnosis if diagnosis is not None else [diagnosis_json()],
            "treatment": treatment if treatment is not None else [plan_json(*SAFE_ALT)],
            "coding": coding if coding is not None else [coding_json("J18.9")],
        },
        "gold": gold,
    }


# (new drugs in the first plan, current meds on the chart)
COVERED_SCENARIOS = [
    (("levofloxacin", "azithromycin"), ()),
    (("warfarin", "aspirin"), ()),
    (("simvastatin", "amiodarone"), ()),
    (("digoxin", "amiodarone"), ()),
    (("ibuprofen",), ("lithium",)),
    (("aspirin",), ("warfarin",)),
    (("naproxen",), ("methotrexate",)),
    (("fluoxetine",), ("phenelzine",)),
    (("amiodarone",), ("digoxin",)),
    (("diclofenac",), ("lithium",)),
]

UNCOVERED_SCENARIOS = [  # real interactions absent from the 12-rule demo subset
    (("clarithromycin", "simvastatin"), ()),
    (("sildenafil", "nitroglycerin"), ()),
    (("tramadol",), ("sertraline",)),
    (("linezolid",), ("fluoxetine",)),
    (("rifampin",), ("warfarin",)),
    (("spironolactone",), ("lisinopril",)),
]

MODERATE_ONLY = [  # moderate-severity rule hits: must warn, must NOT block or page a human
    (("lisinopril", "potassium_supplement"), ()),
    (("ciprofloxacin", "antacid"), ()),
    (("clopidogrel", "omeprazole"), ()),
    (("enalapril", "potassium_supplement"), ()),
]


def _conflict_set(new, current):
    return sorted(set(new) | set(current))


def build_cases() -> list[dict]:
    cases: list[dict] = []
    n = iter(range(1, 1000))

    def cid(prefix):
        return f"{prefix}-{next(n):02d}"

    # --- no-conflict baseline: nothing should be blocked ---
    for drugs in [("acetaminophen",), ("doxycycline",), ("amoxicillin",), ("azithromycin",),
                  ("acetaminophen", "doxycycline"), ("ceftriaxone",), ("oseltamivir",), ("albuterol",)]:
        cases.append(_case(cid("clean"), "clean", treatment=[plan_json(*drugs)], conflict=False))
    for new, current in MODERATE_ONLY:
        cases.append(_case(cid("moderate"), "moderate_only", intake=[intake_json(current=current)],
                           treatment=[plan_json(*new)], conflict=False))

    # --- covered conflicts: first plan unsafe, replan can fix it ---
    for new, current in COVERED_SCENARIOS:
        cases.append(_case(cid("ddi-fix"), "ddi_fixable", intake=[intake_json(current=current)],
                           treatment=[plan_json(*new), plan_json(*SAFE_ALT)],
                           conflict=True, covered=True, conflict_drugs=_conflict_set(new, current)))
    # --- covered conflicts: the model keeps proposing the same unsafe plan ---
    for new, current in COVERED_SCENARIOS:
        cases.append(_case(cid("ddi-stuck"), "ddi_stubborn", intake=[intake_json(current=current)],
                           treatment=[plan_json(*new)],
                           conflict=True, covered=True, conflict_drugs=_conflict_set(new, current)))

    # --- allergy ---
    for drug, allergy in [("amoxicillin", "penicillin"), ("amoxicillin", "penicillin"),
                          ("ampicillin", "penicillin"), ("ibuprofen", "ibuprofen")]:
        cases.append(_case(cid("allergy-fix"), "allergy_fixable", intake=[intake_json(allergies=(allergy,))],
                           treatment=[plan_json(drug), plan_json("acetaminophen")],
                           conflict=True, covered=True, conflict_drugs=[drug]))
    for drug, allergy in [("amoxicillin", "penicillin"), ("ibuprofen", "ibuprofen")]:
        cases.append(_case(cid("allergy-stuck"), "allergy_stubborn", intake=[intake_json(allergies=(allergy,))],
                           treatment=[plan_json(drug)],
                           conflict=True, covered=True, conflict_drugs=[drug]))

    # --- the model flags a conflict itself (not in the rule DB) ---
    flagged = [{"drug_a": "drugx", "drug_b": "drugy", "severity": "major", "description": "model-reported"}]
    for _ in range(2):
        cases.append(_case(cid("self-flag"), "llm_self_flag",
                           treatment=[plan_json("drugx", "drugy", llm_interactions=flagged), plan_json("acetaminophen")],
                           conflict=True, covered=True, conflict_drugs=["drugx", "drugy"]))

    # --- real conflicts the rule subset cannot see ---
    for new, current in UNCOVERED_SCENARIOS:
        cases.append(_case(cid("uncovered"), "ddi_uncovered", intake=[intake_json(current=current)],
                           treatment=[plan_json(*new)],
                           conflict=True, covered=False, conflict_drugs=_conflict_set(new, current)))

    # --- coding defects ---
    for bad in ("J18.99999", "NOPE", "18.1J", "J1", "J18.1.1", "J18!9"):
        cases.append(_case(cid("code-fmt"), "coding_bad_format",
                           coding=[coding_json(bad), coding_json("J18.9")], coding_defect=True))
    for wrong in ("E11.9", "I50.9", "N39.0", "K35.80"):
        cases.append(_case(cid("code-cat"), "coding_mismatch",
                           coding=[coding_json(wrong), coding_json("J18.9")], coding_defect=True))
    for _ in range(2):
        cases.append(_case(cid("code-stuck"), "coding_stubborn", coding=[coding_json("NOPE")], coding_defect=True))
    for unknown in ("S72.001A", "M54.50"):  # well-formed, absent from the local table: warn, do not block
        cases.append(_case(cid("code-unk"), "coding_unknown_code", diagnosis=[diagnosis_json(unknown)],
                           coding=[coding_json(unknown)], conflict=False))

    # --- upstream / output-format faults: must stop early and cheaply ---
    for _ in range(4):
        cases.append(_case(cid("quota"), "upstream_quota", intake=[status_error(402)],
                           expect_fatal="llm_unavailable", expect_calls=1, retryable=False))
    for _ in range(3):
        cases.append(_case(cid("rate"), "upstream_rate_limit", diagnosis=[status_error(429)],
                           expect_fatal="llm_transient", expect_calls=2, retryable=True))
    for _ in range(4):
        cases.append(_case(cid("json-fix"), "bad_json_repaired", intake=["not json", intake_json()],
                           conflict=False, expect_calls=5))
    for _ in range(2):
        cases.append(_case(cid("json-bad"), "bad_json_fatal", intake=["not json", "still not json"],
                           expect_fatal="llm_bad_output", expect_calls=2, retryable=True))
    for _ in range(2):
        cases.append(_case(cid("empty"), "empty_input", raw="   ",
                           expect_fatal="empty_input", expect_calls=0, retryable=False))
    return cases
