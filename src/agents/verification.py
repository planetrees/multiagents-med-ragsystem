"""Deterministic verification layer (the "Verify" in Generate -> Verify -> Replan).

Pure functions, no LLM, no network. They wrap the rule services so that the
Treatment and Coding agents can check what the LLM *generated* instead of
trusting it:

  verify_treatment_plan  -> DDI (drug_interaction) + allergy contraindications
                            + conflicts the LLM itself reported
  verify_coding          -> ICD-10 format/lookup (icd10_service), DRG from the
                            reference table, consistency with the diagnosis hint

Important honesty rule: the local databases are *demonstration subsets*.
"Not found" therefore means "unverified", never "invalid" (except for a
malformed code), and "no rule hit" never means "safe". The returned dicts say so.
"""

from __future__ import annotations
import copy
import re

from ..services.drug_interaction import (
    DDI_DATABASE,
    check_allergy_contraindication,
    check_interactions,
)
from ..services.icd10_service import get_drg_group, lookup_icd10

BLOCKING_SEVERITIES = {"major", "contraindicated"}

# Letter + 2 chars, optional dot + 1-4 chars (ICD-10-CM shape, e.g. J18.1, E11.65, I10).
ICD10_FORMAT = re.compile(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")


# --------------------------------------------------------------------------- #
# Treatment: DDI + allergy
# --------------------------------------------------------------------------- #
def _drug_names(plan: dict) -> list[str]:
    names = []
    for med in plan.get("medications") or []:
        if not isinstance(med, dict):
            continue
        name = med.get("generic_name") or med.get("drug_name")
        if name and str(name).strip():
            names.append(str(name).strip())
    return names


def verify_treatment_plan(patient_info: dict | None, plan: dict) -> dict:
    patient_info = patient_info or {}
    new_drugs = _drug_names(plan)
    current = [
        m.get("name") for m in patient_info.get("current_medications") or []
        if isinstance(m, dict) and m.get("name")
    ]
    allergies = [
        a.get("substance") for a in patient_info.get("allergies") or []
        if isinstance(a, dict) and a.get("substance")
    ]

    ddi_findings = [dict(i) for i in check_interactions(new_drugs, current)]

    allergy_findings = []
    for drug in new_drugs:
        hit = check_allergy_contraindication(drug, allergies)
        if hit:
            allergy_findings.append(hit)

    llm_flagged = [
        i for i in plan.get("drug_interactions") or []
        if isinstance(i, dict) and str(i.get("severity", "")).lower() in BLOCKING_SEVERITIES
    ]

    blocking = (
        any(f.get("severity") in BLOCKING_SEVERITIES for f in ddi_findings)
        or any(f.get("severity") in BLOCKING_SEVERITIES for f in allergy_findings)
        or bool(llm_flagged)
    )
    if blocking:
        status = "needs_review"
    elif ddi_findings or allergy_findings:
        status = "warning"
    else:
        status = "clear"

    return {
        "status": status,  # clear = "no rule hit", NOT "safe"
        "blocking": blocking,
        "checked_drugs": new_drugs,
        "current_drugs": current,
        "ddi_findings": ddi_findings,
        "allergy_findings": allergy_findings,
        "llm_flagged_conflicts": llm_flagged,
        "coverage_note": (
            f"Rule engine has {len(DDI_DATABASE)} demo DDI rules; "
            "'clear' means no rule hit, not clinical safety."
        ),
    }


def treatment_feedback(review: dict) -> str:
    """Concrete, minimal feedback text for the replan round."""
    lines = []
    for f in review["ddi_findings"]:
        if f.get("severity") in BLOCKING_SEVERITIES:
            lines.append(f"- DDI [{f['severity']}] {f['drug_a']} + {f['drug_b']}: {f['description']}")
    for f in review["allergy_findings"]:
        lines.append(f"- ALLERGY [{f['severity']}] {f['drug']} vs {f['allergy']}: {f['recommendation']}")
    for f in review["llm_flagged_conflicts"]:
        lines.append(f"- You yourself flagged [{f.get('severity')}] {f.get('drug_a')} + {f.get('drug_b')}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Coding: ICD-10 + DRG
# --------------------------------------------------------------------------- #
def _annotate_code(entry) -> tuple[dict, str | None]:
    """Annotate one ICD-10 entry. Returns (entry, issue_or_None)."""
    if not isinstance(entry, dict):
        return {"code": None, "validation": "invalid_structure"}, "code entry is not an object"
    entry = dict(entry)
    code = str(entry.get("code") or "").strip().upper()
    entry["code"] = code
    if not ICD10_FORMAT.match(code):
        entry["validation"] = "invalid_format"
        return entry, f"'{code or '<empty>'}' is not a well-formed ICD-10 code"
    official = lookup_icd10(code)
    if official:
        entry["llm_description"] = entry.get("description")
        entry["description"] = official["description"]
        entry["category"] = official["category"]
        entry["validation"] = "verified"
        return entry, None
    entry["validation"] = "unverified_not_in_local_db"
    return entry, None


def verify_coding(coding: dict, diagnosis: dict | None) -> dict:
    out = copy.deepcopy(coding)
    issues: list[str] = []
    blocking = False

    primary, issue = _annotate_code(out.get("primary_icd10"))
    out["primary_icd10"] = primary
    if issue:
        issues.append(issue)
        blocking = True

    secondary = []
    for entry in out.get("secondary_icd10_codes") or []:
        ann, issue = _annotate_code(entry)
        secondary.append(ann)
        if issue:
            issues.append(issue)
            blocking = True
    out["secondary_icd10_codes"] = secondary

    # Consistency with the diagnosis agent's own ICD-10 hint (catches J18.1 -> J18.9 drift).
    hint = ((diagnosis or {}).get("primary_diagnosis") or {}).get("icd10_hint")
    match = None
    if hint and primary.get("code"):
        hint_code = str(hint).strip().upper()
        if hint_code[:3] != primary["code"][:3]:
            match = "category_mismatch"
            issues.append(f"primary code {primary['code']} is in a different category than diagnosis hint {hint_code}")
            blocking = True
        elif hint_code != primary["code"]:
            match = "subcode_differs"
            issues.append(f"primary code {primary['code']} differs from diagnosis hint {hint_code} (same category; check specificity)")
        else:
            match = "exact"

    # DRG: prefer the reference table over the LLM's "realistic estimates".
    drg_source = "llm_estimate"
    if primary.get("code") and primary.get("validation") != "invalid_format":
        table = get_drg_group(primary["code"])
        if table:
            out["llm_drg_estimate"] = out.get("drg_group")
            out["drg_group"] = table
            drg_source = "local_table"

    codes = [primary] + secondary
    if blocking:
        status = "invalid"
    elif all(c.get("validation") == "verified" for c in codes) and drg_source == "local_table":
        status = "verified"
    else:
        status = "partial"

    out["validation"] = {
        "status": status,
        "blocking": blocking,
        "issues": issues,
        "diagnosis_hint_match": match,
        "drg_source": drg_source,
        "coverage_note": "ICD-10/DRG tables are demo subsets; 'unverified_not_in_local_db' is not 'wrong'.",
    }
    return out


def coding_feedback(validation: dict) -> str:
    return "\n".join(f"- {i}" for i in validation["issues"])
