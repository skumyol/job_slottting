from typing import List

VALID_SENIORITIES = [
    "Entry", "Junior", "Mid", "Senior", "Lead", "Manager", "Director", "VP", "C-Suite"
]
REQUIRED_FIELDS = [
    "inferred_title", "seniority", "function", "responsibilities", "required_skills", "confidence"
]


def validate_inference(inferred):
    issues = []

    # Required fields
    for field in REQUIRED_FIELDS:
        if field not in inferred or inferred[field] in (None, "", []):
            issues.append(f"missing_or_empty:{field}")

    # Confidence bounds
    confidence = inferred.get("confidence", 0)
    if not isinstance(confidence, (int, float)):
        issues.append("confidence_not_numeric")
    elif confidence < 0.0 or confidence > 1.0:
        issues.append("confidence_out_of_range")
    elif confidence < 0.6:
        issues.append("low_confidence")

    # Seniority enum
    seniority = inferred.get("seniority", "")
    if seniority and seniority not in VALID_SENIORITIES:
        issues.append(f"invalid_seniority:{seniority}")

    # Responsibilities guard
    responsibilities = inferred.get("responsibilities", [])
    if isinstance(responsibilities, list) and len(responsibilities) < 2:
        issues.append("insufficient_responsibilities")

    # Skills guard
    skills = inferred.get("required_skills", [])
    if isinstance(skills, list) and len(skills) < 3:
        issues.append("insufficient_skills")

    return {"valid": len(issues) == 0, "issues": issues}
