import re

# Common abbreviation expansions for job titles
ABBREVIATIONS = {
    r"\bsr\.?\b": "Senior",
    r"\bjr\.?\b": "Junior",
    r"\bswe\b": "Software Engineer",
    r"\bpm\b": "Product Manager",
    r"\bhr\b": "Human Resources",
    r"\bhrbp\b": "HR Business Partner",
    r"\bdba\b": "Database Administrator",
    r"\bsre\b": "Site Reliability Engineer",
    r"\bui/ux\b": "UI/UX",
    r"\bml\b": "Machine Learning",
    r"\bai\b": "Artificial Intelligence",
    r"\bvp\b": "Vice President",
    r"\bcto\b": "Chief Technology Officer",
    r"\bceo\b": "Chief Executive Officer",
    r"\bcfo\b": "Chief Financial Officer",
    r"\b coo\b": "Chief Operating Officer",
    r"\bqa\b": "Quality Assurance",
    r"\bdevops\b": "DevOps",
    r"\bbi\b": "Business Intelligence",
}

NOISE_PATTERNS = [
    r"\[.*?\]",       # [Remote], [Contract], etc.
    r"\(.*?\)",       # (Remote), (Contract), etc.
    r"\b-\s*",        # Leading hyphen artifacts
    r"\s*\|\s*",      # | separators
    r"\s*/\s*",       # / separators
]


def normalize_job_input(title, description=""):
    raw_title = title.strip()

    # Strip noise patterns
    cleaned = raw_title
    for pattern in NOISE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned)

    # Expand abbreviations (case-insensitive)
    cleaned_lower = cleaned.lower()
    for pattern, expansion in ABBREVIATIONS.items():
        cleaned = re.sub(pattern, expansion, cleaned, flags=re.IGNORECASE)

    # Normalize whitespace and title-case
    cleaned = re.sub(r"\s+", " ", cleaned.strip())
    cleaned = cleaned.title()

    return {
        "title": cleaned,
        "raw_title": raw_title,
        "description": description.strip(),
        "has_description": bool(description),
    }
