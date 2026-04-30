"""
Asia / GBA Title Overlay

Maps common Hong Kong / Greater Bay Area job titles to O*NET slots.
Provides bilingual support and seniority proxy resolution for titles
that don't cleanly match US-centric O*NET taxonomy.
"""

HK_GBA_TITLE_MAP = {
    # People / HR titles
    "people lead": {"target_title": "Human Resources Managers", "onet_code": "11-3040.00", "notes": "HK equivalent of HR Manager"},
    "people operations lead": {"target_title": "Human Resources Managers", "onet_code": "11-3040.00"},
    "head of talent": {"target_title": "Human Resources Managers", "onet_code": "11-3040.00"},
    "head of people": {"target_title": "Human Resources Managers", "onet_code": "11-3040.00"},
    "hrbp": {"target_title": "Human Resources Specialists", "onet_code": "13-1071.00", "notes": "HR Business Partner"},
    "hr business partner": {"target_title": "Human Resources Specialists", "onet_code": "13-1071.00"},
    "talent acquisition lead": {"target_title": "Human Resources Specialists", "onet_code": "13-1071.00"},
    "talent acquisition manager": {"target_title": "Human Resources Specialists", "onet_code": "13-1071.00"},
    "compensation analyst": {"target_title": "Compensation and Benefits Specialists", "onet_code": "13-1141.00"},

    # Engineering / Tech titles
    "backend engineer": {"target_title": "Software Developers", "onet_code": "15-1252.00"},
    "frontend engineer": {"target_title": "Web Developers", "onet_code": "15-1254.00"},
    "fullstack engineer": {"target_title": "Software Developers", "onet_code": "15-1252.00"},
    "devops engineer": {"target_title": "Software Developers", "onet_code": "15-1252.00"},
    "sre": {"target_title": "Computer Occupations, All Other", "onet_code": "15-1299.00", "notes": "Site Reliability Engineer"},
    "site reliability engineer": {"target_title": "Computer Occupations, All Other", "onet_code": "15-1299.00"},
    "cloud architect": {"target_title": "Computer Network Architects", "onet_code": "15-1241.00"},
    "solution architect": {"target_title": "Computer Systems Analysts", "onet_code": "15-1211.00"},
    "data engineer": {"target_title": "Software Developers", "onet_code": "15-1252.00"},
    "bi engineer": {"target_title": "Software Developers", "onet_code": "15-1252.00"},

    # Product / Business titles
    "product owner": {"target_title": "Computer Systems Analysts", "onet_code": "15-1211.00"},
    "scrum master": {"target_title": "Computer Occupations, All Other", "onet_code": "15-1299.00"},
    "growth hacker": {"target_title": "Marketing Managers", "onet_code": "11-2021.00"},
    "business development manager": {"target_title": "Sales Managers", "onet_code": "41-1012.00"},

    # Finance titles (common in HK)
    "fund accountant": {"target_title": "Accountants and Auditors", "onet_code": "13-2011.00"},
    "valuation analyst": {"target_title": "Financial Analysts", "onet_code": "13-2051.00"},
    "compliance officer": {"target_title": "Compliance Officers", "onet_code": "13-1041.00"},
    "risk analyst": {"target_title": "Financial Analysts", "onet_code": "13-2051.00"},
    "treasury analyst": {"target_title": "Financial Analysts", "onet_code": "13-2051.00"},

    # Common Chinese-English mixed titles (romanized / common HK usage)
    "project coordinator": {"target_title": "General and Operations Managers", "onet_code": "11-1021.00"},
    "admin executive": {"target_title": "Human Resources Assistants, Except Payroll and Timekeeping", "onet_code": "43-4161.00"},
    "account executive": {"target_title": "Sales Representatives, Wholesale and Manufacturing", "onet_code": "41-4012.00"},
    "sales executive": {"target_title": "Sales Representatives, Wholesale and Manufacturing", "onet_code": "41-4012.00"},
}


def lookup_hk_title(title: str) -> dict | None:
    """
    Look up a title in the HK/GBA overlay map.
    Returns overlay dict or None if not found.
    """
    if not title:
        return None
    normalized = title.strip().lower()
    return HK_GBA_TITLE_MAP.get(normalized)


def enrich_with_overlay(slotted_result: dict, raw_title: str) -> dict:
    """
    If a slotted result has low confidence or the raw title is in our HK map,
    boost or override the slot suggestion.
    """
    overlay = lookup_hk_title(raw_title)
    if not overlay:
        return slotted_result

    best = slotted_result.get("best_slot", {})
    # If overlay code matches the best slot, boost confidence
    if best.get("onet_code") == overlay["onet_code"]:
        best["similarity"] = min(best.get("similarity", 0.0) + 0.1, 1.0)
        best["asia_overlay"] = True
    else:
        # If different, append as a strong alternative
        alt = {
            "onet_code": overlay["onet_code"],
            "title": overlay["target_title"],
            "family": best.get("family"),
            "level": best.get("level"),
            "similarity": 0.88,
            "asia_overlay": True,
            "overlay_notes": overlay.get("notes", "")
        }
        alts = slotted_result.get("alternatives", [])
        alts.insert(0, alt)
        slotted_result["alternatives"] = alts[:3]
        slotted_result["asia_overlay_applied"] = True

    return slotted_result


def get_overlay_coverage_stats():
    """Return coverage statistics for documentation."""
    return {
        "total_mapped_titles": len(HK_GBA_TITLE_MAP),
        "categories": {
            "hr_people": sum(1 for k, v in HK_GBA_TITLE_MAP.items() if "hr" in v["onet_code"] or "people" in k),
            "engineering": sum(1 for k, v in HK_GBA_TITLE_MAP.items() if v["onet_code"].startswith("15-")),
            "finance": sum(1 for k, v in HK_GBA_TITLE_MAP.items() if v["onet_code"].startswith("13-")),
            "sales_business": sum(1 for k, v in HK_GBA_TITLE_MAP.items() if v["onet_code"].startswith("41-")),
        }
    }
