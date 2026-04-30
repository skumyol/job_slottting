#!/usr/bin/env python3
"""
Build O*NET 30.2 reference taxonomy from official US DoL data.

Downloads O*NET data, parses occupations, skills, alternate titles,
and job zones into a unified JSON reference file for slotting.

Usage:
    python scripts/build_onet.py [--output data/onet_reference.json]

Requirements:
    pip install requests pandas
"""
import argparse
import json
import re
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import requests

# O*NET 30.2 Database download URL (May 2025 release)
ONET_DB_URL = "https://www.onetcenter.org/dl_files/database/db_30_2_text.zip"
# Fallback to earlier compatible URLs if 30.2 is not available
ONET_DB_FALLBACK_URLS = [
    "https://www.onetcenter.org/dl_files/database/db_30_1_text.zip",
    "https://www.onetcenter.org/dl_files/database/db_29_1_text.zip",
]

# CSV file names inside the zip
OCCUPATION_DATA = "Occupation Data.txt"
ALTERNATE_TITLES = "Alternate Titles.txt"
SKILLS = "Skills.txt"
JOB_ZONES = "Job Zones.txt"


def download_onet_data():
    """Download O*NET database zip and return extracted text files."""
    urls = [ONET_DB_URL] + ONET_DB_FALLBACK_URLS
    last_error = None

    for url in urls:
        try:
            print(f"Downloading O*NET database from {url} ...")
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            print(f"Downloaded {len(resp.content) / 1024 / 1024:.1f} MB")

            with zipfile.ZipFile(BytesIO(resp.content)) as zf:
                file_list = zf.namelist()
                print(f"Files in archive: {len(file_list)}")

                files = {}
                for name in [OCCUPATION_DATA, ALTERNATE_TITLES, SKILLS, JOB_ZONES]:
                    matches = [f for f in file_list if f.endswith(name)]
                    if matches:
                        with zf.open(matches[0]) as fh:
                            files[name] = fh.read().decode("utf-8", errors="replace")
                return files
        except Exception as e:
            last_error = e
            print(f"  Failed: {e}")
            continue

    raise RuntimeError(f"Could not download O*NET data: {last_error}")


def _parse_tsv(text: str):
    """Parse O*NET tab-separated text file."""
    lines = text.strip().splitlines()
    if not lines:
        return []
    headers = [h.strip() for h in lines[0].split("\t")]
    rows = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < len(headers):
            continue
        row = {headers[i]: parts[i].strip() for i in range(len(headers))}
        rows.append(row)
    return rows


def _clean_description(desc: str) -> str:
    """Clean O*NET description text."""
    desc = desc.replace("  ", " ").strip()
    return desc


def build_onet_reference():
    """Build unified O*NET reference JSON."""
    files = download_onet_data()

    # Parse occupation data
    occupations = {}
    for row in _parse_tsv(files.get(OCCUPATION_DATA, "")):
        code = row.get("O*NET-SOC Code", "").strip()
        title = row.get("Title", "").strip()
        desc = _clean_description(row.get("Description", ""))
        if not code or not title:
            continue
        occupations[code] = {
            "onet_code": code,
            "title": title,
            "description": desc,
            "alternate_titles": [],
            "key_skills": [],
            "job_zone": None,
            "family": _infer_family(code, title),
            "level": "Individual Contributor",
        }

    # Parse alternate titles
    for row in _parse_tsv(files.get(ALTERNATE_TITLES, "")):
        code = row.get("O*NET-SOC Code", "").strip()
        alt_title = row.get("Alternate Title", "").strip()
        if code in occupations and alt_title:
            occupations[code]["alternate_titles"].append(alt_title)

    # Parse skills (top skills per occupation by importance)
    skills_by_occ = {}
    for row in _parse_tsv(files.get(SKILLS, "")):
        code = row.get("O*NET-SOC Code", "").strip()
        skill = row.get("Element Name", "").strip()
        importance = row.get("Element ID", "").strip()
        if code not in skills_by_occ:
            skills_by_occ[code] = []
        if skill:
            skills_by_occ[code].append(skill)

    for code, skill_list in skills_by_occ.items():
        if code in occupations:
            # Deduplicate and take top unique skills
            seen = set()
            top_skills = []
            for s in skill_list:
                if s.lower() not in seen:
                    seen.add(s.lower())
                    top_skills.append(s)
                    if len(top_skills) >= 8:
                        break
            occupations[code]["key_skills"] = top_skills

    # Parse job zones
    for row in _parse_tsv(files.get(JOB_ZONES, "")):
        code = row.get("O*NET-SOC Code", "").strip()
        zone = row.get("Job Zone", "").strip()
        if code in occupations and zone:
            try:
                occupations[code]["job_zone"] = int(zone)
            except ValueError:
                pass

    # Infer seniority level from title keywords + job zone
    for code, occ in occupations.items():
        occ["level"] = _infer_seniority(occ["title"], occ.get("job_zone"))

    # Convert to list and sort by code
    ref_list = sorted(occupations.values(), key=lambda x: x["onet_code"])
    return ref_list


def _infer_family(code: str, title: str) -> str:
    """Infer job family from SOC major group code."""
    major = code.split("-")[0] if "-" in code else ""
    family_map = {
        "11": "Management",
        "13": "Business and Financial Operations",
        "15": "Computer and Mathematical",
        "17": "Architecture and Engineering",
        "19": "Life, Physical, and Social Science",
        "21": "Community and Social Service",
        "23": "Legal",
        "25": "Education, Training, and Library",
        "27": "Arts, Design, Entertainment, Sports, and Media",
        "29": "Healthcare Practitioners and Technical",
        "31": "Healthcare Support",
        "33": "Protective Service",
        "35": "Food Preparation and Serving Related",
        "37": "Building and Grounds Cleaning and Maintenance",
        "39": "Personal Care and Service",
        "41": "Sales and Related",
        "43": "Office and Administrative Support",
        "45": "Farming, Fishing, and Forestry",
        "47": "Construction and Extraction",
        "49": "Installation, Maintenance, and Repair",
        "51": "Production",
        "53": "Transportation and Material Moving",
        "55": "Military Specific",
    }
    return family_map.get(major, "Other")


def _infer_seniority(title: str, job_zone: int | None) -> str:
    """Infer seniority from title keywords and O*NET job zone."""
    t = title.lower()
    if any(w in t for w in ["chief", "ceo", "cto", "cfo", "coo", "president", "founder"]):
        return "C-Suite"
    if any(w in t for w in ["vice president", "vp ", "vp,"]):
        return "VP"
    if "director" in t or "head of" in t:
        return "Director"
    if "manager" in t or "supervisor" in t or "lead" in t:
        return "Manager"
    if "senior" in t or "sr." in t or "sr " in t or "principal" in t:
        return "Senior"
    if any(w in t for w in ["junior", "jr.", "jr ", "associate", "entry", "trainee"]):
        return "Junior"
    if any(w in t for w in ["intern", "co-op", "apprentice"]):
        return "Entry"

    # Fallback to job zone
    if job_zone is not None:
        if job_zone >= 5:
            return "Senior"
        if job_zone <= 2:
            return "Entry"
    return "Individual Contributor"


def main():
    parser = argparse.ArgumentParser(description="Build O*NET reference taxonomy")
    parser.add_argument("--output", default="data/onet_reference.json", help="Output JSON path")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ref = build_onet_reference()

    # Summary stats
    total = len(ref)
    with_alts = sum(1 for r in ref if r["alternate_titles"])
    with_skills = sum(1 for r in ref if r["key_skills"])
    with_zones = sum(1 for r in ref if r["job_zone"] is not None)

    print(f"\n{'=' * 50}")
    print(f"O*NET Reference Build Complete")
    print(f"{'=' * 50}")
    print(f"Total occupations: {total}")
    print(f"With alternate titles: {with_alts}")
    print(f"With skills: {with_skills}")
    print(f"With job zones: {with_zones}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
