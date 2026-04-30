#!/usr/bin/env python3
"""
Minimal but realistic + runnable pipeline demo.

This script demonstrates the full workflow in a single file:
- Load O*NET reference data
- Build FAISS embedding index
- Mock LLM inference (ready to swap for real LLM)
- Slot jobs into taxonomy
- Show results

Usage:
    cd /path/to/project
    source backend/bin/activate
    python scripts/demo_pipeline.py
"""

import json
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -----------------------------
# 1. LOAD DATASETS
# -----------------------------

def load_data():
    """Load O*NET reference data."""
    data_path = Path(__file__).parent.parent / "data" / "onet_reference.json"

    with open(data_path) as f:
        onet_data = json.load(f)

    print(f"Loaded {len(onet_data)} O*NET roles")
    return onet_data

# -----------------------------
# 2. EMBEDDING MODEL & INDEX
# -----------------------------

class OnetIndex:
    """FAISS index for O*NET job matching."""

    def __init__(self, onet_data):
        self.onet_data = onet_data
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = self._build_index()

    def _build_index(self):
        """Build FAISS index from O*NET data."""
        texts = [
            f"{r['title']}. {r['description']} {' '.join(r.get('key_skills', []))}"
            for r in self.onet_data
        ]

        print(f"Building embeddings for {len(texts)} occupations...")
        embeddings = self.model.encode(texts, normalize_embeddings=True).astype("float32")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # Inner product = cosine similarity for normalized vectors
        index.add(embeddings)

        print(f"Index built: {index.ntotal} vectors, {dim} dimensions")
        return index

    def search(self, text, top_k=3):
        """Search for similar occupations."""
        embedding = self.model.encode([text], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            ref = self.onet_data[idx]
            results.append({
                "onet_code": ref["onet_code"],
                "title": ref["title"],
                "family": ref.get("family"),
                "level": ref.get("level"),
                "similarity": float(score)
            })

        return results

# -----------------------------
# 3. LLM INFERENCE (Mock with upgrade path)
# -----------------------------

def infer_job(title, description="", use_llm=False):
    """
    Infer structured job data.

    Args:
        title: Job title
        description: Optional description
        use_llm: If True, try to use Ollama/NVIDIA/OpenAI

    Returns:
        Dict with inferred_title, seniority, function, responsibilities, skills, confidence
    """
    # Try real LLM if requested
    if use_llm:
        try:
            return _call_ollama(title, description)
        except Exception as e:
            print(f"  LLM failed ({e}), falling back to heuristic")

    # Heuristic fallback (always works)
    return _heuristic_infer(title, description)


def _call_ollama(title, description):
    """Call Ollama for inference (optional)."""
    import requests

    prompt = f"""You are an expert HR analyst.

Given a job title and description, return structured job data as JSON.

Title: {title}
Description: {description if description else "None provided"}

Return ONLY a JSON object with these fields:
- inferred_title: canonical standardized title
- seniority: one of [Entry, Junior, Mid, Senior, Lead, Manager, Director, VP, C-Suite]
- function: primary business function (Engineering, HR, Marketing, Sales, Finance, etc.)
- responsibilities: list of 3-5 key responsibilities
- required_skills: list of 5-8 required skills
- confidence: float 0.0-1.0

Output valid JSON only, no markdown fences."""

    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "mistral", "prompt": prompt, "stream": False},
        timeout=30
    )
    r.raise_for_status()

    text = r.json()["response"]
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)


def _heuristic_infer(title, description=""):
    """Rule-based inference when LLM unavailable."""
    title_lower = title.lower()

    # Infer seniority
    seniority = "Mid"
    if any(w in title_lower for w in ["chief", "ceo", "cto", "vp", "vice president"]):
        seniority = "C-Suite"
    elif any(w in title_lower for w in ["director", "head of"]):
        seniority = "Director"
    elif any(w in title_lower for w in ["manager", "lead"]):
        seniority = "Manager"
    elif any(w in title_lower for w in ["senior", "sr."]):
        seniority = "Senior"
    elif any(w in title_lower for w in ["junior", "jr.", "entry"]):
        seniority = "Junior"

    # Infer function
    function_keywords = {
        "Engineering": ["engineer", "developer", "software", "architect"],
        "Data": ["data scientist", "analyst", "analytics"],
        "Finance": ["finance", "accountant", "financial"],
        "HR": ["hr", "human resources", "recruiter", "talent"],
        "Sales": ["sales", "account executive", "business development"],
        "Marketing": ["marketing", "growth", "brand"],
        "Operations": ["operations", "logistics"],
        "Legal": ["legal", "attorney", "compliance"],
    }

    function = "General"
    text = f"{title} {description}".lower()
    for func, keywords in function_keywords.items():
        if any(kw in text for kw in keywords):
            function = func
            break

    # Confidence based on data quality
    confidence = 0.7 if description and len(description) > 50 else 0.5
    if function != "General":
        confidence += 0.15

    return {
        "inferred_title": title.strip().title(),
        "seniority": seniority,
        "function": function,
        "responsibilities": [],  # Would be filled by LLM
        "required_skills": [],   # Would be filled by LLM
        "confidence": round(min(confidence, 0.95), 2),
        "note": "Heuristic inference - use use_llm=True for better results"
    }


# -----------------------------
# 4. EMBEDDING FOR SLOTTER
# -----------------------------

def build_job_text(inferred):
    """Build search text from inferred job data."""
    parts = [inferred["inferred_title"]]
    if inferred.get("responsibilities"):
        parts.extend(inferred["responsibilities"])
    if inferred.get("required_skills"):
        parts.extend(inferred["required_skills"])
    return " ".join(parts)


# -----------------------------
# 5. RUN PIPELINE
# -----------------------------

def run_pipeline(inputs, onet_index, use_llm=False):
    """Process list of job inputs through pipeline."""
    outputs = []

    for item in inputs:
        title = item.get("title", "")
        desc = item.get("description", "")

        # Step 1: Infer structured data
        inferred = infer_job(title, desc, use_llm=use_llm)

        # Step 2: Build search text
        search_text = build_job_text(inferred)

        # Step 3: Slot into taxonomy
        slots = onet_index.search(search_text, top_k=3)

        result = {
            "input_title": title,
            "inferred": inferred,
            "predicted_slot": slots[0],
            "alternatives": slots[1:]
        }
        outputs.append(result)

    return outputs


# -----------------------------
# 6. DEMO INPUTS
# -----------------------------

DEMO_INPUTS = [
    {"title": "Senior Software Engineer"},
    {"title": "Data Scientist"},
    {"title": "Product Manager"},
    {"title": "Talent Acquisition Lead"},
    {"title": "VP of Engineering"},
    {"title": "Marketing Manager"},
    {"title": "Financial Analyst"},
    {"title": "Backend Engineer"},
    {"title": "HR Business Partner"},
    {"title": "Sales Development Representative"},
    {"title": "Chief Technology Officer"},
    {"title": "Operations Manager"},
]


# -----------------------------
# 7. MAIN
# -----------------------------

def main():
    print("=" * 50)
    print("Job Intelligence Pipeline Demo")
    print("=" * 50)

    # Load data
    onet_data = load_data()

    # Build index (this is the "training" step)
    print("\nBuilding FAISS index...")
    onet_index = OnetIndex(onet_data)

    # Run pipeline
    print(f"\nProcessing {len(DEMO_INPUTS)} job inputs...")
    print("-" * 50)

    outputs = run_pipeline(DEMO_INPUTS, onet_index, use_llm=False)

    # Show results
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)

    for o in outputs:
        print(f"\n{'─' * 40}")
        print(f"Input:     {o['input_title']}")
        print(f"Inferred:  {o['inferred']['inferred_title']} ({o['inferred']['seniority']}, {o['inferred']['function']})")
        print(f"Confidence: {o['inferred']['confidence']}")
        print(f"→ Slot:    {o['predicted_slot']['title']}")
        print(f"   Code:   {o['predicted_slot']['onet_code']}")
        print(f"   Sim:    {o['predicted_slot']['similarity']:.3f}")

        if o['alternatives']:
            print(f"   Alts:   {', '.join(a['title'] for a in o['alternatives'][:2])}")

    # Summary stats
    print(f"\n{'=' * 50}")
    avg_conf = sum(o['inferred']['confidence'] for o in outputs) / len(outputs)
    avg_sim = sum(o['predicted_slot']['similarity'] for o in outputs) / len(outputs)
    print(f"Average Confidence: {avg_conf:.2f}")
    print(f"Average Similarity: {avg_sim:.3f}")
    print(f"\nTo upgrade: set use_llm=True (requires Ollama running)")


if __name__ == "__main__":
    main()
