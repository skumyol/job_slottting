import os
import json
import time
import re
import requests


def infer_job_description(title, description="", use_llm=False, use_rag=True, prefer_local=True):
    """
    Infer structured job data from title and optional description.
    
    Uses LLM as: Interpreter -> Reconstructor -> Structurer
    NOT as: Judge | Matcher | Scorer (those are deterministic)
    
    Args:
        title: Job title
        description: Optional job description
        use_llm: If True, use LLM for inference
        use_rag: If True, retrieve similar ONET roles as context
        prefer_local: If True, try Ollama first before cloud APIs
    
    Returns:
        Dict with inferred_title, seniority, function, responsibilities, 
        required_skills, confidence, confidence_reason, and latency_ms
    """
    start_time = time.time()
    
    # Determine inference strategy
    nvidia_key = os.getenv("NVIDIA_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    
    # Try local Ollama first if prefer_local is set and use_llm is True
    if use_llm and prefer_local:
        try:
            result = _call_ollama_api(title, description, ollama_host, use_rag)
            result["latency_ms"] = int((time.time() - start_time) * 1000)
            result["inference_source"] = "ollama"
            return result
        except Exception as e:
            pass  # Fallback to cloud APIs
    
    # Cloud API fallback (or if prefer_local is False)
    if use_llm and nvidia_key:
        try:
            result = _call_nvidia_api(title, description, nvidia_key, use_rag)
            result["latency_ms"] = int((time.time() - start_time) * 1000)
            result["inference_source"] = "nvidia"
            return result
        except Exception as e:
            pass
    
    if use_llm and openai_key:
        try:
            result = _call_openai_api(title, description, openai_key, use_rag)
            result["latency_ms"] = int((time.time() - start_time) * 1000)
            result["inference_source"] = "openai"
            return result
        except Exception as e:
            pass
    
    # Heuristic inference (rule-based fallback)
    result = _heuristic_infer(title, description)
    result["confidence_reason"] = "Heuristic inference - no LLM available"
    result["latency_ms"] = int((time.time() - start_time) * 1000)
    result["inference_source"] = "heuristic"
    return result


def _get_prompt(title, description, context=""):
    """Generate the prompt for LLM inference with expert HR analyst framing."""
    context_section = f"\nSimilar reference roles from O*NET taxonomy:\n{context}\n" if context else ""
    
    return f"""You are an expert HR analyst and compensation specialist.

Given a job title and optional description, reconstruct a canonical structured job profile.
This profile will be used for role alignment and pay comparability analysis.{context_section}

Job title: {title}
Description: {description if description else "None provided"}

Return ONLY a valid JSON object with these exact fields:
- inferred_title: canonical standardized version of the title
- seniority: one of [Entry, Junior, Mid, Senior, Lead, Manager, Director, VP, C-Suite]
- function: primary business function (e.g., Engineering, HR, Marketing, Sales, Finance, Operations, Legal)
- responsibilities: list of 3-5 key responsibilities as strings
- required_skills: list of 5-8 required skills as strings
- confidence: float 0.0-1.0 indicating certainty (1.0 = very certain, 0.0 = very uncertain)
- confidence_reason: brief explanation if confidence < 0.8 (e.g., "Title ambiguous, no description provided")

Guidelines:
- inferred_title should be the industry-standard version (e.g., "Growth Hacker" -> "Growth Marketing Manager")
- Seniority should reflect actual level of autonomy, not just title keywords
- Function should map to standard business divisions
- Confidence should reflect data quality and title clarity
- If confidence < 0.8, explain briefly in confidence_reason

Output valid JSON only, no markdown fences, no preamble."""


def _retrieve_context(title, top_k=5):
    """
    Retrieve similar ONET roles as context for RAG enhancement.
    Uses full O*NET alternate titles and descriptions directly.
    """
    try:
        import json
        from pathlib import Path
        from .embedder import embed_text
        
        # Load full O*NET reference with alternate titles
        onet_path = Path(__file__).parent.parent / "data" / "onet_reference.json"
        if not onet_path.exists():
            return ""
        
        with open(onet_path) as f:
            onet_data = json.load(f)
        
        # Build search texts with alternate titles
        search_items = []
        for occ in onet_data:
            texts = [occ["title"]]
            if "alternate_titles" in occ:
                texts.extend(occ["alternate_titles"][:3])  # Top 3 alternates
            search_text = " | ".join(texts)
            search_items.append({
                "code": occ["onet_code"],
                "title": occ["title"],
                "description": occ.get("description", ""),
                "search_text": search_text
            })
        
        # Embed title and find similar
        query_emb = embed_text(title)
        model = __import__("src.embedder", fromlist=["get_model"]).get_model()
        
        search_embeddings = model.encode(
            [item["search_text"] for item in search_items], 
            normalize_embeddings=True
        )
        
        # Compute similarities
        import numpy as np
        similarities = np.dot(search_embeddings, query_emb)
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        context_parts = []
        for idx in top_indices:
            item = search_items[idx]
            sim = float(similarities[idx])
            context_parts.append(
                f"- {item['title']} ({item['code']})\n  Description: {item['description'][:100]}...\n  Relevance: {sim:.3f}"
            )
        
        return "\n\n".join(context_parts) if context_parts else ""
    except Exception as e:
        return ""


def _validate_inference(inferred):
    """Validate LLM output. Returns (is_valid, issues)."""
    issues = []
    
    # Check confidence
    confidence = inferred.get("confidence", 0)
    if confidence < 0.6:
        issues.append(f"Low confidence: {confidence}")
    
    # Check responsibilities
    responsibilities = inferred.get("responsibilities", [])
    if len(responsibilities) < 2:
        issues.append(f"Insufficient responsibilities: {len(responsibilities)}")
    
    # Check skills
    skills = inferred.get("required_skills", [])
    if len(skills) < 3:
        issues.append(f"Insufficient skills: {len(skills)}")
    
    # Check for required fields
    required_fields = ["inferred_title", "seniority", "function", "responsibilities", "required_skills", "confidence"]
    for field in required_fields:
        if field not in inferred:
            issues.append(f"Missing field: {field}")
    
    return len(issues) == 0, issues


def _call_nvidia_api(title, description, api_key, use_rag=True):
    """Call NVIDIA API with streaming response and optional RAG context."""
    from openai import OpenAI
    
    # Get RAG context if enabled
    context = _retrieve_context(title) if use_rag else ""
    
    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key
    )
    
    prompt = _get_prompt(title, description, context)
    
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,  # Low randomness for consistent outputs
        top_p=1,
        max_tokens=4096,
        stream=True
    )
    
    # Collect streaming response
    content_parts = []
    for chunk in completion:
        if not getattr(chunk, "choices", None):
            continue
        if chunk.choices and chunk.choices[0].delta.content is not None:
            content_parts.append(chunk.choices[0].delta.content)
    
    content = "".join(content_parts)
    result = _parse_json_response(content)
    
    # Add confidence_reason if missing and confidence is low
    if "confidence_reason" not in result and result.get("confidence", 1.0) < 0.8:
        result["confidence_reason"] = "Low confidence - title may be ambiguous or description insufficient"
    
    # Validate and return
    is_valid, issues = _validate_inference(result)
    if not is_valid:
        result["validation_issues"] = issues
    
    return result


def _call_openai_api(title, description, api_key, use_rag=True):
    """Call standard OpenAI API with optional RAG context."""
    from openai import OpenAI
    
    # Get RAG context if enabled
    context = _retrieve_context(title) if use_rag else ""
    
    client = OpenAI(api_key=api_key)
    
    prompt = _get_prompt(title, description, context)
    
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    
    content = response.choices[0].message.content
    result = _parse_json_response(content)
    
    if "confidence_reason" not in result and result.get("confidence", 1.0) < 0.8:
        result["confidence_reason"] = "Low confidence - title may be ambiguous or description insufficient"
    
    is_valid, issues = _validate_inference(result)
    if not is_valid:
        result["validation_issues"] = issues
    
    return result


def _call_ollama_api(title, description, ollama_host, use_rag=True):
    """Call local Ollama API with optional RAG context."""
    context = _retrieve_context(title) if use_rag else ""
    
    model = os.getenv("OLLAMA_MODEL", "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M")
    prompt = _get_prompt(title, description, context)
    
    response = requests.post(
        f"{ollama_host}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 1024
            }
        },
        timeout=60
    )
    response.raise_for_status()
    
    content = response.json()["response"]
    result = _parse_json_response(content)
    
    if "confidence_reason" not in result and result.get("confidence", 1.0) < 0.8:
        result["confidence_reason"] = "Low confidence - title may be ambiguous or description insufficient"
    
    is_valid, issues = _validate_inference(result)
    if not is_valid:
        result["validation_issues"] = issues
    
    return result


def _heuristic_infer(title, description=""):
    """Rule-based inference when LLM is not available."""
    title_lower = title.lower()
    
    # Infer seniority from title keywords
    seniority = "Mid"
    if any(w in title_lower for w in ["chief", "ceo", "cto", "cfo", "vp", "vice president"]):
        seniority = "C-Suite"
    elif any(w in title_lower for w in ["director", "head of"]):
        seniority = "Director"
    elif any(w in title_lower for w in ["manager", "lead", "supervisor"]):
        seniority = "Manager"
    elif any(w in title_lower for w in ["senior", "sr.", "sr "]):
        seniority = "Senior"
    elif any(w in title_lower for w in ["junior", "jr.", "jr ", "entry", "associate"]):
        seniority = "Junior"
    
    # Infer function from keywords
    function_keywords = {
        "Engineering": ["engineer", "developer", "software", "programmer", "architect", "devops"],
        "Data": ["data scientist", "analyst", "analytics", "business intelligence"],
        "Finance": ["finance", "accountant", "financial", "budget", "accounting"],
        "HR": ["hr", "human resources", "recruiter", "talent", "people"],
        "Sales": ["sales", "account executive", "business development", "sdr"],
        "Marketing": ["marketing", "growth", "brand", "content", "seo"],
        "Operations": ["operations", "logistics", "supply chain"],
        "Legal": ["legal", "attorney", "lawyer", "paralegal", "compliance"],
    }
    
    function = "General"
    text_to_check = f"{title} {description}".lower()
    for func, keywords in function_keywords.items():
        if any(kw in text_to_check for kw in keywords):
            function = func
            break
    
    # Infer responsibilities based on function
    resp_map = {
        "Engineering": ["Develop software solutions", "Write and review code", "Collaborate with product team"],
        "Data": ["Analyze data and build models", "Create reports and visualizations", "Support data-driven decisions"],
        "Finance": ["Manage financial records", "Prepare budgets and forecasts", "Ensure regulatory compliance"],
        "HR": ["Recruit and onboard talent", "Manage employee relations", "Administer benefits and policies"],
        "Sales": ["Generate leads and close deals", "Build client relationships", "Meet sales targets"],
        "Marketing": ["Develop marketing campaigns", "Manage brand presence", "Analyze market trends"],
        "Operations": ["Optimize operational processes", "Coordinate cross-functional teams", "Ensure quality standards"],
        "Legal": ["Draft and review contracts", "Provide legal counsel", "Ensure compliance"],
        "General": ["Perform core job functions", "Collaborate with team members", "Meet performance objectives"]
    }
    responsibilities = resp_map.get(function, resp_map["General"])
    
    # Infer skills based on function
    skill_map = {
        "Engineering": ["Python", "JavaScript", "System Design", "Version Control", "Testing"],
        "Data": ["SQL", "Python", "Statistics", "Machine Learning", "Visualization"],
        "Finance": ["Excel", "Financial Modeling", "GAAP", "Analysis", "Forecasting"],
        "HR": ["Recruiting", "Employee Relations", "HRIS", "Compliance", "Communication"],
        "Sales": ["CRM", "Negotiation", "Cold Calling", "Presentation", "Closing"],
        "Marketing": ["SEO", "Content Creation", "Analytics", "Social Media", "Campaign Management"],
        "Operations": ["Process Improvement", "Supply Chain", "Project Management", "Data Analysis"],
        "Legal": ["Legal Research", "Contract Drafting", "Compliance", "Litigation"],
        "General": ["Communication", "Problem Solving", "Teamwork", "Time Management"]
    }
    required_skills = skill_map.get(function, skill_map["General"])
    
    # Confidence based on description quality and match clarity
    confidence = 0.7 if description and len(description) > 50 else 0.5
    if function != "General":
        confidence += 0.15
    confidence = min(confidence, 0.95)
    
    return {
        "inferred_title": title.strip().title(),
        "seniority": seniority,
        "function": function,
        "responsibilities": responsibilities,
        "required_skills": required_skills,
        "confidence": round(confidence, 2)
    }


def _parse_json_response(raw_content: str):
    """Normalize varied model outputs (code fences, <think>, etc.) into JSON."""
    if not raw_content:
        raise ValueError("Empty model response")

    content = raw_content.strip()
    # Remove code fences
    content = content.replace("```json", "").replace("```", "").strip()
    # Remove <think>...</think> blocks that some models emit
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)

    # Trim to first JSON object if extra preamble remains
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Model response is not valid JSON: {raw_content[:200]}")

    content = content[start:end + 1]
    return json.loads(content)
