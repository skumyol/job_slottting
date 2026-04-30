import time
import os

from .normalizer import normalize_job_input
from .inferencer import infer_job_description
from .validator import validate_inference
from .embedder import embed_text
from .slotter import slot_job


def process_job(title, desc, use_llm=False, prefer_local=True):
    """
    Process a single job through the complete pipeline.

    Args:
        title: Job title
        desc: Job description (optional)
        use_llm: Whether to use LLM for inference
        prefer_local: If True, try Ollama before cloud APIs

    Returns:
        Dict with input, inferred data, validation, slotting, embedding, and latency
    """
    overall_start = time.time()

    norm = normalize_job_input(title, desc)

    # Inference
    t0 = time.time()
    inferred = infer_job_description(
        norm["title"], norm["description"],
        use_llm=use_llm, prefer_local=prefer_local
    )
    inference_ms = int((time.time() - t0) * 1000)

    # Validation
    t0 = time.time()
    validation = validate_inference(inferred)
    validation_ms = int((time.time() - t0) * 1000)

    if not validation["valid"]:
        inferred["note"] = "Low confidence inference - fallback rules used"

    # Build embedding from inferred job data
    t0 = time.time()
    text = (
        f"{inferred['inferred_title']} {inferred.get('function', 'General')} "
        + " ".join(inferred.get("responsibilities", []))
        + " " + " ".join(inferred.get("required_skills", []))
    )
    emb = embed_text(text)
    embed_ms = int((time.time() - t0) * 1000)

    # Slotting
    t0 = time.time()
    slot = slot_job(emb)
    slot_ms = int((time.time() - t0) * 1000)

    # Asia/GBA overlay enrichment
    if os.getenv("ENABLE_ASIA_OVERLAY", "true").lower() in ("1", "true", "yes"):
        from .asia_overlay import enrich_with_overlay
        raw_title = norm.get("raw_title", norm["title"])
        slot = enrich_with_overlay(slot, raw_title)

    overall_ms = int((time.time() - overall_start) * 1000)

    return {
        "input": norm,
        "inferred": inferred,
        "validation": validation,
        "slot": slot,
        "embedding": emb.tolist(),
        "latency_ms": {
            "inference": inference_ms,
            "validation": validation_ms,
            "embedding": embed_ms,
            "slotting": slot_ms,
            "total": overall_ms,
        }
    }


def compare_two_jobs(title_a, desc_a, title_b, desc_b, use_llm=False, prefer_local=True):
    """
    Process and compare two jobs.

    Returns:
        Tuple of (job_a_data, job_b_data, comparison_result)
    """
    from .comparator import compare_jobs

    job_a = process_job(title_a, desc_a, use_llm=use_llm, prefer_local=prefer_local)
    job_b = process_job(title_b, desc_b, use_llm=use_llm, prefer_local=prefer_local)

    comparison = compare_jobs(job_a, job_b)

    # Aggregate latency
    for key, job in [("job_a_latency_ms", job_a), ("job_b_latency_ms", job_b)]:
        comparison[key] = job.get("latency_ms", {})

    return job_a, job_b, comparison
