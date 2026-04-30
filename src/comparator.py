import numpy as np


def compare_jobs(job_a: dict, job_b: dict) -> dict:
    """
    Compare two fully-processed jobs (inferred + slotted).
    Returns a pay-comparability verdict and alignment scores.
    """
    slot_a = job_a["slot"]["best_slot"]
    slot_b = job_b["slot"]["best_slot"]

    same_family = slot_a.get("family") == slot_b.get("family")
    same_slot = slot_a.get("onet_code") == slot_b.get("onet_code")
    seniority_match = job_a["inferred"].get("seniority") == job_b["inferred"].get("seniority")

    # Cosine similarity between embeddings
    emb_a = np.array(job_a["embedding"])
    emb_b = np.array(job_b["embedding"])
    cosine_sim = float(np.dot(emb_a, emb_b))

    # Pay-comparable if same slot OR same family + similar seniority + high cosine
    pay_comparable = same_slot or (same_family and seniority_match and cosine_sim > 0.75)

    return {
        "job_a_title": job_a["input"]["title"],
        "job_b_title": job_b["input"]["title"],
        "job_a_slot": slot_a.get("title", slot_a.get("slot_title", "")),
        "job_b_slot": slot_b.get("title", slot_b.get("slot_title", "")),
        "same_slot": same_slot,
        "same_family": same_family,
        "seniority_alignment": seniority_match,
        "embedding_similarity": round(cosine_sim, 4),
        "pay_comparable": pay_comparable,
        "confidence_a": job_a["inferred"].get("confidence", 1.0),
        "confidence_b": job_b["inferred"].get("confidence", 1.0),
    }
