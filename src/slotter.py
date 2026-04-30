import os
import json
import numpy as np
import faiss
from pathlib import Path
from .embedder import get_model

_index = None
_reference = None


def _get_default_path():
    """Get default O*NET reference path from env or use full taxonomy."""
    return os.getenv("ONET_REFERENCE_PATH", "data/onet_reference_full.json")


def _build_index(data_path=None):
    if data_path is None:
        data_path = _get_default_path()
    global _index, _reference
    with open(data_path) as f:
        _reference = json.load(f)

    model = get_model()
    texts = [
        f"{r['title']}. {r['description']} {' '.join(r.get('key_skills', []))}"
        for r in _reference
    ]
    embeddings = model.encode(texts, normalize_embeddings=True).astype("float32")

    dim = embeddings.shape[1]
    _index = faiss.IndexFlatIP(dim)
    _index.add(embeddings)


def slot_job(query_embedding, top_k=3, data_path=None):
    if data_path is None:
        data_path = _get_default_path()
    """
    Find the top-k nearest O*NET slots for a job embedding.
    Returns the best match + alternatives.
    """
    global _index, _reference
    if _index is None:
        _build_index(data_path)

    query = np.array(query_embedding).reshape(1, -1).astype("float32")
    scores, indices = _index.search(query, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        ref = _reference[idx]
        results.append({
            "onet_code": ref["onet_code"],
            "title": ref["title"],
            "family": ref.get("family"),
            "level": ref.get("level"),
            "similarity": float(score)
        })

    return {
        "best_slot": results[0],
        "alternatives": results[1:],
    }
