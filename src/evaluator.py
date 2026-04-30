from sklearn.metrics import f1_score, precision_score, recall_score
import numpy as np


def evaluate_slot_assignment(predictions, ground_truth):
    """
    Evaluate slot assignment performance.

    Args:
        predictions: List of predicted ONET codes
        ground_truth: List of ground truth ONET codes

    Returns:
        Dict with F1, exact match, and sample count
    """
    labels = sorted(set(ground_truth + predictions))
    label_map = {l: i for i, l in enumerate(labels)}

    y_true = [label_map.get(g, -1) for g in ground_truth]
    y_pred = [label_map.get(p, -1) for p in predictions]

    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    exact_match = sum(p == g for p, g in zip(predictions, ground_truth)) / len(ground_truth)

    return {
        "f1_macro": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "exact_match_rate": round(exact_match, 4),
        "n_samples": len(ground_truth),
    }


def evaluate_description_quality(inferred_embeddings, reference_embeddings):
    """
    Measure average cosine similarity between inferred and reference job descriptions.

    Args:
        inferred_embeddings: List of inferred job embeddings
        reference_embeddings: List of reference embeddings

    Returns:
        Dict with similarity statistics
    """
    sims = []
    for a, b in zip(inferred_embeddings, reference_embeddings):
        a_arr = np.array(a)
        b_arr = np.array(b)
        # Ensure both are normalized unit vectors; if not, normalize
        a_norm = a_arr / (np.linalg.norm(a_arr) + 1e-10)
        b_norm = b_arr / (np.linalg.norm(b_arr) + 1e-10)
        sims.append(float(np.dot(a_norm, b_norm)))

    return {
        "mean_cosine_similarity": round(np.mean(sims), 4),
        "min": round(np.min(sims), 4),
        "max": round(np.max(sims), 4),
        "std": round(np.std(sims), 4),
    }


def evaluate_robustness(results):
    """
    Evaluate robustness metrics from pipeline results.

    Args:
        results: List of result dicts from pipeline

    Returns:
        Dict with robustness metrics
    """
    confidences = [r["inferred"].get("confidence", 0.5) for r in results]
    low_conf_rate = sum(c < 0.6 for c in confidences) / len(confidences)
    valid_count = sum(r["validation"]["valid"] for r in results)

    # Confidence bucketing: accuracy by confidence tier
    high_conf = [r for r in results if r["inferred"].get("confidence", 0) >= 0.8]
    mid_conf = [r for r in results if 0.6 <= r["inferred"].get("confidence", 0) < 0.8]
    low_conf = [r for r in results if r["inferred"].get("confidence", 0) < 0.6]

    return {
        "avg_confidence": round(np.mean(confidences), 4),
        "low_confidence_rate": round(low_conf_rate, 4),
        "validation_pass_rate": round(valid_count / len(results), 4),
        "confidence_tiers": {
            "high_count": len(high_conf),
            "mid_count": len(mid_conf),
            "low_count": len(low_conf),
        },
    }


def evaluate_schema_drift(results_clean, results_noisy):
    """
    Compare pipeline outputs on clean vs. noisy inputs to measure schema drift stability.

    Args:
        results_clean: Pipeline results on clean inputs
        results_noisy: Pipeline results on noisy (missing desc, typos, etc.) inputs

    Returns:
        Dict with drift metrics
    """
    slot_stability = sum(
        c["slot"]["best_slot"]["onet_code"] == n["slot"]["best_slot"]["onet_code"]
        for c, n in zip(results_clean, results_noisy)
    ) / len(results_clean)

    conf_changes = [
        n["inferred"].get("confidence", 0.5) - c["inferred"].get("confidence", 0.5)
        for c, n in zip(results_clean, results_noisy)
    ]

    return {
        "slot_stability": round(slot_stability, 4),
        "mean_confidence_delta": round(np.mean(conf_changes), 4),
        "std_confidence_delta": round(np.std(conf_changes), 4),
    }


def evaluate_inference_source_distribution(results):
    """
    Report distribution of inference sources (ollama, openai, nvidia, heuristic).
    """
    sources = {}
    latencies = []
    for r in results:
        src = r["inferred"].get("inference_source", "unknown")
        sources[src] = sources.get(src, 0) + 1
        if "latency_ms" in r["inferred"]:
            latencies.append(r["inferred"]["latency_ms"])

    report = {
        "source_distribution": sources,
        "total": len(results),
    }
    if latencies:
        report["avg_latency_ms"] = round(np.mean(latencies), 1)
        report["p95_latency_ms"] = round(np.percentile(latencies, 95), 1)
        report["p99_latency_ms"] = round(np.percentile(latencies, 99), 1)
    return report

