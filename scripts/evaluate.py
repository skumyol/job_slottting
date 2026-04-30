#!/usr/bin/env python3
"""
Evaluation script for job slotting system.
Run: python scripts/evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import process_job
from src.evaluator import evaluate_slot_assignment, evaluate_robustness


def run_evaluation(eval_path="eval/eval_pairs.json"):
    """Run evaluation on labeled test pairs."""
    print("=" * 60)
    print("Job Intelligence System - Evaluation Report")
    print("=" * 60)
    
    # Load evaluation pairs
    try:
        with open(eval_path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"\nError: {eval_path} not found.")
        print("Run scripts/build_eval_set.py first.")
        return
    
    # Separate slotting pairs from comparison pairs
    slotting_pairs = [p for p in data if "ground_truth_onet_code" in p]
    
    print(f"\nEvaluating {len(slotting_pairs)} slotting test cases...")
    print("-" * 40)
    
    predictions = []
    ground_truth = []
    results = []
    
    for item in slotting_pairs:
        title = item["input_title"]
        desc = item.get("input_description", "")
        expected_code = item["ground_truth_onet_code"]
        
        # Run through pipeline
        result = process_job(title, desc)
        predicted_code = result["slot"]["best_slot"]["onet_code"]
        
        predictions.append(predicted_code)
        ground_truth.append(expected_code)
        results.append(result)
        
        match = "✓" if predicted_code == expected_code else "✗"
        print(f"{match} '{title[:40]}' -> {predicted_code} (expected: {expected_code})")
    
    # Calculate metrics
    slotting_metrics = evaluate_slot_assignment(predictions, ground_truth)
    robustness_metrics = evaluate_robustness(results)
    
    # Print results
    print("\n" + "=" * 60)
    print("SLOTTING EVALUATION RESULTS")
    print("=" * 60)
    print(f"{'Metric':<30} {'Score':<10}")
    print("-" * 40)
    print(f"{'F1 Macro':<30} {slotting_metrics['f1_macro']:.4f}")
    print(f"{'Precision':<30} {slotting_metrics['precision']:.4f}")
    print(f"{'Recall':<30} {slotting_metrics['recall']:.4f}")
    print(f"{'Exact Match Rate':<30} {slotting_metrics['exact_match_rate']:.4f}")
    print(f"{'Samples Evaluated':<30} {slotting_metrics['n_samples']}")
    
    print("\n" + "=" * 60)
    print("ROBUSTNESS METRICS")
    print("=" * 60)
    print(f"{'Metric':<30} {'Score':<10}")
    print("-" * 40)
    print(f"{'Average Confidence':<30} {robustness_metrics['avg_confidence']:.4f}")
    print(f"{'Low Confidence Rate':<30} {robustness_metrics['low_confidence_rate']:.2%}")
    print(f"{'Validation Pass Rate':<30} {robustness_metrics['validation_pass_rate']:.2%}")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if slotting_metrics['f1_macro'] >= 0.75:
        print("✓ Strong slotting performance (F1 >= 0.75)")
    else:
        print("⚠ Moderate slotting performance (F1 < 0.75)")
        
    if robustness_metrics['low_confidence_rate'] < 0.15:
        print("✓ High inference confidence (low conf rate < 15%)")
    else:
        print("⚠ Higher uncertainty rate (low conf rate >= 15%)")
    
    return {
        "slotting": slotting_metrics,
        "robustness": robustness_metrics
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate job slotting system")
    parser.add_argument("--eval-file", default="eval/eval_pairs.json", help="Path to eval pairs")
    args = parser.parse_args()
    
    results = run_evaluation(args.eval_file)
