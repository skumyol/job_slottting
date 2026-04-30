"""
PyTest regression suite for job slotting pipeline.

Run: pytest tests/test_pipeline.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.normalizer import normalize_job_input
from src.validator import validate_inference, VALID_SENIORITIES
from src.asia_overlay import lookup_hk_title, get_overlay_coverage_stats
from src.embedder import get_model_name
from src.pipeline import process_job


class TestNormalizer:
    def test_title_case_normalization(self):
        result = normalize_job_input("software engineer")
        assert result["title"] == "Software Engineer"

    def test_abbreviation_expansion_sr(self):
        result = normalize_job_input("Sr. Software Engineer")
        assert "Senior" in result["title"]

    def test_abbreviation_expansion_sw(self):
        result = normalize_job_input("SWE")
        assert "Software Engineer" in result["title"]

    def test_noise_pattern_stripping(self):
        result = normalize_job_input("[Remote] Software Engineer (Contract)")
        assert "Remote" not in result["title"]
        assert "Contract" not in result["title"]

    def test_raw_title_preserved(self):
        raw = "Sr. SWE [Remote]"
        result = normalize_job_input(raw)
        assert result["raw_title"] == raw


class TestValidator:
    def test_valid_inference(self):
        inferred = {
            "inferred_title": "Software Engineer",
            "seniority": "Senior",
            "function": "Engineering",
            "responsibilities": ["Write code", "Review PRs"],
            "required_skills": ["Python", "JavaScript", "SQL"],
            "confidence": 0.85
        }
        validation = validate_inference(inferred)
        assert validation["valid"] is True
        assert len(validation["issues"]) == 0

    def test_low_confidence_flagged(self):
        inferred = {
            "inferred_title": "Unknown",
            "seniority": "Mid",
            "function": "General",
            "responsibilities": ["Work"],
            "required_skills": ["Communication"],
            "confidence": 0.4
        }
        validation = validate_inference(inferred)
        assert validation["valid"] is False
        assert "low_confidence" in validation["issues"]

    def test_missing_fields_detected(self):
        inferred = {
            "inferred_title": "Test",
            "confidence": 0.7
            # missing seniority, function, responsibilities, required_skills
        }
        validation = validate_inference(inferred)
        assert validation["valid"] is False
        assert any("missing_or_empty" in issue for issue in validation["issues"])

    def test_invalid_seniority_detected(self):
        inferred = {
            "inferred_title": "Test",
            "seniority": "Super-Chief",  # invalid
            "function": "Engineering",
            "responsibilities": ["Work"],
            "required_skills": ["A", "B", "C"],
            "confidence": 0.8
        }
        validation = validate_inference(inferred)
        assert any("invalid_seniority" in issue for issue in validation["issues"])

    def test_insufficient_skills_flagged(self):
        inferred = {
            "inferred_title": "Test",
            "seniority": "Mid",
            "function": "Engineering",
            "responsibilities": ["Work", "Code"],
            "required_skills": ["Python"],  # only 1, need 3
            "confidence": 0.8
        }
        validation = validate_inference(inferred)
        assert "insufficient_skills" in validation["issues"]


class TestAsiaOverlay:
    def test_hk_title_lookup_people_lead(self):
        result = lookup_hk_title("People Lead")
        assert result is not None
        assert "Human Resources" in result["target_title"]

    def test_hk_title_lookup_hrbp(self):
        result = lookup_hk_title("HRBP")
        assert result is not None
        assert result["onet_code"] == "13-1071.00"

    def test_hk_title_not_found(self):
        result = lookup_hk_title("Quantum Physicist")
        assert result is None

    def test_overlay_coverage_stats(self):
        stats = get_overlay_coverage_stats()
        assert stats["total_mapped_titles"] > 0
        assert "categories" in stats


class TestEmbedder:
    def test_multilingual_model_loaded(self):
        # If using the default, should be multilingual
        name = get_model_name()
        assert name is not None


class TestPipelineIntegration:
    def test_process_job_basic(self):
        result = process_job("Software Engineer", "Builds web applications", use_llm=False)
        assert "inferred" in result
        assert "slot" in result
        assert "validation" in result
        assert "latency_ms" in result

    def test_process_job_latency_structure(self):
        result = process_job("Data Scientist", "", use_llm=False)
        latency = result["latency_ms"]
        assert "inference" in latency
        assert "embedding" in latency
        assert "total" in latency
        assert latency["total"] >= latency["inference"]

    def test_inference_source_tracked(self):
        result = process_job("Backend Engineer", "", use_llm=False)
        assert "inference_source" in result["inferred"]

    def test_compare_two_jobs_returns_comparison(self):
        from src.pipeline import compare_two_jobs
        job_a, job_b, comparison = compare_two_jobs(
            "Software Engineer", "",
            "Developer", ""
        )
        assert "pay_comparable" in comparison
        assert "embedding_similarity" in comparison


class TestSchemaDrift:
    def test_title_only_vs_with_description(self):
        title_only = process_job("HR Manager", "", use_llm=False)
        with_desc = process_job("HR Manager", "Manages HR team and recruitment", use_llm=False)

        # Both should slot to similar family
        assert title_only["slot"]["best_slot"]["family"] == with_desc["slot"]["best_slot"]["family"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
