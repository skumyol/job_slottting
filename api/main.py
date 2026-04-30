"""
FastAPI backend for job intelligence engine.
This wraps the pipeline for deployment as a REST API.
"""
import json
import os
import sys
import numpy as np
from pathlib import Path

# Load environment variables first
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

from src.pipeline import process_job, compare_two_jobs

app = FastAPI(
    title="Job Intelligence API",
    description="AI-powered job slotting and pay comparability",
    version="1.0.0"
)

# CORS for frontend communication
# Production: Set ALLOWED_ORIGINS env var (comma-separated) or defaults to localhost
default_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173,http://localhost:8501,http://localhost:3456").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=default_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class JobInput(BaseModel):
    title: str
    description: Optional[str] = ""
    use_llm: Optional[bool] = False
    inference_mode: Optional[str] = "auto"  # "heuristic" | "llm" | "hybrid" | "auto"
    model: Optional[str] = None  # Ollama model override


class JobResponse(BaseModel):
    input: dict
    inferred: dict
    validation: dict
    slot: dict
    embedding: List[float]


class CompareInput(BaseModel):
    job_a_title: str
    job_a_description: Optional[str] = ""
    job_b_title: str
    job_b_description: Optional[str] = ""
    use_llm: Optional[bool] = False
    inference_mode: Optional[str] = "auto"
    model: Optional[str] = None


class CompareResponse(BaseModel):
    job_a: dict
    job_b: dict
    comparison: dict


class BatchJobInput(BaseModel):
    title: str
    description: Optional[str] = ""


class BatchInput(BaseModel):
    jobs: List[BatchJobInput]
    use_llm: Optional[bool] = False
    inference_mode: Optional[str] = "auto"
    model: Optional[str] = None
    batch_size: Optional[int] = 10  # Process N jobs at a time


class BatchJobResult(BaseModel):
    title: str
    result: dict
    success: bool
    error: Optional[str] = None


class BatchResponse(BaseModel):
    results: List[BatchJobResult]
    total: int
    successful: int
    failed: int
    total_latency_ms: int


@app.get("/")
def root():
    return {"status": "ok", "service": "Job Intelligence API"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze/batch", response_model=BatchResponse)
def analyze_batch(input: BatchInput):
    """Analyze multiple jobs in batch with configurable batch size."""
    import time
    overall_start = time.time()
    
    from src.pipeline import process_job
    
    results = []
    successful = 0
    failed = 0
    
    # Determine use_llm based on inference_mode
    use_llm = input.use_llm
    if input.inference_mode == "heuristic":
        use_llm = False
    elif input.inference_mode == "llm":
        use_llm = True
    
    # Process jobs sequentially (respect batch_size for concurrency control if needed later)
    for job in input.jobs:
        try:
            result = process_job(
                title=job.title,
                desc=job.description,
                use_llm=use_llm
            )
            if input.model:
                result["model_used"] = input.model
            results.append(BatchJobResult(
                title=job.title,
                result=result,
                success=True
            ))
            successful += 1
        except Exception as e:
            results.append(BatchJobResult(
                title=job.title,
                result={},
                success=False,
                error=str(e)
            ))
            failed += 1
    
    total_ms = int((time.time() - overall_start) * 1000)
    
    return BatchResponse(
        results=results,
        total=len(input.jobs),
        successful=successful,
        failed=failed,
        total_latency_ms=total_ms
    )


@app.post("/analyze", response_model=JobResponse)
def analyze_job(input: JobInput):
    """Analyze a single job and return slotting results."""
    try:
        from src.pipeline import process_job
        
        # Handle inference mode
        use_llm = input.use_llm
        if input.inference_mode == "heuristic":
            use_llm = False
        elif input.inference_mode == "llm":
            use_llm = True
        elif input.inference_mode == "hybrid":
            # Return hybrid response with both
            import json
            
            heuristic_result = process_job(input.title, input.description, use_llm=False)
            llm_result = process_job(input.title, input.description, use_llm=True)
            
            return {
                "hybrid": True,
                "heuristic": heuristic_result,
                "llm": llm_result,
                "comparison": {
                    "title_match": heuristic_result["slot"]["best_slot"]["title"] == llm_result["slot"]["best_slot"]["title"],
                    "seniority_match": heuristic_result["inferred"]["seniority"] == llm_result["inferred"]["seniority"],
                    "function_match": heuristic_result["inferred"]["function"] == llm_result["inferred"]["function"],
                    "confidence_diff": llm_result["inferred"]["confidence"] - heuristic_result["inferred"]["confidence"],
                    "similarity": heuristic_result.get("embedding") and llm_result.get("embedding") and {
                        "heuristic_vs_llm": float(np.dot(np.array(heuristic_result["embedding"]), np.array(llm_result["embedding"])))
                    }
                }
            }
        
        result = process_job(
            title=input.title,
            desc=input.description,
            use_llm=use_llm
        )
        if input.model:
            result["model_used"] = input.model
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/compare", response_model=CompareResponse)
def compare_jobs(input: CompareInput):
    """Compare two jobs for pay comparability."""
    try:
        use_llm = input.use_llm
        if input.inference_mode == "heuristic":
            use_llm = False
        elif input.inference_mode == "llm":
            use_llm = True
        elif input.inference_mode == "hybrid":
            # Return hybrid comparison
            import json
            from src.pipeline import process_job
            from src.comparator import compare_jobs as compare_fn
            
            h_a = process_job(input.job_a_title, input.job_a_description, use_llm=False)
            h_b = process_job(input.job_b_title, input.job_b_description, use_llm=False)
            l_a = process_job(input.job_a_title, input.job_a_description, use_llm=True)
            l_b = process_job(input.job_b_title, input.job_b_description, use_llm=True)
            
            h_comp = compare_fn(h_a, h_b)
            l_comp = compare_fn(l_a, l_b)
            
            return {
                "hybrid": True,
                "heuristic": {"job_a": h_a, "job_b": h_b, "comparison": h_comp},
                "llm": {"job_a": l_a, "job_b": l_b, "comparison": l_comp},
                "comparison": {
                    "pay_comparable_match": h_comp["pay_comparable"] == l_comp["pay_comparable"],
                    "heuristic": h_comp,
                    "llm": l_comp
                }
            }
        
        job_a, job_b, comparison = compare_two_jobs(
            title_a=input.job_a_title,
            desc_a=input.job_a_description,
            title_b=input.job_b_title,
            desc_b=input.job_b_description,
            use_llm=use_llm
        )
        return {
            "job_a": job_a,
            "job_b": job_b,
            "comparison": comparison
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/occupations")
def list_occupations():
    """List available O*NET occupations in the taxonomy."""
    import json
    try:
        with open("data/onet_reference.json") as f:
            occupations = json.load(f)
        return {
            "count": len(occupations),
            "occupations": [
                {
                    "code": occ["onet_code"],
                    "title": occ["title"],
                    "family": occ.get("family"),
                    "level": occ.get("level")
                }
                for occ in occupations[:20]  # Limit for brevity
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def evaluation_streamer():
    import json
    from src.pipeline import process_job
    from fastapi.responses import StreamingResponse

    try:
        with open("eval/eval_pairs.json") as f:
            eval_pairs = json.load(f)

        total = len(eval_pairs)
        results = []
        for idx, pair in enumerate(eval_pairs):
            title = pair["input_title"]
            desc = pair.get("input_description", "") or ""

            no_llm = process_job(title, desc, use_llm=False)
            with_llm = process_job(title, desc, use_llm=True)

            item = {
                "title": title,
                "description": desc,
                "ground_truth_code": pair["ground_truth_onet_code"],
                "ground_truth_slot": pair["ground_truth_slot"],
                "no_llm": {
                    "predicted_code": no_llm["slot"]["best_slot"]["onet_code"],
                    "predicted_title": no_llm["slot"]["best_slot"]["title"],
                    "predicted_family": no_llm["slot"]["best_slot"].get("family", "Unknown"),
                    "confidence": no_llm["inferred"]["confidence"],
                    "inferred_title": no_llm["inferred"]["inferred_title"],
                    "match": no_llm["slot"]["best_slot"]["onet_code"] == pair["ground_truth_onet_code"]
                },
                "with_llm": {
                    "predicted_code": with_llm["slot"]["best_slot"]["onet_code"],
                    "predicted_title": with_llm["slot"]["best_slot"]["title"],
                    "predicted_family": with_llm["slot"]["best_slot"].get("family", "Unknown"),
                    "confidence": with_llm["inferred"]["confidence"],
                    "inferred_title": with_llm["inferred"]["inferred_title"],
                    "match": with_llm["slot"]["best_slot"]["onet_code"] == pair["ground_truth_onet_code"]
                }
            }
            results.append(item)

            chunk = {
                "type": "progress",
                "completed": idx + 1,
                "total": total,
                "item": item
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        no_llm_matches = sum(1 for r in results if r["no_llm"]["match"])
        with_llm_matches = sum(1 for r in results if r["with_llm"]["match"])
        no_llm_conf = sum(r["no_llm"]["confidence"] for r in results) / total
        with_llm_conf = sum(r["with_llm"]["confidence"] for r in results) / total

        final = {
            "type": "complete",
            "samples": total,
            "no_llm": {
                "accuracy": (no_llm_matches / total) * 100,
                "matches": no_llm_matches,
                "avg_confidence": no_llm_conf
            },
            "with_llm": {
                "accuracy": (with_llm_matches / total) * 100,
                "matches": with_llm_matches,
                "avg_confidence": with_llm_conf
            },
            "results": results
        }
        yield f"data: {json.dumps(final)}\n\n"
    except Exception as e:
        import traceback
        err = {
            "type": "error",
            "detail": f"Evaluation failed: {str(e)}\n{traceback.format_exc()}"
        }
        yield f"data: {json.dumps(err)}\n\n"


@app.get("/evaluate")
def run_evaluation():
    from fastapi.responses import StreamingResponse
    return StreamingResponse(
        evaluation_streamer(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
