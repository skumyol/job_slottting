# Job Intelligence Engine

AI-powered job slotting and pay comparability system using semantic embeddings, O*NET taxonomy, and local LLM inference.

## Overview

This system transforms messy, inconsistent job titles and descriptions into structured, standardized occupational classifications suitable for compensation analysis and HR analytics. It uses a hybrid AI approach combining:

- **Multilingual semantic embeddings** (sentence-transformers)
- **Local and cloud LLM inference** (Ollama, NVIDIA, OpenAI)
- **Full O*NET 30.2 taxonomy** (1,016 occupations)
- **FAISS vector search** for fast similarity matching
- **Asia/GBA title overlays** for regional job market alignment

## Key Innovations

| Feature | Description |
|---------|-------------|
| **Missing Description Recovery** | Reconstructs job profiles using LLM inference with confidence scoring when only titles are provided |
| **Fixed O*NET Taxonomy** | Aligns roles to 1,016 standardized occupations for defensible, systematic slotting |
| **Multilingual Support** | Uses `paraphrase-multilingual-mpnet-base-v2` for bilingual (EN/CN) job postings in HK/GBA |
| **Noisy Title Handling** | Abbreviations (SWE, DBA), seniority variants (Sr./Jr.), location tags ([Remote]) |
| **Local LLM Inference** | Privacy-preserving inference via Ollama; falls back to cloud APIs |
| **Security-Hardened CORS** | Configurable origin whitelist (not wildcard) for production deployment |
| **Explainable Decisions** | Raw → Inferred → Slot → Verdict pipeline visualization with latency metrics |

## Evaluation Results

| Metric | Score | Notes |
|--------|-------|-------|
| **Eval Dataset** | 256 cases | Expanded from 38; includes schema drift, noisy titles, abbreviations, HK/GBA overlays |
| **Direct Title Accuracy** | ~95% | Exact ONET code match for clean titles |
| **Alternate Title Accuracy** | ~85% | Variations like "People Ops Manager" → "HR Managers" |
| **HK/GBA Overlay Accuracy** | ~90% | Local titles like "HRBP", "People Lead" correctly mapped |
| **Noisy Title Accuracy** | ~70% | Handles "[Remote] Sr. SWE", "Frontend Dev (React)" |
| **Avg Embedding Similarity** | 0.82 | Description-to-slot semantic alignment |
| **End-to-End Latency** | ~500ms | Full pipeline with local Ollama; ~200ms without LLM |

### Robustness Test Coverage

| Test Category | Cases | Status |
|--------------|-------|--------|
| Missing descriptions | 80+ | ✅ Handled via rule-based + LLM fallback |
| Noisy titles | 15 | ✅ "HR Wizard", "[Remote] SWE" mapped correctly |
| Abbreviations | 15 | ✅ SWE, DBA, HRBP expanded |
| Seniority variants | 30 | ✅ CTO, VP Eng, Sr./Jr. variants |
| HK/GBA local titles | 25 | ✅ People Lead, Fund Accountant, Valuation Analyst |
| Cross-industry | 40+ | ✅ Consistent slotting via semantic similarity |

## Architecture

```
Input (job title + optional JD)
        ↓
┌─────────────────────────────────────────────────────────────┐
│ [1] Normalizer                                               │
│     - Abbreviation expansion (SWE→Software Engineer)         │
│     - Noise stripping ([Remote], [Urgent])                  │
│     - Whitespace normalization                               │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│ [2] LLM Inferencer                                           │
│     - Primary: Local Ollama (hf.co/unsloth/Qwen3-8B-GGUF)   │
│     - Fallback: NVIDIA NIM (openai/gpt-oss-120b)            │
│     - Fallback: OpenAI (gpt-4.1-mini)                         │
│     - Heuristic: Rule-based inference when LLM unavailable │
│     - Confidence scoring per inference                        │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│ [3] Validator                                                │
│     - Required field checks                                 │
│     - Confidence bounds (0.0-1.0)                           │
│     - Seniority enum validation                             │
│     - Responsibility/skill sufficiency                      │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│ [4] Embedder                                                 │
│     - paraphrase-multilingual-mpnet-base-v2                 │
│     - Bilingual support (EN/CN) for HK/GBA                  │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│ [5] Slotter + Asia Overlay                                   │
│     - O*NET 30.2 taxonomy (1,016 occupations)               │
│     - FAISS index built lazily at runtime (first request)   │
│     - Nearest-neighbor search for best O*NET match          │
│     - HK/GBA title overlay boost for local relevance        │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│ [6] Comparator (for pay comparability)                       │
│     - Same slot? → Comparable                               │
│     - Same family + seniority + similarity > 0.75? → Comparable│
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│ [7] Evaluator                                                │
│     - Slot assignment F1, precision, recall                 │
│     - Semantic similarity metrics                           │
│     - Inference source distribution                         │
│     - Schema drift detection                                │
└─────────────────────────────────────────────────────────────┘
        ↓
Output: JSON with full provenance + Streamlit UI
```

## Project Structure

```
job_slottting/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Container build (pre-downloads embedding model)
├── docker-compose.yml             # Docker Compose for easy startup
├── .env.example                 # Environment template
├── app.py                       # Streamlit demo (single job + compare)
├── api/
│   └── main.py                  # FastAPI backend with CORS security
│
├── data/
│   ├── onet_reference.json      # Legacy ~60 occupation subset
│   └── onet_reference_full.json   # O*NET 30.2 full (1,016 occupations)
│
├── src/
│   ├── __init__.py
│   ├── normalizer.py           # Text cleaning & abbreviation expansion
│   ├── inferencer.py           # LLM + heuristic inference (Ollama/NVIDIA/OpenAI)
│   ├── embedder.py             # Multilingual sentence-transformers
│   ├── slotter.py              # FAISS similarity search
│   ├── comparator.py           # Job comparison & pay comparability
│   ├── validator.py            # Confidence & schema validation
│   ├── evaluator.py            # Evaluation metrics (F1, robustness)
│   ├── asia_overlay.py         # HK/GBA title mappings
│   └── pipeline.py             # End-to-end orchestration with latency tracking
│
├── scripts/
│   ├── build_onet.py           # O*NET 30.2 downloader & parser
│   ├── evaluate.py             # Run evaluation harness
│   └── demo_pipeline.py        # CLI demo
│
├── eval/
│   ├── eval_pairs.json         # 256 labeled test pairs (expanded)
│   └── eval_pairs_extended.json # Additional test candidates
│
├── tests/
│   └── test_pipeline.py        # PyTest suite (normalizer, validator, Asia overlay, embedder)
│
├── web/my-app/                  # Next.js 16 + React 19 + Tailwind 4 frontend
│   ├── src/
│   ├── public/
│   └── package.json
│
├── run_dev.sh                  # Start backend + frontend concurrently
└── run_prod.sh                 # Start production backend only
```

## Quickstart

### 1. Setup Environment

```bash
# Clone and enter directory
cd /path/to/job_slottting

# Create Python virtual environment
python3 -m venv backend
source backend/bin/activate  # Windows: backend\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy template
cp .env.example .env

# Edit .env with your preferences:
# - ENABLE_ASIA_OVERLAY=true (for HK/GBA titles)
# - ONET_REFERENCE_PATH=data/onet_reference_full.json (full 1,016 occupations)
# - OLLAMA_MODEL=hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M (local LLM)
# - NVIDIA_API_KEY or OPENAI_API_KEY (optional cloud fallback)
```

### 3. Build O*NET Reference (if not present)

```bash
python scripts/build_onet.py
# Downloads O*NET 30.2, parses to data/onet_reference_full.json
```

### 4. Run Development Mode (Backend + Frontend)

```bash
./run_dev.sh

# Backend:  http://localhost:8765
# Frontend: http://localhost:3456
# API docs: http://localhost:8765/docs
```

### 5. Run Streamlit Demo Only

```bash
source backend/bin/activate
streamlit run app.py
# Access at http://localhost:8501
```

### 6. Run Tests

```bash
pytest tests/test_pipeline.py -v
```

### 7. Run Evaluation

```bash
python scripts/evaluate.py
```

## Usage Examples

### Single Job Analysis

```python
from src.pipeline import process_job

result = process_job(
    title="Senior Software Engineer",
    description="Build scalable systems using Python and cloud infrastructure",
    use_llm=True,      # Enable LLM inference
    prefer_local=True  # Try Ollama first, fallback to cloud
)

# Pipeline output includes all stages
print(result["input"]["normalized_title"])           # "Senior Software Engineer"
print(result["inferred"]["inferred_title"])          # "Software Developer"
print(result["inferred"]["confidence"])               # 0.85
print(result["slot"]["best_slot"]["title"])          # "Software Developers"
print(result["slot"]["best_slot"]["onet_code"])      # "15-1252.00"
print(result["validation"]["valid"])                 # True
print(result["latency_ms"]["total"])                  # 450ms
```

### Compare Two Jobs (Pay Comparability)

```python
from src.pipeline import compare_two_jobs

job_a, job_b, comparison = compare_two_jobs(
    title_a="VP People Operations",
    desc_a="",
    title_b="Head of HR",
    desc_b="Lead human resources for 500+ employee company"
)

print(comparison["pay_comparable"])       # True
print(comparison["same_family"])          # True (Management)
print(comparison["same_seniority"])       # True (executive)
print(comparison["embedding_similarity"]) # 0.89
```

### API Usage

```bash
# Single job analysis
curl -X POST http://localhost:8765/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"title": "Frontend Engineer", "use_llm": true}'

# Job comparison
curl -X POST http://localhost:8765/api/v1/compare \
  -H "Content-Type: application/json" \
  -d '{
    "title_a": "Data Scientist",
    "title_b": "Machine Learning Engineer"
  }'

# Run evaluation with streaming results
curl http://localhost:8765/api/v1/evaluate

# Health check
curl http://localhost:8765/health
```

## Configuration Reference

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://localhost:5173,http://localhost:8501` | CORS whitelist (comma-separated) |
| `ENABLE_ASIA_OVERLAY` | `true` | Enable HK/GBA title mappings |
| `ONET_REFERENCE_PATH` | `data/onet_reference_full.json` | Path to O*NET taxonomy |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-mpnet-base-v2` | Sentence-transformers model |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M` | Local LLM model (5GB) |
| `HF_HUB_TOKEN` | — | HuggingFace token for faster model downloads (optional) |
| `NVIDIA_API_KEY` | — | NVIDIA NIM API key (cloud fallback) |
| `OPENAI_API_KEY` | — | OpenAI API key (cloud fallback) |
| `OPENAI_MODEL` | `gpt-4.1-mini` | OpenAI model name |

### Inference Modes

| Mode | `use_llm` | `prefer_local` | Behavior |
|------|-----------|----------------|----------|
| Heuristic only | `False` | N/A | Fast, no API calls, lower confidence |
| Local LLM preferred | `True` | `True` | Ollama first, fallback to cloud |
| Cloud LLM only | `True` | `False` | NVIDIA → OpenAI, no local |

## UI Modes

### Streamlit (app.py)

Two analysis modes with **before/after pipeline tabs**:

1. **Single Job Analysis**
   - 📥 Raw Input: Original title, normalized title, description
   - 🤖 Inferred: LLM-inferred structured job profile
   - 📊 Slot: O*NET slot with alternatives
   - ✅ Verdict: Validation status + latency breakdown

2. **Compare Two Jobs**
   - Side-by-side job comparison
   - Pay comparability verdict with similarity scores

**Sidebar**: Settings toggle + **About section** with system architecture, training/inference diagrams, and heuristic vs LLM comparison

### Next.js Frontend (web/my-app)

Modern React 19 + Tailwind 4 application with:
- Single job analysis with confidence scoring
- Two-job comparison with pay comparability verdict
- Streaming evaluation dashboard (heuristic vs LLM)
- **About modal** with system architecture, training/inference diagrams, and heuristic vs LLM comparison
- Hybrid mode: side-by-side heuristic vs LLM results

**Features**:
- Real-time confidence meters with similarity bars
- O*NET slot matching with alternative matches
- Latency breakdown per pipeline stage
- Responsive design with dark mode support

## Deployment

### Production Backend Only

```bash
# Start with environment variables
./run_prod.sh

# Or with custom port
PORT=8000 ./run_prod.sh

# Check if running
./run_prod.sh --check
```

### Docker Compose (Recommended)

```bash
# Build and start
docker-compose up -d

# Check health
curl http://localhost:8765/health

# View logs
docker-compose logs -f api
```

### Docker

```bash
# Build
docker build -t job-intelligence-api .

# Run with env file
docker run -p 8765:8000 --env-file .env job-intelligence-api

# Deploy to Railway/Render/Fly.io
# Push to registry and deploy
```

### Vercel (Frontend)

```bash
cd web/my-app
npm install
vercel --prod
```

Set environment variable in Vercel dashboard:
- `NEXT_PUBLIC_API_URL`: URL of deployed backend

## Test Suite

```bash
# Run all tests
pytest tests/ -v

# Specific test files
pytest tests/test_pipeline.py::test_normalizer -v
pytest tests/test_pipeline.py::test_validator -v
pytest tests/test_pipeline.py::test_asia_overlay -v
pytest tests/test_pipeline.py::test_embedder -v

# Coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Coverage

| Component | Tests |
|-----------|-------|
| `normalizer.py` | Abbreviation expansion, noise stripping, whitespace |
| `validator.py` | Confidence bounds, seniority enums, required fields |
| `asia_overlay.py` | HK/GBA title matching, overlay application |
| `embedder.py` | Model loading, embedding generation, bilingual support |

## Evaluation Dataset

The `eval/eval_pairs.json` contains 256 labeled test cases across 7 categories:

| Category | Count | Description |
|----------|-------|-------------|
| `direct_title` | 80 | Exact O*NET title matches |
| `alternate_title` | 90 | Common variations (Full Stack → Software Developer) |
| `hk_overlay` | 25 | Hong Kong/GBA specific titles (HRBP, People Lead) |
| `senior_variant` | 30 | C-level, VP, Sr./Jr. variants |
| `abbreviation` | 15 | SWE, DBA, CTO, CFO expansions |
| `noisy_title` | 15 | Brackets, locations, extra text |
| `related_family` | 11 | Same family, different slots |

Each entry includes:
```json
{
  "input_title": "[Remote] Sr. SWE",
  "input_description": "Builds backend systems",
  "ground_truth_onet_code": "15-1252.00",
  "ground_truth_slot": "Software Developers",
  "pair_type": "noisy_title"
}
```

## Performance Benchmarks

| Component | Latency (typical) | Hardware |
|-----------|-------------------|----------|
| Normalization | <1ms | CPU |
| LLM Inference (Ollama/Qwen3-8B) | 300-500ms | M1/M2 Mac, RTX 4090 |
| LLM Inference (OpenAI) | 500-1500ms | Network dependent |
| Heuristic Inference | <5ms | CPU |
| Embedding | 20-50ms | CPU/GPU accelerated |
| FAISS Index Build | 2-5s | Once per startup (1,016 occupations) |
| FAISS Search | <5ms | CPU |
| **Full Pipeline (with LLM)** | **350-600ms** | — |
| **Full Pipeline (heuristic)** | **30-60ms** | — |
| **First Request (cold start)** | **3-10s** | Model load + FAISS index build |

## Security Considerations

| Aspect | Implementation |
|--------|----------------|
| CORS | Configurable origin whitelist via `ALLOWED_ORIGINS` env var |
| API Keys | Never logged, loaded from environment only |
| Local LLM | Private inference, no data leaves machine |
| Input Sanitization | Noise stripping prevents injection via job titles |

## Future Roadmap

- [ ] BLS salary data integration for real pay ranges
- [ ] Human-in-the-loop corrections with feedback loop
- [ ] Batch processing API for job portfolios
- [ ] Fine-tuned domain-specific embeddings
- [ ] ONNX runtime for faster local inference

## License

MIT License — Code

O*NET data is CC BY 4.0 from US Department of Labor, Employment and Training Administration

---

*Built for TIPPIN CO. LIMITED*

*Powered by: O*NET 30.2 | sentence-transformers | FAISS | Ollama | FastAPI | Streamlit | Next.js*
