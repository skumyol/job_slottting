import streamlit as st
from src.pipeline import process_job, compare_two_jobs

st.set_page_config(
    page_title="Job Intelligence Engine",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
# Job Intelligence Engine  
### AI-powered job slotting & pay comparability
""")

st.markdown("""
This system uses **semantic embeddings** and **O*NET taxonomy** to:
- Reconstruct job descriptions from minimal inputs
- Slot roles into standardized occupational categories
- Compare jobs for pay comparability
""")

# Sidebar for settings
with st.sidebar:
    st.header("Settings")
    use_llm = st.toggle("Use LLM inference", value=False, 
                        help="Enable LLM for higher quality job description inference")
    if use_llm:
        st.info("""ℹ️ Set one of these in .env file:
        - NVIDIA_API_KEY (uses openai/gpt-oss-120b)
        - OPENAI_API_KEY (uses gpt-4.1-mini)
        """)
    
    st.divider()
    st.markdown("### About")
    st.markdown("**Job Intelligence Engine**")
    st.markdown("AI-powered job slotting & pay comparability system")
    
    st.markdown("---")
    st.markdown("### System Architecture")
    
    st.markdown("""
    **Pipeline Flow:**
    1. **Input** - Job title + optional description
    2. **Normalize** - Clean titles, expand abbreviations (Sr, SWE, etc.)
    3. **Infer** - Reconstruct job details (seniority, function, skills)
    4. **Validate** - Check inference quality, flag issues
    5. **Embed** - Generate semantic embeddings (multilingual MPNet)
    6. **Slot** - Match to O*NET taxonomy via FAISS vector search
    7. **Compare** - Evaluate pay comparability between two jobs
    """)
    
    st.markdown("---")
    st.markdown("### Architecture")
    
    st.markdown("**Pipeline Flow**")
    st.markdown("```\nJob Input → Normalize → Infer Job Details → Generate Embedding → FAISS Search → O*NET Slot\n          ↑                               ↑\n          │          LLM Mode:          │\n          │      Ollama Qwen3-8B        │\n          │          (or)               │\n          │      Heuristic Mode:        │\n          │      Rule-based logic       │\n          └─────────────────────────────┘\n```")
    
    st.markdown("**How Slotting Works**")
    st.markdown("""
    1. **O*NET Taxonomy** loaded from JSON (1,016 occupations with titles, descriptions, skills)
    2. **FAISS Index** built at runtime on first request (embeds all occupations, creates similarity search index)
    3. **User's job** gets embedded using the same model
    4. **Nearest neighbor search** finds the closest O*NET match
    
    *Note: FAISS index is built lazily on first request, not pre-computed.*
    """)
    
    st.markdown("The inference path can use either **LLM mode** (Ollama Qwen3-8B) for higher quality or **Heuristic mode** (rule-based) for speed.")
    
    st.markdown("---")
    st.markdown("### Heuristic vs LLM")
    
    st.markdown("""
    **Heuristic Mode** = Simple pattern matching (no AI)
    - Looks for keywords in the job title: "Senior", "Manager", "Engineer", "HR", etc.
    - Matches against pre-defined templates for each job function
    - Same output for every "Senior Engineer" regardless of actual role nuances
    - **Good for**: Standard titles like "Software Engineer", "HR Manager"
    - **Struggles with**: Creative titles like "Growth Hacker", "People Operations Lead"
    
    **LLM Mode** = AI-powered understanding (uses language model)
    - Actually reads and understands the title + description
    - Can interpret industry jargon, ambiguous terms, context
    - Generates job-specific responsibilities and skills
    - **Good for**: Complex titles, creative roles, when you have descriptions
    - **Struggles with**: Needs Ollama running or API key, slower
    """)
    
    st.markdown("---")
    st.markdown('**Real Example: "Chief Growth Hacker"**')
    
    st.markdown("""
    | | **Heuristic Result** | **LLM Result** |
    |---|:---|:---|
    | **Inferred Title** | "Chief Growth Hacker" (no change) | "Growth Marketing Manager" |
    | **Seniority** | C-Suite (saw "Chief") | Senior (understands "Growth Hacker" is marketing) |
    | **Function** | General (no match) | Marketing |
    | **Responsibilities** | Generic: "Perform core job functions", "Collaborate with team", "Meet objectives" | Specific: "Design growth experiments", "Optimize conversion funnels", "Analyze user acquisition channels" |
    | **Skills** | Communication, Problem Solving, Teamwork, Time Management | SEO, A/B Testing, Analytics, Content Marketing, Viral Loop Design |
    | **Confidence** | 0.55 (low - unrecognized title) | 0.82 (high - understood the role) |
    """)
    
    st.markdown("---")
    st.markdown("**Summary Table**")
    
    st.markdown("""
    | | **Heuristic** | **LLM** |
    |---|:---|:---|
    | **Speed** | Instant | 2-30 seconds |
    | **How it works** | Keyword matching | AI reads & understands |
    | **Best for** | Standard titles (SWE, HR Manager) | Creative/ambiguous titles |
    | **Needs** | Nothing (offline) | Ollama or API key |
    | **Quality** | Generic templates | Job-specific details |
    """)
    
    st.markdown("---")
    st.markdown("### Terminology, Data & Models")
    
    st.markdown("""
    **Key Terms**
    
    - **Slotting**: Mapping a messy real-world job title to a standardized O*NET occupation code
    - **Pay Comparability**: Two jobs can be meaningfully benchmarked side-by-side (same function + similar seniority)
    - **Embedding**: Converting text into a numerical vector so similarity can be measured mathematically
    - **FAISS**: Facebook AI Similarity Search — fast nearest-neighbor lookup in vector space
    - **O*NET**: US Department of Labor's official occupation taxonomy (30.2 = 1,016 standardized roles)
    - **Asia/GBA Overlay**: Hong Kong/Greater Bay Area title mappings (e.g., "HRBP" → "Human Resources Specialists")
    
    **Data Sources**
    
    - **O*NET 30.2 Taxonomy**: 1,016 occupations with titles, descriptions, key skills, and job families
    - **Asia Overlay**: 25+ HK-specific title mappings for local job market alignment
    - **Embedding Model**: `paraphrase-multilingual-mpnet-base-v2` — supports English and Chinese text
    
    **Models Used**
    
    - **Embedding**: Sentence-Transformers (420MB, multilingual, runs locally on CPU)
    - **LLM (Local)**: Qwen3-8B-GGUF via Ollama — 5B parameter model, quantized to 4-bit, ~5GB
    - **LLM (Cloud fallback)**: NVIDIA NIM (openai/gpt-oss-120b) or OpenAI GPT-4.1-mini
    - **Vector Search**: FAISS IndexFlatIP (exact inner product search, no approximation)
    """)
    
    st.markdown("---")
    st.markdown("### Tech Stack")
    st.markdown("""
    - **Embeddings**: Sentence-Transformers (paraphrase-multilingual-mpnet-base-v2)
    - **Vector Search**: FAISS for O*NET taxonomy matching
    - **Taxonomy**: O*NET 30.2 (1016 occupations) + Asia/GBA overlay
    - **LLM Inference**: Ollama (Qwen3-8B) or OpenAI/NVIDIA APIs
    - **Frontend**: Streamlit or Next.js
    - **Backend**: FastAPI
    """)
    
    st.markdown("---")
    st.caption("Built for TIPPIN CO. LIMITED challenge")

# Mode selection
mode = st.radio("Select mode:", ["Single Job Analysis", "Compare Two Jobs", "Batch Analysis"], horizontal=True)

if mode == "Single Job Analysis":
    col1, col2 = st.columns([2, 3])

    with col1:
        st.subheader("Job Input")
        title = st.text_input("Job Title", placeholder="e.g. Senior Software Engineer")
        desc = st.text_area("Job Description (optional)", height=150,
                           placeholder="Paste job description here...")

        analyze_btn = st.button("Analyze Job", type="primary", use_container_width=True)

    with col2:
        if analyze_btn and title:
            with st.spinner("Processing job through AI pipeline..."):
                result = process_job(title, desc, use_llm=use_llm)

            # Confidence indicator
            conf = result["inferred"].get("confidence", 0.5)
            if conf >= 0.8:
                st.success(f"✓ High confidence inference ({conf:.0%})")
            elif conf >= 0.6:
                st.info(f"ℹ️ Moderate confidence ({conf:.0%})")
            else:
                st.warning(f"⚠️ Low confidence ({conf:.0%}) - using fallback rules")

            # Pipeline flow tabs
            tab_input, tab_inferred, tab_slot, tab_verdict = st.tabs(["📥 Raw Input", "🤖 Inferred", "📊 Slot", "✅ Verdict"])

            with tab_input:
                inp = result["input"]
                st.markdown(f"**Raw Title:** `{inp['raw_title']}`")
                st.markdown(f"**Normalized Title:** `{inp['title']}`")
                if inp["has_description"]:
                    st.markdown(f"**Description:** {inp['description'][:200]}{'...' if len(inp['description']) > 200 else ''}")
                else:
                    st.caption("No description provided")

            with tab_inferred:
                inf = result["inferred"]
                c1, c2, c3 = st.columns(3)
                c1.metric("Inferred Title", inf.get("inferred_title", "N/A"))
                c2.metric("Seniority", inf.get("seniority", "N/A"))
                c3.metric("Function", inf.get("function", "N/A"))
                st.markdown("**Responsibilities:**")
                for resp in inf.get("responsibilities", []):
                    st.markdown(f"- {resp}")
                st.markdown("**Required Skills:**")
                st.markdown(", ".join(inf.get("required_skills", [])))
                if "inference_source" in inf:
                    st.caption(f"Source: `{inf['inference_source']}` | Latency: `{result['latency_ms']['inference']}ms`")
                if "validation_issues" in inf:
                    st.warning(f"Validation issues: {', '.join(inf['validation_issues'])}")

            with tab_slot:
                slot = result["slot"]["best_slot"]
                st.markdown(f"**O*NET Slot:** `{slot['title']}`")
                st.markdown(f"**ONET Code:** `{slot['onet_code']}`")
                st.markdown(f"**Family:** {slot.get('family', 'N/A')} | **Level:** {slot.get('level', 'N/A')}")
                st.metric("Similarity Score", f"{slot['similarity']:.3f}")
                if result["slot"].get("asia_overlay_applied"):
                    st.info("Asia/GBA overlay applied")
                st.divider()
                st.markdown("**Alternative Slots:**")
                for alt in result["slot"].get("alternatives", []):
                    st.markdown(f"- {alt['title']} ({alt['onet_code']}) — {alt['similarity']:.3f}")

            with tab_verdict:
                val = result["validation"]
                if val["valid"]:
                    st.success("✅ Validation passed")
                else:
                    st.warning(f"⚠️ Validation issues: {', '.join(val['issues'])}")
                st.markdown("**Pipeline Latency:**")
                lat = result["latency_ms"]
                l1, l2, l3, l4 = st.columns(4)
                l1.metric("Inference", f"{lat['inference']}ms")
                l2.metric("Validation", f"{lat['validation']}ms")
                l3.metric("Embedding", f"{lat['embedding']}ms")
                l4.metric("Slotting", f"{lat['slotting']}ms")
                st.caption(f"Total: `{lat['total']}ms`")

                with st.expander("Full JSON output"):
                    st.json(result)

        elif analyze_btn and not title:
            st.error("Please enter a job title")

elif mode == "Compare Two Jobs":
    st.subheader("Compare Two Jobs for Pay Comparability")
    st.caption("Enter two job titles to see if they are pay-comparable based on O*NET taxonomy")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Job A")
        title_a = st.text_input("Job Title A", key="ta", placeholder="e.g. VP People Operations")
        desc_a = st.text_area("Description (optional)", key="da", height=100)
    
    with col2:
        st.markdown("### Job B")
        title_b = st.text_input("Job Title B", key="tb", placeholder="e.g. Head of HR")
        desc_b = st.text_area("Description (optional)", key="db", height=100)
    
    if st.button("Compare Jobs", type="primary", use_container_width=True):
        if not title_a or not title_b:
            st.warning("Please enter both job titles")
        else:
            with st.spinner("Analyzing and comparing jobs..."):
                job_a, job_b, result = compare_two_jobs(
                    title_a, desc_a, title_b, desc_b, use_llm=use_llm
                )
            
            # Verdict banner
            st.divider()
            if result["pay_comparable"]:
                st.success("✓ **Pay-comparable** — these roles can be meaningfully benchmarked side-by-side.")
            else:
                st.error("✗ **Not directly comparable** — different function or seniority level.")
            
            # Side-by-side comparison
            st.subheader("Job Details Comparison")
            ca, cb = st.columns(2)
            
            for col, job, label in [(ca, job_a, "Job A"), (cb, job_b, "Job B")]:
                with col:
                    inf = job["inferred"]
                    slot = job["slot"]["best_slot"]
                    
                    st.markdown(f"**{label}: {inf['inferred_title']}**")
                    st.markdown(f"- Seniority: `{inf['seniority']}`")
                    st.markdown(f"- Function: `{inf['function']}`")
                    st.markdown(f"- Slot: `{slot['title']}`")
                    st.markdown(f"- Family: `{slot.get('family', 'N/A')}`")
                    st.markdown(f"- Confidence: `{inf['confidence']}`")
            
            # Comparison metrics
            st.divider()
            st.subheader("Comparison Metrics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Embedding Similarity", result["embedding_similarity"])
            m2.metric("Same Job Family", "Yes" if result["same_family"] else "No")
            m3.metric("Seniority Match", "Yes" if result["seniority_alignment"] else "No")
            m4.metric("Same Slot", "Yes" if result["same_slot"] else "No")
            
            with st.expander("Full comparison details"):
                st.json(result)

else:  # Batch Analysis
    st.subheader("Batch Job Analysis")
    st.caption("Analyze multiple jobs at once. Enter one job title per line.")
    
    # Batch size selector
    batch_size = st.selectbox("Batch Size (jobs to process at once)", options=[5, 10, 20, 50], index=1)
    
    # Input area
    batch_input = st.text_area(
        "Job Titles (one per line)",
        height=200,
        placeholder="Senior Software Engineer\nData Scientist\nProduct Manager\nUX Designer",
        help="Enter one job title per line. Optional: add a tab then description after the title."
    )
    
    # Parse input
    lines = [line.strip() for line in batch_input.strip().split("\n") if line.strip()]
    st.caption(f"{len(lines)} job(s) ready to analyze")
    
    if st.button("Analyze Batch", type="primary", use_container_width=True):
        if not lines:
            st.error("Please enter at least one job title")
        else:
            import time
            overall_start = time.time()
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            successful = 0
            failed = 0
            
            for i, line in enumerate(lines):
                # Update progress
                progress = (i + 1) / len(lines)
                progress_bar.progress(progress)
                status_text.text(f"Processing {i+1}/{len(lines)}: {line[:50]}...")
                
                # Parse title and optional description
                parts = line.split("\t", 1)
                title = parts[0].strip()
                desc = parts[1].strip() if len(parts) > 1 else ""
                
                try:
                    result = process_job(title, desc, use_llm=use_llm)
                    results.append({
                        "title": title,
                        "result": result,
                        "success": True
                    })
                    successful += 1
                except Exception as e:
                    results.append({
                        "title": title,
                        "result": {},
                        "success": False,
                        "error": str(e)
                    })
                    failed += 1
            
            total_ms = int((time.time() - overall_start) * 1000)
            progress_bar.empty()
            status_text.empty()
            
            # Summary
            st.divider()
            st.subheader("Batch Results Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Jobs", len(lines))
            col2.metric("Successful", successful, delta=f"{successful/len(lines)*100:.0f}%" if lines else "0%")
            col3.metric("Failed", failed)
            col4.metric("Total Time", f"{total_ms/1000:.1f}s")
            
            # Results table
            st.subheader("Detailed Results")
            
            # Prepare data for display
            table_data = []
            for item in results:
                if item["success"]:
                    result = item["result"]
                    table_data.append({
                        "Job Title": item["title"],
                        "O*NET Slot": f"{result['slot']['best_slot']['title']} ({result['slot']['best_slot']['onet_code']})",
                        "Function": result["inferred"]["function"],
                        "Seniority": result["inferred"]["seniority"],
                        "Confidence": f"{result['inferred']['confidence']:.0%}",
                        "Status": "✓"
                    })
                else:
                    table_data.append({
                        "Job Title": item["title"],
                        "O*NET Slot": "—",
                        "Function": "—",
                        "Seniority": "—",
                        "Confidence": "—",
                        "Status": f"✗ {item.get('error', 'Error')[:30]}"
                    })
            
            st.dataframe(table_data, use_container_width=True)
            
            # Export option
            import json
            st.download_button(
                "Download Results (JSON)",
                data=json.dumps({
                    "results": results,
                    "total": len(lines),
                    "successful": successful,
                    "failed": failed,
                    "total_latency_ms": total_ms
                }, indent=2),
                file_name="batch_results.json",
                mime="application/json"
            )
