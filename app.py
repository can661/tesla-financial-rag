"""
Streamlit UI for Tesla Financial QA System.

IMPORTANT: torch threads MUST be limited BEFORE sentence-transformers
is imported, otherwise PyTorch multi-threading conflicts with OpenAI's
httpx client and causes segfaults on Windows.
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# --- Pre-load torch and embedding model to prevent segfault ---
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

try:
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except (ImportError, RuntimeError):
    pass

try:
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    _model.encode(["warmup"], normalize_embeddings=True)
    import src.embedder as _emb
    _emb._local_model = _model
    _emb._local_backend = "sentence_transformers"
except Exception:
    pass  # Will fall back to API or hash

# --- Now safe to import the rest ---
import streamlit as st
import time
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from src.qa_pipeline import get_pipeline
from src.vector_store import get_collection_stats
from src.embedder import get_backend_info

st.set_page_config(
    page_title="Tesla Financial QA",
    page_icon="📊",
    layout="wide",
)

# ---- Header ----
st.title("📊 Tesla 跨年财报智能问答系统")
st.caption("Query Tesla 10-K & 10-Q filings (2021–2025) with hybrid retrieval + LLM")

# ---- Sidebar: Settings ----
with st.sidebar:
    st.header("⚙️ Settings")

    scope = st.radio(
        "Search Scope",
        ["All Documents", "10-K Only", "10-Q Only"],
        index=0,
    )

    multi_hop = st.checkbox(
        "Multi-hop Reasoning",
        value=True,
        help="Agent planning → multi-query retrieval → answer synthesis",
    )

    show_debug = st.checkbox(
        "Show Debug Info",
        value=False,
    )

    st.divider()

    # System status
    st.header("📈 System Status")
    try:
        stats = get_collection_stats()
        backend = get_backend_info()
        st.metric("Chunks Indexed", stats.get("total_chunks", 0))
        st.caption(f"Embedding: {backend.get('backend', 'N/A')} | "
                   f"{backend.get('model', 'N/A')} | "
                   f"{backend.get('dimension', 'N/A')}d")
    except Exception:
        st.warning("Index not loaded. Run: python build_index.py")

    st.divider()
    st.caption("LLM: qwen-plus (DashScope)")
    st.caption("Data: 20 filings × 6,008 chunks")

# ---- Session state init ----
if "current_question" not in st.session_state:
    st.session_state.current_question = ""
if "trigger_search" not in st.session_state:
    st.session_state.trigger_search = False
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

# ---- Main area: Question & Answer ----
col1, col2 = st.columns([3, 2])

with col1:
    question = st.text_area(
        "Your Question",
        value=st.session_state.current_question,
        placeholder="e.g., 对比2021年至2023年，特斯拉在哪个季度的汽车毛利率最高？",
        height=80,
        key="question_input",
    )
    ask_btn = st.button("🔍 Ask", type="primary", use_container_width=True)

with col2:
    st.markdown("**Example Questions:**")
    examples = [
        "对比2021年10-K和2023年10-K中关于中国市场风险的描述变化",
        "计算2022年四个季度研发费用总和，与2021年全年对比",
        "找到汽车毛利率最低的季度，并提取管理层讨论中的关键描述",
        "描述2021年到2023年自由现金流的季度波动情况",
        "2022年哪份季报提到了供应链挑战？营收环比如何？",
    ]
    for i, ex in enumerate(examples):
        if st.button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state.current_question = ex
            st.session_state.trigger_search = True
            st.rerun()

# ---- Trigger search via Ask button ----
if ask_btn and question.strip():
    st.session_state.current_question = question
    st.session_state.trigger_search = True
    st.rerun()

# ---- Answer area ----
if st.session_state.trigger_search and st.session_state.current_question.strip():
    st.session_state.trigger_search = False
    question = st.session_state.current_question

    with st.spinner("检索中..."):
        t0 = time.time()

        ft = None
        if scope == "10-K Only":
            ft = "10-K"
        elif scope == "10-Q Only":
            ft = "10-Q"

        pipeline = get_pipeline()

        try:
            if multi_hop:
                result = pipeline.answer_multi_hop(question, filing_type=ft, debug=show_debug)
            else:
                result = pipeline.answer(question, filing_type=ft, debug=show_debug)
        except Exception as e:
            result = {
                "answer": f"系统错误: {e}",
                "sources": [],
                "extracted_numbers": "",
            }

        elapsed = time.time() - t0

    answer = result.get("answer", "No answer generated.")
    sources = result.get("sources", [])
    extracted = result.get("extracted_numbers", "")

    # Display answer
    st.markdown("### 💡 Answer")
    # Clean emojis that might cause encoding issues in some terminals
    safe_answer = answer.replace("\U0001F4CC", "[PIN]") \
                        .replace("\U0001F50D", "[SEARCH]") \
                        .replace("✅", "[OK]") \
                        .replace("⚠", "[WARN]") \
                        .replace("❌", "[X]") \
                        .replace("➡", "->") \
                        .replace("\U0001F4CC", "[PIN]")
    st.markdown(safe_answer)

    st.caption(f"⏱️ {elapsed:.1f}s · {len(sources)} sources · {len(answer)} chars")

    # Save to history
    st.session_state.qa_history.append({
        "question": question,
        "answer": answer,
        "elapsed": elapsed,
        "sources": len(sources),
    })

    # Sources
    if sources:
        with st.expander(f"📄 Sources ({len(sources)})"):
            for s in sources:
                chunk_type = s.get("chunk_type", "")
                label = f" [{chunk_type}]" if chunk_type else ""
                st.markdown(
                    f"- **{s['filename']}**{label} "
                    f"({s.get('section', 'N/A')}, score: {s['score']:.3f})"
                )

    # Debug info
    if show_debug:
        with st.expander("🔧 Debug Info"):
            debug_data = {
                "backend": get_backend_info(),
                "collection": get_collection_stats(),
                "plan": result.get("plan", {}),
                "sub_questions": result.get("sub_questions", []),
                "reasoning_steps": result.get("reasoning_steps", []),
                "extracted_numbers": result.get("extracted_numbers", ""),
            }
            st.json(debug_data)

            chunks = result.get("retrieved_chunks", [])
            if chunks:
                st.subheader(f"Retrieved Chunks ({len(chunks)})")
                for c in chunks:
                    content_preview = c['content'][:200].encode(
                        'ascii', errors='replace'
                    ).decode('ascii')
                    chunk_type = c.get("type", "?")
                    st.text(f"[{chunk_type}] score={c['score']:.4f} | {content_preview}...")

# ---- History sidebar ----
if st.session_state.qa_history:
    with st.sidebar:
        st.divider()
        st.header("📝 History")
        for h in reversed(st.session_state.qa_history[-5:]):
            q_preview = h['question'][:50] + ("..." if len(h['question']) > 50 else "")
            st.caption(f"Q: {q_preview}")
            st.caption(f"⏱️ {h['elapsed']:.1f}s · {h['sources']} sources")
            st.divider()
