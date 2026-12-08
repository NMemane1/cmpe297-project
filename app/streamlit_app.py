"""
Streamlit web app for the AgentRAG demo.
Provides document upload, Q&A chat, and evaluation dashboards.
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import DocumentLoader
from src.data.preprocessor import get_chunker
from src.data.embeddings import EmbeddingModel
from src.retrieval.vector_store import VectorStore
from src.retrieval.retriever import Retriever
from src.agents.llm_client import LLMClient
from src.agents.router import QueryRouter
from src.agents.generator import GeneratorAgent
from src.agents.evaluator import EvaluatorAgent
from src.agents.orchestrator import AgentOrchestrator
from src.evaluation.experiment import ExperimentTracker
from src.evaluation.metrics import compute_all_metrics


# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgentRAG - Intelligent Document Q&A",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Session state initialization ─────────────────────────────────────────
def init_session():
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
        st.session_state.messages = []
        st.session_state.query_results = []
        st.session_state.documents_loaded = 0
        st.session_state.chunks_indexed = 0


init_session()


# ── Build pipeline components ────────────────────────────────────────────
@st.cache_resource
def load_config():
    import yaml
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


@st.cache_resource
def get_embedding_model(model_name, batch_size):
    return EmbeddingModel(model_name=model_name, batch_size=batch_size)


@st.cache_resource
def get_vector_store(collection_name, persist_dir):
    return VectorStore(collection_name=collection_name, persist_dir=persist_dir)


def build_agents(config):
    llm = LLMClient(
        provider=config["llm"]["provider"],
        model=config["llm"]["model"],
        temperature=config["llm"]["temperature"],
        max_tokens=config["llm"]["max_tokens"],
    )
    router = QueryRouter(llm_client=llm)
    generator = GeneratorAgent(llm_client=llm)
    evaluator = EvaluatorAgent(
        llm_client=llm,
        metrics=config["agents"]["evaluator"]["metrics"],
        threshold=config["agents"]["evaluator"]["threshold"],
    )
    return router, generator, evaluator


# ── Sidebar ──────────────────────────────────────────────────────────────
def render_sidebar():
    config = load_config()

    st.sidebar.title("AgentRAG")
    st.sidebar.caption("Multi-Agent RAG with Auto-Evaluation")
    st.sidebar.divider()

    # System status
    store = get_vector_store(
        config["vector_store"]["collection_name"],
        config["vector_store"]["persist_directory"],
    )
    st.sidebar.metric("Chunks Indexed", store.count)
    st.sidebar.metric("Queries This Session", len(st.session_state.query_results))

    st.sidebar.divider()

    # Document upload
    st.sidebar.subheader("Upload Documents")
    uploaded_files = st.sidebar.file_uploader(
        "Drop PDFs, TXT, or Markdown files",
        accept_multiple_files=True,
        type=["pdf", "txt", "md", "docx"],
    )

    if uploaded_files and st.sidebar.button("Process Documents", type="primary"):
        with st.spinner("Processing documents..."):
            process_uploaded_files(uploaded_files, config)

    st.sidebar.divider()

    # Settings
    st.sidebar.subheader("Settings")
    eval_enabled = st.sidebar.toggle("Auto-Evaluation", value=True)
    show_sources = st.sidebar.toggle("Show Sources", value=True)
    show_trace = st.sidebar.toggle("Show Pipeline Trace", value=False)

    return {
        "evaluate": eval_enabled,
        "show_sources": show_sources,
        "show_trace": show_trace,
        "config": config,
    }


def process_uploaded_files(files, config):
    """Save uploaded files, chunk them, embed, and index."""
    upload_dir = Path("./data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    loader = DocumentLoader(source_dir=str(upload_dir))
    embed_model = get_embedding_model(
        config["embeddings"]["model"],
        config["embeddings"]["batch_size"],
    )
    store = get_vector_store(
        config["vector_store"]["collection_name"],
        config["vector_store"]["persist_directory"],
    )
    chunker = get_chunker(
        strategy=config["chunking"]["strategy"],
        chunk_size=config["chunking"]["chunk_size"],
        chunk_overlap=config["chunking"]["chunk_overlap"],
    )

    progress = st.sidebar.progress(0, "Processing...")
    total = len(files)

    for i, file in enumerate(files):
        filepath = upload_dir / file.name
        filepath.write_bytes(file.read())

        doc = loader.load_file(filepath)
        if doc:
            chunks = chunker.chunk_document(doc)
            if chunks:
                texts = [c.text for c in chunks]
                embeddings = embed_model.embed_texts(texts, show_progress=False)
                store.add_chunks(chunks, embeddings)
                st.session_state.documents_loaded += 1
                st.session_state.chunks_indexed += len(chunks)

        progress.progress((i + 1) / total, f"Processed {file.name}")

    progress.empty()
    st.sidebar.success(f"Indexed {st.session_state.chunks_indexed} chunks from {total} files")


# ── Main chat interface ──────────────────────────────────────────────────
def render_chat(settings):
    config = settings["config"]

    tab_chat, tab_dashboard, tab_experiments, tab_architecture = st.tabs([
        "Chat", "Evaluation Dashboard", "Experiments", "Architecture"
    ])

    with tab_chat:
        render_chat_tab(settings, config)

    with tab_dashboard:
        render_dashboard_tab()

    with tab_experiments:
        render_experiments_tab()

    with tab_architecture:
        render_architecture_tab()


def render_chat_tab(settings, config):
    st.header("Document Q&A")

    # display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("evaluation"):
                render_inline_eval(msg["evaluation"])

    # chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = run_query(prompt, settings, config)

            st.markdown(result["answer"])

            if settings["show_sources"] and result.get("sources"):
                with st.expander("Sources"):
                    for s in result["sources"]:
                        st.text(s)

            if result.get("evaluation"):
                render_inline_eval(result["evaluation"])

            if settings["show_trace"] and result.get("trace"):
                with st.expander("Pipeline Trace"):
                    st.json(result["trace"])

        msg_data = {
            "role": "assistant",
            "content": result["answer"],
            "evaluation": result.get("evaluation"),
        }
        st.session_state.messages.append(msg_data)


def run_query(query, settings, config):
    """Execute the full pipeline for a query."""
    embed_model = get_embedding_model(
        config["embeddings"]["model"],
        config["embeddings"]["batch_size"],
    )
    store = get_vector_store(
        config["vector_store"]["collection_name"],
        config["vector_store"]["persist_directory"],
    )

    if store.count == 0:
        return {
            "answer": "No documents indexed yet. Please upload some documents using the sidebar.",
            "sources": [],
            "evaluation": None,
            "trace": None,
        }

    retriever = Retriever(
        vector_store=store,
        embedding_model=embed_model,
        top_k=config["retrieval"]["top_k"],
        score_threshold=config["retrieval"]["score_threshold"],
        rerank=config["retrieval"]["rerank"],
        rerank_top_k=config["retrieval"]["rerank_top_k"],
    )

    router, generator, evaluator = build_agents(config)
    tracker = ExperimentTracker()

    orchestrator = AgentOrchestrator(
        router=router,
        retriever=retriever,
        generator=generator,
        evaluator=evaluator,
        experiment_tracker=tracker,
    )

    result = orchestrator.process_query(query, evaluate=settings["evaluate"])
    st.session_state.query_results.append(result)

    return result


def render_inline_eval(evaluation):
    """Show compact evaluation scores inline with the answer."""
    if not evaluation or not evaluation.get("scores"):
        return

    cols = st.columns(len(evaluation["scores"]) + 1)
    for i, (metric, score) in enumerate(evaluation["scores"].items()):
        color = "green" if score >= 0.7 else ("orange" if score >= 0.5 else "red")
        cols[i].metric(metric.capitalize(), f"{score:.2f}", delta=None)

    aggregate = evaluation.get("aggregate_score", 0)
    status = "PASS" if evaluation.get("passed") else "FAIL"
    cols[-1].metric("Overall", f"{aggregate:.2f}", delta=status)


# ── Dashboard tab ────────────────────────────────────────────────────────
def render_dashboard_tab():
    st.header("Evaluation Dashboard")

    results = st.session_state.query_results
    if not results:
        st.info("Run some queries first to see evaluation metrics here.")
        return

    # collect all scores
    all_scores = {"faithfulness": [], "relevance": [], "coherence": [], "completeness": []}
    latencies = []
    categories = {}

    for r in results:
        latencies.append(r.get("total_latency_ms", 0))
        cat = r.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

        if r.get("evaluation") and r["evaluation"].get("scores"):
            for m, s in r["evaluation"]["scores"].items():
                if m in all_scores:
                    all_scores[m].append(s)

    # row 1: summary metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Queries", len(results))
    col2.metric("Avg Latency", f"{np.mean(latencies):.0f}ms" if latencies else "N/A")

    pass_count = sum(1 for r in results if r.get("evaluation", {}).get("passed"))
    col3.metric("Pass Rate", f"{pass_count/len(results)*100:.0f}%" if results else "N/A")

    avg_aggregate = np.mean([
        r["evaluation"]["aggregate_score"]
        for r in results if r.get("evaluation")
    ]) if any(r.get("evaluation") for r in results) else 0
    col4.metric("Avg Quality", f"{avg_aggregate:.3f}")

    st.divider()

    # row 2: charts
    col_left, col_right = st.columns(2)

    with col_left:
        # radar chart
        avg_scores = {m: np.mean(s) for m, s in all_scores.items() if s}
        if avg_scores:
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=list(avg_scores.values()) + [list(avg_scores.values())[0]],
                theta=[m.capitalize() for m in avg_scores.keys()] + [list(avg_scores.keys())[0].capitalize()],
                fill="toself",
                fillcolor="rgba(79, 70, 229, 0.2)",
                line=dict(color="#4F46E5", width=2),
                name="Avg Score",
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                title="Average Evaluation Scores",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # category distribution
        if categories:
            fig = px.pie(
                names=list(categories.keys()),
                values=list(categories.values()),
                title="Query Category Distribution",
                color_discrete_sequence=["#4F46E5", "#7C3AED", "#059669", "#D97706"],
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    # row 3: score trends
    if any(s for s in all_scores.values()):
        st.subheader("Score Trends")
        trend_data = []
        for m, scores in all_scores.items():
            for i, s in enumerate(scores):
                trend_data.append({"Query": i + 1, "Metric": m.capitalize(), "Score": s})

        if trend_data:
            df = pd.DataFrame(trend_data)
            fig = px.line(df, x="Query", y="Score", color="Metric",
                         markers=True, title="Evaluation Scores Over Queries")
            fig.add_hline(y=0.7, line_dash="dash", line_color="red",
                         annotation_text="Threshold")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    # row 4: latency
    if latencies:
        st.subheader("Latency Analysis")
        fig = px.histogram(x=latencies, nbins=15, title="Query Latency Distribution (ms)",
                          labels={"x": "Latency (ms)", "y": "Count"},
                          color_discrete_sequence=["#4F46E5"])
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)


# ── Experiments tab ──────────────────────────────────────────────────────
def render_experiments_tab():
    st.header("Experiment History")

    tracker = ExperimentTracker()
    runs = tracker.list_runs()

    if not runs:
        st.info("No saved experiment runs yet. Use the CLI pipeline to generate experiments.")
        return

    for run in reversed(runs):
        with st.expander(f"Run {run['run_id']} — {run['total_queries']} queries"):
            summary = run.get("summary", {})
            if summary:
                cols = st.columns(3)
                cols[0].metric("Queries", run["total_queries"])
                cols[1].metric("Avg Latency", f"{summary.get('avg_latency_ms', 0)}ms")
                cols[2].metric("Pass Rate", f"{summary.get('pass_rate', 0)*100:.0f}%")

                if summary.get("avg_eval_scores"):
                    st.json(summary["avg_eval_scores"])


# ── Architecture tab ─────────────────────────────────────────────────────
def render_architecture_tab():
    st.header("System Architecture")

    st.markdown("""
    ### Multi-Agent RAG Pipeline

    The system uses four specialized agents working together:

    **1. Query Router Agent**
    - Classifies incoming queries (Factual, Analytical, Creative, Comparison)
    - Dynamically adjusts retrieval parameters based on query type
    - Uses LLM classification with rule-based fallback

    **2. Retriever**
    - Embeds queries using sentence-transformers (all-MiniLM-L6-v2)
    - Performs vector similarity search in ChromaDB
    - Optional cross-encoder reranking for precision

    **3. Generator Agent**
    - Produces grounded answers using retrieved context
    - Adapts response style to query category
    - Includes source attribution

    **4. Evaluator Agent**
    - Scores answers across 4 dimensions using LLM-as-a-judge:
      - **Faithfulness**: Are claims supported by the context?
      - **Relevance**: Does the answer address the question?
      - **Coherence**: Is the answer well-structured?
      - **Completeness**: Are all aspects of the question covered?
    - Produces pass/fail verdict against configurable threshold

    ### Data Flow
    ```
    User Query
       |
       v
    [Router Agent] --> classify query type
       |
       v
    [Retriever] --> embed query --> vector search --> rerank
       |
       v
    [Generator Agent] --> produce grounded answer
       |
       v
    [Evaluator Agent] --> score quality (4 metrics)
       |
       v
    Response + Evaluation Scores
    ```

    ### Technology Stack
    - **LLM**: OpenAI GPT-4o-mini / Anthropic Claude (configurable)
    - **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
    - **Vector Store**: ChromaDB with cosine similarity
    - **Reranking**: cross-encoder/ms-marco-MiniLM-L-6-v2
    - **Frontend**: Streamlit
    - **Visualization**: Plotly, Matplotlib
    - **Tracking**: Custom JSON-based experiment tracker
    """)


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    settings = render_sidebar()
    render_chat(settings)


if __name__ == "__main__":
    main()
