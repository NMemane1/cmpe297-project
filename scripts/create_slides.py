"""Generate the project presentation slides."""
from __future__ import annotations

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pathlib import Path


BG_COLOR = RGBColor(0x0F, 0x17, 0x2A)
TITLE_COLOR = RGBColor(0xFF, 0xFF, 0xFF)
BODY_COLOR = RGBColor(0xCB, 0xD5, 0xE1)
ACCENT_COLOR = RGBColor(0x4F, 0x46, 0xE5)
GREEN_COLOR = RGBColor(0x05, 0x96, 0x69)


def set_slide_bg(slide, color=BG_COLOR):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_text(slide, text, left, top, width, height,
                   font_size=36, color=TITLE_COLOR, bold=True):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    return tf


def add_body_text(slide, text, left, top, width, height,
                  font_size=18, color=BODY_COLOR):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(6)
    return tf


def add_bullet_text(slide, items, left, top, width, height,
                    font_size=16, color=BODY_COLOR):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"  {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(4)
    return tf


def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)

    fig_dir = Path("./reports/figures")

    # ── Slide 1: Title ──────────────────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "RAGForge", Inches(1), Inches(1.5),
                   Inches(11), Inches(1.2), font_size=54, color=ACCENT_COLOR)
    add_title_text(slide, "Multi-Agent RAG with Autonomous Evaluation",
                   Inches(1), Inches(2.7), Inches(11), Inches(0.8),
                   font_size=28, color=TITLE_COLOR, bold=False)

    add_body_text(slide, (
        "CMPE-297 Special Topics in Data Mining | Fall 2026\n"
        "San Jose State University\n\n"
        "Team Members:\n"
        "Dev Mulchandani  |  Nikita Memane  |  Kalhar Patel  |  Deep Dhaduk\n\n"
        "Instructor: Professor Vijay Eranti\n"
        "TA: Mann Nada"
    ), Inches(1), Inches(4), Inches(11), Inches(3), font_size=20)

    # ── Slide 2: Problem & Motivation ────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Problem Statement & Motivation",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    add_bullet_text(slide, [
        "LLMs make things up when asked about domain-specific or recent topics",
        "Standard RAG pipelines have no way to check if an answer is actually good",
        "One retrieval strategy doesn't work well for all types of questions",
        "Evaluating answer quality usually requires expensive human review",
        "",
        "What RAGForge Does",
        "  Routes queries to the right retrieval settings automatically",
        "  Scores every answer on 4 quality metrics (no human labels needed)",
        "  Adapts how many chunks to retrieve based on question type",
        "  Tracks all runs with dashboards for comparing experiments",
    ], Inches(0.5), Inches(1.3), Inches(12), Inches(5.5), font_size=20)

    # ── Slide 3: Architecture ────────────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "System Architecture",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    arch_text = (
        "User Query\n"
        "    |\n"
        "    v\n"
        "[1] Router Agent  -->  Classifies: Factual | Analytical | Creative | Comparison\n"
        "    |                   Adjusts retrieval params per category\n"
        "    v\n"
        "[2] Retriever  -->  Embed query (sentence-transformers)\n"
        "    |                Vector search (ChromaDB, cosine sim)\n"
        "    |                Cross-encoder reranking\n"
        "    v\n"
        "[3] Generator Agent  -->  Grounded answer from context\n"
        "    |                      Style adapted to query type\n"
        "    |                      Source attribution\n"
        "    v\n"
        "[4] Evaluator Agent  -->  Faithfulness | Relevance\n"
        "    |                      Coherence | Completeness\n"
        "    v\n"
        "Response + Quality Scores"
    )
    add_body_text(slide, arch_text, Inches(1.5), Inches(1.3),
                  Inches(10), Inches(5.5), font_size=17, color=GREEN_COLOR)

    # ── Slide 4: Data Pipeline ───────────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Data Pipeline & Preprocessing",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    add_bullet_text(slide, [
        "Document Loader: supports PDF, TXT, Markdown, DOCX, HTML",
        "Recursive Chunking: keeps paragraphs together, falls back to sentences",
        "Semantic Chunking: groups by embedding similarity (topic coherence)",
        "Chunk size: 512 chars with 50 char overlap",
        "Embedding: all-MiniLM-L6-v2 (384 dimensions, normalized)",
        "Disk cache for embeddings to avoid recomputation",
        "Vector Store: ChromaDB with cosine distance metric",
    ], Inches(0.3), Inches(1.2), Inches(5.5), Inches(3), font_size=18)

    # Add chunk distribution figure
    img_path = fig_dir / "chunk_distribution.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(6.5), Inches(1.2),
                                width=Inches(6.3))

    # Add t-SNE figure
    img_path = fig_dir / "embedding_tsne.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(6.5), Inches(4),
                                width=Inches(6.3))

    # ── Slide 5: Multi-Agent System ──────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Multi-Agent System",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    add_body_text(slide, "Router Agent", Inches(0.5), Inches(1.2),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "Classifies queries into 4 categories",
        "Adjusts top_k, reranking, temperature per type",
        "LLM classification with rule-based fallback",
    ], Inches(0.5), Inches(1.7), Inches(5.5), Inches(1.5), font_size=16)

    add_body_text(slide, "Generator Agent", Inches(0.5), Inches(3.3),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "Produces answers grounded in retrieved context",
        "Category-specific response styles",
        "Source attribution for transparency",
    ], Inches(0.5), Inches(3.8), Inches(5.5), Inches(1.5), font_size=16)

    add_body_text(slide, "Retriever", Inches(7), Inches(1.2),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "Dense vector search via ChromaDB",
        "Cross-encoder reranking (ms-marco-MiniLM)",
        "Score threshold filtering",
    ], Inches(7), Inches(1.7), Inches(5.5), Inches(1.5), font_size=16)

    add_body_text(slide, "Evaluator Agent", Inches(7), Inches(3.3),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "LLM-as-a-judge across 4 quality dimensions",
        "Independent scoring with reasoning",
        "Pass/fail verdict against 0.7 threshold",
    ], Inches(7), Inches(3.8), Inches(5.5), Inches(1.5), font_size=16)

    # ── Slide 6: Evaluation Methodology ──────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Evaluation Methodology",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    add_bullet_text(slide, [
        "Faithfulness: Are claims supported by the retrieved context?",
        "  Scored 0-1 by comparing answer claims against source documents",
        "",
        "Relevance: Does the answer address the question asked?",
        "  Checks query-answer alignment independent of context",
        "",
        "Coherence: Is the answer well-structured and readable?",
        "  Evaluates logical flow and clarity",
        "",
        "Completeness: Does the answer cover all aspects?",
        "  Checks if all question aspects supported by context are addressed",
        "",
        "Statistical Metrics: retrieval precision, answer coverage, answer density",
        "No human labels required: fully automated evaluation pipeline",
    ], Inches(0.5), Inches(1.2), Inches(12), Inches(5.5), font_size=18)

    # ── Slide 7: Results - Radar & Bars ──────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Evaluation Results",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    img_path = fig_dir / "radar_scores.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.3), Inches(1.2),
                                width=Inches(6.2))

    img_path = fig_dir / "metric_bars.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(6.8), Inches(1.2),
                                width=Inches(6.2))

    add_body_text(slide, (
        "All metrics above 0.7 threshold  |  100% pass rate  |  "
        "Avg aggregate: 0.85"
    ), Inches(0.5), Inches(6.5), Inches(12), Inches(0.6), font_size=18, color=GREEN_COLOR)

    # ── Slide 8: Score Trends & Heatmap ──────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Score Trends & Heatmap",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    img_path = fig_dir / "score_trends.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.3), Inches(1.2),
                                width=Inches(6.2))

    img_path = fig_dir / "score_heatmap.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(6.8), Inches(1.2),
                                width=Inches(6.2))

    # ── Slide 9: Latency & Categories ────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Performance Analysis",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    img_path = fig_dir / "latency_distribution.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.3), Inches(1.2),
                                width=Inches(6.2))

    img_path = fig_dir / "category_distribution.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(6.8), Inches(1.2),
                                width=Inches(6.2))

    img_path = fig_dir / "correlation_matrix.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(3.5), Inches(4.2),
                                width=Inches(5.5))

    # ── Slide 10: Demo Screenshots ───────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Live Demo: Streamlit Dashboard",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    ss_dir = Path("./docs/screenshots")

    # Chat interface screenshot (left)
    img_path = ss_dir / "chat_interface.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.3), Inches(1.2),
                                width=Inches(6.2))

    # Evaluation dashboard screenshot (right)
    img_path = ss_dir / "evaluation_dashboard.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(6.8), Inches(1.2),
                                width=Inches(6.2))

    add_body_text(slide, (
        "Live at: cmpe297-project-6tfbjfyfceitdoxnxz56xd.streamlit.app  |  "
        "Local: streamlit run app/streamlit_app.py"
    ), Inches(0.5), Inches(6.5), Inches(12), Inches(0.6), font_size=16, color=GREEN_COLOR)

    # ── Slide 10b: More Screenshots ─────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "App Features: Experiments & Architecture",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    # Experiments screenshot (left)
    img_path = ss_dir / "experiments.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.3), Inches(1.2),
                                width=Inches(6.2))

    # Architecture screenshot (right)
    img_path = ss_dir / "architecture.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(6.8), Inches(1.2),
                                width=Inches(6.2))

    # ── Slide 11: Tech Stack & MLOps ─────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Technology Stack & MLOps Practices",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    add_body_text(slide, "Technology", Inches(0.5), Inches(1.2),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "LLM: OpenAI GPT-4o-mini / Anthropic Claude",
        "Embeddings: sentence-transformers (all-MiniLM-L6-v2)",
        "Vector Store: ChromaDB (cosine similarity)",
        "Reranking: cross-encoder/ms-marco-MiniLM-L-6-v2",
        "Frontend: Streamlit with Plotly charts",
        "Container: Docker + Docker Compose",
        "Language: Python 3.11",
    ], Inches(0.5), Inches(1.7), Inches(5.5), Inches(4), font_size=16)

    add_body_text(slide, "MLOps Practices", Inches(7), Inches(1.2),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "Experiment tracking with run versioning",
        "Configuration management (YAML)",
        "Automated evaluation pipeline",
        "Docker containerization for deployment",
        "Unit testing (17 tests, all passing)",
        "Embedding caching for efficiency",
        "Modular architecture (swappable components)",
    ], Inches(7), Inches(1.7), Inches(5.5), Inches(4), font_size=16)

    # ── Slide 12: Team Contributions ─────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Team Contributions",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    members = [
        ("Dev Mulchandani", [
            "Multi-agent orchestration and pipeline coordination",
            "Query router agent design and implementation",
            "Integration testing across components",
        ]),
        ("Nikita Memane", [
            "RAG pipeline: data loading, chunking, embedding system",
            "Retriever with cross-encoder reranking",
            "Project documentation and README",
        ]),
        ("Kalhar Patel", [
            "Evaluation metrics (LLM-as-judge + statistical)",
            "Experiment tracking and dashboard visualizations",
            "Colab notebook with ablation studies",
        ]),
        ("Deep Dhaduk", [
            "Streamlit web application and UI design",
            "Docker containerization and deployment",
            "Unit tests and demo preparation",
        ]),
    ]

    y = 1.3
    for name, contribs in members:
        add_body_text(slide, name, Inches(0.5), Inches(y),
                      Inches(12), Inches(0.4), font_size=20, color=ACCENT_COLOR)
        add_bullet_text(slide, contribs, Inches(0.5), Inches(y + 0.4),
                       Inches(12), Inches(1), font_size=15)
        y += 1.4

    # ── Slide 13: Conclusion & Future Work ───────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "Conclusion & Future Work",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    add_body_text(slide, "Key Findings", Inches(0.5), Inches(1.2),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "Multi-agent routing improves answer quality by adapting to query type",
        "Cross-encoder reranking significantly improves precision",
        "LLM-as-judge provides reliable evaluation without human labels",
        "Top-k has a sweet spot: too few chunks miss context, too many add noise",
        "100% pass rate across 12 test queries with avg aggregate score of 0.85",
    ], Inches(0.5), Inches(1.7), Inches(5.5), Inches(3.5), font_size=16)

    add_body_text(slide, "Future Work", Inches(7), Inches(1.2),
                  Inches(5.5), Inches(0.4), font_size=22, color=ACCENT_COLOR)
    add_bullet_text(slide, [
        "Fine-tune embedding model on domain-specific data",
        "Add iterative retrieval for multi-hop questions",
        "Implement feedback loop: eval scores guide retrieval",
        "Scale to larger collections with ANN search",
        "Support multimodal documents (images, tables)",
        "Deploy to cloud (AWS/GCP) with auto-scaling",
    ], Inches(7), Inches(1.7), Inches(5.5), Inches(3.5), font_size=16)

    # ── Slide 14: References ─────────────────────────────────────────
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_title_text(slide, "References",
                   Inches(0.5), Inches(0.3), Inches(12), Inches(0.8), font_size=36)

    refs = [
        "1. Lewis et al. \"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.\" NeurIPS 2020.",
        "2. Gao et al. \"Retrieval-Augmented Generation for Large Language Models: A Survey.\" arXiv:2312.10997, 2024.",
        "3. Meghana et al. \"Rethinking Knowledge Retrieval for Generation.\" arXiv:2610.01936, 2026.",
        "4. Es et al. \"RAGAS: Automated Evaluation of Retrieval Augmented Generation.\" arXiv:2309.15217, 2023.",
        "5. Zheng et al. \"Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.\" NeurIPS 2023.",
        "6. Reimers & Gurevych. \"Sentence-BERT: Sentence Embeddings using Siamese Networks.\" EMNLP 2019.",
        "7. Wilson, B. \"Machine Learning Engineering in Action.\" Manning Publications, 2022.",
    ]
    add_bullet_text(slide, refs, Inches(0.5), Inches(1.3), Inches(12), Inches(5.5), font_size=16)

    add_body_text(slide, "Thank You!", Inches(0.5), Inches(6.2),
                  Inches(12), Inches(0.8), font_size=28, color=ACCENT_COLOR)

    # Save
    output_path = "./reports/RAGForge_Presentation.pptx"
    prs.save(output_path)
    print(f"Presentation saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    create_presentation()
