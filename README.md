# RAGForge: Multi-Agent RAG with Autonomous Evaluation

**CMPE-297 Special Topics in Data Mining — Fall 2026**  
**San Jose State University**

**Team Members:**
- Dev Mulchandani
- Nikita Memane
- Kalhar Patel
- Deep Dhaduk

**Instructor:** Professor Vijay Eranti  
**TA:** Mann Nada

---

## Abstract

RAGForge is a multi-agent Retrieval-Augmented Generation system that combines intelligent query routing, context-aware retrieval, grounded answer generation, and autonomous quality evaluation. The system uses four specialized agents working in a pipeline: a Router Agent that classifies queries to optimize retrieval, a Retriever that combines vector similarity search with cross-encoder reranking, a Generator Agent that produces answers grounded in retrieved context, and an Evaluator Agent that scores answer quality across four dimensions using an LLM-as-a-judge approach. The system is evaluated on faithfulness, relevance, coherence, and completeness metrics without requiring human-labeled data.

## Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  Router Agent    │  ← Classifies query type (factual/analytical/creative/comparison)
│  (LLM + rules)  │  ← Adjusts retrieval parameters per category
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Retriever     │  ← Embeds query (sentence-transformers)
│  (Vector + Re-  │  ← Searches ChromaDB (cosine similarity)
│   rank)         │  ← Reranks with cross-encoder
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Generator Agent │  ← Produces grounded answer from context
│  (LLM)          │  ← Adapts style to query category
│                 │  ← Includes source attribution
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Evaluator Agent │  ← Scores: faithfulness, relevance, coherence, completeness
│ (LLM-as-judge)  │  ← Pass/fail verdict against threshold
└────────┬────────┘
         │
         ▼
   Response + Scores
```

## Live Demo

🚀 **[Try RAGForge Live](https://cmpe297-project-6tfbjfyfceitdoxnxz56xd.streamlit.app)**

## Features

- **Multi-Agent Pipeline**: Four specialized agents with distinct roles
- **Intelligent Routing**: Automatically classifies queries and optimizes retrieval
- **Hybrid Retrieval**: Dense vector search + cross-encoder reranking
- **Autonomous Evaluation**: LLM-as-a-judge scoring across 4 quality dimensions
- **Experiment Tracking**: JSON-based logging with run comparison
- **Interactive Dashboard**: Streamlit app with chat, metrics, and visualizations
- **Multiple LLM Support**: OpenAI, Anthropic, and Ollama backends
- **Document Support**: PDF, TXT, Markdown, DOCX, HTML
- **Embedding Caching**: Disk cache to avoid recomputing embeddings
- **Docker Deployment**: Containerized for easy deployment

## Technology Stack

| Component | Technology |
|-----------|-----------|
| LLM | OpenAI GPT-4o-mini / Anthropic Claude |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | ChromaDB |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Web App | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Experiment Tracking | Custom JSON tracker |
| Containerization | Docker, Docker Compose |
| Language | Python 3.11 |

## Project Structure

```
cmpe297-project/
├── app/
│   └── streamlit_app.py          # Streamlit web dashboard
├── config/
│   └── config.yaml               # Pipeline configuration
├── data/
│   └── sample/                   # Sample documents for demo
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── notebooks/
│   └── experiments.ipynb          # Colab-ready experiment notebook
├── reports/
│   └── figures/                   # Generated charts and visualizations
├── src/
│   ├── agents/
│   │   ├── evaluator.py          # LLM-as-judge evaluation agent
│   │   ├── generator.py          # Answer generation agent
│   │   ├── llm_client.py         # Unified LLM API wrapper
│   │   ├── orchestrator.py       # Multi-agent pipeline coordinator
│   │   └── router.py             # Query classification agent
│   ├── data/
│   │   ├── embeddings.py         # Embedding generation with caching
│   │   ├── loader.py             # Multi-format document loader
│   │   └── preprocessor.py       # Text chunking strategies
│   ├── evaluation/
│   │   ├── dashboard.py          # Matplotlib chart generation
│   │   ├── experiment.py         # Experiment tracking and logging
│   │   └── metrics.py            # Retrieval and generation metrics
│   └── pipeline/
│       ├── inference.py          # Inference pipeline and CLI
│       └── train.py              # Document ingestion pipeline
├── tests/
│   └── test_pipeline.py          # Unit tests
├── .env.example                  # API key template
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/NMemane1/cmpe297-project.git
cd cmpe297-project

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your OpenAI or Anthropic API key
```

### 3. Ingest Documents

```bash
# Index the sample documents
python -m src.pipeline.train

# Or specify your own documents
python -m src.pipeline.train --source ./path/to/your/docs
```

### 4. Run the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

### 5. Run with Docker

```bash
cd docker
docker-compose up --build
```

### 6. Run Tests

```bash
python -m pytest tests/ -v
```

## Evaluation Methodology

### Metrics

| Metric | Description | Method |
|--------|-------------|--------|
| Faithfulness | Are claims supported by context? | LLM-as-judge |
| Relevance | Does the answer address the question? | LLM-as-judge |
| Coherence | Is the answer well-structured? | LLM-as-judge |
| Completeness | Are all aspects covered? | LLM-as-judge |
| Retrieval Precision | Fraction of relevant retrieved chunks | Score threshold |
| Answer Coverage | Key term overlap with context | Statistical |
| Answer Density | Information density of response | Statistical |

### Experiment Tracking

Each query run is logged with:
- Timestamps and latency per pipeline stage
- Query category classification
- Evaluation scores and reasonings
- Retrieval source metadata
- Aggregate statistics per experiment run

Runs are saved as JSON files in `reports/experiments/` and can be compared in the Streamlit dashboard.

## Notebooks

The `notebooks/experiments.ipynb` notebook provides a complete walkthrough:
1. Document loading and chunk size analysis
2. Embedding visualization (t-SNE)
3. Multi-agent query processing
4. Comprehensive evaluation dashboards (radar charts, heatmaps, trends)
5. Ablation study on retrieval parameters
6. Performance summary and conclusions

## Screenshots

### Chat Interface
![Chat Interface](docs/screenshots/chat_interface.png)

### Evaluation Dashboard
![Evaluation Dashboard](docs/screenshots/evaluation_dashboard.png)

### System Architecture
![Architecture](docs/screenshots/architecture.png)

### Data Flow
![Data Flow](docs/screenshots/data_flow.png)

### Experiment History
![Experiments](docs/screenshots/experiments.png)

### Evaluation Scores
![Evaluation Scores](docs/screenshots/chat_evaluation.png)

### Ingestion Pipeline
![Ingestion Pipeline](docs/screenshots/ingestion_pipeline.png)

## Video Walkthrough

📹 **Project Presentation:** [Watch on YouTube](https://youtu.be/x5Ej2lH8JnM?is=Fen8zJLBl9qX6VcG)

🎬 **Live App Demo:** [Watch on Google Drive](https://drive.google.com/file/d/1lHKAQA50zv_iymLA9-BKym-DYck1iw9p/view?usp=sharing)

## Team Contributions

| Member | Contributions |
|--------|-------------|
| **Dev Mulchandani** | Multi-agent orchestration, query router, pipeline integration |
| **Nikita Memane** | RAG pipeline, data preprocessing, embedding system, documentation |
| **Kalhar Patel** | Evaluation metrics, experiment tracking, visualization dashboards |
| **Deep Dhaduk** | Streamlit app, Docker deployment, testing, demo preparation |

## References

1. Lewis, P., et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." NeurIPS 2020.
2. Gao, Y., et al. "Retrieval-Augmented Generation for Large Language Models: A Survey." arXiv:2312.10997, 2024.
3. Meghana, S., et al. "Rethinking Knowledge Retrieval for Generation: A Survey on RAG Architectures." arXiv:2610.01936, 2026.
4. Es, S., et al. "RAGAS: Automated Evaluation of Retrieval Augmented Generation." arXiv:2309.15217, 2023.
5. Zheng, L., et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." NeurIPS 2023.
