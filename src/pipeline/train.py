"""
Training pipeline: ingests documents, chunks them, generates embeddings,
and indexes everything into the vector store.
"""
from __future__ import annotations


import sys
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.loader import DocumentLoader
from src.data.preprocessor import get_chunker
from src.data.embeddings import EmbeddingModel
from src.retrieval.vector_store import VectorStore


def run_ingestion_pipeline(config_path: str = "./config/config.yaml",
                           source_dir: str = None) -> dict:
    """
    Full ingestion pipeline:
    1. Load documents from source directory
    2. Chunk documents using configured strategy
    3. Generate embeddings for all chunks
    4. Index chunks in vector store
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    source = source_dir or "./data/sample"
    print(f"\n{'='*60}")
    print(f"  INGESTION PIPELINE")
    print(f"{'='*60}\n")

    # Step 1: Load documents
    print("Step 1: Loading documents...")
    loader = DocumentLoader(source_dir=source)
    documents = loader.load_all()

    if not documents:
        print("No documents found. Add files to the data/sample directory.")
        return {"status": "no_documents"}

    # Step 2: Chunk documents
    print(f"\nStep 2: Chunking ({config['chunking']['strategy']} strategy)...")
    chunker = get_chunker(
        strategy=config["chunking"]["strategy"],
        chunk_size=config["chunking"]["chunk_size"],
        chunk_overlap=config["chunking"]["chunk_overlap"],
    )

    all_chunks = []
    for doc in documents:
        chunks = chunker.chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc.metadata['filename']}: {len(chunks)} chunks")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Step 3: Generate embeddings
    print(f"\nStep 3: Generating embeddings ({config['embeddings']['model']})...")
    embed_model = EmbeddingModel(
        model_name=config["embeddings"]["model"],
        batch_size=config["embeddings"]["batch_size"],
    )
    texts = [c.text for c in all_chunks]
    embeddings = embed_model.embed_texts(texts)
    print(f"  Embedding dimension: {embeddings.shape[1]}")

    # Step 4: Index in vector store
    print(f"\nStep 4: Indexing in vector store...")
    store = VectorStore(
        collection_name=config["vector_store"]["collection_name"],
        persist_dir=config["vector_store"]["persist_directory"],
    )
    store.add_chunks(all_chunks, embeddings)

    stats = {
        "documents_loaded": len(documents),
        "total_chunks": len(all_chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "vector_store_size": store.count,
    }

    print(f"\n{'='*60}")
    print(f"  INGESTION COMPLETE")
    print(f"  Documents: {stats['documents_loaded']}")
    print(f"  Chunks indexed: {stats['vector_store_size']}")
    print(f"{'='*60}\n")

    return stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the ingestion pipeline")
    parser.add_argument("--config", default="./config/config.yaml")
    parser.add_argument("--source", default=None, help="Override source directory")
    args = parser.parse_args()

    run_ingestion_pipeline(args.config, args.source)
