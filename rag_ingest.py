"""Build or update the RAG index from the knowledge_base/ folder.

    python rag_ingest.py            # incremental (only changed files re-embedded)
    python rag_ingest.py --rebuild  # re-embed everything
"""
import argparse

from rag import RAGPipeline, load_config


def main():
    parser = argparse.ArgumentParser(description="Index the knowledge base for RAG.")
    parser.add_argument("--rebuild", action="store_true", help="Discard the index and re-embed all files.")
    args = parser.parse_args()

    cfg = load_config()
    print(f"Knowledge base : {cfg.kb_dir}")
    print(f"Index          : {cfg.index_dir}")
    print(f"Embedder       : {cfg.embedding_provider} ({cfg.embedding_model if cfg.embedding_provider == 'gemini' else 'offline'})")

    stats = RAGPipeline(cfg).ingest(rebuild=args.rebuild)
    print("\nDone:", ", ".join(f"{k}={v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
