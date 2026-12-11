"""Retrieval-Augmented Generation (RAG) package for the AI Email Assistant.

Pipeline:  load -> chunk -> embed -> store   (ingestion)
           retrieve (dense + BM25 + RRF + MMR) -> grounded generation (query time)
"""
from .config import RAGConfig, load_config
from .pipeline import RAGPipeline, RAGAnswer

__all__ = ["RAGConfig", "load_config", "RAGPipeline", "RAGAnswer"]
