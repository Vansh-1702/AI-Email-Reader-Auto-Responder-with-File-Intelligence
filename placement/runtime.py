"""Shared configuration for the CLI, local web app, and email integration."""
from pathlib import Path
import os

from rag import RAGPipeline, load_config
from .agent import PlacementAssistant
from .students import StudentStore, init_demo_database

ROOT = Path(__file__).resolve().parent.parent
DEMO_DATE = "2026-11-16"


def make_assistant(*, offline=True, as_of=None, index_dir=None, initialize=False, dataset=None):
    selected = dataset or ('demo' if offline else os.getenv('PLACEMENT_DATASET', 'demo'))
    if selected not in {'demo', 'upes'}:
        raise ValueError('PLACEMENT_DATASET must be demo or upes')
    overrides = {"as_of": as_of or (DEMO_DATE if offline else None)}
    if offline:
        overrides.update(embedding_provider="hashing", min_score=0.12, reranker="none",
                         kb_dir=ROOT / 'knowledge_base', index_dir=index_dir or ROOT / ".placement_demo_index")
    elif index_dir:
        overrides["index_dir"] = index_dir
    if selected == 'upes':
        overrides.update(kb_dir=ROOT / 'knowledge_base_upes',
                         index_dir=index_dir or ROOT / ('.upes_offline_index' if offline else '.rag_index_upes'))
    elif dataset == 'demo':
        overrides.update(kb_dir=ROOT / 'knowledge_base',
                         index_dir=index_dir or ROOT / ('.placement_demo_index' if offline else '.rag_index'))
    rag = RAGPipeline(load_config(**overrides))
    if initialize:
        rag.ingest()
    db = ROOT / ".placement_data" / "students.sqlite3"
    init_demo_database(db, ROOT / "data" / "demo_students.json")
    return PlacementAssistant(rag, StudentStore(db), offline=offline)


def add_mode_arguments(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Local deterministic demo (default)")
    mode.add_argument("--online", action="store_true", help="LLM agent using your configured API keys")
    parser.add_argument("--as-of", help="ISO date for notice selection; offline defaults to 2026-11-16")
    parser.add_argument('--dataset', choices=['demo', 'upes'], help='UPES public sources or fictional demo; online defaults to PLACEMENT_DATASET')
