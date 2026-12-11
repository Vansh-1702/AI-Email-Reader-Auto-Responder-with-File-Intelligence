"""Compare retrieval modes on the bundled synthetic development questions.

python eval_rag.py --offline --json-out reports/retrieval_evaluation.json
Online: python rag_ingest.py, then python eval_rag.py
This measures document retrieval, not generated-answer correctness or confidence.
"""
import argparse
import json
import platform
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from rag import RAGPipeline, load_config
from placement.runtime import DEMO_DATE, ROOT, add_mode_arguments
from rag.vector_math import backend_name

EVAL_PATH = ROOT / 'tests' / 'eval_set.json'


def evaluate(rag, answerable, mode, k):
    hit, mrr, _, _ = measure(rag, answerable, mode, k)
    return hit, mrr


def measure(rag, answerable, mode, k):
    hits, reciprocal_ranks, durations, misses = [], [], [], []
    for item in answerable:
        start = perf_counter()
        found = rag.retrieve(item['q'], k=k, mode=mode, mmr=False)
        durations.append((perf_counter() - start) * 1000)
        sources = [h.chunk.source for h in found]
        good = item['source'] in sources
        hits.append(int(good))
        reciprocal_ranks.append(1 / (sources.index(item['source']) + 1) if good else 0)
        if not good:
            misses.append({'question': item['q'], 'expected': item['source'], 'retrieved': sources})
    return mean(hits), mean(reciprocal_ranks), median(durations), misses


def best_dense(rag, question):
    hits = rag.retrieve(question, k=1, mode='dense', mmr=False)
    return hits[0].dense if hits else 0.0


def run_evaluation(rag, data, k=3):
    modes = {}
    for mode in ('dense', 'bm25', 'hybrid'):
        hit, mrr, latency, misses = measure(rag, data['answerable'], mode, k)
        modes[mode] = {'hit_at_k': round(hit, 4), 'mrr': round(mrr, 4),
                       'median_retrieval_ms': round(latency, 3), 'misses': misses}
    good = [best_dense(rag, row['q']) for row in data['answerable']]
    bad = [best_dense(rag, q) for q in data['unanswerable']]
    return {'scope': data.get('description', 'Development questions; document retrieval only. No answer-generation evaluation.'),
            'python': platform.python_version(), 'embedder': rag.embedder.name,
            'vector_backend': backend_name(),
            'reranker': rag.cfg.reranker, 'as_of': rag.cfg.as_of, 'chunks': len(rag.store),
            'answerable_questions': len(good), 'unanswerable_questions': len(bad), 'k': k,
            'llm_calls': 0, 'modes': modes,
            'threshold_diagnostic': {'threshold': rag.cfg.min_score,
                'answerable_min_score': round(min(good), 4),
                'unanswerable_max_score': round(max(bad), 4),
                'answerable_retained': sum(s >= rag.cfg.min_score for s in good),
                'unanswerable_rejected': sum(s < rag.cfg.min_score for s in bad),
                'note': 'Similarity is not confidence. Overlapping score ranges cannot be separated by one threshold.'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_arguments(parser)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--eval-set')
    parser.add_argument('--json-out')
    args = parser.parse_args()
    if args.k < 1:
        parser.error('--k must be positive')
    overrides = {}
    if args.offline:
        overrides.update(embedding_provider='hashing', index_dir=ROOT / '.placement_demo_index',
                         min_score=0.12, as_of=args.as_of or DEMO_DATE, reranker='none')
    elif args.as_of:
        overrides['as_of'] = args.as_of
    dataset = args.dataset or ('demo' if args.offline else os.getenv('PLACEMENT_DATASET', 'demo'))
    if dataset == 'upes':
        overrides.update(kb_dir=ROOT / 'knowledge_base_upes',
                         index_dir=ROOT / ('.upes_offline_index' if args.offline else '.rag_index_upes'))
    rag = RAGPipeline(load_config(**overrides))
    if args.offline:
        rag.ingest()
    if not rag.ready:
        raise SystemExit('No index found. Run python rag_ingest.py first, or use --offline.')
    eval_path = Path(args.eval_set) if args.eval_set else (ROOT / 'tests/eval_set_upes.json' if dataset == 'upes' else EVAL_PATH)
    data = json.loads(eval_path.read_text(encoding='utf-8'))
    report = run_evaluation(rag, data, args.k)
    print(f"{report['answerable_questions']} answerable / {report['unanswerable_questions']} unanswerable; {report['embedder']}; k={args.k}")
    print(f"{'mode':<10} {'Hit@k':>9} {'MRR':>9} {'median ms':>12}")
    for mode, row in report['modes'].items():
        print(f"{mode:<10} {row['hit_at_k']:>9.2%} {row['mrr']:>9.3f} {row['median_retrieval_ms']:>12.3f}")
    d = report['threshold_diagnostic']
    print(f"Threshold {d['threshold']}: kept {d['answerable_retained']}/{report['answerable_questions']} answerable; rejected {d['unanswerable_rejected']}/{report['unanswerable_questions']} unanswerable.")
    print(d['note'])
    print(report['scope'])
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f'Saved: {p}')


if __name__ == '__main__':
    main()
