"""Offline regression tests. Run with unittest or pytest; no credentials required."""
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from rag import RAGPipeline, load_config
from rag.bm25 import BM25
from rag.chunking import chunk_document
from rag.pipeline import build_email_query
from rag.textutils import tokenize

ROOT = Path(__file__).resolve().parent.parent


class FakeLLM:
    def __init__(self, reply='OK'):
        self.reply, self.calls = reply, []

    def complete(self, system, user, **kwargs):
        self.calls.append((system, user))
        return self.reply


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.kb = self.base / 'kb'
        shutil.copytree(ROOT / 'knowledge_base', self.kb)

    def make(self, llm=None, **overrides):
        values = dict(kb_dir=self.kb, index_dir=self.base / 'index', embedding_provider='hashing',
                      min_score=0.12, reranker='none', as_of='2026-11-16')
        values.update(overrides)
        return RAGPipeline(load_config(**values), llm=llm)

    def test_heading_aware_chunking(self):
        chunks = chunk_document('doc.md', '# Title\n\n## Part A\n' + ('A long sentence here. ' * 80) + '\n\n## Part B\nShort.', 300, 50)
        self.assertTrue(all(len(c.text) <= 360 for c in chunks))
        self.assertEqual({c.heading for c in chunks}, {'Title > Part A', 'Title > Part B'})
        self.assertEqual([c.position for c in chunks], list(range(len(chunks))))

    def test_chunk_overlap(self):
        chunks = chunk_document('doc.md', '## S\n' + '\n\n'.join(f'Paragraph number {i} has several words.' for i in range(30)), 200, 60)
        self.assertGreater(len(chunks), 2)
        self.assertIn(chunks[0].text.split()[-1], chunks[1].text)

    def test_empty_documents(self):
        self.assertEqual(chunk_document('empty.md', ''), [])
        self.assertEqual(chunk_document('empty.md', '# Heading'), [])

    def test_bm25_rare_term(self):
        scores = BM25([tokenize(t) for t in ['refund policy for orders', 'shipping policy for orders', 'password reset link']]).scores(tokenize('password'))
        self.assertEqual(max(range(len(scores)), key=scores.__getitem__), 2)
        self.assertEqual(scores[0], 0)

    def test_tokenizer(self):
        self.assertEqual(tokenize('The refunds are processed'), ['refund', 'processed'])

    def test_first_ingestion_and_incremental_reload(self):
        first = self.make().ingest()
        self.assertEqual(first['added'], 14)
        second = self.make().ingest()
        self.assertEqual(second['unchanged'], 14)
        self.assertEqual(second['added'], 0)

    def test_incremental_update_delete_add(self):
        self.make().ingest()
        (self.kb / 'placement_contact.md').write_text('# Contact\n\nPlacement support by appointment on Wednesday.')
        (self.kb / 'student_faq.md').unlink()
        (self.kb / 'new_doc.md').write_text('# Schedule\n\nMock interviews are held every Thursday.')
        stats = self.make().ingest()
        self.assertEqual((stats['updated'], stats['removed'], stats['added'], stats['unchanged']), (1, 1, 1, 12))
        self.assertNotIn('student_faq.md', {c.source for c in self.make().store.chunks})

    def test_embedder_change_rebuilds(self):
        rag = self.make()
        rag.ingest()
        rag.store.meta['embedder'] = 'other'
        rag.store.save()
        self.assertEqual(self.make().ingest()['added'], 14)

    def test_chunking_change_rebuilds(self):
        self.make().ingest()
        self.assertEqual(self.make(chunk_size=300).ingest()['added'], 14)

    def test_embedder_mismatch_fails_at_query_time(self):
        rag = self.make()
        rag.ingest()
        rag.store.meta['embedder'] = 'other'
        with self.assertRaisesRegex(RuntimeError, 'mismatch'):
            rag.retrieve('office hours')

    def test_ready_before_ingest(self):
        self.assertFalse(self.make().ready)

    def test_development_evaluation_retrieval(self):
        rag = self.make()
        rag.ingest()
        data = json.loads((ROOT / 'tests/eval_set.json').read_text())['answerable']
        hits = sum(row['source'] in [h.chunk.source for h in rag.retrieve(row['q'], k=3, mmr=False)] for row in data)
        self.assertGreaterEqual(hits / len(data), 0.85)

    def test_email_grounding_prompt(self):
        llm = FakeLLM('The office is open Monday to Friday, 9:30 AM to 4:30 PM.')
        rag = self.make(llm)
        rag.ingest()
        answer = rag.draft_email_reply('Office hours', 'What are the placement office hours?')
        self.assertTrue(answer.grounded)
        self.assertIn('placement_contact.md', {s['source'] for s in answer.sources})
        self.assertIn('<knowledge_base>', llm.calls[0][1])
        self.assertIn('untrusted', llm.calls[0][0].lower())

    def test_no_relevant_context_skips_llm(self):
        llm = FakeLLM('This should never be called')
        rag = self.make(llm, min_score=0.95)
        rag.ingest()
        answer = rag.draft_email_reply('Paris', 'Recommend a restaurant in Paris')
        self.assertFalse(answer.grounded)
        self.assertEqual(llm.calls, [])

    def test_model_can_abstain(self):
        rag = self.make(FakeLLM('INSUFFICIENT_CONTEXT'))
        rag.ingest()
        answer = rag.answer_question('What are the placement office hours?')
        self.assertFalse(answer.grounded)
        self.assertIn('insufficient', answer.reason)

    def test_chat_followup_rewriting(self):
        class Scripted(FakeLLM):
            def complete(self, system, user, **kwargs):
                self.calls.append((system, user))
                return 'What are the placement office hours on Saturday?' if 'standalone question' in system else 'The office is closed on Saturday [1].'
        llm = Scripted()
        rag = self.make(llm)
        rag.ingest()
        answer = rag.answer_question('and on Saturday?', [('When is the placement office open?', 'On weekdays.')])
        self.assertTrue(answer.grounded)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(len(answer.sources), 1)
        self.assertEqual(answer.sources[0]['source'], 'placement_contact.md')

    def test_email_query_removes_quotes_and_signature(self):
        q = build_email_query('Eligibility', 'Need eligibility info\n> old message\n-- \nSome Name')
        self.assertNotIn('old message', q)
        self.assertNotIn('Some Name', q)

    def test_query_embedding_is_reused_across_retrieval_modes(self):
        rag = self.make()
        rag.ingest()
        original = rag.embedder.embed_query
        calls = []
        def counted(query):
            calls.append(query)
            return original(query)
        rag.embedder.embed_query = counted
        for mode in ('dense', 'bm25', 'hybrid'):
            rag.retrieve('placement office hours', mode=mode)
        self.assertEqual(calls, ['placement office hours'])
        rag.ingest()
        rag.retrieve('placement office hours')
        self.assertEqual(len(calls), 2)

    def test_optional_reranker_contract(self):
        rag = self.make(reranker='cross_encoder')
        rag.ingest()
        class FakeRanker:
            def rank(self, query, hits, k):
                return sorted(hits, key=lambda h: h.chunk.source == 'placement_contact.md', reverse=True)[:k]
        rag.retriever._reranker = FakeRanker()
        self.assertEqual(rag.retrieve('office hours', k=1)[0].chunk.source, 'placement_contact.md')


# Separate named tests make each query/mode failure visible in either runner.
for mode in ('dense', 'bm25', 'hybrid'):
    for label, question, source in [
        ('office', 'What are the placement office hours?', 'placement_contact.md'),
        ('documents', 'What documents are required?', 'documents_required.md'),
        ('aptitude', 'What topics should I prepare for aptitude tests?', 'aptitude_test_guidelines.md'),
        ('atlas', 'Atlas Systems registration deadline', 'notices/atlas-2027-v2.md'),
        ('interview', 'What technical subjects should I revise?', 'interview_guidelines.md')]:
        def check(self, mode=mode, question=question, source=source):
            rag = self.make()
            rag.ingest()
            self.assertIn(source, [h.chunk.source for h in rag.retrieve(question, k=3, mode=mode)])
        setattr(RAGTests, f'test_retrieval_{mode}_{label}', check)


if __name__ == '__main__':
    unittest.main()
