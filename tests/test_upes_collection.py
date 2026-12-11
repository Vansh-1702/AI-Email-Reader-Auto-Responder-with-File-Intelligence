"""Collection separation, source integrity, guarded answers and public references."""
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import urlparse

from placement.agent import PlacementAssistant
from placement.runtime import make_assistant
from placement.students import StudentStore, init_demo_database
from placement_app import create_server
from rag import RAGPipeline, load_config
from rag.loaders import load_documents
from rag.notices import NoticeCatalog
from rag.provenance import collection_profile

ROOT = Path(__file__).resolve().parent.parent


class UPESCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.kb = ROOT / 'knowledge_base_upes'
        self.db = self.root / 'students.sqlite3'
        init_demo_database(self.db, ROOT / 'data/demo_students.json')
        self.rag = RAGPipeline(load_config(kb_dir=self.kb, index_dir=self.root/'index', embedding_provider='hashing', min_score=0.12, reranker='none', as_of='2026-11-17'))
        self.rag.ingest()

    def assistant(self, **kwargs):
        return PlacementAssistant(self.rag, StudentStore(self.db), **kwargs)

    def test_source_integrity_and_official_domains(self):
        profile = collection_profile(self.kb, validate=True)
        self.assertFalse(profile['is_demo'])
        self.assertEqual(len(profile['documents']), 9)
        self.assertTrue(all(urlparse(item['url']).hostname == 'www.upes.ac.in' for item in profile['documents']))

    def test_demo_rules_are_not_mixed_into_upes(self):
        docs = load_documents(self.kb)
        self.assertEqual(len(docs), 9)
        self.assertFalse(any('Atlas Systems' in d.text or 'Northstar' in d.text for d in docs))
        self.assertEqual(NoticeCatalog(self.kb).active(), [])

    def test_dataset_indexes_are_separate_and_offline_default_stays_demo(self):
        with patch.dict(os.environ, {'PLACEMENT_DATASET':'upes'}):
            official = make_assistant(offline=False)
            demo = make_assistant(offline=True)
        self.assertEqual(official.rag.cfg.kb_dir, self.kb)
        self.assertEqual(official.rag.cfg.index_dir.name, '.rag_index_upes')
        self.assertEqual(demo.rag.cfg.kb_dir, ROOT/'knowledge_base')
        self.assertNotEqual(official.rag.cfg.index_dir, demo.rag.cfg.index_dir)

    def test_changed_summary_requires_attribution_review(self):
        copied = self.root/'copy'
        shutil.copytree(self.kb,copied)
        (copied/'upes_recruitment_contact.md').write_text('Changed facts')
        with self.assertRaisesRegex(ValueError,'review its attribution'):
            collection_profile(copied,validate=True)

    def test_personal_eligibility_needs_a_verified_company_notice(self):
        result = self.assistant(offline=True).ask('Am I eligible for TCS?')
        self.assertEqual(result.execution_status,'needs_input')
        self.assertIsNone(result.eligibility)
        self.assertIn('verified company recruitment notice',result.text)
        self.assertEqual(result.llm_calls,0)

    def test_public_source_links_are_attached_to_retrieval(self):
        result = self.assistant(offline=True).ask('Which recruitment contact email does UPES publish?')
        self.assertTrue(result.sources)
        source = next(s for s in result.sources if s['source']=='upes_recruitment_contact.md')
        self.assertEqual(source['url'],'https://www.upes.ac.in/contact')
        self.assertTrue(any('campusrecruitment@upes.ac.in' in e['excerpt'] for e in result.evidence))

    def test_online_public_answers_require_search_before_finish(self):
        class FakeLLM:
            def complete(self,*args,**kwargs):
                return 'EDGE provides career preparation [1].'
        self.rag._llm=FakeLLM()
        class Planner:
            def __init__(self):
                self.actions=iter([{'tool':'finish','arguments':{}},{'tool':'search_knowledge','arguments':{'query':'EDGE preparation'}},{'tool':'finish','arguments':{}}])
            def decide(self,*args):
                return next(self.actions)
        result=self.assistant(planner=Planner()).ask('What is EDGE?')
        self.assertEqual(result.trace[0]['status'],'blocked')
        self.assertEqual(result.execution_status,'complete')
        self.assertTrue(result.knowledge_answer)
        self.assertTrue(all(s.get('url','').startswith('https://www.upes.ac.in/') for s in result.sources))

    def test_upes_app_config_has_no_mock_profile_or_company_choices(self):
        server=create_server(self.assistant(offline=True),0)
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
            conn.request('GET','/api/config');response=conn.getresponse();data=json.loads(response.read())
            self.assertEqual(response.status,200)
            self.assertEqual(data['students'],[])
            self.assertEqual(data['notices'],[])
            self.assertFalse(data['collection']['is_demo'])
            conn.close()
        finally:
            server.shutdown();server.server_close();thread.join(timeout=3)


if __name__=='__main__':
    unittest.main()
