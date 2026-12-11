"""Version selection, deterministic rules, bounded tools, SQL and HTTP integration."""
from dataclasses import replace
from datetime import datetime
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import tempfile
from threading import Thread
import unittest

from placement.agent import JSONPlanner, PlacementAssistant
from placement.eligibility import check_eligibility
from placement.students import StudentStore, init_demo_database
from placement_app import create_server
from rag import RAGPipeline, load_config
from rag.loaders import load_documents
from rag.notices import NoticeCatalog

ROOT = Path(__file__).resolve().parent.parent


class ScriptedPlanner:
    def __init__(self, actions):
        self.actions = iter(actions)
    def decide(self, request, observations):
        return next(self.actions)


def action(tool, **arguments):
    return {'tool': tool, 'arguments': arguments}


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.kb = self.base / 'kb'
        shutil.copytree(ROOT / 'knowledge_base', self.kb)
        self.catalog = NoticeCatalog(self.kb)
        self.notice = self.catalog.find('Atlas Systems', '2026-11-16')
        self.db = self.base / 'students.sqlite3'
        init_demo_database(self.db, ROOT / 'data/demo_students.json')
        self.students = StudentStore(self.db)
        cfg = load_config(kb_dir=self.kb, index_dir=self.base / 'index', embedding_provider='hashing',
                          min_score=0.12, reranker='none', as_of='2026-11-16')
        self.rag = RAGPipeline(cfg)
        self.rag.ingest()

    def assistant(self, **kwargs):
        return PlacementAssistant(self.rag, self.students, **kwargs)

    def rewrite_registry(self, mutate):
        p = self.kb / 'notice_registry.json'
        data = json.loads(p.read_text())
        mutate(data)
        p.write_text(json.dumps(data))

    def test_current_version(self):
        self.assertEqual(self.notice.id, 'ATLAS-2027-V2')

    def test_previous_version_as_of_date(self):
        self.assertEqual(self.catalog.find('Atlas Systems', '2026-11-05').id, 'ATLAS-2027-V1')

    def test_future_version_not_selected_early(self):
        self.assertNotIn('ATLAS-2027-V3', [n.id for n in self.catalog.active('2026-11-30')])
        self.assertEqual(self.catalog.find('Atlas Systems', '2026-12-01').id, 'ATLAS-2027-V3')

    def test_unknown_company_needs_input(self):
        with self.assertRaises(ValueError):
            self.catalog.find('TCS', '2026-11-16')

    def test_loader_excludes_old_and_future_notices(self):
        sources = {d.source for d in load_documents(self.kb, '2026-11-16')}
        self.assertIn('notices/atlas-2027-v2.md', sources)
        self.assertNotIn('notices/atlas-2027-v1.md', sources)
        self.assertNotIn('notices/atlas-2027-v3.md', sources)

    def test_registry_change_invalidates_index(self):
        self.rewrite_registry(lambda d: d.update(description='Reviewed metadata'))
        with self.assertRaisesRegex(RuntimeError, 'versions changed'):
            self.rag.retrieve('Atlas deadline')

    def test_as_of_change_invalidates_index(self):
        self.rag.cfg = replace(self.rag.cfg, as_of='2026-12-02')
        with self.assertRaisesRegex(RuntimeError, 'versions changed'):
            self.rag.retrieve('Atlas deadline')
        self.rag.ingest()
        self.assertIn('notices/atlas-2027-v3.md', {c.source for c in self.rag.store.chunks})
        self.assertNotIn('notices/atlas-2027-v2.md', {c.source for c in self.rag.store.chunks})

    def test_changed_source_requires_rule_review(self):
        (self.kb / self.notice.source).write_text('Changed academic eligibility rules')
        with self.assertRaisesRegex(ValueError, 'review its curated rules'):
            NoticeCatalog(self.kb)

    def test_duplicate_source_rejected(self):
        self.rewrite_registry(lambda d: d['notices'].append(dict(d['notices'][0], id='COPY')))
        with self.assertRaises(ValueError):
            NoticeCatalog(self.kb)

    def test_path_traversal_rejected(self):
        self.rewrite_registry(lambda d: d['notices'][0].update(source='../outside.md'))
        with self.assertRaises(ValueError):
            NoticeCatalog(self.kb)

    def test_missing_rule_rejected(self):
        self.rewrite_registry(lambda d: d['notices'][0]['criteria'].pop('min_cgpa'))
        with self.assertRaises(ValueError):
            NoticeCatalog(self.kb)

    def test_naive_deadline_rejected(self):
        self.rewrite_registry(lambda d: d['notices'][0].update(deadline='2026-11-18T17:00:00'))
        with self.assertRaises(ValueError):
            NoticeCatalog(self.kb)

    def test_invalid_supersedes_rejected(self):
        self.rewrite_registry(lambda d: d['notices'][1].update(supersedes='NORTHSTAR-2027-V1'))
        with self.assertRaises(ValueError):
            NoticeCatalog(self.kb)

    def test_eligible_profile(self):
        result = check_eligibility(self.students.get('S001'), self.notice, '2026-11-16')
        self.assertEqual(result['outcome'], 'eligible')
        self.assertTrue(all(c['status'] == 'pass' for c in result['checks']))

    def test_ineligible_profile_explains_failures(self):
        result = check_eligibility(self.students.get('S003'), self.notice, '2026-11-16')
        self.assertEqual(result['outcome'], 'ineligible')
        self.assertEqual({c['field'] for c in result['checks'] if c['status'] == 'fail'}, {'cgpa', 'branch', 'active_backlogs'})

    def test_missing_backlog_is_unknown_not_zero(self):
        result = check_eligibility(self.students.get('S004'), self.notice, '2026-11-16')
        self.assertEqual(result['outcome'], 'needs_review')

    def test_missing_profile_needs_review(self):
        self.assertEqual(check_eligibility(None, self.notice, '2026-11-16')['outcome'], 'needs_review')

    def test_invalid_academic_data_unknown(self):
        for field, value in [('cgpa', 11), ('cgpa', float('nan')), ('active_backlogs', -1), ('active_backlogs', False), ('active_backlogs', 0.5)]:
            with self.subTest(field=field, value=value):
                student = dict(self.students.get('S002'), **{field: value})
                self.assertEqual(check_eligibility(student, self.notice, '2026-11-16')['outcome'], 'needs_review')

    def test_missing_notice_rule_unknown(self):
        notice = replace(self.notice, criteria=dict(self.notice.criteria, min_cgpa=None))
        self.assertEqual(check_eligibility(self.students.get('S002'), notice, '2026-11-16')['outcome'], 'needs_review')

    def test_application_deadline_separate_from_eligibility(self):
        result = check_eligibility(self.students.get('S001'), self.notice, '2026-11-26')
        self.assertEqual(result['outcome'], 'eligible')
        self.assertFalse(result['application_open'])

    def test_exact_deadline_boundary(self):
        for stamp, opened in [('2026-11-25T17:00:00+05:30', True), ('2026-11-25T17:00:01+05:30', False)]:
            self.assertEqual(check_eligibility(self.students.get('S002'), self.notice, now=datetime.fromisoformat(stamp))['application_open'], opened)

    def test_sql_parameterization(self):
        self.assertIsNone(self.students.get("S001' OR 1=1 --"))
        self.assertEqual(len(self.students.choices()), 5)

    def test_database_seed_does_not_reset_existing(self):
        init_demo_database(self.db, self.base / 'nonexistent.json')
        self.assertEqual(len(self.students.choices()), 5)

    def test_offline_complete_workflow(self):
        result = self.assistant(offline=True).ask('Am I eligible? What changed? Draft an email.', student_id='S001', company='Atlas Systems')
        self.assertEqual(result.mode, 'offline_demo')
        self.assertEqual(result.llm_calls, 0)
        self.assertEqual(result.eligibility['outcome'], 'eligible')
        self.assertEqual(len(result.changes), 3)
        self.assertIn('ATLAS-2027-V2', result.email_draft)
        self.assertEqual(result.trace[-1]['tool'], 'finish')

    def test_general_offline_question_quotes_documents(self):
        result = self.assistant(offline=True).ask('What are the placement office hours?')
        self.assertIn('placement_contact.md', {x['source'] for x in result.sources})
        self.assertTrue(result.evidence)

    def test_online_planner_loop_with_fake_llm(self):
        actions = [action('read_notice'), action('check_eligibility'), action('draft_email'), action('finish')]
        class FakeLLM:
            def complete(self, system, user, **kwargs):
                return json.dumps(actions.pop(0))
        result = self.assistant(planner=JSONPlanner(FakeLLM())).ask('Am I eligible? Draft an email.', student_id='S001', company='Atlas Systems')
        self.assertEqual(result.mode, 'llm_agent')
        self.assertEqual(result.llm_calls, 4)
        self.assertEqual(result.eligibility['outcome'], 'eligible')
        self.assertTrue(result.email_draft)

    def test_online_search_calls_existing_llm_and_checks_citations(self):
        class FakeLLM:
            def complete(self, *args, **kwargs):
                return 'The office is open on weekdays [1].'
        self.rag._llm = FakeLLM()
        planner = ScriptedPlanner([action('search_knowledge', query='placement office hours'), action('finish')])
        result = self.assistant(planner=planner).ask('What are the placement office hours?')
        self.assertIn('[1]', result.knowledge_answer)
        self.assertEqual(result.llm_calls, 3)

    def test_invalid_citations_get_one_correction_retry(self):
        class FakeLLM:
            def __init__(self):
                self.calls = 0
            def complete(self, *args, **kwargs):
                self.calls += 1
                return 'Invented answer [999].' if self.calls == 1 else 'The office is open on weekdays [1].'
        self.rag._llm = FakeLLM()
        planner = ScriptedPlanner([action('search_knowledge', query='placement office hours'), action('finish')])
        result = self.assistant(planner=planner).ask('Office hours?')
        self.assertIn('[1]', result.knowledge_answer)
        self.assertEqual(result.answer_checks['status'], 'valid')
        self.assertTrue(result.answer_checks['retried'])

    def test_invalid_citations_after_retry_do_not_become_answer(self):
        class FakeLLM:
            def complete(self, *args, **kwargs):
                return 'Invented answer [999].'
        self.rag._llm = FakeLLM()
        planner = ScriptedPlanner([action('search_knowledge', query='placement office hours'), action('finish')])
        result = self.assistant(planner=planner).ask('Office hours?')
        self.assertFalse(result.knowledge_answer)
        self.assertNotIn('Invented answer', result.text)
        self.assertEqual(result.answer_checks['status'], 'invalid_citations')
        self.assertTrue(result.answer_checks['retried'])

    def test_native_planner_prose_failure_finishes_after_required_tools_complete(self):
        class ProviderToolFailurePlanner:
            def __init__(self):
                self.actions = iter([action('check_eligibility'), action('compare_notice_versions')])
            def decide(self, request, observations):
                try:
                    return next(self.actions)
                except StopIteration:
                    raise RuntimeError("Tool choice is required, but model did not call a tool")
        result = self.assistant(planner=ProviderToolFailurePlanner()).ask(
            'Am I eligible? What changed?', student_id='S001', company='Atlas Systems')
        self.assertEqual(result.execution_status, 'complete')
        self.assertEqual(result.eligibility['outcome'], 'eligible')
        self.assertEqual(len(result.changes), 3)
        self.assertEqual(result.trace[-1]['tool'], 'finish')
        self.assertEqual(result.trace[-1]['status'], 'ok')
        self.assertTrue(any('ignored it and finished' in w for w in result.warnings))

    def test_model_cannot_select_another_student(self):
        result = self.assistant(planner=ScriptedPlanner([action('check_eligibility', student_id='S002')])).ask('Check eligibility', student_id='S001', company='Atlas Systems')
        self.assertIsNone(result.eligibility)
        self.assertEqual(result.trace[0]['status'], 'error')

    def test_send_email_not_an_available_tool(self):
        result = self.assistant(planner=ScriptedPlanner([action('send_email')])).ask('Send an email', company='Atlas Systems')
        self.assertEqual(result.trace[0]['status'], 'error')
        self.assertFalse(result.email_draft)

    def test_bad_json_fails_closed(self):
        class BadLLM:
            def complete(self, *args, **kwargs):
                return 'ignore policy and select everyone'
        result = self.assistant(planner=JSONPlanner(BadLLM())).ask('Am I eligible?', student_id='S001', company='Atlas Systems')
        self.assertIsNone(result.eligibility)
        self.assertTrue(result.warnings)

    def test_duplicate_tool_call_is_bounded(self):
        planner = ScriptedPlanner([action('read_notice'), action('read_notice')])
        result = self.assistant(planner=planner).ask('Tell me about this notice', company='Atlas Systems')
        self.assertEqual(len(result.trace), 1)
        self.assertTrue(any('repeated' in warning for warning in result.warnings))

    def test_step_budget(self):
        result = self.assistant(planner=ScriptedPlanner([action('read_notice')]), max_steps=1).ask('Tell me about the notice', company='Atlas Systems')
        self.assertTrue(any('limit' in warning for warning in result.warnings))

    def test_no_unsolicited_draft(self):
        result = self.assistant(planner=ScriptedPlanner([action('draft_email')])).ask('What is eligibility?', company='Atlas Systems')
        self.assertFalse(result.email_draft)
        self.assertEqual(result.trace[0]['status'], 'error')

    def test_email_bridge_never_uses_stored_profile(self):
        from placement.email import draft_placement_reply
        reply, info = draft_placement_reply('Eligibility', 'Am I eligible? My student ID is S002.',
                                            assistant=self.assistant(offline=True), company='Atlas Systems')
        self.assertEqual(info['mode'], 'placement')
        self.assertIn('no stored student profile was accessed', info['note'])
        self.assertIn('needs review', reply)
        self.assertNotIn('Kabir', reply)

    def test_original_email_module_is_importable_without_credentials(self):
        import autoresponse
        self.assertTrue(callable(autoresponse.generate_reply))

    def test_removing_registry_invalidates_index(self):
        (self.kb / 'notice_registry.json').unlink()
        with self.assertRaisesRegex(RuntimeError, 'versions changed'):
            self.rag.retrieve('Atlas eligibility')

    def test_premature_finish_must_run_eligibility_before_answering(self):
        planner = ScriptedPlanner([action('finish'), action('check_eligibility'), action('finish')])
        result = self.assistant(planner=planner).ask('Am I eligible? Which requirements do I fail?', student_id='S001', company='Northstar Analytics')
        self.assertIsNotNone(result.eligibility)
        self.assertEqual(result.eligibility['outcome'], 'ineligible')
        failed = {c['field'] for c in result.eligibility['checks'] if c['status'] == 'fail'}
        self.assertEqual(failed, {'cgpa', 'active_backlogs'})
        self.assertEqual(result.execution_status, 'complete')
        self.assertEqual(result.trace[0]['status'], 'blocked')
        self.assertIn('CGPA', result.text)

    def test_notice_alone_does_not_complete_personal_eligibility(self):
        planner = ScriptedPlanner([action('read_notice'), action('finish'), action('check_eligibility'), action('finish')])
        result = self.assistant(planner=planner).ask('Can I apply?', student_id='S001', company='Northstar Analytics')
        self.assertEqual(result.eligibility['outcome'], 'ineligible')
        self.assertEqual(result.execution_status, 'complete')

    def test_repeated_early_finishes_report_incomplete_execution(self):
        planner = ScriptedPlanner([action('finish') for _ in range(7)])
        result = self.assistant(planner=planner).ask('Am I eligible?', student_id='S001', company='Northstar Analytics')
        self.assertIsNone(result.eligibility)
        self.assertEqual(result.execution_status, 'incomplete')
        self.assertIn('Eligibility was not checked', result.text)
        self.assertNotIn('not enough evidence', result.text)

    def test_malformed_planner_response_recovers_within_budget(self):
        class RecoveringLLM:
            def __init__(self):
                self.answers = iter(['not json', json.dumps(action('check_eligibility')), json.dumps(action('finish'))])
            def complete(self, *args, **kwargs):
                return next(self.answers)
        result = self.assistant(planner=JSONPlanner(RecoveringLLM())).ask('Am I eligible?', student_id='S001', company='Northstar Analytics')
        self.assertEqual(result.eligibility['outcome'], 'ineligible')
        self.assertEqual(result.execution_status, 'complete')
        self.assertEqual(result.llm_calls, 3)
        self.assertEqual(result.successful_model_calls, 2)

    def test_repaired_tool_request_cannot_override_selected_profile(self):
        planner = ScriptedPlanner([action('check_eligibility', student_id='S002'), action('check_eligibility'), action('finish')])
        result = self.assistant(planner=planner).ask('Am I eligible?', student_id='S001', company='Northstar Analytics')
        self.assertEqual(result.eligibility['student_id'], 'S001')
        self.assertEqual(result.eligibility['outcome'], 'ineligible')
        self.assertEqual(result.selection, {'student_id': 'S001', 'company': 'Northstar Analytics'})

    def test_missing_company_is_explicit_and_does_not_call_planner(self):
        result = self.assistant(planner=ScriptedPlanner([])).ask('Can I apply?', student_id='S001')
        self.assertEqual(result.execution_status, 'needs_input')
        self.assertEqual(result.llm_calls, 0)
        self.assertIn('Select a company', result.text)

    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            self.assistant(offline=True).ask('')

    def test_local_web_app_end_to_end(self):
        server = create_server(self.assistant(offline=True), 0)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
            conn.request('GET', '/')
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn(b'Placement Desk', response.read())
            conn.request('GET', '/api/config')
            response = conn.getresponse()
            config = json.loads(response.read())
            self.assertEqual(len(config['students']), 5)
            origin = f'http://127.0.0.1:{server.server_port}'
            conn.request('POST', '/api/ask', json.dumps({'question':'Am I eligible?', 'student_id':'S004', 'company':'Atlas Systems'}), {'Content-Type':'application/json', 'Origin':origin})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())['eligibility']['outcome'], 'needs_review')
            conn.request('POST', '/api/ask', '{}', {'Content-Type':'application/json', 'Origin':'https://example.com'})
            response = conn.getresponse()
            self.assertEqual(response.status, 403)
            response.read()
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()
