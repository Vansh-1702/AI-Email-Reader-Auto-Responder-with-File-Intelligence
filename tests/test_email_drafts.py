"""User-facing email wording and separation of reviewer evidence."""
from pathlib import Path
import unittest

from placement.agent import AssistantResult
from placement.email import draft_placement_reply, format_email_body
from rag.notices import NoticeCatalog

ROOT = Path(__file__).resolve().parent.parent


class EmailDraftTests(unittest.TestCase):
    def setUp(self):
        catalog = NoticeCatalog(ROOT / 'knowledge_base')
        self.result = AssistantResult('', 'llm_agent', notice=catalog.describe(catalog.find('Atlas Systems', '2026-11-16')),
                                      sources=[{'source':'notices/atlas-2027-v2.md','section':'Eligibility criteria'}])

    def test_cgpa_and_backlogs_answer_only_requested_fields(self):
        text = format_email_body(self.result, 'What are the minimum CGPA and maximum active backlogs?')
        self.assertIn('Minimum CGPA: 7.0', text)
        self.assertIn('Maximum active backlogs: 1', text)
        self.assertNotIn('Eligible branches', text)
        self.assertNotIn('Registration deadline', text)

    def test_branch_list_is_human_readable(self):
        text = format_email_body(self.result, 'Which branches are eligible?')
        self.assertIn('CSE, IT and DS', text)
        self.assertNotIn("['CSE'", text)
        self.assertIn('10 November 2026', text)

    def test_source_paths_stay_with_reviewer(self):
        result = self.result
        class FakeAssistant:
            def ask(self, question, **kwargs):
                self.kwargs = kwargs
                return result
        assistant = FakeAssistant()
        text, info = draft_placement_reply('Atlas question', 'Minimum CGPA and allowed backlogs?', assistant=assistant, company='Atlas Systems')
        self.assertNotIn('notices/', text)
        self.assertEqual(info['sources'], result.sources)
        self.assertIsNone(assistant.kwargs['student_id'])
        self.assertIn('ATLAS-2027-V2', text)

    def test_missing_rule_is_not_formatted_as_none(self):
        self.result.notice['criteria'] = dict(self.result.notice['criteria'], min_cgpa=None)
        text = format_email_body(self.result, 'Minimum CGPA?')
        self.assertIn('not specified', text)
        self.assertNotIn('None', text)

    def test_deadline_uses_readable_india_time(self):
        text = format_email_body(self.result, 'What is the registration deadline?')
        self.assertIn('25 November 2026 at 17:00 IST', text)
        self.assertNotIn('T17:00', text)

    def test_general_answer_omits_internal_citation_markers(self):
        self.result.notice = None
        self.result.knowledge_answer = 'The office is closed on Sunday [1].'
        text = format_email_body(self.result, 'Office hours?')
        self.assertIn('The office is closed on Sunday.', text)
        self.assertNotIn('[1]', text)

    def test_personal_eligibility_requires_verified_details(self):
        self.result.eligibility = {'outcome':'needs_review'}
        text = format_email_body(self.result, 'Am I eligible?')
        self.assertIn('personal eligibility needs review', text)
        self.assertNotIn('Meets the listed', text)

    def test_no_evidence_does_not_invent_company_rules(self):
        result = AssistantResult('', 'llm_agent')
        text = format_email_body(result, 'What is the salary?')
        self.assertIn('could not verify', text)
        self.assertNotIn('7.0', text)

    def test_planner_error_does_not_become_an_evidence_refusal(self):
        result = AssistantResult('', 'llm_agent', execution_status='error')
        text = format_email_body(result, 'What are the requirements?')
        self.assertIn('could not complete this check', text)
        self.assertNotIn('could not verify', text)


if __name__ == '__main__':
    unittest.main()
