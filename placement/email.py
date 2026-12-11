"""Draft-only bridge: reader-friendly replies plus separate reviewer evidence."""
from datetime import date, datetime
import os
import re

from rag.notices import IST
from rag.pipeline import build_email_query
from .agent import PlacementAssistant
from .runtime import make_assistant

CRITERIA = (
    ('min_cgpa', 'Minimum CGPA', r'\bcgpa\b', ''),
    ('max_active_backlogs', 'Maximum active backlogs', r'\bbacklogs?\b', ''),
    ('branches', 'Eligible branches', r'\b(?:branch|branches|discipline)\b', ''),
    ('graduation_years', 'Graduation year', r'\b(?:graduation|batch)\b', ''),
    ('min_tenth_percentage', 'Minimum Class 10 percentage', r'\b(?:class\s*(?:10|x)|10th|tenth)\b', '%'),
    ('min_twelfth_percentage', 'Minimum Class 12 percentage', r'\b(?:class\s*(?:12|xii)|12th|twelfth)\b', '%'),
    ('max_gap_months', 'Maximum academic gap', r'\b(?:gap|academic break)\b', ' months'),
)


def _human_list(values):
    values = [str(v) for v in values]
    if len(values) < 2:
        return ''.join(values)
    return ', '.join(values[:-1]) + ' and ' + values[-1]


def _notice_paragraphs(notice, query):
    selected = [item for item in CRITERIA if re.search(item[2], query, re.I)]
    deadline_requested = bool(re.search(r'\b(?:deadline|last date|closing date|registration date)\b', query, re.I))
    if not selected and not deadline_requested:
        selected = list(CRITERIA)
    lines = []
    for key, label, _, suffix in selected:
        value = notice['criteria'].get(key)
        if value is None:
            rendered = 'not specified; please confirm with the placement team'
        elif isinstance(value, list):
            rendered = _human_list(value)
        else:
            rendered = str(value) + suffix
        lines.append(f'- {label}: {rendered}')
    if deadline_requested:
        deadline = datetime.fromisoformat(notice['deadline']).astimezone(IST)
        lines.append(f"- Registration deadline: {deadline.day} {deadline:%B %Y} at {deadline:%H:%M} IST")
    effective = date.fromisoformat(notice['effective_from'])
    return [f"For the {notice['company']} {notice['role']} drive, the notice lists:",
            '\n'.join(lines),
            f"Reference: notice {notice['id']}, effective {effective.day} {effective:%B %Y}."]


def format_email_body(result, query):
    """Format known facts; never copy the application's diagnostic summary."""
    parts = ['Hello,']
    personal = 'check_eligibility' in result.required_tools or PlacementAssistant._eligibility_requested(query)
    if personal:
        if result.execution_status in {'error', 'incomplete'}:
            parts.append('Your personal eligibility check could not be completed. Please confirm your eligibility with the placement team.')
        else:
            parts.append('Your personal eligibility needs review because your academic details have not been verified. Please provide the relevant academic details through your college\'s approved process.')
    if result.knowledge_answer and not personal:
        answer = re.sub(r'\[\d+\]', '', result.knowledge_answer).strip()
        parts.append(re.sub(r'\s+([.,;:!?])', r'\1', answer))
    elif result.notice:
        parts.extend(_notice_paragraphs(result.notice, query))
    elif result.evidence:
        parts.append('The available documents contain the following guidance. Please confirm any details that are not covered:')
        parts.extend(item['excerpt'] for item in result.evidence[:2])
    elif not personal:
        if result.execution_status in {'error', 'incomplete'}:
            parts.append('I could not complete this check at the moment. Please contact the placement team for confirmation.')
        else:
            parts.append('I could not verify the requested information from the available documents. Please check with the placement team for clarification.')
    parts.append('Regards,\nPlacement Support')
    return '\n\n'.join(parts)


def draft_placement_reply(subject, body, *, assistant=None, company=None):
    offline = os.getenv('PLACEMENT_OFFLINE', 'false').lower() == 'true'
    assistant = assistant or make_assistant(offline=offline, initialize=offline)
    company = company or os.getenv('PLACEMENT_COMPANY') or None
    query = build_email_query(subject, body)
    # A student ID in incoming text never authorizes access to that profile.
    result = assistant.ask(query, company=company, student_id=None)
    note = 'Review this draft. Personal eligibility is not verified by email identity; no stored student profile was accessed.'
    if result.execution_status != 'complete':
        note += f' Agent execution status: {result.execution_status}; inspect tool activity before using the draft.'
    return format_email_body(result, query), {'mode': 'placement', 'sources': result.sources,
        'note': note, 'trace': result.trace, 'warnings': result.warnings,
        'execution_status': result.execution_status}
