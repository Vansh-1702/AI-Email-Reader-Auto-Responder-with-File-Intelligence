"""Evaluate curated rule outcomes separately from LLM or answer quality."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from statistics import median

from placement.runtime import make_assistant
from placement.eligibility import check_eligibility
from rag.notices import NoticeCatalog

EXPECTED = {
    'S001': ['eligible', 'ineligible', 'eligible'],
    'S002': ['eligible', 'eligible', 'eligible'],
    'S003': ['ineligible', 'ineligible', 'ineligible'],
    'S004': ['needs_review', 'needs_review', 'needs_review'],
    'S005': ['ineligible', 'ineligible', 'ineligible'],
}
COMPANIES = ['Atlas Systems', 'Northstar Analytics', 'Cedar Labs']


def evaluate_rules():
    assistant = make_assistant(offline=True, as_of='2026-11-16', initialize=True)
    rows = []
    for student, outcomes in EXPECTED.items():
        for company, expected in zip(COMPANIES, outcomes):
            result = assistant.ask('Am I eligible?', student_id=student, company=company)
            actual = (result.eligibility or {}).get('outcome')
            rows.append({'student': student, 'company': company, 'expected': expected,
                         'actual': actual, 'passed': actual == expected, 'latency_ms': result.latency_ms})
    catalog = NoticeCatalog(assistant.rag.cfg.kb_dir)
    versions = []
    for day, expected in [('2026-11-05', 'ATLAS-2027-V1'), ('2026-11-16', 'ATLAS-2027-V2'), ('2026-12-02', 'ATLAS-2027-V3')]:
        actual = catalog.find('Atlas Systems', day).id
        versions.append({'date': day, 'expected': expected, 'actual': actual, 'passed': actual == expected})
    return {'scope': 'Synthetic deterministic rule and offline-workflow checks; not LLM-agent accuracy.',
            'as_of': '2026-11-16', 'rule_cases': len(rows),
            'rule_cases_passed': sum(r['passed'] for r in rows),
            'median_workflow_ms': median(r['latency_ms'] for r in rows),
            'version_cases': versions, 'rule_results': rows, 'llm_calls': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json-out', default='reports/placement_evaluation.json')
    args = parser.parse_args()
    report = evaluate_rules()
    path = Path(args.json_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"Rule cases: {report['rule_cases_passed']}/{report['rule_cases']} passed")
    print(f"Notice versions: {sum(r['passed'] for r in report['version_cases'])}/{len(report['version_cases'])} passed")
    print(report['scope'])
    print(f'Saved: {path}')
    if report['rule_cases_passed'] != report['rule_cases'] or not all(r['passed'] for r in report['version_cases']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
