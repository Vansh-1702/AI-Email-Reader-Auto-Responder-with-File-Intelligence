"""Ask the upgraded placement assistant from a terminal."""
import argparse
import json
from placement.runtime import add_mode_arguments, make_assistant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_arguments(parser)
    parser.add_argument("--student", help="Operator-selected mock profile, e.g. S001")
    parser.add_argument("--company", help="Exact company name or drive ID")
    parser.add_argument("--question", default="Am I eligible? What changed in the latest notice?")
    parser.add_argument("--draft-email", action="store_true")
    parser.add_argument("--json", action="store_true", help="Machine-readable results")
    args = parser.parse_args()
    assistant = make_assistant(offline=not args.online, as_of=args.as_of, initialize=not args.online, dataset=args.dataset)
    if not assistant.rag.ready:
        raise SystemExit("Build the online index first: python placement_setup.py --online")
    result = assistant.ask(args.question, student_id=args.student, company=args.company, want_email=args.draft_email)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=True))
        return
    print(result.text)
    if result.eligibility:
        for check in result.eligibility["checks"]:
            print(f"  {check['status'].upper():7} {check['label']}: {check['actual']} ({check['requirement']})")
    for item in result.evidence:
        print(f"\nSource: {item['source']} / {item['section']}\n{item['excerpt']}")
    if result.email_draft:
        print("\nEMAIL DRAFT FOR REVIEW\n" + result.email_draft)
    print("\nTOOLS:", " -> ".join(step["tool"] for step in result.trace))
    for warning in result.warnings:
        print("Note:", warning)


if __name__ == "__main__":
    main()
