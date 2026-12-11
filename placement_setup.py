"""Prepare a separate offline demo index or the configured online index."""
import argparse
from placement.runtime import add_mode_arguments, make_assistant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_arguments(parser)
    args = parser.parse_args()
    assistant = make_assistant(offline=not args.online, as_of=args.as_of, initialize=True, dataset=args.dataset)
    print(f"Ready: {len(assistant.rag.store)} chunks indexed.")
    print("Mode:", "LLM agent" if args.online else "offline demo (no API keys required)")
    print('Collection:', assistant.collection_profile['name'])
    print("Next: python placement_app.py" + (" --online" if args.online else " --offline")
          + (' --dataset ' + args.dataset if args.dataset else ''))


if __name__ == "__main__":
    main()
