"""Terminal chatbot that answers ONLY from the knowledge base, with citations.

    python rag_ingest.py     # once, and whenever the documents change
    python rag_chatbot.py
"""
from rag import RAGPipeline

MAX_TURNS_REMEMBERED = 6


def main():
    rag = RAGPipeline()
    if not rag.ready:
        raise SystemExit("No index found. Add files to knowledge_base/ and run: python rag_ingest.py")

    print(f"Knowledge-base chatbot ({len(rag.store)} chunks indexed). Type 'exit' to quit.\n")
    history: list[tuple[str, str]] = []

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if not question:
            continue

        try:
            ans = rag.answer_question(question, history)
        except Exception as exc:
            print(f"\nCould not generate a response: {exc}\n")
            continue

        print(f"\nAssistant: {ans.text}")
        if ans.sources:
            print("  Sources:", "; ".join(f"{s['source']}" + (f" > {s['section']}" if s["section"] else "") for s in ans.sources))
        print(f"  (retrieval similarity {ans.confidence:.2f}, not a probability; {'grounded' if ans.grounded else 'not grounded'})\n")

        if ans.grounded:
            history.append((question, ans.text))
            history = history[-MAX_TURNS_REMEMBERED:]


if __name__ == "__main__":
    main()
