import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not API_KEY:
    raise SystemExit("Missing GROQ_API_KEY. Configure it in your .env file.")

client = Groq(api_key=API_KEY)

messages = [
    {
        "role": "system",
        "content": "You are a helpful, accurate, and friendly AI assistant.",
    }
]

MAX_HISTORY_MESSAGES = 20  # keep an even number so turns stay in user/assistant pairs


def reasoning_kwargs(model):
    """gpt-oss models spend output tokens on hidden reasoning; keep it short."""
    return {"reasoning_effort": "low"} if "gpt-oss" in model.lower() else {}


def get_reply(user_input):
    """Generate a response while keeping conversation context."""
    messages.append({"role": "user", "content": user_input})

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
            # Reasoning tokens count against this limit, so leave generous room.
            max_completion_tokens=4096,
            **reasoning_kwargs(MODEL),
        )

        reply = (response.choices[0].message.content or "").strip()
        if not reply:
            raise RuntimeError("The model returned an empty reply. Try again.")

        messages.append({"role": "assistant", "content": reply})

        # Keep the system prompt plus the most recent turns, dropping whole
        # user/assistant pairs so history never starts with an orphan reply.
        while len(messages) - 1 > MAX_HISTORY_MESSAGES:
            del messages[1:3]

        return reply

    except Exception:
        # Remove the unanswered user message so the next try starts clean.
        if messages and messages[-1]["role"] == "user":
            messages.pop()
        raise


def main():
    print(f"AI Chatbot using Groq ({MODEL})")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_input:
            continue

        try:
            reply = get_reply(user_input)
            print(f"\nAssistant: {reply}\n")
        except Exception as exc:
            print(f"\nCould not generate a response: {exc}\n")


if __name__ == "__main__":
    main()
