import os
import re

from dotenv import load_dotenv

load_dotenv()


def normalize_number(number):
    """'+91 98765-43210' -> '+919876543210' (WhatsApp URLs break on spaces)."""
    number = (number or "").strip()
    if not number:
        return ""
    return ("+" if number.startswith("+") else "") + re.sub(r"\D", "", number)


def main():
    import pywhatkit  # needs a desktop session with WhatsApp Web logged in

    number = normalize_number(os.getenv("WHATSAPP_NUMBER"))
    if not number.startswith("+"):
        raise SystemExit(
            "Set WHATSAPP_NUMBER in .env with the country code (e.g. +911234567890)."
        )

    message = input("Message to send: ").strip()
    if not message:
        raise SystemExit("Empty message; nothing sent.")

    if input(f"Send to {number}? Type YES: ").strip() != "YES":
        print("Cancelled.")
        return

    pywhatkit.sendwhatmsg_instantly(number, message, wait_time=20, tab_close=True)


if __name__ == "__main__":
    main()
