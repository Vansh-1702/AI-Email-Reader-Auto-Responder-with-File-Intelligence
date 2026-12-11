import os
import re
import imaplib
import email
import time

from pathlib import Path
from datetime import date
from email.header import decode_header

from dotenv import load_dotenv

# OCR, classification, retry logic and file moving live in doxprocessing.py
# so there is a single copy to maintain.
from doxprocessing import (
    BASE_DIR,
    FOLDER_MAP,
    extract_text_from_image,
    classify_document,
    save_file_to_folder,
    unique_path,
)

load_dotenv()

EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
APP_PASSWORD = os.getenv("APP_PASSWORD")

IMAP_SERVER = os.getenv("IMAP_SERVER", "imap.gmail.com")
IMAP_PORT = int(os.getenv("IMAP_PORT", "993"))

DOWNLOAD_FOLDER = BASE_DIR / "DownloadedAttachments"
MAX_EMAILS_PER_RUN = 5
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

IMAP_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def normalize_number(number):
    """'+91 98765-43210' -> '+919876543210' (WhatsApp URLs break on spaces)."""
    number = (number or "").strip()
    if not number:
        return ""
    return ("+" if number.startswith("+") else "") + re.sub(r"\D", "", number)


WHATSAPP_NUMBER = normalize_number(os.getenv("WHATSAPP_NUMBER"))

if not all([EMAIL_ADDRESS, APP_PASSWORD]):
    raise SystemExit("Configure EMAIL_ADDRESS and APP_PASSWORD in your .env file.")

DOWNLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
for folder in FOLDER_MAP.values():
    (BASE_DIR / folder).mkdir(parents=True, exist_ok=True)


def decode_filename(filename):
    if not filename:
        return None

    result = []
    for content, encoding in decode_header(filename):
        if isinstance(content, bytes):
            try:
                result.append(content.decode(encoding or "utf-8", errors="replace"))
            except LookupError:  # unknown charset label
                result.append(content.decode("utf-8", errors="replace"))
        else:
            result.append(content)

    return "".join(result)


def safe_filename(filename):
    """Strip path parts and characters Windows rejects in filenames."""
    name = Path(filename.replace("\\", "/")).name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return name or "attachment"


def imap_date(day):
    # strftime("%b") follows the OS locale; IMAP requires English month names.
    return f"{day.day:02d}-{IMAP_MONTHS[day.month - 1]}-{day.year}"


def fetch_image_attachments():
    """Download supported attachments from today's unread emails."""
    mail = None
    attachments = []

    try:
        mail = imaplib.IMAP4_SSL(IMAP_SERVER, IMAP_PORT)
        mail.login(EMAIL_ADDRESS, APP_PASSWORD)
        status, _ = mail.select("INBOX")

        if status != "OK":
            raise RuntimeError("Could not open Gmail inbox.")

        status, data = mail.search(None, f"(UNSEEN SINCE {imap_date(date.today())})")

        if status != "OK" or not data or not data[0]:
            print("No unread emails found for today.")
            return []

        message_ids = data[0].split()[-MAX_EMAILS_PER_RUN:]

        for message_id in message_ids:
            # PEEK so the message is only marked read once we've saved its files.
            status, response = mail.fetch(message_id, "(BODY.PEEK[])")
            if status != "OK":
                continue

            raw_message = next(
                (item[1] for item in response if isinstance(item, tuple)),
                None,
            )
            if not raw_message:
                continue

            message = email.message_from_bytes(raw_message)
            saved_from_message = 0

            for part in message.walk():
                if part.get_content_maintype() == "multipart":
                    continue
                if part.get_content_disposition() != "attachment":
                    continue

                filename = decode_filename(part.get_filename())
                if not filename:
                    continue

                filename = safe_filename(filename)
                if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue

                content = part.get_payload(decode=True)
                if not content:
                    continue

                destination = unique_path(DOWNLOAD_FOLDER, filename)
                destination.write_bytes(content)
                attachments.append(str(destination))
                saved_from_message += 1
                print(f"Downloaded: {destination.name}")

            if saved_from_message:
                mail.store(message_id, "+FLAGS", "\\Seen")

        return attachments

    except imaplib.IMAP4.error as exc:
        raise RuntimeError(
            "Gmail login/search failed. Check your app password and IMAP access."
        ) from exc

    finally:
        if mail is not None:
            try:
                mail.logout()
            except Exception:
                pass


def send_image(filepath, number, caption=""):
    import pywhatkit  # needs a desktop session; imported lazily

    if not number:
        print("WhatsApp number is missing; image not sent.")
        return False

    try:
        pywhatkit.sendwhats_image(
            receiver=number,
            img_path=str(Path(filepath).resolve()),
            caption=caption,
            wait_time=20,
            tab_close=True,
        )
        print(f"WhatsApp image send requested: {Path(filepath).name}")
        return True
    except Exception as exc:
        print(f"Could not send image {Path(filepath).name}: {exc}")
        return False


def send_text_report(report_lines, number):
    import pywhatkit  # needs a desktop session; imported lazily

    if not number or not report_lines:
        return False

    message = "Document Classification Summary\n\n" + "\n".join(report_lines)

    try:
        pywhatkit.sendwhatmsg_instantly(
            phone_no=number,
            message=message,
            wait_time=20,
            tab_close=True,
        )
        print("WhatsApp summary send requested.")
        return True
    except Exception as exc:
        print(f"Could not send WhatsApp summary: {exc}")
        return False


def main():
    print("Email Document Processing")
    print("Gemini: OCR | Groq: document classification\n")

    if input("Fetch today's unread image attachments? Type YES: ").strip() != "YES":
        print("Cancelled.")
        return

    files = fetch_image_attachments()
    if not files:
        print("No eligible image attachments found.")
        return

    print(f"\nFound {len(files)} image attachment(s).")
    if input("Process these documents? Type YES: ").strip() != "YES":
        print("Processing cancelled. Files remain in DownloadedAttachments.")
        return

    report = []
    classified_images = []

    for filepath in files:
        print(f"\nProcessing: {Path(filepath).name}")

        try:
            text = extract_text_from_image(filepath)
            doc_type = classify_document(text)
            final_path = save_file_to_folder(filepath, doc_type)

            # Keep sensitive OCR text out of logs and WhatsApp reports.
            report.append(f"File: {Path(final_path).name} | Type: {doc_type}")

            if doc_type != "unknown":
                classified_images.append((final_path, doc_type))

        except Exception as exc:
            print(f"Processing failed for {Path(filepath).name}: {exc}")
            report.append(f"File: {Path(filepath).name} | Processing failed")

    print("\nSummary:")
    for line in report:
        print(line)

    if not report:
        return

    if not WHATSAPP_NUMBER.startswith("+"):
        print("\nSet WHATSAPP_NUMBER (with country code, e.g. +911234567890) "
              "in .env to enable WhatsApp sharing.")
        return

    print(
        "\nWarning: Aadhaar, PAN, and driving-license images contain "
        "sensitive personal information."
    )
    confirm = input(
        "Share classified images and the summary on WhatsApp? "
        "Type YES to confirm: "
    ).strip()

    if confirm != "YES":
        print("WhatsApp sharing skipped.")
        return

    for filepath, doc_type in classified_images:
        send_image(
            filepath,
            WHATSAPP_NUMBER,
            caption=f"{Path(filepath).name} - {doc_type}",
        )
        time.sleep(3)

    send_text_report(report, WHATSAPP_NUMBER)
    print("\nWorkflow completed.")


if __name__ == "__main__":
    main()
