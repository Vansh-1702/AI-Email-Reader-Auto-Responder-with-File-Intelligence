import io
import time
import os
import re
import argparse
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageOps
from google import genai
from google.genai import types
from groq import Groq

load_dotenv()

# Anchor folders to the project directory so results don't depend on where
# the script is launched from.
BASE_DIR = Path(__file__).resolve().parent

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

GEMINI_FALLBACKS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite"
    ).split(",")
    if m.strip()
]

PROMPT = (
    "Extract the visible text from this document image as accurately as "
    "possible. Do not guess unreadable text. Return only the extracted text."
)

# Used when Gemini refuses a full transcription (finish reason RECITATION,
# common with ID cards full of boilerplate). Headings/labels are enough to
# classify, and it avoids pulling out personal details.
PROMPT_LABELS_ONLY = (
    "This is a photo of a document. List only the printed headings, field "
    "labels, logos/issuing-authority names and the document title that are "
    "visible. Do not transcribe personal details such as names, dates of "
    "birth, addresses or ID numbers. Return only that list."
)

FOLDER_MAP = {
    "aadhar": "Aadhar",
    "pan": "PAN",
    "driving license": "DrivingLicense",
}

if not GEMINI_API_KEY or not GROQ_API_KEY:
    raise SystemExit("Configure GEMINI_API_KEY and GROQ_API_KEY in .env.")

gemini_client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=120000),
)
groq_client = Groq(api_key=GROQ_API_KEY)


_available_cache = []


def available_flash_models():
    """Ask Google which Flash models this key can call right now (newest first)."""
    if _available_cache:
        return _available_cache
    try:
        names = []
        for m in gemini_client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if "flash" not in name:
                continue
            if actions and "generateContent" not in actions:
                continue
            if any(x in name for x in ("image", "tts", "live", "audio", "embed", "native", "robotics")):
                continue
            names.append(name)
        _available_cache.extend(sorted(set(names), reverse=True))
    except Exception:
        pass
    return _available_cache


RETRYABLE_CODES = {429, 500, 503, 504}
RETRYABLE_TEXT = ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE", "timed out", "Timeout")


def generate_with_retry(contents):
    """Call Gemini, retrying overloaded/timeout errors and trying other models."""
    models = []
    for m in [GEMINI_MODEL] + GEMINI_FALLBACKS + available_flash_models():
        if m not in models:
            models.append(m)
    last_error = None
    tried = 0

    for model in models:
        if tried >= 6:
            break
        tried += 1
        for delay in (0, 3, 8):
            if delay:
                time.sleep(delay)
            try:
                return gemini_client.models.generate_content(
                    model=model, contents=contents
                )
            except Exception as exc:
                last_error = exc
                code = getattr(exc, "code", None)
                text = str(exc)
                if code == 404 or "NOT_FOUND" in text:
                    break  # model retired/unknown; try the next one
                if code in RETRYABLE_CODES or any(s in text for s in RETRYABLE_TEXT):
                    continue
                raise

    raise RuntimeError(f"Gemini unavailable after trying {tried} model(s): {last_error}")


def extract_text_from_image(image_path):
    """Extract visible text from a document image."""
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as source:
        source.verify()

    with Image.open(image_path) as source:
        # Shrink large phone photos so the upload is fast and does not time out.
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1600, 1600))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)

    image_part = types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg")
    reason = "unknown"

    # Try full OCR first; fall back to labels-only if Gemini returns nothing
    # (e.g. RECITATION or a safety stop).
    for prompt in (PROMPT, PROMPT_LABELS_ONLY):
        response = generate_with_retry([image_part, prompt])

        try:
            text = (response.text or "").strip()
        except Exception:  # .text can raise when there is no valid candidate
            text = ""
        if text:
            return text

        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "finish_reason", None):
            reason = getattr(candidates[0].finish_reason, "name", str(candidates[0].finish_reason))

    raise RuntimeError(f"Gemini returned no extracted text (finish reason: {reason}).")


def classify_document(text):
    """Return one normalized document category."""
    if not text.strip():
        return "unknown"

    kwargs = {}
    if "gpt-oss" in GROQ_MODEL.lower():
        # Reasoning models burn output tokens thinking; keep that short.
        kwargs["reasoning_effort"] = "low"

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Classify the supplied OCR text as exactly one of these "
                    "categories: Aadhar, PAN, DrivingLicense, Unknown. "
                    "Use Unknown if the evidence is insufficient. "
                    "Return only the category. Do not repeat personal data."
                ),
            },
            {
                "role": "user",
                "content": f"Classify this document text:\n{text[:8000]}",
            },
        ],
        temperature=0,
        # Reasoning tokens count against this limit. 30 was far too small and
        # produced empty answers (shown as "unknown"), so leave real headroom.
        max_completion_tokens=1024,
        **kwargs,
    )

    result = (response.choices[0].message.content or "").strip().lower()

    if not result:
        # Don't silently report "unknown" when the model simply returned nothing.
        raise RuntimeError("Groq returned an empty classification.")

    if re.search(r"driving\s*licen[cs]e|drivinglicen[cs]e", result):
        return "driving license"
    if re.search(r"\baadhaar\b|\baadhar\b", result):
        return "aadhar"
    if re.search(r"\bpan\b", result):
        return "pan"

    return "unknown"


def unique_path(folder, filename):
    """Choose a destination filename without overwriting an existing file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    original = Path(filename).name
    destination = folder / original
    counter = 1

    while destination.exists():
        destination = folder / f"{Path(original).stem}_{counter}{Path(original).suffix}"
        counter += 1

    return destination


def save_file_to_folder(file_path, doc_type):
    """Move a classified image into its category folder."""
    folder = FOLDER_MAP.get(doc_type.lower())

    if not folder:
        print("Document could not be classified; file was not moved.")
        return str(file_path)

    source = Path(file_path)
    destination = unique_path(BASE_DIR / folder, source.name)

    if source.resolve() != destination.resolve():
        source.replace(destination)

    print(f"Document classified as: {doc_type}")
    print(f"Saved to: {destination}")
    return str(destination)


def process_document(image_path):
    print(f"Processing image: {Path(image_path).name}")

    extracted_text = extract_text_from_image(image_path)
    doc_type = classify_document(extracted_text)
    destination = save_file_to_folder(image_path, doc_type)

    # Do not display OCR text, which may contain sensitive identity details.
    return {
        "document_type": doc_type,
        "saved_path": destination,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract and classify an Indian identity document image."
    )
    parser.add_argument("image", help="Path to a JPG, JPEG, or PNG image")
    args = parser.parse_args()

    try:
        result = process_document(args.image)
        print("Result:", result["document_type"])
    except Exception as exc:
        print(f"Processing failed: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
