import io
from PIL import Image, ImageOps
from google.genai import types
import doxprocessing as d

p = r"C:\Users\HP\Downloads\WhatsApp Image 2026-10-27 at 1.05.02 PM.jpeg"

im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
im.thumbnail((1600, 1600))
b = io.BytesIO()
im.save(b, "JPEG", quality=85)

r = d.generate_with_retry([
    types.Part.from_bytes(data=b.getvalue(), mime_type="image/jpeg"),
    d.PROMPT,
])
print("size:", im.size)
print("feedback:", r.prompt_feedback)
print("finish:", [c.finish_reason for c in (r.candidates or [])])
print("text:", repr(r.text))
