from __future__ import annotations
from app.utils.text import normalize_ws

def parse_bytes(filename: str, data: bytes) -> str:
    # Minimal parser: txt/md -> utf-8. PDF parsing intentionally avoided in this lightweight template.
    # You can extend later with pypdf or unstructured.
    name = filename.lower()
    if name.endswith((".txt", ".md")):
        try:
            return normalize_ws(data.decode("utf-8", errors="ignore"))
        except Exception:
            return ""
    # fallback: attempt utf-8 for anything
    return normalize_ws(data.decode("utf-8", errors="ignore"))
