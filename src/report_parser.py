from __future__ import annotations

import io
import re
from typing import Any

from PIL import Image
from PyPDF2 import PdfReader


PATTERNS = {
    "age": r"(?:age)\D{0,8}(\d{2})",
    "trestbps": r"(?:blood pressure|bp|resting blood pressure)\D{0,12}(\d{2,3})",
    "chol": r"(?:cholesterol|chol)\D{0,12}(\d{2,3})",
    "thalach": r"(?:heart rate|max heart rate|pulse)\D{0,12}(\d{2,3})",
    "oldpeak": r"(?:oldpeak|st depression)\D{0,12}(\d(?:\.\d)?)",
    "fbs": r"(?:fasting blood sugar|fbs)\D{0,12}(\d{2,3})",
}


def _extract_text_from_image(file_bytes: bytes) -> str:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("Install pytesseract to parse uploaded images.") from exc
    image = Image.open(io.BytesIO(file_bytes))
    try:
        return pytesseract.image_to_string(image)
    except Exception as exc:
        raise RuntimeError(
            "Image OCR requires the Tesseract engine to be installed and available in PATH."
        ) from exc


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_fields(text: str) -> dict[str, Any]:
    lowered = text.lower()
    fields: dict[str, Any] = {}
    for key, pattern in PATTERNS.items():
        match = re.search(pattern, lowered)
        if not match:
            continue
        value = match.group(1)
        if key == "oldpeak":
            fields[key] = float(value)
        elif key == "fbs":
            fields[key] = 1 if int(value) > 120 else 0
        else:
            fields[key] = int(float(value))
    if "age" in fields:
        fields.setdefault("sex", 1)
        fields.setdefault("cp", 1)
        fields.setdefault("restecg", 1)
        fields.setdefault("exang", 0)
        fields.setdefault("slope", 1)
        fields.setdefault("ca", 0)
        fields.setdefault("thal", 2)
    return fields


def parse_uploaded_report(uploaded_file) -> dict[str, Any]:
    file_bytes = uploaded_file.read()
    suffix = uploaded_file.name.lower()
    try:
        text = _extract_text_from_pdf(file_bytes) if suffix.endswith(".pdf") else _extract_text_from_image(file_bytes)
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Could not parse the report automatically: {exc}",
            "text": "",
            "fields": {},
        }

    fields = _extract_fields(text)
    if not fields:
        return {
            "ok": False,
            "message": "Text was extracted, but recognizable health factors were limited. Try a clearer image or report format.",
            "text": text,
            "fields": {},
        }
    return {
        "ok": True,
        "message": "Report parsed successfully. Review the recognized values before using them.",
        "text": text,
        "fields": fields,
    }
