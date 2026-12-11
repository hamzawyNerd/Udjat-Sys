"""User-uploaded CSV or JSON comments."""

import contextvars
import csv
import io
import json
from typing import Any

from udjat.sources.common import NotConfigured, SourceError, make_item

name = "upload"
label_ar = "ملف تعليقات"
_UPLOAD: contextvars.ContextVar[tuple[bytes, str] | None] = contextvars.ContextVar(
    "udjat_upload", default=None
)
_TEXT_FIELDS = ("text", "comment", "review", "message", "content")


def configure_upload(content: bytes | None, filename: str = "") -> None:
    _UPLOAD.set((content, filename) if content is not None else None)


def available() -> bool:
    return _UPLOAD.get() is not None


def availability_note() -> str:
    return "ارفع ملف CSV أو JSON لتفعيل هذا المصدر."


def _extract_texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        texts: list[str] = []
        for row in value:
            texts.extend(_extract_texts(row))
        return texts
    if isinstance(value, dict):
        values_by_name = {str(key).casefold(): item for key, item in value.items()}
        for field in _TEXT_FIELDS:
            if field in values_by_name:
                return _extract_texts(values_by_name[field])
    return []


def fetch(query: str) -> list[dict[str, str]]:
    uploaded = _UPLOAD.get()
    if uploaded is None:
        raise NotConfigured(availability_note())
    content, filename = uploaded
    suffix = filename.rsplit(".", 1)[-1].casefold() if "." in filename else ""
    try:
        decoded = content.decode("utf-8-sig")
        if suffix == "csv":
            reader = csv.DictReader(io.StringIO(decoded))
            if not reader.fieldnames or not any(field.casefold() in _TEXT_FIELDS for field in reader.fieldnames):
                raise SourceError("يجب أن يحتوي CSV على عمود نص مثل text أو comment.")
            texts = _extract_texts(list(reader))
        elif suffix == "json":
            texts = _extract_texts(json.loads(decoded))
        else:
            raise SourceError("صيغة الملف المدعومة هي CSV أو JSON فقط.")
    except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as exc:
        raise SourceError("تعذر قراءة ملف التعليقات؛ تحقق من ترميزه وبنيته.") from exc

    needle = query.strip().casefold()
    return [
        make_item(text.strip(), f"ملف مرفوع: {filename}")
        for text in texts
        if text.strip() and (not needle or needle in text.casefold())
    ]
