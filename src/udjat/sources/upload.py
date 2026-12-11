"""User-uploaded CSV or JSON comments."""

import contextvars
import csv
import io
import json
from typing import Any

from udjat.sources.common import NotConfigured, SourceError, make_item

name = "upload"
label_ar = "ملف تعليقات"
default_selected = True
_UPLOAD: contextvars.ContextVar[tuple[bytes, str] | None] = contextvars.ContextVar(
    "udjat_upload", default=None
)
_TEXT_FIELDS = ("text", "comment", "review", "message", "content")
_CONTAINER_FIELDS = ("comments", "reviews", "tweets", "messages", "data", "items", "results")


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
        for field in _CONTAINER_FIELDS:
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
            fieldnames = reader.fieldnames or []
            if not any(
                isinstance(field, str) and field.casefold() in _TEXT_FIELDS
                for field in fieldnames
            ):
                raise SourceError("يجب أن يحتوي CSV على عمود نص مثل text أو comment.")
            texts = _extract_texts(list(reader))
        elif suffix == "json":
            texts = _extract_texts(json.loads(decoded))
        else:
            raise SourceError("صيغة الملف المدعومة هي CSV أو JSON فقط.")
    except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as exc:
        raise SourceError("تعذر قراءة ملف التعليقات؛ تحقق من ترميزه وبنيته.") from exc

    if not texts:
        raise SourceError("لم يُعثر على نصوص تعليقات في الملف.")
    needle = query.strip().casefold()
    return [
        make_item(text.strip(), f"ملف مرفوع: {filename}")
        for text in texts
        if text.strip() and (not needle or needle in text.casefold())
    ]
