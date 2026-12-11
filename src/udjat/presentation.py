"""Formatting helpers for mixed Arabic and left-to-right display text."""

import re
from collections.abc import Sequence
from datetime import date
from html import escape

_LTR_FRAGMENT = re.compile(
    r"https?://[^\s<>]+|[A-Za-z0-9]+(?:[._:/?&=%+#_-][A-Za-z0-9]+)*%?"
)


def bidi_markup(value: object) -> str:
    text = str(value)
    parts = []
    start = 0
    for match in _LTR_FRAGMENT.finditer(text):
        parts.append(escape(text[start:match.start()]))
        fragment = match.group()
        if fragment.lower().startswith(("http://", "https://")):
            url = fragment.rstrip(".,،؛!?؟:)]}")
            parts.append(f'<span dir="ltr">{escape(url)}</span>')
            parts.append(escape(fragment[len(url):]))
        else:
            parts.append(f'<span dir="ltr">{escape(fragment)}</span>')
        start = match.end()
    parts.append(escape(text[start:]))
    return "".join(parts)


def format_display_date(value: str) -> str:
    if len(value) > 10 and value[10] in ("T", " "):
        try:
            date.fromisoformat(value[:10])
        except ValueError:
            return value
        return value[:10]
    return value


def metadata_caption(item: dict[str, str]) -> str:
    parts = (
        bidi_markup(format_display_date(item[key]) if key == "date" else item[key])
        for key in ("source", "date")
        if item.get(key)
    )
    return " · ".join(parts)


def select_diverse_examples(items: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    examples = []
    selected_indices = set()
    seen_sources = set()
    for index, item in enumerate(items):
        source = item.get("source", "")
        if source not in seen_sources:
            examples.append(item)
            selected_indices.add(index)
            seen_sources.add(source)
            if len(examples) == 5:
                return examples
    for index, item in enumerate(items):
        if index not in selected_indices:
            examples.append(item)
            if len(examples) == 5:
                break
    return examples
