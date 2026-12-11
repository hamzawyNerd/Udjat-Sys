"""Unavailable X source stub."""

from udjat.sources.common import NotConfigured

name = "x"
label_ar = "منصة X"
default_selected = False


def available() -> bool:
    return False


def availability_note() -> str:
    return "مصدر X غير متاح حاليًا."


def fetch(query: str) -> list[dict[str, str]]:
    raise NotConfigured(availability_note())
