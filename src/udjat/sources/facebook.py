"""Unavailable Facebook source stub."""

from udjat.sources.common import NotConfigured

name = "facebook"
label_ar = "فيسبوك"
default_selected = False


def available() -> bool:
    return False


def availability_note() -> str:
    return "مصدر فيسبوك غير متاح حاليًا."


def fetch(query: str) -> list[dict[str, str]]:
    raise NotConfigured(availability_note())
