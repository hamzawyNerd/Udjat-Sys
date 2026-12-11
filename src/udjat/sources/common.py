"""Shared source contracts and secret access."""

from typing import Any


class SourceError(RuntimeError):
    """Raised when an external or uploaded source cannot be read."""


class NotConfigured(SourceError):
    """Raised when a source is intentionally unavailable without credentials."""


def get_secret(name: str) -> str | None:
    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        return None

    try:
        value: Any = st.secrets[name]
    except (KeyError, StreamlitSecretNotFoundError):
        return None
    return str(value) if value else None


def make_item(text: str, source: str, url: str = "", date: str = "") -> dict[str, str]:
    return {"text": text, "source": source, "url": url, "date": date}
