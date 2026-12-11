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


def http_error_details(exc: Exception) -> tuple[str, str, set[str]]:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or "unknown"
    try:
        payload: Any = response.json() if response is not None else {}
    except (AttributeError, ValueError):
        payload = {}

    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    message = error.get("message", "") if isinstance(error, dict) else ""
    reasons: set[str] = set()
    if isinstance(error, dict):
        error_items = error.get("errors", [])
        if isinstance(error_items, list):
            reasons = {
                str(item["reason"])
                for item in error_items
                if isinstance(item, dict) and item.get("reason")
            }
    if not message and response is not None:
        message = getattr(response, "reason", "")
    return str(status), str(message or "No API error message was provided."), reasons
