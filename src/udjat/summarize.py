"""Arabic summaries from configured LLM providers or observed counts."""

from collections.abc import Mapping, Sequence
from typing import Any

from udjat.sources.common import get_secret, http_error_details

_GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
_GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_SESSION_MODEL_KEY = "_udjat_resolved_groq_model"


class SummaryProviderError(RuntimeError):
    """Raised when a configured summary provider cannot complete a request."""


def _http_provider_error(provider: str, exc: Exception) -> SummaryProviderError:
    status, message, _ = http_error_details(exc)
    prefix = f"تعذر إنشاء الملخص عبر {provider}؛ راجع إعداد المفتاح وحالة الخدمة."
    return SummaryProviderError(f"{prefix} HTTP {status}: {message}")


def _cached_groq_model() -> str | None:
    try:
        import streamlit as st
        from streamlit.errors import StreamlitAPIException
    except ImportError:
        return None
    try:
        model = st.session_state.get(_GROQ_SESSION_MODEL_KEY)
    except StreamlitAPIException:
        return None
    return str(model) if model else None


def _cache_groq_model(model: str) -> None:
    try:
        import streamlit as st
        from streamlit.errors import StreamlitAPIException
    except ImportError:
        return
    try:
        st.session_state[_GROQ_SESSION_MODEL_KEY] = model
    except StreamlitAPIException:
        return


def _looks_like_chat_model(model_id: str) -> bool:
    model_id = model_id.lower()
    if any(
        marker in model_id
        for marker in ("embed", "whisper", "transcrib", "speech", "tts", "guard", "moderation")
    ):
        return False
    return any(
        marker in model_id
        for marker in (
            "chat",
            "instruct",
            "versatile",
            "instant",
            "allam",
            "compound",
            "llama",
            "mixtral",
            "mistral",
            "gemma",
            "qwen",
            "deepseek",
            "gpt",
            "kimi",
        )
    )


def _first_groq_chat_model(requests: Any, api_key: str) -> str | None:
    try:
        response = requests.get(
            _GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        raise _http_provider_error("Groq", exc) from exc
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        raise SummaryProviderError(
            "تعذر الحصول على قائمة نماذج Groq؛ راجع إعداد المفتاح وحالة الخدمة."
        ) from exc

    models = payload.get("data", []) if isinstance(payload, dict) else []
    for model in models:
        model_id = model.get("id") if isinstance(model, dict) else None
        if isinstance(model_id, str) and _looks_like_chat_model(model_id):
            return model_id
    return None


def _groq_summary(requests: Any, api_key: str, model: str, prompt: str) -> str:
    response = requests.post(
        _GROQ_CHAT_COMPLETIONS_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": "أنت مساعد يلخص بيانات مرصودة دون اختلاق معلومات."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 180,
        },
        timeout=30,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"].strip()
    if not content:
        raise SummaryProviderError("استجابة Groq كانت فارغة.")
    return content


def _template(counts: Mapping[str, int], clusters: Sequence[Mapping[str, Any]]) -> str:
    total = sum(int(value) for value in counts.values())
    if total == 0:
        return "لا توجد تعليقات كافية لإعداد ملخص."
    order = tuple(label for label in ("negative", "positive", "neutral") if label in counts)
    labels = {"negative": "سلبي", "positive": "إيجابي", "neutral": "محايد"}
    parts = [
        f"{labels[label]}: {int(counts.get(label, 0))} ({int(counts.get(label, 0)) / total:.1%})"
        for label in order
    ]
    most_common = max(order, key=lambda label: int(counts.get(label, 0)))
    cluster_line = ""
    if clusters:
        largest = clusters[0]
        terms = "، ".join(str(term) for term in largest.get("top_terms", []))
        if terms:
            cluster_line = f" أكثر موضوع ظاهر في التجميع الأكبر: {terms}."
    return (
        f"من أصل {total} تعليقًا: {'؛ '.join(parts)}. "
        f"التصنيف الأكثر عددًا هو {labels[most_common]}.{cluster_line}"
    )


def _prompt(counts, clusters, query, headlines=None):
    total = sum(int(v) for v in counts.values())
    lines = [
        f"الموضوع: {query}",
        f"إجمالي التعليقات المحللة: {total}",
        f"سلبي: {int(counts.get('negative', 0))}",
        f"إيجابي: {int(counts.get('positive', 0))}",
        f"محايد: {int(counts.get('neutral', 0))}",
    ]
    for i, item in enumerate(clusters[:5], 1):
        terms = "، ".join(str(t) for t in item.get("top_terms", []))
        lines.append(f"المجموعة {i}: {int(item['count'])} تعليق، كلمات المجموعة: {terms}")
    if headlines:
        lines.append(f"عدد العناوين الصحفية: {len(headlines)}")
        for title in headlines[:3]:
            lines.append(f"عنوان: {title}")
    return (
        "اكتب ملخصًا عربيًا قصيرًا ومحايدًا اعتمادًا على الأرقام التالية فقط.\n"
        "قواعد صارمة: استخدم إجمالي التعليقات المحللة كما هو مكتوب ولا تحسبه بنفسك. "
        "لا تصف كلمات أي مجموعة بأنها سلبية أو إيجابية؛ هي مجرد كلمات المجموعة. "
        "اذكر التغطية الصحفية إن وجدت. لا تضف أي رقم أو معلومة غير مذكورة.\n\n"
        + "\n".join(lines)
    )


def summarize(
    counts: Mapping[str, int],
    clusters: Sequence[Mapping[str, Any]],
    *,
    query: str = "",
    headlines: Sequence[str] | None = None,
) -> str:
    """Use Groq, then Gemini, when configured; otherwise summarize observed counts."""
    groq_key = get_secret("GROQ_API_KEY")
    groq_model = get_secret("GROQ_MODEL")
    gemini_key = get_secret("GEMINI_API_KEY")
    if not groq_key and not gemini_key:
        return _template(counts, clusters)

    import requests

    prompt = _prompt(counts, clusters, query, headlines)
    if groq_key:
        if not groq_model:
            groq_model = _cached_groq_model()
            if not groq_model:
                groq_model = _first_groq_chat_model(requests, groq_key)
                if not groq_model:
                    raise SummaryProviderError("لم تُرجع Groq أي نماذج محادثة متاحة.")
                _cache_groq_model(groq_model)
        try:
            return _groq_summary(requests, groq_key, groq_model, prompt)
        except requests.HTTPError as exc:
            status, _, _ = http_error_details(exc)
            if status != "404":
                raise _http_provider_error("Groq", exc) from exc
            groq_model = _first_groq_chat_model(requests, groq_key)
            if not groq_model:
                raise _http_provider_error("Groq", exc) from exc
            _cache_groq_model(groq_model)
            try:
                return _groq_summary(requests, groq_key, groq_model, prompt)
            except requests.HTTPError as retry_exc:
                raise _http_provider_error("Groq", retry_exc) from retry_exc
            except (requests.RequestException, KeyError, IndexError, TypeError) as retry_exc:
                raise SummaryProviderError(
                    "تعذر إنشاء الملخص عبر Groq؛ راجع إعداد المفتاح وحالة الخدمة."
                ) from retry_exc
        except (requests.RequestException, KeyError, IndexError, TypeError) as exc:
            raise SummaryProviderError(
                "تعذر إنشاء الملخص عبر Groq؛ راجع إعداد المفتاح وحالة الخدمة."
            ) from exc

    try:
        response = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
            headers={"x-goog-api-key": gemini_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 180},
            },
            timeout=30,
        )
        response.raise_for_status()
        content = response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        if not content:
            raise SummaryProviderError("استجابة Gemini كانت فارغة.")
        return content
    except requests.HTTPError as exc:
        raise _http_provider_error("Gemini", exc) from exc
    except (requests.RequestException, KeyError, IndexError, TypeError) as exc:
        raise SummaryProviderError(
            "تعذر إنشاء الملخص عبر Gemini؛ راجع إعداد المفتاح وحالة الخدمة."
        ) from exc
