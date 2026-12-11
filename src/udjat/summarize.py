"""Arabic summaries from configured LLM providers or observed counts."""

from collections.abc import Mapping, Sequence
from typing import Any

from udjat.sources.common import get_secret, http_error_details


class SummaryProviderError(RuntimeError):
    """Raised when a configured summary provider cannot complete a request."""


def _http_provider_error(provider: str, exc: Exception) -> SummaryProviderError:
    status, message, _ = http_error_details(exc)
    prefix = f"تعذر إنشاء الملخص عبر {provider}؛ راجع إعداد المفتاح وحالة الخدمة."
    return SummaryProviderError(f"{prefix} HTTP {status}: {message}")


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


def _prompt(
    counts: Mapping[str, int],
    clusters: Sequence[Mapping[str, Any]],
    query: str,
) -> str:
    facts = {
        "query": query,
        "sentiment_counts": {key: int(value) for key, value in counts.items()},
        "clusters": [
            {"count": int(item["count"]), "top_terms": list(item.get("top_terms", []))}
            for item in clusters[:5]
        ],
    }
    return (
        "اكتب ملخصًا عربيًا قصيرًا ومحايدًا اعتمادًا على هذه الأرقام والموضوعات فقط. "
        "لا تضف معلومات أو استنتاجات غير موجودة فيها:\n"
        f"{facts}"
    )


def summarize(
    counts: Mapping[str, int],
    clusters: Sequence[Mapping[str, Any]],
    *,
    query: str = "",
) -> str:
    """Use Groq, then Gemini, when configured; otherwise summarize observed counts."""
    groq_key = get_secret("GROQ_API_KEY")
    gemini_key = get_secret("GEMINI_API_KEY")
    if not groq_key and not gemini_key:
        return _template(counts, clusters)

    import requests

    prompt = _prompt(counts, clusters, query)
    if groq_key:
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}"},
                json={
                    "model": "llama-3.3-70b-versatile",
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
        except requests.HTTPError as exc:
            raise _http_provider_error("Groq", exc) from exc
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
