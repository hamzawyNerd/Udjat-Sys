"""YouTube Data API v3 comments."""

from datetime import datetime, timedelta, timezone
import time
from typing import Any

from udjat.sources.common import (
    NotConfigured,
    SourceError,
    get_secret,
    http_error_details,
    make_item,
)

name = "youtube"
label_ar = "تعليقات يوتيوب"
default_selected = True
_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"
_HTTP_ERROR_PREFIX = (
    "تعذر جلب نتائج يوتيوب؛ تحقق من المفتاح والحصة وإعدادات واجهة YouTube Data API."
)


def available() -> bool:
    return bool(get_secret("YOUTUBE_API_KEY"))


def availability_note() -> str:
    return "يتطلب مفتاح YOUTUBE_API_KEY في إعدادات Streamlit."


def _http_detail(exc: Exception) -> str:
    status, message, _ = http_error_details(exc)
    return f"HTTP {status}: {message}"


def _get_json(requests_module: Any, url: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests_module.get(url, params=params, timeout=20)
        response.raise_for_status()
        return response.json()
    except requests_module.RequestException:
        time.sleep(2)
        response = requests_module.get(url, params=params, timeout=20)
        response.raise_for_status()
        return response.json()


def fetch(query: str) -> list[dict[str, str]]:
    api_key = get_secret("YOUTUBE_API_KEY")
    if not api_key:
        raise NotConfigured(availability_note())
    if not query.strip():
        raise ValueError("اكتب موضوعًا للبحث في يوتيوب.")

    import requests

    published_after = (datetime.now(timezone.utc) - timedelta(days=60)).replace(microsecond=0)
    try:
        search = _get_json(
            requests,
            _SEARCH_URL,
            {
                "key": api_key,
                "part": "id,snippet",
                "q": query,
                "type": "video",
                "order": "relevance",
                "regionCode": "EG",
                "relevanceLanguage": "ar",
                "publishedAfter": published_after.isoformat().replace("+00:00", "Z"),
                "maxResults": 10,
            },
        )
    except requests.HTTPError as exc:
        raise SourceError(f"{_HTTP_ERROR_PREFIX} {_http_detail(exc)}") from exc
    except ValueError as exc:
        raise SourceError("تعذر تحليل استجابة YouTube Data API.") from exc
    except requests.RequestException as exc:
        raise SourceError("تعذر الاتصال بواجهة YouTube Data API.") from exc

    items: list[dict[str, str]] = []
    for video in search.get("items", [])[:10]:
        video_id = video.get("id", {}).get("videoId")
        if not video_id:
            continue
        title = video.get("snippet", {}).get("title", "YouTube")
        try:
            comment_response = _get_json(
                requests,
                _COMMENTS_URL,
                {
                    "key": api_key,
                    "part": "snippet",
                    "videoId": video_id,
                    "order": "relevance",
                    "textFormat": "plainText",
                    "maxResults": min(40, 300 - len(items)),
                },
            )
        except requests.HTTPError as exc:
            status, message, reasons = http_error_details(exc)
            if "commentsDisabled" in reasons:
                continue
            raise SourceError(
                f"{_HTTP_ERROR_PREFIX} HTTP {status}: {message}"
            ) from exc
        except ValueError as exc:
            raise SourceError("تعذر تحليل استجابة تعليقات YouTube Data API.") from exc
        except requests.RequestException as exc:
            raise SourceError("تعذر الاتصال بواجهة YouTube Data API لجلب التعليقات.") from exc

        for entry in comment_response.get("items", [])[:40]:
            comment = entry["snippet"]["topLevelComment"]
            details = comment["snippet"]
            items.append(
                make_item(
                    details.get("textDisplay", ""),
                    f"YouTube — {title}",
                    f"https://www.youtube.com/watch?v={video_id}&lc={comment.get('id', '')}",
                    details.get("publishedAt", ""),
                )
            )
            if len(items) >= 300:
                return items
    return items
