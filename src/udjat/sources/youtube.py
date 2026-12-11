"""YouTube Data API v3 comments."""

from datetime import datetime, timedelta, timezone
from typing import Any

from udjat.sources.common import NotConfigured, SourceError, get_secret, make_item

name = "youtube"
label_ar = "تعليقات يوتيوب"
default_selected = True


def available() -> bool:
    return bool(get_secret("YOUTUBE_API_KEY"))


def availability_note() -> str:
    return "يتطلب مفتاح YOUTUBE_API_KEY في إعدادات Streamlit."


def fetch(query: str) -> list[dict[str, str]]:
    api_key = get_secret("YOUTUBE_API_KEY")
    if not api_key:
        raise NotConfigured(availability_note())
    if not query.strip():
        raise ValueError("اكتب موضوعًا للبحث في يوتيوب.")

    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError

    published_after = (datetime.now(timezone.utc) - timedelta(days=60)).replace(microsecond=0)
    try:
        youtube = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
        search = youtube.search().list(
            part="id,snippet",
            q=query,
            type="video",
            order="relevance",
            regionCode="EG",
            relevanceLanguage="ar",
            publishedAfter=published_after.isoformat().replace("+00:00", "Z"),
            maxResults=5,
        ).execute()
        videos = search.get("items", [])
        items: list[dict[str, str]] = []
        for video in videos[:5]:
            video_id = video.get("id", {}).get("videoId")
            if not video_id:
                continue
            title = video.get("snippet", {}).get("title", "YouTube")
            try:
                response = youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    order="relevance",
                    textFormat="plainText",
                    maxResults=min(60, 300 - len(items)),
                ).execute()
            except HttpError as exc:
                if "commentsDisabled" in str(getattr(exc, "reason", "")):
                    continue
                raise
            for entry in response.get("items", []):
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
    except HttpError as exc:
        raise SourceError(
            "تعذر جلب نتائج يوتيوب؛ تحقق من المفتاح والحصة وإعدادات واجهة YouTube Data API."
        ) from exc
