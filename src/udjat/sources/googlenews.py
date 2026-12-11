"""Google News RSS headlines."""

from urllib.parse import urlencode

from udjat.sources.common import SourceError, make_item

name = "googlenews"
label_ar = "أخبار Google"
default_selected = True
kind = "news"
_RSS_URL = "https://news.google.com/rss/search"


def available() -> bool:
    return True


def availability_note() -> str:
    return ""


def fetch(query: str) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("اكتب موضوعًا للبحث في الأخبار.")
    from urllib.parse import urlparse

    import feedparser
    import requests

    url = f"{_RSS_URL}?{urlencode({'q': query, 'hl': 'ar', 'gl': 'EG', 'ceid': 'EG:ar'})}"
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise SourceError("تعذر جلب موجز أخبار Google.") from exc

    feed = feedparser.parse(response.content)
    if feed.bozo and not feed.entries:
        raise SourceError("تعذر تحليل موجز أخبار Google.")

    items: list[dict[str, str]] = []
    for entry in feed.entries:
        title = str(entry.get("title", "")).strip()
        headline, separator, publisher = title.rpartition(" - ")
        if not separator:
            headline, publisher = title, "Google News"
        published = str(entry.get("published", ""))
        parsed_date = entry.get("published_parsed")
        if parsed_date:
            from datetime import datetime, timezone

            published = datetime(*parsed_date[:6], tzinfo=timezone.utc).date().isoformat()
        item_url = str(entry.get("link", ""))
        source = publisher or urlparse(item_url).hostname or "Google News"
        items.append(make_item(headline.strip(), source, item_url, published))
    return items


def today_egypt() -> list[dict[str, str]]:
    return fetch("مصر when:1d")
