"""Reddit search across r/Egypt and sitewide."""

from datetime import datetime, timezone

from udjat.sources.common import NotConfigured, SourceError, get_secret, make_item

name = "reddit"
label_ar = "منشورات Reddit"
default_selected = False


def available() -> bool:
    return bool(get_secret("REDDIT_CLIENT_ID") and get_secret("REDDIT_CLIENT_SECRET"))


def availability_note() -> str:
    return "يتطلب REDDIT_CLIENT_ID وREDDIT_CLIENT_SECRET في إعدادات Streamlit."


def fetch(query: str) -> list[dict[str, str]]:
    client_id = get_secret("REDDIT_CLIENT_ID")
    client_secret = get_secret("REDDIT_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise NotConfigured(availability_note())
    if not query.strip():
        raise ValueError("اكتب موضوعًا للبحث في Reddit.")

    import praw
    import prawcore

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent="udjat-arabic-opinion/0.1",
    )
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    try:
        for community in ("Egypt", "all"):
            for post in reddit.subreddit(community).search(query, sort="relevance", limit=50):
                if post.id in seen:
                    continue
                seen.add(post.id)
                text = "\n".join(part for part in (post.title, post.selftext) if part).strip()
                items.append(
                    make_item(
                        text,
                        f"Reddit — r/{post.subreddit.display_name}",
                        f"https://www.reddit.com{post.permalink}",
                        datetime.fromtimestamp(post.created_utc, timezone.utc).date().isoformat(),
                    )
                )
    except (praw.exceptions.PRAWException, prawcore.exceptions.PrawcoreException) as exc:
        raise SourceError("تعذر البحث في Reddit؛ تحقق من بيانات التطبيق وحدود الخدمة.") from exc
    return items
