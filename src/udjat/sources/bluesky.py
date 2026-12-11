"""Public Bluesky AT Protocol search."""

from udjat.sources.common import SourceError, make_item

name = "bluesky"
label_ar = "منشورات Bluesky"
default_selected = False
_SEARCH_URL = "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts"


def available() -> bool:
    return True


def availability_note() -> str:
    return "قد لا يعمل من بعض السيرفرات"


def fetch(query: str) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("اكتب موضوعًا للبحث في Bluesky.")
    import requests

    try:
        response = requests.get(
            _SEARCH_URL,
            params={"q": query, "limit": 100},
            timeout=20,
        )
        response.raise_for_status()
        posts = response.json().get("posts", [])
    except (requests.RequestException, ValueError) as exc:
        raise SourceError("تعذر البحث في Bluesky.") from exc

    items: list[dict[str, str]] = []
    for post in posts:
        record = post.get("record", {})
        author = post.get("author", {})
        handle = author.get("handle", "")
        uri = str(post.get("uri", ""))
        post_id = uri.rsplit("/", 1)[-1]
        profile = handle or author.get("did", "")
        post_url = f"https://bsky.app/profile/{profile}/post/{post_id}" if profile and post_id else uri
        items.append(
            make_item(
                str(record.get("text", "")),
                f"Bluesky — {handle}" if handle else "Bluesky",
                post_url,
                str(post.get("indexedAt", "")),
            )
        )
    return items
