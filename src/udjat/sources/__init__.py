"""Public-opinion source registry."""

from udjat.sources import bluesky, facebook, googlenews, reddit, upload, x, youtube

SOURCES = [youtube, googlenews, reddit, bluesky, upload, x, facebook]

__all__ = ["SOURCES", "bluesky", "facebook", "googlenews", "reddit", "upload", "x", "youtube"]
