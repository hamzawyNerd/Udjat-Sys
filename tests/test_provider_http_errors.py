import sys
import types
import unittest
from unittest.mock import patch

from udjat.sources import youtube
from udjat.sources.common import SourceError
from udjat.summarize import SummaryProviderError, summarize


class FakeRequestException(Exception):
    pass


class FakeHTTPError(FakeRequestException):
    def __init__(self, response):
        self.response = response


class FakeResponse:
    def __init__(self, status_code=429, message="provider quota limit", reasons=()):
        self.status_code = status_code
        self.reason = "Too Many Requests"
        self._payload = {
            "error": {
                "message": message,
                "errors": [{"reason": reason} for reason in reasons],
            }
        }

    def json(self):
        return self._payload

    def raise_for_status(self):
        raise FakeHTTPError(self)


def fake_requests_module():
    module = types.ModuleType("requests")
    module.HTTPError = FakeHTTPError
    module.RequestException = FakeRequestException
    module.get = lambda *args, **kwargs: FakeResponse(403, "YouTube quota exceeded")
    module.post = lambda *args, **kwargs: FakeResponse()
    return module


class ProviderHTTPErrorTests(unittest.TestCase):
    def test_youtube_error_includes_status_and_api_message(self):
        with (
            patch.dict(sys.modules, {"requests": fake_requests_module()}),
            patch("udjat.sources.youtube.get_secret", return_value="placeholder"),
            patch("udjat.sources.youtube.time.sleep"),
        ):
            with self.assertRaises(SourceError) as context:
                youtube.fetch("مصر")

        self.assertIn("HTTP 403", str(context.exception))
        self.assertIn("YouTube quota exceeded", str(context.exception))

    def test_youtube_comment_http_error_includes_status_and_api_message(self):
        requests = fake_requests_module()

        class SearchResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "items": [
                        {
                            "id": {"videoId": "video-id"},
                            "snippet": {"title": "Title"},
                        }
                    ]
                }

        def get(url, **kwargs):
            if url.endswith("/search"):
                return SearchResponse()
            return FakeResponse(403, "Comment access denied")

        requests.get = get
        with (
            patch.dict(sys.modules, {"requests": requests}),
            patch("udjat.sources.youtube.get_secret", return_value="placeholder"),
            patch("udjat.sources.youtube.time.sleep"),
        ):
            with self.assertRaises(SourceError) as context:
                youtube.fetch("مصر")

        self.assertIn("HTTP 403", str(context.exception))
        self.assertIn("Comment access denied", str(context.exception))

    def test_youtube_retries_once_after_two_seconds(self):
        requests = fake_requests_module()
        attempts = 0

        class SearchResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"items": []}

        def get(url, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise FakeRequestException("temporary connection failure")
            return SearchResponse()

        requests.get = get
        with (
            patch.dict(sys.modules, {"requests": requests}),
            patch("udjat.sources.youtube.get_secret", return_value="placeholder"),
            patch("udjat.sources.youtube.time.sleep") as sleep,
        ):
            self.assertEqual(youtube.fetch("مصر"), [])

        self.assertEqual(attempts, 2)
        sleep.assert_called_once_with(2)

    def test_youtube_skips_videos_with_disabled_comments(self):
        requests = fake_requests_module()

        class SearchResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "items": [
                        {
                            "id": {"videoId": "video-id"},
                            "snippet": {"title": "Title"},
                        }
                    ]
                }

        def get(url, **kwargs):
            if url.endswith("/search"):
                return SearchResponse()
            return FakeResponse(
                403,
                "Comments are disabled",
                reasons=("commentsDisabled",),
            )

        requests.get = get
        with (
            patch.dict(sys.modules, {"requests": requests}),
            patch("udjat.sources.youtube.get_secret", return_value="placeholder"),
            patch("udjat.sources.youtube.time.sleep"),
        ):
            self.assertEqual(youtube.fetch("مصر"), [])

    def test_groq_and_gemini_errors_include_status_and_provider_message(self):
        for provider in ("Groq", "Gemini"):
            secrets = {
                "GROQ_API_KEY": "placeholder" if provider == "Groq" else "",
                "GEMINI_API_KEY": "placeholder" if provider == "Gemini" else "",
            }
            with (
                patch.dict(sys.modules, {"requests": fake_requests_module()}),
                patch("udjat.summarize.get_secret", side_effect=secrets.get),
            ):
                with self.assertRaises(SummaryProviderError) as context:
                    summarize({"negative": 1, "positive": 1}, [])

            self.assertIn(provider, str(context.exception))
            self.assertIn("HTTP 429", str(context.exception))
            self.assertIn("provider quota limit", str(context.exception))


if __name__ == "__main__":
    unittest.main()
