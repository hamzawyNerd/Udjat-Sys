import sys
import types
import unittest
from collections import Counter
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


class FakeJSONResponse:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


def fake_requests_module():
    module = types.ModuleType("requests")
    module.HTTPError = FakeHTTPError
    module.RequestException = FakeRequestException
    module.get = lambda *args, **kwargs: FakeResponse(403, "YouTube quota exceeded")
    module.post = lambda *args, **kwargs: FakeResponse()
    return module


def fake_streamlit_session():
    streamlit = types.ModuleType("streamlit")
    streamlit.__path__ = []
    streamlit.session_state = {}
    errors = types.ModuleType("streamlit.errors")
    errors.StreamlitAPIException = type("StreamlitAPIException", (Exception,), {})
    return streamlit, errors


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

    def test_youtube_spreads_comments_across_ten_videos_with_a_300_cap(self):
        requests = fake_requests_module()
        comment_limits = []
        search_limits = []

        def get(url, **kwargs):
            params = kwargs["params"]
            if url.endswith("/search"):
                search_limits.append(params["maxResults"])
                return FakeJSONResponse(
                    {
                        "items": [
                            {
                                "id": {"videoId": f"video-{index}"},
                                "snippet": {"title": f"Video {index}"},
                            }
                            for index in range(10)
                        ]
                    }
                )

            comment_limits.append(params["maxResults"])
            video_id = params["videoId"]
            return FakeJSONResponse(
                {
                    "items": [
                        {
                            "snippet": {
                                "topLevelComment": {
                                    "id": f"{video_id}-{index}",
                                    "snippet": {
                                        "textDisplay": f"comment {index}",
                                        "publishedAt": "2026-11-15T23:32:38Z",
                                    },
                                }
                            }
                        }
                        for index in range(40)
                    ]
                }
            )

        requests.get = get
        with (
            patch.dict(sys.modules, {"requests": requests}),
            patch("udjat.sources.youtube.get_secret", return_value="placeholder"),
            patch("udjat.sources.youtube.time.sleep"),
        ):
            items = youtube.fetch("مصر")

        sources = Counter(item["source"] for item in items)
        self.assertEqual(len(items), 300)
        self.assertEqual(search_limits, [10])
        self.assertEqual(comment_limits, [40] * 7 + [20])
        self.assertEqual(sources["YouTube — Video 0"], 40)
        self.assertEqual(sources["YouTube — Video 7"], 20)
        self.assertEqual(len(sources), 8)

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
                "GROQ_MODEL": "configured-chat-model",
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

    def test_groq_discovers_and_caches_first_chat_model_in_session(self):
        requests = fake_requests_module()
        model_requests = 0
        model_headers = []

        def get_models(*args, **kwargs):
            nonlocal model_requests
            model_requests += 1
            model_headers.append(kwargs["headers"]["Authorization"])
            return FakeJSONResponse(
                {
                    "data": [
                        {"id": "whisper-large-v3"},
                        {"id": "llama-3.3-70b-versatile"},
                        {"id": "mixtral-8x7b-32768"},
                    ]
                }
            )

        requests.get = get_models
        used_models = []

        def post(url, **kwargs):
            used_models.append(kwargs["json"]["model"])
            return FakeJSONResponse(
                {"choices": [{"message": {"content": "ملخص"}}]}
            )

        requests.post = post
        streamlit, errors = fake_streamlit_session()
        secrets = {
            "GROQ_API_KEY": "placeholder",
            "GROQ_MODEL": None,
            "GEMINI_API_KEY": None,
        }
        with (
            patch.dict(
                sys.modules,
                {"requests": requests, "streamlit": streamlit, "streamlit.errors": errors},
            ),
            patch("udjat.summarize.get_secret", side_effect=secrets.get),
        ):
            self.assertEqual(summarize({"positive": 1}, []), "ملخص")
            self.assertEqual(summarize({"positive": 1}, []), "ملخص")

        self.assertEqual(used_models, ["llama-3.3-70b-versatile"] * 2)
        self.assertEqual(model_requests, 1)
        self.assertEqual(model_headers, ["Bearer placeholder"])
        self.assertEqual(
            streamlit.session_state["_udjat_resolved_groq_model"],
            "llama-3.3-70b-versatile",
        )

    def test_groq_model_404_discovers_and_retries_with_available_chat_model(self):
        requests = fake_requests_module()
        requests.get = lambda *args, **kwargs: FakeJSONResponse(
            {"data": [{"id": "whisper-large-v3"}, {"id": "gemma2-9b-it"}]}
        )
        used_models = []

        def post(url, **kwargs):
            model = kwargs["json"]["model"]
            used_models.append(model)
            if len(used_models) == 1:
                raise FakeHTTPError(FakeResponse(404, "model retired"))
            return FakeJSONResponse(
                {"choices": [{"message": {"content": "ملخص"}}]}
            )

        requests.post = post
        streamlit, errors = fake_streamlit_session()
        secrets = {
            "GROQ_API_KEY": "placeholder",
            "GROQ_MODEL": "retired-model",
            "GEMINI_API_KEY": None,
        }
        with (
            patch.dict(
                sys.modules,
                {"requests": requests, "streamlit": streamlit, "streamlit.errors": errors},
            ),
            patch("udjat.summarize.get_secret", side_effect=secrets.get),
        ):
            self.assertEqual(summarize({"positive": 1}, []), "ملخص")

        self.assertEqual(used_models, ["retired-model", "gemma2-9b-it"])
        self.assertEqual(streamlit.session_state["_udjat_resolved_groq_model"], "gemma2-9b-it")


if __name__ == "__main__":
    unittest.main()
