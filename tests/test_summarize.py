import sys
import types
import unittest
from unittest.mock import patch

from udjat.summarize import _prompt, summarize


class SummaryTests(unittest.TestCase):
    def test_summary_without_provider_uses_observed_counts_and_terms(self):
        result = summarize(
            {"negative": 2, "positive": 1, "neutral": 1},
            [{"count": 2, "top_terms": ["سعر"]}],
        )
        self.assertIn("من أصل 4 تعليقًا", result)
        self.assertIn("سلبي: 2 (50.0%)", result)
        self.assertIn("سعر", result)

    def test_binary_summary_omits_neutral_percent(self):
        result = summarize({"negative": 2, "positive": 1}, [])
        self.assertIn("سلبي: 2", result)
        self.assertIn("إيجابي: 1", result)
        self.assertNotIn("محايد", result)

    def test_prompt_includes_counts_clusters_and_first_three_headlines(self):
        self.assertEqual(
            _prompt(
                {"negative": 2, "positive": 1},
                [{"count": 3, "top_terms": ["الوزير", "المشاريع"]}],
                "الاقتصاد",
                ["عنوان أول", "عنوان ثان", "عنوان ثالث", "عنوان رابع"],
            ),
            "اكتب ملخصًا عربيًا قصيرًا ومحايدًا اعتمادًا على الأرقام التالية فقط.\n"
            "قواعد صارمة: استخدم إجمالي التعليقات المحللة كما هو مكتوب ولا تحسبه بنفسك. "
            "لا تصف كلمات أي مجموعة بأنها سلبية أو إيجابية؛ هي مجرد كلمات المجموعة. "
            "اذكر التغطية الصحفية إن وجدت. لا تضف أي رقم أو معلومة غير مذكورة.\n\n"
            "الموضوع: الاقتصاد\n"
            "إجمالي التعليقات المحللة: 3\n"
            "سلبي: 2\n"
            "إيجابي: 1\n"
            "محايد: 0\n"
            "المجموعة 1: 3 تعليق، كلمات المجموعة: الوزير، المشاريع\n"
            "عدد العناوين الصحفية: 4\n"
            "عنوان: عنوان أول\n"
            "عنوان: عنوان ثان\n"
            "عنوان: عنوان ثالث",
        )

    def test_summarize_passes_headlines_to_prompt(self):
        counts = {"negative": 1, "positive": 2}
        clusters = [{"count": 2, "top_terms": ["سعر"]}]
        headlines = ["خبر"]
        secrets = {
            "GROQ_API_KEY": "placeholder",
            "GROQ_MODEL": "configured-model",
            "GEMINI_API_KEY": None,
        }
        with (
            patch.dict(sys.modules, {"requests": types.ModuleType("requests")}),
            patch("udjat.summarize.get_secret", side_effect=secrets.get),
            patch("udjat.summarize._prompt", return_value="prompt") as prompt,
            patch("udjat.summarize._groq_summary", return_value="ملخص"),
        ):
            self.assertEqual(
                summarize(counts, clusters, query="الأسعار", headlines=headlines),
                "ملخص",
            )

        prompt.assert_called_once_with(counts, clusters, "الأسعار", headlines)


if __name__ == "__main__":
    unittest.main()
