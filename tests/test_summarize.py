import unittest

from udjat.summarize import summarize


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


if __name__ == "__main__":
    unittest.main()
