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


if __name__ == "__main__":
    unittest.main()
