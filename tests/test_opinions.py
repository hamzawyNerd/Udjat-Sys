import unittest
from unittest.mock import patch

from udjat.opinions import _top_original_terms, cluster_comments


class OpinionClusteringTests(unittest.TestCase):
    def test_keywords_use_most_frequent_original_forms(self):
        class FakeStemmer:
            stems = {"الوزير": "وزر", "الوزر": "وزر", "كامل": "كمل"}

            def stem(self, token):
                return self.stems.get(token, token)

        self.assertEqual(
            _top_original_terms(
                ["وزر", "كمل"],
                ["الوزير", "الوزير", "الوزر", "كامل", "كامل"],
                FakeStemmer(),
            ),
            ["الوزير", "كامل"],
        )

    def test_identical_inputs_skip_clustering_before_loading_dependencies(self):
        with patch("udjat.opinions._load_cluster_stopwords", side_effect=AssertionError):
            self.assertEqual(cluster_comments(["same", "same", "same"]), [])

    def test_fewer_than_three_distinct_cleaned_texts_skip_clustering(self):
        with (
            patch("udjat.opinions._load_cluster_stopwords", return_value=set()),
            patch("udjat.opinions._preprocess", side_effect=["clean", "clean", ""]),
        ):
            self.assertEqual(cluster_comments(["first", "second", "third"]), [])


if __name__ == "__main__":
    unittest.main()
