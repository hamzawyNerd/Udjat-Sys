import unittest
from unittest.mock import patch

from udjat.opinions import cluster_comments


class OpinionClusteringTests(unittest.TestCase):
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
