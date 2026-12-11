import unittest
from unittest.mock import patch

from udjat.sentiment import predict


class FakeVectorizer:
    def transform(self, texts):
        return texts


class FakeModel:
    def predict(self, features):
        return [0, 1][: len(features)]


class SentimentTests(unittest.TestCase):
    def test_predict_normalizes_and_maps_binary_classes(self):
        with patch("udjat.sentiment.normalize", side_effect=lambda text: f"clean:{text}"):
            result = predict(
                ["أول", "ثاني"],
                artifacts=(FakeModel(), FakeVectorizer()),
            )
        self.assertEqual(result, ["negative", "positive"])

    def test_empty_input_does_not_load_model(self):
        with patch("udjat.sentiment.load_model", side_effect=AssertionError):
            self.assertEqual(predict([]), [])


if __name__ == "__main__":
    unittest.main()
