import unittest

from udjat.normalize import _PUNCTUATION, decode_emojis


class NormalizeTests(unittest.TestCase):
    def test_known_emoji_is_replaced_with_arabic_text(self):
        decoded = decode_emojis("رأي 😊")
        self.assertIn("رأي", decoded)
        self.assertNotIn("😊", decoded)

    def test_punctuation_matches_source_pipeline_allowlist(self):
        cleaned = _PUNCTUATION.sub("", "عرب،؟?!.$؛")
        self.assertEqual(cleaned, "عرب،?!.$")


if __name__ == "__main__":
    unittest.main()
