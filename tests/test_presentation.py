import unittest

from udjat.presentation import (
    bidi_markup,
    format_display_date,
    metadata_caption,
    select_diverse_examples,
)


class PresentationTests(unittest.TestCase):
    def test_iso_timestamp_displays_date_without_time_or_reordering(self):
        self.assertEqual(
            format_display_date("2026-11-15T23:32:38Z"),
            "2026-11-15",
        )

    def test_metadata_isolates_source_fragments_and_date(self):
        self.assertEqual(
            metadata_caption(
                {
                    "source": "YouTube — Video 12",
                    "date": "2026-11-15T23:32:38Z",
                }
            ),
            '<span dir="ltr">YouTube</span> — '
            '<span dir="ltr">Video</span> <span dir="ltr">12</span> · '
            '<span dir="ltr">2026-11-15</span>',
        )

    def test_url_fragments_are_isolated_without_absorbing_sentence_punctuation(self):
        self.assertEqual(
            bidi_markup("الرابط https://example.com/post. انتهى."),
            'الرابط <span dir="ltr">https://example.com/post</span>. انتهى.',
        )

    def test_numeric_fragment_does_not_absorb_arabic_sentence_full_stop(self):
        self.assertEqual(
            bidi_markup("النتيجة 42."),
            'النتيجة <span dir="ltr">42</span>.',
        )

    def test_examples_take_distinct_sources_before_filling(self):
        items = [
            {"source": "Video A", "text": "A1"},
            {"source": "Video B", "text": "B1"},
            {"source": "Video A", "text": "A2"},
            {"source": "Video C", "text": "C1"},
            {"source": "Video B", "text": "B2"},
            {"source": "Video D", "text": "D1"},
        ]

        self.assertEqual(
            [item["text"] for item in select_diverse_examples(items)],
            ["A1", "B1", "C1", "D1", "A2"],
        )


if __name__ == "__main__":
    unittest.main()
