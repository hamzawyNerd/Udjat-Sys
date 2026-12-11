import unittest

from udjat.sources import SOURCES, bluesky


class SourceDefaultsTests(unittest.TestCase):
    def test_every_source_has_requested_default_selection(self):
        expected = {
            "youtube": True,
            "googlenews": True,
            "upload": True,
            "bluesky": False,
            "reddit": False,
            "x": False,
            "facebook": False,
        }
        self.assertEqual(
            {source.name: source.default_selected for source in SOURCES},
            expected,
        )

    def test_bluesky_availability_note_includes_server_caveat(self):
        self.assertIn("قد لا يعمل من بعض السيرفرات", bluesky.availability_note())


if __name__ == "__main__":
    unittest.main()
