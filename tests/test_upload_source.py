import unittest

from udjat.sources.common import NotConfigured, SourceError
from udjat.sources import upload


class UploadSourceTests(unittest.TestCase):
    def tearDown(self):
        upload.configure_upload(None)

    def test_csv_accepts_case_insensitive_text_header_and_filters_query(self):
        upload.configure_upload(
            b"Text,label\nEgypt news,1\nOther subject,0\n",
            "comments.csv",
        )
        items = upload.fetch("egypt")
        self.assertEqual([item["text"] for item in items], ["Egypt news"])
        self.assertEqual(set(items[0]), {"text", "source", "url", "date"})

    def test_json_list_of_comments_is_supported(self):
        upload.configure_upload(b'["comment one","comment two"]', "comments.json")
        items = upload.fetch("")
        self.assertEqual([item["text"] for item in items], ["comment one", "comment two"])

    def test_json_comment_container_and_case_insensitive_field_are_supported(self):
        upload.configure_upload(b'{"comments":[{"TEXT":"A comment"}]}', "comments.json")
        self.assertEqual([item["text"] for item in upload.fetch("")], ["A comment"])

    def test_json_without_recognized_text_is_reported(self):
        upload.configure_upload(b'{"metadata":{"source":"example"}}', "comments.json")
        with self.assertRaises(SourceError):
            upload.fetch("")

    def test_unconfigured_upload_is_not_available(self):
        upload.configure_upload(None)
        self.assertFalse(upload.available())
        with self.assertRaises(NotConfigured):
            upload.fetch("query")


if __name__ == "__main__":
    unittest.main()
