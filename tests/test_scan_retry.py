import unittest

from idn_dharmasastra_archive.ocr.scan_retry import retry_pages


class ScanRetryTests(unittest.TestCase):
    def test_noise_and_a_nearby_article_gap_select_different_retries(self):
        def page(number, source, confidence):
            return {"page": number, "extraction_source": source,
                    "lines": [{"conf": value} for value in confidence]}
        pages = [
            page(1, "ocr", [0.5] * 4 + [0.9] * 6),
            page(2, "text", [0.4] * 10),
            page(3, "ocr", [0.95] * 20),
            page(4, "ocr", [0.95] * 20),
            page(5, "ocr", [0.95] * 20),
        ]
        outline = [
            {"id": "p1-a", "page": 1},
            {"id": "p4-b", "page": 4,
             "review": {"reason": "possible_article_number_gap", "after": "p1-a"}},
        ]
        self.assertEqual(
            retry_pages(pages, outline),
            {1: "strong_ink_contrast", 3: "rendered_scan", 4: "rendered_scan"},
        )


if __name__ == "__main__":
    unittest.main()
