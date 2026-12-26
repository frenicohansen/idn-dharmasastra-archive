import copy
import unittest

from idn_dharmasastra_archive.ocr.reviewed_records import reviewed_records


class ReviewedRecordsTests(unittest.TestCase):
    def setUp(self):
        self.file_id = "perda-kota-denpasar_1_2022"
        self.checksum = "a" * 64
        self.archive_url = f"https://archive.org/download/item/{self.file_id}.pdf"
        self.document = {
            "schema_version": 1,
            "bpk_id": 217153,
            "files": [{
                "id": self.file_id,
                "sha256": self.checksum,
                "archive_url": self.archive_url,
                "page_count": 19,
                "pages": [
                    {"page": 13, "status": "needs_review"},
                    {"page": 14, "status": "needs_review"},
                    {"page": 15, "status": "failed"},
                ],
            }],
        }
        self.item = {
            "id": "neon-box-kelebihan-luas",
            "kind": "table_row",
            "text": "Neon box. Kelebihan luas ≥ 6 m². Harga satuan 120.000 per m².",
            "fields": [
                {"label": "Kondisi", "value": "Kelebihan luas ≥ 6 m²"},
                {"label": "Harga satuan", "value": "120.000"},
            ],
            "sources": [
                {"file_id": self.file_id, "sha256": self.checksum, "page": page}
                for page in (13, 14, 15)
            ],
        }
        self.review = {"schema_version": 1, "bpk_id": 217153, "items": [self.item]}

    def test_exact_review_text_and_all_source_pages_are_kept(self):
        [record] = reviewed_records(self.document, self.review)
        self.assertEqual(record["id"], self.item["id"])
        self.assertEqual(record["status"], "source_checked")
        self.assertEqual(record["kind"], "table_row")
        self.assertEqual(record["text"], self.item["text"])
        self.assertEqual(record["fields"], self.item["fields"])
        self.assertEqual(
            [source["url"] for source in record["sources"]],
            [f"{self.archive_url}#page={page}" for page in (13, 14, 15)],
        )
        self.assertEqual([source["sha256"] for source in record["sources"]], [self.checksum] * 3)

    def test_review_for_a_changed_file_or_regulation_is_rejected(self):
        self.item["sources"][0]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            reviewed_records(self.document, self.review)
        self.review["bpk_id"] = 217154
        with self.assertRaisesRegex(ValueError, "BPK ID"):
            reviewed_records(self.document, self.review)

    def test_page_in_bounds_must_exist_exactly_once_in_ledger(self):
        self.item["sources"][0]["page"] = 12
        with self.assertRaisesRegex(ValueError, "absent or ambiguous"):
            reviewed_records(self.document, self.review)

        self.item["sources"][0]["page"] = 13
        self.document["files"][0]["pages"].append({"page": 13})
        with self.assertRaisesRegex(ValueError, "absent or ambiguous"):
            reviewed_records(self.document, self.review)

    def test_duplicate_ids_and_duplicate_page_references_are_rejected(self):
        self.review["items"].append(copy.deepcopy(self.item))
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            reviewed_records(self.document, self.review)

        self.review["items"].pop()
        self.item["sources"].append(self.item["sources"][0])
        with self.assertRaisesRegex(ValueError, "duplicate source page"):
            reviewed_records(self.document, self.review)

    def test_claimed_geometry_or_a_non_string_field_is_rejected(self):
        self.item["sources"][0]["bbox"] = [0, 0, 10, 10]
        with self.assertRaisesRegex(ValueError, "unexpected or missing fields"):
            reviewed_records(self.document, self.review)
        self.item["sources"][0].pop("bbox")
        self.item["fields"][0]["value"] = 6
        with self.assertRaisesRegex(ValueError, "expected nonempty text"):
            reviewed_records(self.document, self.review)
