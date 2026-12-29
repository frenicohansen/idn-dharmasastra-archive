import tempfile
import unittest
from pathlib import Path

from idn_dharmasastra_archive.ocr.record import (
    DPI, INDRA_VERSION, PIPELINE_VERSION, Record, base_jenis, conversion_header, iter_records, jenis_of, matching_record,
    reading_text, reusable, write_record, year_of,
)


class StoredRecord(unittest.TestCase):
    def test_the_header_is_the_reuse_key(self):
        header = conversion_header(7, f"indra-ocr {INDRA_VERSION}")
        self.assertEqual({"schema_version": 2, "pipeline_version": PIPELINE_VERSION, "bpk_id": 7,
                          "engine": {"indra": f"indra-ocr {INDRA_VERSION}", "variant": "tiny", "dpi": DPI}}, header)
        self.assertEqual(set(header) | {"files", "status", "tier_summary", "review_flags"}, set(Record.__annotations__))

    def test_a_record_is_written_whole_and_read_in_id_order(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "regulations").mkdir()
            header = conversion_header(7, "indra-ocr x")
            for bpk_id in (10, 9):
                write_record(out / "regulations" / f"{bpk_id}.json", {**header, "bpk_id": bpk_id, "files": []})
            self.assertEqual([9, 10], [record["bpk_id"] for record in iter_records(out)])
            self.assertEqual([], list((out / "regulations").glob(".*")) + list(out.glob("tmp*")))
            path = out / "regulations" / "10.json"
            self.assertIsNone(matching_record(path, header))   # another bpk_id
            self.assertIsNone(reusable(path, {**header, "bpk_id": 10}, [{"id": "a"}]))   # one file asked, none stored
            self.assertEqual([], reusable(path, {**header, "bpk_id": 10}, [])["files"])

    def test_the_type_and_year_of_a_law_come_from_the_id_of_its_file(self):
        self.assertEqual("perda-kab-majalengka", jenis_of("perda-kab-majalengka_3_2022_1_1"))
        self.assertEqual("perda", base_jenis("perda-kab-majalengka"))
        self.assertEqual("pp", base_jenis("pp"))
        self.assertEqual(2022, year_of("perda-kab-majalengka_3_2022_1_1"))
        self.assertEqual(1950, year_of("pp_40_1950"))


class ReadingText(unittest.TestCase):
    def page(self, **candidates):
        return {"candidates": candidates}

    def test_plain_text_lines_and_markdown(self):
        page = self.page(poppler={"text": "a\nb"}, indra_tiny={"markdown": "x", "lines": [{"text": "c"}, {"text": "d"}]},
                         guided={"markdown": "only markdown"}, lightonocr_2_1b={"text": ""})
        self.assertEqual("a\nb", reading_text(page, "poppler"))
        self.assertEqual("c\nd", reading_text(page, "indra_tiny"))
        self.assertEqual("only markdown", reading_text(page, "guided"))

    def test_an_engine_that_did_not_read_the_page_has_no_text(self):
        page = self.page(lightonocr_2_1b={"text": ""})
        self.assertEqual("", reading_text(page, "poppler"))
        self.assertEqual("", reading_text(page, "lightonocr_2_1b"))


if __name__ == "__main__":
    unittest.main()
