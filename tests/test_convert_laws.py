import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.convert_laws import PIPELINE_VERSION, main, reusable_files, transcript_pages
from idn_dharmasastra_archive.ocr.sources import DPI, read_pages, select_mappings, source_file


class ConvertLawsTests(unittest.TestCase):
    def test_selecting_an_attachment_includes_its_main_file_and_siblings(self):
        main = Path("data/mapping/uu/2023/uu_22_2023.yaml")
        attachment = main.with_name("uu_22_2023_2.yaml")
        groups = select_mappings([attachment])
        self.assertEqual(list(groups), [274228])
        self.assertEqual(
            [entry["id"] for entry in groups[274228]],
            ["uu_22_2023", "uu_22_2023_2", "uu_22_2023_3"],
        )
        self.assertEqual(select_mappings([attachment, main]), groups)

    def test_local_original_must_match_mapping_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "uu_22_2023.pdf"
            source.write_bytes(b"the archived bytes")
            entry = {
                "id": "uu_22_2023",
                "format": "pdf",
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            self.assertEqual(source_file(entry, folder, folder / "cache", False), source)
            source.write_bytes(b"different bytes")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                source_file(entry, folder, folder / "cache", False)

    def test_missing_page_does_not_shift_source_page_links(self):
        raw = {
            "page": 2, "source": "ocr", "markdown": "Pasal 1", "lines": [],
            "blocks": [{"label": "Text", "text": "Pasal 1", "bbox": [1, 2, 3, 4]}],
        }
        entry = {"id": "uu_22_2023", "archive_url": "https://archive.org/download/item/uu_22_2023.pdf"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "indra.jsonl"
            path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
            candidates, errors = read_pages(path, 3)
            self.assertEqual(errors, [])
            pages = transcript_pages(entry, 3, candidates, None)
            self.assertEqual([page["status"] for page in pages], ["failed", "failed", "needs_review"])
            self.assertTrue(pages[2]["source_url"].endswith("#page=3"))
            self.assertEqual(pages[2]["blocks"][0]["id"], "uu_22_2023:p3:b1")

            path.write_text(
                (json.dumps(raw) + "\n") * 2 + "{\n" + json.dumps({**raw, "page": 0}) + "\n",
                encoding="utf-8",
            )
            candidates, errors = read_pages(path, 3)
            self.assertEqual(set(candidates), {0})
            self.assertEqual(len(errors), 2)

    def test_empty_ocr_output_is_an_unresolved_page(self):
        entry = {"id": "doc", "archive_url": "https://archive.org/download/item/doc.pdf"}
        raw = {"page": 0, "source": "ocr", "markdown": "", "lines": [], "blocks": []}
        [page] = transcript_pages(entry, 1, {0: raw}, None)
        self.assertEqual(page["status"], "needs_review")
        self.assertIn("No content detected", page["review_reason"])


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.mapping = Path("data/mapping/perda/2022/perda-kota-denpasar_1_2022.yaml")
        (bpk_id, self.entries), = select_mappings([self.mapping]).items()
        self.path = self.out / f"{bpk_id}.json"
        self.header = {
            "schema_version": 1,
            "pipeline_version": PIPELINE_VERSION,
            "bpk_id": bpk_id,
            "engine": {"version": "indra-ocr 1.3.1", "mode": "auto", "dpi": DPI, "math": False, "probe_math": False, "retry_ink": False},
        }
        entry = self.entries[0]
        self.file = {
            **entry, "page_count": 2, "status": "needs_review", "table_links": [], "outline": [],
            "pages": [
                {
                    "page": number, "status": "needs_review", "markdown": "", "blocks": [], "lines": [],
                    "source_url": f"{entry['archive_url']}#page={number}",
                }
                for number in (1, 2)
            ],
        }
        self.record = {**self.header, "status": "needs_review", "files": [self.file]}

    def write_record(self):
        self.path.write_text(json.dumps(self.record), encoding="utf-8")

    def test_resume_reuses_matching_output_without_converting_or_rewriting(self):
        self.write_record()
        before = self.path.stat().st_mtime_ns
        with (
            patch("idn_dharmasastra_archive.ocr.convert_laws.shutil.which", return_value="/bin/independent"),
            patch("idn_dharmasastra_archive.ocr.convert_laws.capture", return_value="indra-ocr 1.3.1"),
            patch("idn_dharmasastra_archive.ocr.convert_laws.convert_file") as convert,
        ):
            self.assertEqual(main(["--resume", "--out", str(self.out), str(self.mapping)]), 0)
        convert.assert_not_called()
        self.assertEqual(self.path.stat().st_mtime_ns, before)

    def test_explicit_run_without_resume_reconverts_matching_output(self):
        self.write_record()
        with (
            patch("idn_dharmasastra_archive.ocr.convert_laws.shutil.which", return_value="/bin/independent"),
            patch("idn_dharmasastra_archive.ocr.convert_laws.capture", return_value="indra-ocr 1.3.1"),
            patch("idn_dharmasastra_archive.ocr.convert_laws.convert_file", return_value=self.file) as convert,
        ):
            self.assertEqual(main(["--out", str(self.out), str(self.mapping)]), 0)
        convert.assert_called_once()

    def test_stale_manifest_or_conversion_settings_require_conversion(self):
        self.write_record()
        self.assertEqual(list(reusable_files(self.path, self.header, self.entries)), [self.entries[0]["id"]])
        attachment = {**self.entries[0], "id": "extra_attachment", "part": 2}
        cases = (
            ("changed SHA-256", self.header, [{**self.entries[0], "sha256": "0" * 64}]),
            ("new attachment", self.header, [*self.entries, attachment]),
            ("new pipeline", {**self.header, "pipeline_version": PIPELINE_VERSION + 1}, self.entries),
            ("different mode", {**self.header, "engine": {**self.header["engine"], "mode": "ocr"}}, self.entries),
            ("new Indra version", {**self.header, "engine": {**self.header["engine"], "version": "new"}}, self.entries),
        )
        for description, header, entries in cases:
            with self.subTest(description):
                self.assertFalse(reusable_files(self.path, header, entries))

    def test_partial_or_malformed_output_requires_conversion(self):
        cases = {
            "missing page": {"pages": self.file["pages"][:1]},
            "duplicate page": {"pages": [self.file["pages"][0]] * 2},
            "unfinished page": {"pages": [{**self.file["pages"][0], "status": "failed"}, self.file["pages"][1]]},
            "invalid blocks": {"pages": [{**self.file["pages"][0], "blocks": None}, self.file["pages"][1]]},
            "invalid page count": {"page_count": "2"},
            "missing file": {"status": "missing"},
        }
        for description, change in cases.items():
            with self.subTest(description):
                self.record["files"] = [{**self.file, **change}]
                self.write_record()
                self.assertFalse(reusable_files(self.path, self.header, self.entries))
        self.path.write_text("{", encoding="utf-8")
        self.assertFalse(reusable_files(self.path, self.header, self.entries))
        self.path.unlink()
        self.assertFalse(reusable_files(self.path, self.header, self.entries))

    def test_incomplete_group_reuses_covered_sibling(self):
        extra = {**self.entries[0], "id": "extra_attachment", "part": 2}
        self.record["status"] = "incomplete"
        self.record["files"].append({**extra, "status": "missing", "page_count": None})
        self.write_record()
        self.assertEqual(
            reusable_files(self.path, self.header, [*self.entries, extra]),
            {self.entries[0]["id"]: self.file},
        )


if __name__ == "__main__":
    unittest.main()
