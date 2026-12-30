"""Where the merged branches meet: the one structure, the guided and mixed readings, and the digital text and script
readers. A page shows one reading, decided by ``judge.page.shown_engine``; export and search follow the dataset."""
import argparse
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_dataset import build, digital, plain, record, scanned

from idn_dharmasastra_archive.ocr import convert
from idn_dharmasastra_archive.ocr.judge import mixed
from idn_dharmasastra_archive.ocr.judge.digital_text import cross_source_quality
from idn_dharmasastra_archive.ocr.judge.page import shown_engine
from idn_dharmasastra_archive.ocr.publish import dataset, export, search
from idn_dharmasastra_archive.ocr.read import guided_reading

SHA = "a" * 64
LINES = [("Setiap orang waji membayar pajak sebesar 15 persen.", 100, 100, 1500),
         ("Pasal 3 berlaku sejak 1 Januari 1999.", 100, 160, 1500)]


def guided_page(number=1):
    page = scanned(number, [plain(LINES)])
    raw = page["candidates"]["indra_tiny"]
    edit = {"line": 0, "token": 2, "box": raw["lines"][0]["box"], "old": "waji", "new": "wajib", "min_p": .9, "support_p": .8}
    page["candidates"]["indra_tiny_lm"] = guided_reading.apply_edits(raw, [edit], SHA)
    return page


def with_mixed(page):
    raw = page["candidates"]["indra_tiny"]
    found = mixed.edits(raw["lines"], ["Setiap orang wajib membayar pajak sebesar 15 persen.", "Pasal 3 berlaku sejak 1 Januari 1999."])
    page["candidates"]["indra_mixed"] = {**guided_reading.rewrite(raw, {0: found}, SHA),
                                          "recognizer_sha256": mixed.RECOGNIZER_SHA256, "disputed": []}
    return page


class Unread(unittest.TestCase):
    """A page the script reader or nobody read must never show Indra's text, edited or not."""

    def page(self, engine):
        page = with_mixed(guided_page())
        page["selected_engine"] = engine
        page["status"] = "needs_review"
        if engine == "script_reader":
            page["candidates"]["script_reader"] = {"script": "cyrillic", "text": "Статья 1 Соглашение", "lines": [], "conf": 0.9}
        return page

    def test_no_edited_indra_text_is_shown_for_a_script_page_or_an_unread_page(self):
        for engine, shown in (("script_reader", "script_reader"), (None, None)):
            with self.subTest(engine=engine):
                page = self.page(engine)
                self.assertEqual(shown, shown_engine(page))
                self.assertEqual([], mixed.disputed(page))
                regulation, evidence = build(page)
                for word in ("wajib", "waji", "Setiap"):
                    self.assertNotIn(word, regulation["text"])
                self.assertEqual([], evidence[0]["changed_words"])
                self.assertFalse(mixed.covered(page, 1970))

    def test_a_page_that_goes_to_the_script_reader_does_not_cost_a_mixed_reading(self):
        early = record(guided_page(1), guided_page(2), file_id="pp_7_1970")
        early["files"][0].update(format="pdf", status="processed", sha256="b" * 64)
        for page in early["files"][0]["pages"]:
            page["pdf_facts_v1"] = {}
        with patch.object(mixed, "page_label", lambda reading: "id"), \
                patch.object(convert, "wants_script_gate", lambda page, lm, needs_indra=False: (page["page"] == 1, 0.5)):
            work = convert.plan_record(early, set(), set(), None, SHA, script=True, lm=object())
        item = work["pp_7_1970"]
        self.assertEqual([1], item["script"])
        self.assertEqual([2], item["mixed"])


class Switched(unittest.TestCase):
    def test_a_page_that_takes_its_own_digital_text_shows_it_and_not_an_edited_indra_reading(self):
        page = with_mixed(guided_page())
        text = "Setiap orang wajib membayar pajak sebesar 15 persen. Pasal 3 berlaku sejak 1 Januari 1999."
        page["candidates"]["poppler"] = {"text": text}
        page.update(tier=1, selected_engine="poppler", status="auto_accepted")
        self.assertEqual("poppler", shown_engine(page))
        regulation, evidence = build(page)
        self.assertEqual("text_layer", evidence[0]["reader"])
        self.assertEqual([], evidence[0]["changed_words"])
        self.assertEqual([], evidence[0]["disputed_digits"])
        self.assertIn("Pasal 3 berlaku", regulation["text"])
        self.assertEqual(regulation["pages"][0]["language"], "id")   # made from the published text


class Meeting(unittest.TestCase):
    """The dataset's published reading, language and unread pages arrive in export and in search."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        unread = guided_page(2)
        unread.update(selected_engine=None, status="needs_review")
        self.regulation, self.evidence = build(with_mixed(guided_page(1)), unread)
        self.chunks = export.regulation_chunks(self.regulation)

    def test_export_cuts_the_shown_reading_and_names_it(self):
        clauses = [chunk for chunk in self.chunks if chunk["kind"] == "clause"]
        self.assertTrue(clauses)
        self.assertIn("wajib membayar", " ".join(chunk["text"] for chunk in clauses))
        self.assertEqual({"indra_mixed"}, {chunk["reader"] for chunk in clauses})

    def test_export_carries_the_language_and_the_unread_page_with_its_pdf_link(self):
        clause = next(chunk for chunk in self.chunks if chunk["kind"] == "clause")
        self.assertEqual("id", clause["language"])
        figure, = [chunk for chunk in self.chunks if chunk["kind"] == "figure"]
        self.assertEqual(("unread", 2), (figure["quality_status"], figure["sources"][0]["page"]))
        self.assertTrue(figure["sources"][0]["url"].endswith("#page=2"))

    def test_search_keeps_the_language_and_filters_by_it(self):
        records = self.root / "records.jsonl"
        records.write_text("\n".join(json.dumps(chunk) for chunk in self.chunks), encoding="utf-8")
        db = self.root / "index.sqlite"
        search.build(records, db)
        for language, found in (("id", True), ("en", False)):
            args = argparse.Namespace(jenis=None, tahun=None, min_year=None, max_year=None, kind=None, bpk_id=None,
                                      language=language, min_quality=None, limit=10)
            with sqlite3.connect(db) as connection:
                hits = search.search(connection, '"wajib"', args)
            self.assertEqual(found, bool(hits), language)
            self.assertTrue(all(hit["language"] == language for hit in hits))


class Queued(unittest.TestCase):
    """A page queued for Tier 3 that shows its Indra reading is doubtful already: a second reading adds evidence only."""

    def page(self, second=None):
        page = scanned(1, [plain(LINES)], status="tier3_queued")
        page["tier"] = 3
        if second is not None:
            page["second_reading"] = {"engine": "pp_ocrv5_latin_mobile", "model_sha256": "abc", "lines": {
                "0": {"text": second, "conf": 0.9}}}
        return page

    def test_a_second_reading_of_a_queued_page_changes_its_text_and_quality_in_nothing(self):
        plain_text, (alone,) = build(self.page())
        for second, doubts in ((LINES[0][0], ["reader_check"]),
                               (LINES[0][0].replace("15", "16"), ["reader_check", "two_readers_disagree_on_a_number"])):
            with self.subTest(second=second):
                text, (read,) = build(self.page(second))
                self.assertEqual((plain_text["text"], "doubtful", doubts),
                                 (text["text"], read["quality"], [mark["reason"] for mark in read["doubts"]]))
                self.assertEqual(alone["readings"], read["readings"])
        self.assertEqual(("doubtful", ["reader_check"]),
                         (alone["quality"], [mark["reason"] for mark in alone["doubts"]]))
        _, (read,) = build(self.page(LINES[0][0].replace("15", "16")))
        self.assertEqual([(0, LINES[0][0], LINES[0][0].replace("15", "16"))],
                         [(d["line"], d["indra"], d["second"]) for d in read["second_reading"]["disagreements"]])


class Waiting(unittest.TestCase):
    def test_pages_indra_reads_in_a_pass_are_counted_as_waiting_for_their_mixed_reading(self):
        from idn_dharmasastra_archive.ocr.convert.pass_jobs import empty_outcome
        page = guided_page()
        reading = page["candidates"].pop("indra_tiny")
        page["candidates"].pop("indra_tiny_lm")
        page.update(tier=1, selected_engine="poppler", status="auto_accepted")
        early = record(page, file_id="pp_7_1970")
        got = empty_outcome()
        got["indra"] = {1: reading}

        def route(page, year, model, furniture):
            page.update(tier=2, selected_engine="indra_tiny", status="auto_accepted")

        with patch.object(mixed, "page_label", lambda reading: "id"), patch.object(convert, "route_ocr", route), \
                patch.object(convert, "ocr_furniture", lambda pages, model: {}):
            counts, _ = convert.apply_outcome(early, {"pp_7_1970": got}, None, SHA, True)
            self.assertEqual((1, 1), (counts["indra_pages"], counts["mixed_waiting"]))
            again = record(dict(page, candidates={"poppler": {"text": ""}}), file_id="pp_7_1970")
            counts, _ = convert.apply_outcome(again, {"pp_7_1970": got}, None, SHA, False)
            self.assertEqual(0, counts["mixed_waiting"])
            late = record(dict(page, candidates={"poppler": {"text": ""}}), file_id="pp_7_2001")
            counts, _ = convert.apply_outcome(late, {"pp_7_2001": got}, None, SHA, True)
            self.assertEqual(0, counts["mixed_waiting"])   # a law of 1986 or later is not read by the mixed reader


class Lanes(unittest.TestCase):
    def test_a_session_with_a_wrong_mixed_recognizer_stops_before_reading(self):
        from idn_dharmasastra_archive.ocr.read import mixed_reader
        from idn_dharmasastra_archive.ocr.run import records_pass as rp
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "models").mkdir()
            work = {"entry": {"id": "pp_1_1970", "format": "pdf", "sha256": "a" * 64, "archive_url": "u"},
                    "facts": [], "indra": [], "tables": [], "gpu": [], "second": [], "mixed": [1], "script": []}
            unit = base / "unit.json"
            unit.write_text(json.dumps([{"reg": {"bpk_id": 1, "path": "a/regulations/1.json", "jenis": "pp",
                                                 "year": 1970, "size": 100}, "work": {"pp_1_1970": work}, "info": {}}]))
            model = base / "models" / "latin_PP-OCRv5_mobile_rec.onnx"
            with patch("idn_dharmasastra_archive.ocr.read.second_reader.verify_model", return_value="x"), \
                    patch.object(mixed_reader, "verify", side_effect=ValueError("not the pinned recognizer")):
                model.write_bytes(b"")
                from idn_dharmasastra_archive.ocr.run import records_pass
                self.assertEqual(records_pass.EXIT_MODEL, records_pass.remote(unit, base / "result.tgz", base / "scratch"))


if __name__ == "__main__":
    unittest.main()
