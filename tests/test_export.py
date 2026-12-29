import gzip
import json
from pathlib import Path
import tempfile
import unittest

from idn_dharmasastra_archive.ocr.publish import dataset, export as exporter
from idn_dharmasastra_archive.ocr.structure.view import is_heading

URL = "https://archive.org/download/item/pp_40_1950.pdf"
QUALITY = {"route": "accept_native", "reasons": [], "metrics": {}}


def digital(number, body, status="auto_accepted", engine="poppler"):
    return {"page": number, "source_url": f"{URL}#page={number}", "raster_axis_coverage": 0.0,
            "candidates": {"poppler": {"text": body}}, "tier": 1, "selected_engine": engine,
            "status": status, "quality": QUALITY}


def record(*pages, bpk_id=77289):
    file = {"id": "pp_40_1950", "bpk_id": bpk_id, "bpk_detail_url": "d", "bpk_url": "b", "bpk_filename": "n.pdf",
            "archive_url": URL, "sha256": "b" * 64, "format": "pdf", "part": 1, "page_count": len(pages),
            "pages": list(pages), "status": "processed"}
    return {"schema_version": 2, "bpk_id": bpk_id, "files": [file]}


def centred(*lines):
    return "\n\n".join(line.center(70).rstrip() for line in lines)


def published(*pages, bpk_id=77289):
    regulation, _ = dataset.build(record(*pages, bpk_id=bpk_id), None)
    return regulation


def cell(text, column, header=False):
    return {"text": text, "column": column, "colspan": 1, "rowspan": 1, "header": header}


def with_tables(regulation, *tables):
    """A published regulation with these tables (rows of cell texts, the first row a header) on its first pages."""
    return {**regulation, "tables": [
        {"id": f"pp_40_1950:p{page}:b1", "file": "pp_40_1950", "page": page, "start": 0, "end": 1,
         "columns": len(rows[0]), "continues": continues,
         "rows": [[cell(text, column, number == 0 and header) for column, text in enumerate(row)]
                  for number, row in enumerate(rows)]}
        for page, rows, header, continues in tables]}


class Chunks(unittest.TestCase):
    def setUp(self):
        self.regulation = published(
            digital(1, centred("BAB I", "", "Pasal 1") + "\n\nOrang jang berhak menerima pensiun."),
            digital(2, "Sambungan pasal.\n\n" + centred("Pasal 2") + "\n\nBerlaku mulai diundangkan."),
            digital(3, "", status="needs_review"))
        self.items = exporter.regulation_chunks(self.regulation)

    def test_an_article_is_one_chunk_that_spans_its_pages_and_keeps_old_spelling(self):
        article = next(i for i in self.items if i["id"] == "77289:pp_40_1950/pasal-1")
        self.assertEqual(["PP 40/1950", "BAB I", "Pasal 1"], article["breadcrumb"])
        self.assertEqual([1, 2], [source["page"] for source in article["sources"]])
        self.assertEqual("b" * 64, article["sources"][0]["sha256"])
        self.assertIn("Sambungan pasal.", article["text"])
        self.assertNotIn("Pasal 2", article["text"])
        self.assertNotIn("yang", article["text"])
        self.assertIn("yang", article["search_text"].split())
        self.assertIn("jang", article["search_text"].split())
        self.assertNotIn("yang", exporter.search_text("jang", 1980).split())

    def test_every_article_and_every_page_is_cited_and_ids_are_unique(self):
        articles = [i["id"] for i in self.items if i["kind"] == "clause" and i["breadcrumb"][-1].startswith("Pasal")]
        self.assertEqual(["77289:pp_40_1950/pasal-1", "77289:pp_40_1950/pasal-2"], articles)
        self.assertEqual({1, 2, 3}, {s["page"] for i in self.items for s in i["sources"]})
        self.assertEqual(len({i["id"] for i in self.items}), len(self.items))

    def test_the_worst_page_under_a_chunk_sets_its_quality(self):
        quality = {i["id"]: i["quality_status"] for i in self.items}
        self.assertEqual("no_problem_found", quality["77289:pp_40_1950/pasal-1"])
        regulation = published(digital(1, centred("Pasal 1") + "\n\nIsi."),
                               digital(2, "Terus.", status="needs_review"))
        self.assertEqual(["doubtful"], [i["quality_status"] for i in exporter.regulation_chunks(regulation)])

    def test_a_page_without_a_reading_is_a_figure_chunk_that_needs_a_look(self):
        figure, = [i for i in self.items if i["kind"] == "figure"]
        self.assertEqual((3, "unread"), (figure["sources"][0]["page"], figure["quality_status"]))
        self.assertFalse([i for i in self.items if i["kind"] == "clause" and i["sources"][0]["page"] == 3
                          and i["breadcrumb"][-1] != "Pasal 2"])

    def test_text_between_headings_is_cut_at_the_page(self):
        regulation = published(digital(1, "Menimbang bahwa perlu.\n\nMengingat undang-undang."),
                               digital(2, "Memutuskan menetapkan peraturan.\n\n" + centred("Pasal 1") + "\n\nIsi."))
        first, second, article = [i for i in exporter.regulation_chunks(regulation)]
        self.assertEqual([[1], [2]], [[s["page"] for s in i["sources"]] for i in (first, second)])
        self.assertEqual(["PP 40/1950"], first["breadcrumb"])
        self.assertIn("Mengingat", first["text"])
        self.assertEqual(["PP 40/1950", "Pasal 1"], article["breadcrumb"])

    def test_the_role_follows_the_division_the_text_is_in(self):
        regulation = published(digital(1, centred("Pasal 1") + "\n\nIsi."),
                               digital(2, centred("PENJELASAN", "ATAS") + "\n\n" + centred("Pasal 1") + "\n\nCukup jelas."))
        roles = [(i["breadcrumb"], i["part_role"]) for i in exporter.regulation_chunks(regulation)
                 if i["breadcrumb"][-1] == "Pasal 1"]
        self.assertEqual([(["PP 40/1950", "Pasal 1"], "body"), (["PP 40/1950", "PENJELASAN", "Pasal 1"], "explanation")],
                         roles)

    def test_annex_heading_is_recognised(self):
        self.assertTrue(is_heading("LAMPIRAN : PERATURAN DAERAH KABUPATEN MAJALENGKA"))
        self.assertFalse(is_heading("lampiran yang merupakan bagian tidak terpisahkan dari ini"))


class Tables(unittest.TestCase):
    def setUp(self):
        base = published(digital(1, centred("Pasal 1") + "\n\nIsi."), digital(2, "Sambungan."))
        self.regulation = with_tables(
            base,
            (1, [["URAIAN", "TARIF (Rp)"], ["Sewa", "50.000,00"]], True, None),
            (2, [["1", "2"], ["Parkir", "10.000,00"]], False, "pp_40_1950:p1:b1"))

    def test_rows_carry_headers_and_inherit_across_continued_tables(self):
        rows = [i for i in exporter.regulation_chunks(self.regulation) if i["kind"] == "table_row"]
        self.assertEqual([{"label": "URAIAN", "value": "Sewa"}, {"label": "TARIF (Rp)", "value": "50.000,00"}],
                         rows[0]["fields"])
        self.assertEqual({"label": "TARIF (Rp)", "value": "10.000,00"}, rows[1]["fields"][1])
        self.assertEqual([f"{URL}#page=1", f"{URL}#page=2"], [s["url"] for s in rows[1]["sources"]])
        self.assertEqual(2, len(rows))
        self.assertIn("TARIF (Rp): 10.000,00", rows[1]["text"])

    def test_a_layout_kept_as_printed_has_no_rows(self):
        regulation = {**self.regulation, "tables": [{**self.regulation["tables"][0], "rows": None, "columns": None}]}
        self.assertEqual([], [i for i in exporter.regulation_chunks(regulation) if i["kind"] == "table_row"])


class Command(unittest.TestCase):
    def write(self, folder, *regulations):
        (folder / "regulations").mkdir(parents=True)
        (folder / "regulations" / "pp.jsonl.gz").write_bytes(dataset.packed(list(regulations)))

    def test_export_streams_every_regulation_and_counts_them(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            first, second = (published(digital(1, centred("Pasal 1") + "\n\nIsi."), bpk_id=n) for n in (9, 10))
            self.write(temp / "in", first, second)
            manifest = exporter.export(temp / "in", temp / "out")
            self.assertEqual((2, 2, []), (manifest["regulations"], manifest["pages"], manifest["unresolved"]))
            self.assertEqual({"no_problem_found": 2}, manifest["page_quality"])
            with gzip.open(temp / "out" / "records.jsonl.gz", "rt") as stream:
                chunks = [json.loads(line) for line in stream]
            self.assertEqual([9, 10], [c["bpk_id"] for c in chunks])
            self.assertEqual(manifest, json.loads((temp / "out" / "export_manifest.json").read_text()))

    def test_a_page_no_chunk_stands_on_is_listed(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            regulation = published(digital(1, centred("Pasal 1") + "\n\nIsi."))
            self.write(temp / "in", {**regulation, "pages": [*regulation["pages"], {
                **regulation["pages"][0], "page": 2, "start": None, "end": None, "quality": "no_problem_found"}]})
            manifest = exporter.export(temp / "in", temp / "out")
            self.assertEqual([{"file_id": "pp_40_1950", "page": 2, "status": "uncited"}], manifest["unresolved"])

    def test_a_directory_that_is_not_dataset_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "regulations"):
                exporter.export(Path(temp), Path(temp) / "out")


if __name__ == "__main__":
    unittest.main()
