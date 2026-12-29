import gzip
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import unittest

from idn_dharmasastra_archive.ocr.convert import summarize
from idn_dharmasastra_archive.ocr.structure.view import annotate, is_heading
from idn_dharmasastra_archive.ocr.publish import export as exporter
from idn_dharmasastra_archive.ocr.structure.tables import parse_table

URL = "https://archive.org/download/item/pp_40_1950.pdf"
HEADER = "<table><tr><th>URAIAN</th><th>TARIF (Rp)</th></tr><tr><td>Sewa</td><td>50.000,00</td></tr></table>"
CONTINUED = "<table><tr><td>1</td><td>2</td></tr><tr><td>Parkir</td><td>10.000,00</td></tr></table>"


def table_block(markdown):
    table = parse_table(markdown)
    text = " ".join(cell["text"] for row in table["rows"] for cell in row)
    return {"label": "Table", "text": text, "table": table, "bbox": [0, 0, 100, 100]}


def page(number, blocks):
    text = "\n\n".join(block["text"] for block in blocks)
    return {"page": number, "source_url": f"{URL}#page={number}", "tier": 2, "status": "auto_accepted",
            "selected_engine": "indra_tiny", "quality": {"reasons": []},
            "candidates": {"indra_tiny": {"markdown": text, "lines": [], "blocks": blocks}}}


def record():
    file = {"id": "pp_40_1950", "sha256": "b" * 64, "archive_url": URL, "status": "processed",
            "part": 1, "inner": None,
            "pages": [
                page(1, [{"label": "Section-Header", "text": "BAB I"},
                         {"label": "Section-Header", "text": "Pasal 1"},
                         {"label": "Text", "text": "Orang jang <berhak> menerima pensiun."}]),
                page(2, [{"label": "Text", "text": "Sambungan pasal."}, table_block(HEADER)]),
                page(3, [table_block(CONTINUED), {"label": "Picture", "text": "Bagan", "bbox": [1, 2, 3, 4]}]),
                page(4, []),
            ]}
    annotate(file)
    file["table_links"] = [{"from": "pp_40_1950:p2:b2", "to": "pp_40_1950:p3:b1"}]
    result = {"schema_version": 2, "bpk_id": 77289, "files": [file]}
    summarize(result)
    return result


class Balanced(HTMLParser):
    VOID = {"meta", "input", "br"}

    def __init__(self):
        super().__init__()
        self.stack = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag, tag


class ExportCorpusTests(unittest.TestCase):
    def setUp(self):
        self.items = exporter.regulation_records(record())

    def test_article_chunk_spans_pages_and_keeps_old_spelling(self):
        clause = next(i for i in self.items if i["kind"] == "clause" and "jang" in i["text"])
        self.assertEqual(clause["breadcrumb"], ["PP 40/1950", "BAB I", "Pasal 1"])
        self.assertEqual([s["page"] for s in clause["sources"]], [1, 2, 3])
        self.assertTrue(clause["text"].startswith("BAB I\nPasal 1"))
        self.assertNotIn("yang", clause["text"])
        self.assertIn("yang", clause["search_text"].split())
        self.assertIn("jang", clause["search_text"].split())
        self.assertNotIn("yang", exporter.search_text("jang", 1980).split())

    def test_table_rows_carry_headers_and_inherit_across_linked_pages(self):
        rows = [i for i in self.items if i["kind"] == "table_row"]
        self.assertEqual(rows[0]["fields"], [{"label": "URAIAN", "value": "Sewa"},
                                             {"label": "TARIF (Rp)", "value": "50.000,00"}])
        self.assertEqual(rows[1]["fields"][1], {"label": "TARIF (Rp)", "value": "10.000,00"})
        self.assertEqual([s["url"] for s in rows[1]["sources"]], [f"{URL}#page=2", f"{URL}#page=3"])
        self.assertEqual(len(rows), 2)

    def test_every_page_is_cited_and_visuals_need_a_crop(self):
        self.assertEqual({s["page"] for i in self.items for s in i["sources"]}, {1, 2, 3, 4})
        figures = [i for i in self.items if i["kind"] == "figure"]
        self.assertEqual([(f["sources"][0]["page"], f["quality_status"]) for f in figures],
                         [(3, "visual_crop_required"), (4, "visual_crop_required")])
        self.assertEqual(len({i["id"] for i in self.items}), len(self.items))

    def test_ink_outside_the_text_boxes_flags_a_crop_and_a_printed_title_does_not(self):
        def figures_with(ink_out):
            data = record()
            page_4 = data["files"][0]["pages"][3]
            page_4["candidates"]["indra_tiny"]["blocks"] = [
                {"label": "Text", "text": "STRUKTUR ORGANISASI KECAMATAN", "bbox": [0, 0, 9, 9]}]
            if ink_out is not None:
                page_4["pdf_facts_v1"] = {"ink_out": ink_out}
            annotate(data["files"][0])
            return [i for i in exporter.regulation_records(data) if i["kind"] == "figure" and i["sources"][0]["page"] == 4]

        self.assertEqual(figures_with(None), [])
        self.assertEqual(figures_with(0.002), [])
        figure, = figures_with(0.02)
        self.assertEqual((figure["quality_status"], figure["bbox"]), ("visual_crop_required", None))

    def test_annex_heading_is_recognised(self):
        self.assertTrue(is_heading("LAMPIRAN : PERATURAN DAERAH KABUPATEN MAJALENGKA"))
        self.assertFalse(is_heading("lampiran yang merupakan bagian tidak terpisahkan dari ini"))

    def test_export_writes_escaped_balanced_html_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / "in").mkdir()
            (temp / "in" / "77289.json").write_text(json.dumps(record()))
            manifest = exporter.export(temp / "in", temp / "out", compress=True)
            self.assertEqual((manifest["pages"], manifest["unresolved"]), (4, []))
            self.assertEqual(manifest["chunks"]["table_row"], 2)
            with gzip.open(temp / "out" / "records.jsonl.gz", "rt") as stream:
                self.assertEqual(stream.read(), (temp / "out" / "records.jsonl").read_text())
            for name in ("index.html", "77289.html"):
                text = (temp / "out" / "html" / name).read_text()
                parser = Balanced()
                parser.feed(text)
                self.assertEqual(parser.stack, [], name)
            self.assertIn("&lt;berhak&gt;", text)
            self.assertIn('<th scope="col">TARIF (Rp)</th>', text)
            self.assertIn(f'href="{URL}#page=3"', text)

    def test_clause_ids_count_up_per_file(self):
        data = record()
        data["files"][0]["pages"][3]["candidates"]["indra_tiny"]["blocks"] = [
            {"label": "Section-Header", "text": "Pasal 2", "bbox": [0, 0, 9, 9]},
            {"label": "Text", "text": "Ketentuan lain.", "bbox": [0, 10, 9, 19]}]
        annotate(data["files"][0])
        clauses = [i["id"] for i in exporter.regulation_records(data) if i["kind"] == "clause"]
        self.assertEqual(clauses, ["pp_40_1950:c1", "pp_40_1950:c2"])

    def test_export_streams_every_regulation_into_both_outputs_and_can_skip_html(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / "in").mkdir()
            expected = {}
            for bpk_id in (9, 10):
                data = record()
                data["bpk_id"] = bpk_id
                (temp / "in" / f"{bpk_id}.json").write_text(json.dumps(data))
                for file in data["files"]:
                    annotate(file)  # export derives the views from the candidates
                expected[bpk_id] = "".join(json.dumps(item, ensure_ascii=False) + "\n"
                                           for item in exporter.regulation_records(data))
            full = exporter.export(temp / "in", temp / "full", compress=True)
            lean = exporter.export(temp / "in", temp / "lean", html=False)
            records = (temp / "full" / "records.jsonl").read_text()
            self.assertEqual(records, expected[10] + expected[9])
            with gzip.open(temp / "full" / "records.jsonl.gz", "rt") as stream:
                self.assertEqual(stream.read(), records)
            self.assertEqual((temp / "lean" / "records.jsonl").read_text(), records)
            self.assertEqual(lean, full)
            self.assertFalse((temp / "lean" / "html").exists())
            self.assertFalse((temp / "lean" / "records.jsonl.gz").exists())
            self.assertTrue((temp / "full" / "html" / "index.html").exists())

    def test_export_rejects_records_that_are_not_tiered_laws_output(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / "in").mkdir()
            (temp / "in" / "1.json").write_text(json.dumps({"schema_version": 1}))
            with self.assertRaisesRegex(ValueError, "schema_version 2"):
                exporter.export(temp / "in", temp / "out")


if __name__ == "__main__":
    unittest.main()
