import argparse
import json
import sqlite3
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from idn_dharmasastra_archive.ocr import export, office, search, tiered
from idn_dharmasastra_archive.ocr.office_odf import NS, read_flat_odf
from idn_dharmasastra_archive.ocr.sources import file_hash, write_record
from idn_dharmasastra_archive.ocr.state import StateStore


def odf(body, style="", kind="text"):
    namespaces = " ".join(f'xmlns:{name}="{uri}"' for name, uri in NS.items() if name != "xml")
    return (f'<office:document {namespaces}><office:styles>{style}</office:styles>'
            f'<office:body><office:{kind}>{body}</office:{kind}></office:body></office:document>').encode()


NUMBERING = """<text:list-style style:name="Law">
    <text:list-level-style-number text:level="1" style:num-format="1" loext:num-list-format="(%1%)"/>
    <text:list-level-style-number text:level="2" style:num-format="a" loext:num-list-format="%2%."/>
</text:list-style>"""
WRITER = odf("""
    <text:p>Pasal 1</text:p>
    <text:list text:style-name="Law" xml:id="first">
        <text:list-item text:start-value="3"><text:p>Hak<text:s/>warga</text:p>
            <text:list><text:list-item><text:p>Daftar</text:p></text:list-item></text:list>
        </text:list-item>
    </text:list>
    <text:p>Ketentuan:</text:p>
    <text:list text:style-name="Law" text:continue-list="first">
        <text:list-item><text:p>Surat lama</text:p></text:list-item>
    </text:list>
    <table:table>
        <table:table-header-rows><table:table-row>
            <table:table-cell><text:p>Jenis</text:p></table:table-cell>
            <table:table-cell><text:p>Tarif</text:p></table:table-cell>
        </table:table-row></table:table-header-rows>
        <table:table-row>
            <table:table-cell><text:p>Pasar</text:p></table:table-cell>
            <table:table-cell><text:p>Rp 500</text:p></table:table-cell>
        </table:table-row>
    </table:table>
    <text:p><draw:frame><draw:image/></draw:frame></text:p>
""", NUMBERING)


class OfficeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "regulations").mkdir()
        self.args = argparse.Namespace(local_dir=self.root, out=self.root, fetch=False, resume=True)

    def test_writer_numbering_table_and_pageless_citations_reach_search(self):
        with patch.object(office, "convert", return_value=WRITER):
            entry = self.make_rtf()
            file = tiered.convert_file(entry, 1976, self.args)
        page = file["pages"][0]
        self.assertIsNone(file["page_count"])
        self.assertIsNone(page["source_page"])
        self.assertEqual(page["status"], "needs_review")
        self.assertEqual(page["quality"]["reasons"], ["embedded_office_visual"])
        self.assertEqual([block["text"] for block in page["blocks"][:5]],
                         ["Pasal 1", "(3) Hak warga", "a. Daftar", "Ketentuan:", "(4) Surat lama"])
        self.assertEqual([item["label"] for item in file["outline"]], ["Pasal 1"])
        self.assertEqual(tiered.reroute_file(file), {})
        self.assertEqual(page["status"], "needs_review")

        record = {**tiered.conversion_header(42, "indra-ocr 1.3.1"), "files": [file]}
        tiered.summarize(record)
        write_record(self.root / "regulations" / "42.json", record)
        target = self.root / "export"
        export.export(self.root / "regulations", target)
        entries = [json.loads(line) for line in (target / "records.jsonl").read_text().splitlines()]
        self.assertEqual({row["kind"] for row in entries}, {"clause", "table_row", "figure"})
        self.assertEqual(next(row["fields"] for row in entries if row["kind"] == "table_row"),
                         [{"label": "Jenis", "value": "Pasar"}, {"label": "Tarif", "value": "Rp 500"}])
        self.assertTrue(all(source["url"] == entry["archive_url"] and source["page"] is None
                            for row in entries for source in row["sources"]))
        self.assertNotIn("#page=", (target / "html" / "42.html").read_text())
        index = target / "search.sqlite"
        search.build(target / "records.jsonl", index)
        with sqlite3.connect(index) as db:
            args = argparse.Namespace(jenis=[], tahun=None, min_year=None, max_year=None, kind=None,
                                      bpk_id=None, min_quality=None, limit=10)
            hits = search.search(db, search.fts_query(["warga"]), args)
        self.assertEqual(hits[0]["sources"][0]["url"], entry["archive_url"])

    def test_spreadsheet_keeps_sheet_order_sparse_columns_and_display_values(self):
        raw = odf("""
          <table:table table:name="Tarif">
           <table:table-row>
            <table:table-cell table:number-columns-repeated="2"/>
            <table:table-cell table:number-columns-spanned="2" table:number-rows-spanned="2">
             <text:p>Rp 5.000</text:p>
            </table:table-cell>
            <table:covered-table-cell/>
            <table:table-cell table:number-columns-repeated="16380"/>
           </table:table-row>
           <table:table-row>
            <table:table-cell><text:p>Pasar</text:p></table:table-cell>
            <table:table-cell/><table:covered-table-cell table:number-columns-repeated="2"/>
           </table:table-row>
           <table:table-row table:number-rows-repeated="1048574"><table:table-cell/></table:table-row>
          </table:table>
          <table:table table:name="Lainnya">
           <table:table-row><table:table-cell><text:p>Keterangan</text:p></table:table-cell></table:table-row>
          </table:table>
        """, kind="spreadsheet")
        blocks, flags = read_flat_odf(raw, spreadsheet=True)
        self.assertEqual(flags, set())
        self.assertEqual([blocks[0]["text"], blocks[2]["text"]], ["Tarif", "Lainnya"])
        table = blocks[1]["table"]
        self.assertEqual(table["column_count"], 4)
        self.assertEqual(export.table_grid(table), [["", "", "Rp 5.000", "Rp 5.000"],
                                                   ["Pasar", "", "Rp 5.000", "Rp 5.000"]])
        self.assertIn("<td></td><td></td>", export.render_table(table))

    def test_extracts_shape_labels_and_skips_hidden_styles_and_print_fields(self):
        body = """<text:p>Pasal <text:span text:style-name="Hidden">draft</text:span>1
            <draw:frame><draw:text-box><text:p>Cap</text:p></draw:text-box></draw:frame>
            <text:page-number>9</text:page-number>
        </text:p>"""
        style = """<style:style style:name="Hidden" style:family="text">
            <style:text-properties text:display="none"/></style:style>"""
        blocks, _ = read_flat_odf(odf(body, style), spreadsheet=False)
        self.assertEqual([block["text"] for block in blocks], ["Pasal 1", "Cap"])
        sheet = """<table:table table:name="Bagan"><table:shapes><draw:g>
            <draw:custom-shape><text:p>Sekretariat</text:p></draw:custom-shape>
        </draw:g></table:shapes></table:table>"""
        blocks, reasons = read_flat_odf(odf(sheet, kind="spreadsheet"), spreadsheet=True)
        self.assertEqual([block["text"] for block in blocks], ["Bagan", "Sekretariat"])
        self.assertEqual(reasons, {"embedded_office_visual"})

    def test_nested_tables_keep_the_parent_text_order_and_child_cells(self):
        body = """<table:table><table:table-row><table:table-cell>
            <text:p>Sebelum</text:p>
            <table:table><table:table-row>
                <table:table-cell><text:p>Jenis</text:p></table:table-cell>
                <table:table-cell><text:p>Tarif</text:p></table:table-cell>
            </table:table-row></table:table>
            <text:p>Sesudah</text:p>
        </table:table-cell></table:table-row></table:table>"""
        blocks, _ = read_flat_odf(odf(body), spreadsheet=False)
        self.assertEqual(blocks[0]["text"], "Sebelum\nJenis | Tarif\nSesudah")
        self.assertEqual(export.table_grid(blocks[1]["table"]), [["Jenis", "Tarif"]])

    def test_ooxml_limits_and_doctype_are_checked_before_conversion(self):
        source = self.root / "source.docx"
        for member, payload, expected in (
            ("word/document.xml", b"<!DOCTYPE doc [<!ENTITY x SYSTEM 'file:///secret'>]><doc>&x;</doc>", "DTD"),
            ("word/document.xml", b"<doc>too long</doc>", "oversized"),
            ("../word/document.xml", b"<doc/>", "unsafe"),
        ):
            with self.subTest(expected=expected), zipfile.ZipFile(source, "w") as archive:
                archive.writestr("[Content_Types].xml", b"<types/>")
                archive.writestr(member, payload)
            bound = 16 if expected == "oversized" else office.MEMBER_LIMIT
            with patch.object(office, "MEMBER_LIMIT", bound), self.assertRaisesRegex(ValueError, expected):
                office.validate_source(source, "docx")

    def test_linked_picture_is_detected_before_import(self):
        source = self.root / "source.docx"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("[Content_Types].xml", b"<types/>")
            archive.writestr("word/document.xml", b"<doc/>")
            archive.writestr("word/_rels/document.xml.rels", b'<r:Relationships xmlns:r="urn:rels">'
                             b'<r:Relationship TargetMode="External" Type="urn:test/image" Target="https://test.invalid/p"/>'
                             b'</r:Relationships>')
        self.assertEqual(office.validate_source(source, "docx"),
                         {"embedded_office_visual", "office_external_content_omitted"})

    def test_resume_upgrades_office_and_preserves_a_finished_pdf(self):
        office_entry = self.make_rtf()
        pdf = {**office_entry, "id": "pp_18_1976_2", "format": "pdf",
               "archive_url": "https://archive.org/download/item/pp_18_1976_2.pdf"}
        pdf_page = {"page": 1, "tier": 1, "selected_engine": "poppler", "status": "auto_accepted", "quality": {},
                    "source_url": pdf["archive_url"] + "#page=1", "candidates": {"poppler": {"text": "PDF text"}}}
        saved_pdf = {**pdf, "status": "processed", "page_count": 1, "pages": [pdf_page]}
        tiered.annotate(saved_pdf)
        saved_office = {
            **office_entry, "status": "unsupported", "page_count": None, "pages": [], "outline": [], "table_links": [],
        }
        header = tiered.conversion_header(42, "indra-ocr 1.3.1")
        old_record = {**header, "files": [saved_office, saved_pdf]}
        tiered.summarize(old_record)
        path = self.root / "regulations" / "42.json"
        write_record(path, old_record)
        store = StateStore(self.root)
        self.addCleanup(store.close)
        store.upsert_regulation(old_record)
        with store.db:
            store.db.execute("UPDATE regulations SET reusable = 1 WHERE bpk_id = 42")
        entries = [office_entry, pdf]
        self.assertIsNone(tiered.reuse(store, header, entries, path))
        with patch.object(office, "convert", return_value=WRITER) as converter, \
                patch.object(tiered, "route_file", side_effect=AssertionError("PDF re-read")):
            _, record = tiered.convert_group(header, entries, self.args, None)
        converter.assert_called_once()
        self.assertEqual(record["files"][1], saved_pdf)
        store.upsert_regulation(record)
        self.assertEqual(tiered.reuse(store, header, entries, path)[0], "needs_review")

    def make_rtf(self):
        path = self.root / "pp_18_1976.rtf"
        path.write_bytes(b"{\\rtf1 Test}")
        return {"id": path.stem, "format": "rtf", "bpk_id": 42, "sha256": file_hash(path),
                "archive_url": "https://archive.org/download/item/pp_18_1976.rtf"}
