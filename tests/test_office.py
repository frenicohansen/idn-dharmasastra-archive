import argparse
import gzip
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from idn_dharmasastra_archive.ocr.convert import convert_file, convert_group, summarize
from idn_dharmasastra_archive.ocr.judge import office as office_judge
from idn_dharmasastra_archive.ocr.judge.page import reroute_file
from idn_dharmasastra_archive.ocr.structure.view import annotate, set_view
from idn_dharmasastra_archive.ocr import convert as conversion
from idn_dharmasastra_archive.ocr.publish import dataset, export, search
from idn_dharmasastra_archive.ocr.run import tiered
from idn_dharmasastra_archive.ocr.judge.ocr_router import load_packaged_router
from idn_dharmasastra_archive.ocr.read import office
from idn_dharmasastra_archive.ocr.read.office_odf import NS, read_flat_odf
from idn_dharmasastra_archive.ocr.record import conversion_header, write_record
from idn_dharmasastra_archive.ocr.sources import file_hash
from idn_dharmasastra_archive.ocr.run.state import StateStore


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
            file = convert_file(entry, 1976, self.args, model=load_packaged_router())
        page = file["pages"][0]
        self.assertIsNone(file["page_count"])
        self.assertIsNone(page["source_page"])
        self.assertEqual(page["status"], "needs_review")
        self.assertEqual(page["quality"]["reasons"], ["office_picture_may_contain_unread_text"])
        self.assertEqual([block["text"] for block in page["blocks"][:5]],
                         ["Pasal 1", "(3) Hak warga", "a. Daftar", "Ketentuan:", "(4) Surat lama"])
        self.assertEqual(reroute_file(file, load_packaged_router()), {})
        self.assertEqual(page["status"], "needs_review")

        record = {**conversion_header(42, "indra-ocr 1.3.1"), "files": [file]}
        summarize(record)
        write_record(self.root / "regulations" / "42.json", record)
        regulation, evidence = dataset.build({**record, "files": [{**file, "bpk_filename": "n.rtf", "bpk_detail_url": "d"}]}, None)
        self.assertIsNone(regulation["pages"][0]["source_page"])
        self.assertIsNone(evidence[0]["source_page"])
        self.assertEqual([doubt["reason"] for doubt in evidence[0]["doubts"]],
                         ["clause_number_skipped", "office_picture_may_contain_unread_text"])
        self.assertEqual(evidence[0]["office_visuals"], [
            {"kind": "image", "width_mm": None, "height_mm": None, "may_contain_unread_text": True}])
        self.assertEqual(["file", "pasal", "ayat", "huruf", "ayat"], [node["type"] for node in regulation["structure"]])
        (self.root / "dataset" / "regulations").mkdir(parents=True)
        (self.root / "dataset" / "regulations" / "pp.jsonl.gz").write_bytes(dataset.packed([regulation]))
        target = self.root / "export"
        self.assertEqual(export.export(self.root / "dataset", target)["unresolved"], [])
        with gzip.open(target / "records.jsonl.gz", "rt") as stream:
            entries = [json.loads(line) for line in stream]
        self.assertEqual({row["kind"] for row in entries}, {"clause", "table_row"})
        self.assertEqual(next(row["fields"] for row in entries if row["kind"] == "table_row"),
                         [{"label": "Jenis", "value": "Pasar"}, {"label": "Tarif", "value": "Rp 500"}])
        self.assertTrue(all(source["url"] == entry["archive_url"] for row in entries for source in row["sources"]))
        self.assertTrue(all(source["page"] is None for row in entries for source in row["sources"]))
        index = target / "search.sqlite"
        search.build(target / "records.jsonl.gz", index)
        with sqlite3.connect(index) as db:
            args = argparse.Namespace(jenis=[], tahun=None, min_year=None, max_year=None, kind=None,
                                      bpk_id=None, language=None, min_quality=None, limit=10)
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
        blocks, flags, _, _ = read_flat_odf(raw, spreadsheet=True)
        self.assertEqual(flags, set())
        self.assertEqual([blocks[0]["text"], blocks[2]["text"]], ["Tarif", "Lainnya"])
        table = blocks[1]["table"]
        self.assertEqual(table["column_count"], 4)
        self.assertEqual(export.table_grid({**table, "columns": table["column_count"]}),
                         [["", "", "Rp 5.000", "Rp 5.000"], ["Pasar", "", "Rp 5.000", "Rp 5.000"]])

    def test_extracts_shape_labels_and_skips_hidden_styles_and_print_fields(self):
        body = """<text:p>Pasal <text:span text:style-name="Hidden">draft</text:span>1
            <draw:frame><draw:text-box><text:p>Cap</text:p></draw:text-box></draw:frame>
            <text:page-number>9</text:page-number>
        </text:p>"""
        style = """<style:style style:name="Hidden" style:family="text">
            <style:text-properties text:display="none"/></style:style>"""
        blocks, _, _, _ = read_flat_odf(odf(body, style), spreadsheet=False)
        self.assertEqual([block["text"] for block in blocks], ["Pasal 1", "Cap"])
        sheet = """<table:table table:name="Bagan"><table:shapes><draw:g>
            <draw:custom-shape><text:p>Sekretariat</text:p></draw:custom-shape>
        </draw:g></table:shapes></table:table>"""
        blocks, reasons, _, visuals = read_flat_odf(odf(sheet, kind="spreadsheet"), spreadsheet=True)
        self.assertEqual([block["text"] for block in blocks], ["Bagan", "Sekretariat"])
        self.assertEqual(reasons, set())
        self.assertEqual(visuals, [{"kind": "drawing", "width_mm": None, "height_mm": None}])

    def test_picture_representations_share_a_placement_and_small_image_is_decorative(self):
        body = """<text:p>Pasal 1</text:p>
            <text:p><draw:frame svg:width="2cm" svg:height=".75in">
                <draw:image/><draw:image/>
            </draw:frame></text:p>"""
        entry = self.make_rtf()
        with patch.object(office, "convert", return_value=odf(body)):
            file = convert_file(entry, 1976, self.args, model=load_packaged_router())
        regulation, evidence = dataset.build({"bpk_id": 42, "files": [file]}, None)
        self.assertEqual(file["pages"][0]["status"], "auto_accepted")
        self.assertEqual(regulation["pages"][0]["quality"], "no_problem_found")
        self.assertEqual(evidence[0]["office_visuals"], [
            {"kind": "image", "width_mm": 20, "height_mm": 19.05, "may_contain_unread_text": False}])

    def test_nested_tables_keep_the_parent_text_order_and_child_cells(self):
        body = """<table:table><table:table-row><table:table-cell>
            <text:p>Sebelum</text:p>
            <table:table><table:table-row>
                <table:table-cell><text:p>Jenis Unik</text:p></table:table-cell>
                <table:table-cell><text:p>Tarif</text:p></table:table-cell>
            </table:table-row></table:table>
            <text:p>Sesudah</text:p>
        </table:table-cell></table:table-row></table:table>"""
        blocks, _, _, _ = read_flat_odf(odf(body), spreadsheet=False)
        self.assertEqual(blocks[0]["text"], "Sebelum\nJenis Unik | Tarif\nSesudah")
        self.assertEqual(export.table_grid({**blocks[1]["table"], "columns": 2}), [["Jenis Unik", "Tarif"]])
        entry = self.make_rtf()
        with patch.object(office, "convert", return_value=odf(body)):
            file = convert_file(entry, 1976, self.args, model=load_packaged_router())
        page = file["pages"][0]
        self.assertEqual(page["candidates"]["libreoffice"]["text"], blocks[0]["text"])
        regulation, _ = dataset.build({"bpk_id": 42, "files": [file]}, None)
        self.assertEqual(regulation["text"].count("Jenis Unik"), 1)
        self.assertEqual([table.get("nested", False) for table in regulation["tables"]], [False, True])
        self.assertEqual(regulation["tables"][0]["rows"][0][0]["text"], "Sebelum\nJenis Unik | Tarif\nSesudah")
        self.assertLess(regulation["text"].index("Jenis Unik"), regulation["text"].index("Sesudah"))
        self.assertIn(f"42:{regulation['tables'][1]['id']}:r1",
                      [chunk["id"] for chunk in export.regulation_chunks(regulation)])

    def test_writer_master_page_text_stays_in_the_candidate_outside_the_body(self):
        body = odf("<text:p>Pasal 1</text:p>").replace(b"<office:body>", b"""
            <office:master-styles><style:master-page>
                <style:header><text:p>Judul</text:p></style:header>
                <style:footer><text:p>Catatan <text:page-number>3</text:page-number></text:p></style:footer>
            </style:master-page></office:master-styles><office:body>""")
        entry = self.make_rtf()
        with patch.object(office, "convert", return_value=body):
            page = office.read_document(self.root / f"{entry['id']}.rtf", entry)
        raw = page["candidates"]["libreoffice"]
        self.assertEqual(raw["text"], "Pasal 1")
        self.assertEqual(raw["blocks"], [{"label": "Text", "text": "Pasal 1"}])
        self.assertEqual(raw["print_furniture"], [
            {"label": "Text", "role": "header", "text": "Judul"},
            {"label": "Text", "role": "footer", "text": "Catatan"},
        ])

    def test_spreadsheet_omits_nonprinting_external_caches(self):
        body = """<table:table table:name="Lembar" table:print="false">
            <table:table-row><table:table-cell><text:p>Isi</text:p></table:table-cell></table:table-row>
        </table:table><table:table table:name="Cache" table:print="false">
            <table:table-source table:table-name="Lain"/>
            <table:table-row><table:table-cell><text:p>Isi lain</text:p></table:table-cell></table:table-row>
        </table:table>"""
        blocks, flags, _, _ = read_flat_odf(odf(body, kind="spreadsheet"), spreadsheet=True)
        self.assertEqual([block["text"] for block in blocks], ["Lembar", "Isi"])
        self.assertEqual(flags, {"office_external_content_omitted"})

    def test_numeric_numbering_can_start_or_restart_at_zero(self):
        body = """<text:list text:style-name="L">
            <text:list-item><text:p>Awal</text:p></text:list-item>
            <text:list-item><text:p>Kedua</text:p></text:list-item>
            <text:list-item text:start-value="0"><text:p>Ulang</text:p></text:list-item>
        </text:list>"""
        style = """<text:list-style style:name="L">
            <text:list-level-style-number text:level="1" text:start-value="0"
                style:num-format="1" style:num-suffix="."/>
        </text:list-style>"""
        blocks, flags, _, _ = read_flat_odf(odf(body, style), spreadsheet=False)
        self.assertEqual([block["text"] for block in blocks], ["0. Awal", "1. Kedua", "0. Ulang"])
        self.assertFalse(flags)

    def test_nested_wrapper_advances_its_level_without_printing_a_label(self):
        body = """<text:list text:style-name="L">
            <text:list-item><text:p>Awal</text:p><text:list>
                <text:list-item><text:list><text:list-item><text:p>Dalam</text:p></text:list-item></text:list></text:list-item>
                <text:list-item><text:p>Kedua</text:p></text:list-item>
            </text:list></text:list-item>
        </text:list><text:list text:style-name="L" text:continue-numbering="true">
            <text:list-item><text:list><text:list-item><text:p>Ketiga</text:p></text:list-item></text:list></text:list-item>
        </text:list><text:list text:style-name="L" text:continue-numbering="true">
            <text:list-item><text:p>Lanjut</text:p></text:list-item>
        </text:list>"""
        style = NUMBERING.replace('style:name="Law"', 'style:name="L"').replace("</text:list-style>", """
            <text:list-level-style-number text:level="3" style:num-format="1" style:num-suffix="."/>
        </text:list-style>""")
        blocks, flags, _, _ = read_flat_odf(odf(body, style), spreadsheet=False)
        self.assertEqual([block["text"] for block in blocks],
                         ["(1) Awal", "1. Dalam", "b. Kedua", "c. Ketiga", "(2) Lanjut"])
        self.assertFalse(flags)

    def test_nested_wrappers_keep_continued_deeper_numbers(self):
        body = """<text:list text:style-name="Law" xml:id="first">
            <text:list-item><text:list><text:list-item><text:list>
                <text:list-item><text:p>Awal</text:p></text:list-item>
            </text:list></text:list-item></text:list></text:list-item>
        </text:list><text:list text:style-name="Law" text:continue-list="first" xml:id="second">
            <text:list-item><text:list><text:list-item><text:list>
                <text:list-item><text:p>Lanjut</text:p></text:list-item>
            </text:list></text:list-item></text:list></text:list-item>
        </text:list><text:list text:style-name="Law" text:continue-list="second">
            <text:list-item><text:list><text:list-item><text:p>Kedua</text:p></text:list-item></text:list></text:list-item>
        </text:list>"""
        style = NUMBERING.replace("</text:list-style>", """
            <text:list-level-style-number text:level="3" style:num-format="1" style:num-suffix="."/>
        </text:list-style>""")
        blocks, flags, _, _ = read_flat_odf(odf(body, style), spreadsheet=False)
        self.assertEqual([block["text"] for block in blocks], ["1. Awal", "2. Lanjut", "b. Kedua"])
        self.assertFalse(flags)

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
        entry = {"format": "docx", "archive_url": "https://archive.org/download/item/pp_18_1976.docx"}
        with patch.object(office, "convert", return_value=odf("<text:p>Pasal 1</text:p>")):
            page = office.read_document(source, entry)
        self.assertEqual(page["office_visuals"], [{"kind": "unknown", "width_mm": None, "height_mm": None}])
        self.assertEqual(office_judge.doubts(page),
                         ["office_external_content_omitted", "office_picture_may_contain_unread_text"])

    def test_unread_office_file_does_not_get_a_printed_page_number(self):
        entry = self.make_rtf()
        with patch.object(office, "convert", return_value=odf("")):
            file = convert_file(entry, 1976, self.args, model=load_packaged_router())
        regulation, evidence = dataset.build({"bpk_id": 42, "files": [file]}, None)
        self.assertIn("[Dokumen tidak terbaca]", regulation["text"])
        self.assertEqual(evidence[0]["quality"], "unread")
        self.assertEqual([doubt["reason"] for doubt in evidence[0]["doubts"]], ["office_no_extractable_text"])

    def odt(self, content=WRITER, doctype=b""):
        """An ODT package whose styles.xml and content.xml hold the two halves of a flat document."""
        namespaces = " ".join(f'xmlns:{name}="{uri}"' for name, uri in NS.items() if name != "xml")
        body = content.split(b"<office:body>", 1)[1].rsplit(b"</office:body>", 1)[0]
        path = self.root / "out.odt"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("styles.xml", f'<office:document-styles {namespaces}><office:styles/>'
                             f'</office:document-styles>'.encode())
            archive.writestr("content.xml", doctype + f'<office:document-content {namespaces}>'.encode()
                             + b"<office:body>" + body + b"</office:body></office:document-content>")
        return path.read_bytes()

    def test_word_file_falls_back_to_onlyoffice_and_says_so(self):
        source = self.root / "pp_18_1976.rtf"
        source.write_bytes(b"{\\rtf1 Test}")
        entry = {"format": "rtf", "archive_url": "https://archive.org/download/item/pp_18_1976.rtf"}
        timeout = subprocess.TimeoutExpired(["libreoffice"], 90)
        with patch.object(office, "convert", side_effect=timeout), \
                patch.object(office, "convert_x2t", return_value=office.flat_odf(self.odt())) as fallback:
            page = office.read_document(source, entry)
        fallback.assert_called_once_with(source, "rtf")
        self.assertEqual(page["selected_engine"], "onlyoffice_x2t")
        self.assertEqual(list(page["candidates"]), ["onlyoffice_x2t"])
        self.assertEqual(page["quality"]["fallback_from"], "libreoffice")
        self.assertEqual(page["quality"]["fallback_reason"], "LibreOffice conversion timed out after 90 s")
        self.assertIn("office_converter_fallback", office_judge.doubts(page))
        self.assertIn("Pasal 1", page["candidates"]["onlyoffice_x2t"]["text"])
        view = dict(page)
        set_view("pp_18_1976", view)
        self.assertEqual(view["markdown"], page["candidates"]["onlyoffice_x2t"]["text"])
        self.assertTrue(view["blocks"])
        before = json.loads(json.dumps(view))
        reroute_file({"id": "pp_18_1976", "pages": [view]}, load_packaged_router())
        self.assertEqual(view, before)

    def test_libreoffice_is_not_replaced_when_it_works_and_spreadsheets_never_fall_back(self):
        source = self.root / "pp_18_1976.rtf"
        source.write_bytes(b"{\\rtf1 Test}")
        entry = {"format": "rtf", "archive_url": "https://archive.org/download/item/pp_18_1976.rtf"}
        with patch.object(office, "convert", return_value=WRITER), \
                patch.object(office, "convert_x2t", side_effect=AssertionError("fallback used")):
            page = office.read_document(source, entry)
        self.assertEqual(page["selected_engine"], "libreoffice")
        self.assertNotIn("fallback_from", page["quality"])
        sheet = self.root / "sheet.xls"
        sheet.write_bytes(bytes.fromhex("d0cf11e0a1b11ae1") + b"0" * 16)
        with patch.object(office, "convert", side_effect=ValueError("LibreOffice conversion failed: exit 137")), \
                patch.object(office, "convert_x2t", side_effect=AssertionError("fallback used")), \
                self.assertRaisesRegex(ValueError, "exit 137"):
            office.read_document(sheet, {"format": "xls", "archive_url": "https://archive.org/download/item/s.xls"})

    def test_both_converters_failing_reports_both(self):
        source = self.root / "x.rtf"
        source.write_bytes(b"{\\rtf1 Test}")
        with patch.object(office, "convert", side_effect=ValueError("LibreOffice conversion failed: exit 137")), \
                patch.object(office, "convert_x2t", side_effect=ValueError("OnlyOffice conversion failed: exit 1")), \
                self.assertRaisesRegex(ValueError, "exit 137.*OnlyOffice fallback: .*exit 1"):
            office.read_document(source, {"format": "rtf", "archive_url": "https://archive.org/download/item/x.rtf"})

    def test_flat_odf_joins_styles_and_content_and_refuses_a_dtd(self):
        blocks, _, _, _ = read_flat_odf(office.flat_odf(self.odt()), False)
        self.assertEqual(blocks[0]["text"], "Pasal 1")
        with self.assertRaisesRegex(ValueError, "DTD"):
            office.flat_odf(self.odt(doctype=b"<!DOCTYPE d [<!ENTITY x SYSTEM 'file:///secret'>]>"))
        with patch.object(office, "MEMBER_LIMIT", 16), self.assertRaisesRegex(ValueError, "exceeds"):
            office.flat_odf(self.odt())
        with self.assertRaisesRegex(ValueError, "invalid OnlyOffice output"):
            office.flat_odf(b"not a zip")

    @unittest.skipUnless(shutil.which("bwrap") and shutil.which("prlimit") and Path(office.X2T).is_file(),
                         "x2t, bubblewrap and prlimit are not installed")
    def test_x2t_reads_a_docx_in_the_sandbox(self):
        source = self.root / "pasal.docx"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
            archive.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
            archive.writestr("word/document.xml", '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Pasal 1 Tarif Rp 500</w:t></w:r></w:p></w:body></w:document>')
        blocks, _, _, _ = read_flat_odf(office.convert_x2t(source, "docx"), False)
        self.assertIn("Pasal 1 Tarif Rp 500", [block["text"] for block in blocks])

    def test_resume_upgrades_office_and_preserves_a_finished_pdf(self):
        office_entry = self.make_rtf()
        pdf = {**office_entry, "id": "pp_18_1976_2", "format": "pdf",
               "archive_url": "https://archive.org/download/item/pp_18_1976_2.pdf"}
        pdf_page = {"page": 1, "tier": 1, "selected_engine": "poppler", "status": "auto_accepted", "quality": {},
                    "source_url": pdf["archive_url"] + "#page=1", "candidates": {"poppler": {"text": "PDF text"}}}
        saved_pdf = {**pdf, "status": "processed", "page_count": 1, "pages": [pdf_page]}
        annotate(saved_pdf)
        saved_office = {
            **office_entry, "status": "unsupported", "page_count": None, "pages": [],
        }
        header = conversion_header(42, "indra-ocr 1.3.1")
        old_record = {**header, "files": [saved_office, saved_pdf]}
        summarize(old_record)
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
                patch.object(conversion, "route_file", side_effect=AssertionError("PDF re-read")):
            _, record = convert_group(header, entries, self.args, None)
        converter.assert_called_once()
        self.assertEqual(record["files"][1], saved_pdf)
        store.upsert_regulation(record)
        self.assertEqual(tiered.reuse(store, header, entries, path)[0], "needs_review")

    def make_rtf(self):
        path = self.root / "pp_18_1976.rtf"
        path.write_bytes(b"{\\rtf1 Test}")
        return {"id": path.stem, "format": "rtf", "bpk_id": 42, "sha256": file_hash(path),
                "bpk_filename": path.name, "bpk_detail_url": "https://peraturan.bpk.go.id/Details/42",
                "archive_url": "https://archive.org/download/item/pp_18_1976.rtf"}
