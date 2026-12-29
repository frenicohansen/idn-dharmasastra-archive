import contextlib
import csv
import gzip
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.publish import dataset
from idn_dharmasastra_archive.ocr.structure import text
from idn_dharmasastra_archive.ocr.structure.heading_model import HeadingModel

QUALITY = {"route": "accept_native", "reasons": [], "metrics": {}}
FILL = "yang diatur menurut ketentuan peraturan ini di seluruh wilayah daerah"   # makes a printed line full


def digital(number, body, status="auto_accepted"):
    return {"page": number, "source_url": f"https://archive.org/x.pdf#page={number}", "raster_axis_coverage": 0.0,
            "candidates": {"poppler": {"text": body}}, "tier": 1, "selected_engine": "poppler",
            "status": status, "quality": QUALITY}


def scanned(number, blocks, status="auto_accepted"):
    """``blocks``: (label, markdown, [(line text, x0, y0, x1)]); a line is 40 pixels high."""
    lines = [{"text": t, "conf": 0.99, "box": [x0, y0, x1, y0 + 40]} for _, _, ls in blocks for t, x0, y0, x1 in ls]
    made = [{"label": label, "text": "\n".join(l[0] for l in ls),
             "bbox": [min(l[1] for l in ls), min(l[2] for l in ls), max(l[3] for l in ls), max(l[2] for l in ls) + 40]}
            for label, _, ls in blocks]
    page = digital(number, "", status)
    page.update(tier=2, selected_engine="indra_tiny", raster_axis_coverage=1.0,
                candidates={"poppler": {"text": ""}, "indra_tiny": {
                    "markdown": "\n\n".join(body for _, body, _ in blocks), "lines": lines, "blocks": made}})
    return page


def plain(lines, label="Text"):
    return label, "\n".join(l[0] for l in lines), lines


def record(*pages, bpk_id=7, file_id="pp_7_2001"):
    file = {"id": file_id, "bpk_id": bpk_id, "bpk_detail_url": "d", "bpk_url": "b", "bpk_filename": "n.pdf",
            "archive_url": "https://archive.org/x.pdf", "sha256": "0", "format": "pdf", "part": 1,
            "page_count": len(pages), "pages": list(pages), "outline": [], "table_links": [], "status": "complete"}
    return {"schema_version": 2, "bpk_id": bpk_id, "files": [file]}


def build(*pages, facts=None):
    return dataset.build(record(*pages), facts)


def kinds(regulation):
    return [(node["type"], node.get("number", "")) for node in regulation["structure"][1:]]


def doubts(evidence):
    return [row["doubts"] for row in evidence]


class TextLayer(unittest.TestCase):
    def test_native_image_body_changes_only_page_quality_and_evidence(self):
        body = "Rincian untuk lampiran " * 12
        page = digital(1, body)
        clear, _ = build(page)
        page["pdf_facts_v1"] = {"ink_all": 0.02, "ink_layer": 0.018, "ink_out": 0.018, "ink": "0" * 192}
        doubtful, evidence = build(page)
        self.assertEqual(clear["text"], doubtful["text"])
        self.assertEqual(clear["structure"], doubtful["structure"])
        self.assertEqual("doubtful", evidence[0]["quality"])
        self.assertIn("image_body_unread", evidence[0]["doubts"])

    def test_a_legacy_raster_needs_facts_to_clear_its_sparse_text_layer(self):
        page = digital(1, "Naskah ditutup pada hari ini.")
        page["raster_axis_coverage"] = 0.12
        before, evidence = build(page)
        self.assertEqual("doubtful", evidence[0]["quality"])
        self.assertIn("image_body_unverified", evidence[0]["doubts"])
        page["pdf_facts_v1"] = {"ink_all": 0.004, "ink_layer": 0.0, "ink_out": 0.0, "ink": "0" * 192}
        after, evidence = build(page)
        self.assertEqual("no_problem_found", evidence[0]["quality"])
        self.assertEqual(before["text"], after["text"])

    def test_learned_heading_adds_review_evidence_without_editing_text(self):
        class FixtureModel(HeadingModel):
            thresholds = {"bagian": 0.9}

            def __init__(self):
                pass

            def score(self, row):
                return ("bagian", 0.99) if row.text == "Haginn Keduq" else ("none", 1.0)

        source = scanned(1, [plain([("Bagian Kesatu", 240, 100, 430)], "Section-Header"),
                             plain([("Haginn Keduq", 240, 300, 410)], "Section-Header"),
                             plain([("Bagian Ketiga", 240, 500, 425)], "Section-Header")])
        before, _ = build(source)
        after, evidence = dataset.build(record(source), None, model=FixtureModel(), in_structure=True)
        self.assertEqual(after["text"], before["text"])
        [added] = [node for node in after["structure"] if node.get("status") == "needs_review"]
        self.assertEqual(after["text"][added["start"]:added["end"]], "Haginn Keduq")
        self.assertEqual(added["number_as_read"], "Keduq")
        self.assertEqual(added["review"]["number_implied_by_sequence"], 2)
        self.assertIn("heading_found_by_model", evidence[0]["doubts"])
        self.assertEqual([hint["text"] for hint in evidence[0]["possible_missed_headings"]], ["Haginn Keduq"])

    def test_learned_heading_is_by_default_only_a_hint_on_its_page(self):
        class FixtureModel(HeadingModel):
            thresholds = {"bagian": 0.9}

            def __init__(self):
                pass

            def score(self, row):
                return ("bagian", 0.99) if row.text == "Haginn Keduq" else ("none", 1.0)

        source = scanned(1, [plain([("Bagian Kesatu", 240, 100, 430)], "Section-Header"),
                             plain([("Haginn Keduq", 240, 300, 410)], "Section-Header"),
                             plain([("Bagian Ketiga", 240, 500, 425)], "Section-Header")])
        before, before_evidence = build(source)
        after, evidence = dataset.build(record(source), None, model=FixtureModel())
        self.assertEqual(after, before)
        self.assertEqual(before_evidence[0]["possible_missed_headings"], [])
        self.assertEqual(evidence[0]["doubts"], before_evidence[0]["doubts"])
        self.assertEqual(evidence[0]["quality"], before_evidence[0]["quality"])
        [hint] = evidence[0]["possible_missed_headings"]
        self.assertEqual((hint["kind"], hint["score"], hint["text"], hint["number_implied_by_sequence"]),
                         ("bagian", 0.99, "Haginn Keduq", 2))
        self.assertEqual(hint["line"], 1)
        self.assertTrue(hint["block_id"].endswith(":b2"))
        self.assertEqual({key: value for key, value in evidence[0].items() if key != "possible_missed_headings"},
                         {key: value for key, value in before_evidence[0].items() if key != "possible_missed_headings"})

    def test_wide_word_gaps_of_justified_lines_are_not_a_table(self):
        body = "\n".join((
            "Pemerintah    daerah menyelenggarakan urusan pemerintahan yang menjadi",
            "kewenangannya sesuai     dengan peraturan perundang-undangan yang ada",
            "serta  melaksanakan pembinaan    dan pengawasan atas penyelenggaraan",
            "pemerintahan daerah    yang dilakukan oleh satuan kerja di wilayahnya",
            "dengan tetap memperhatikan     ketentuan yang diatur dalam peraturan."))
        regulation, _ = build(digital(1, body))
        self.assertEqual([], regulation["tables"])
        self.assertEqual(" ".join(body.split()), regulation["text"])

    def test_justified_lines_with_gaps_that_line_up_make_the_page_doubtful(self):
        _, evidence = build(digital(1, "\n".join((
            "   provinsi;", "b. menyelenggarakan  pengelolaan     sampah    skala",
            "   kabupaten/kota sesuai dengan     norma, standar,", "   prosedur, dan kriteria yang      ditetapkan oleh",
            "   Pemerintah;"))))
        self.assertEqual([["columns_or_sentences"]], doubts(evidence))

    def test_title_in_spread_capitals_is_not_a_table(self):
        regulation, _ = build(digital(1, "\n".join((
            "Menetapkan : UNDANG-UNDANG            TENTANG      PENETAPAN         ATURAN",
            "          UNDANG        DARURAT        UNTUK      MEMPERPANJANG        WAKTU",
            "          BERLAKUNYA ATURAN HUKUMAN TERMAKSUD DALAM",
            "          PASAL     3   AYAT     2    ORDONANSI      YANG       LAMA       UNTUK",
            "          INDONESIA SEBAGAI UNDANG-UNDANG."))))
        self.assertEqual([], regulation["tables"])

    def test_printed_columns_stay_columns(self):
        body = "\n".join((
            "No    Uraian tarif retribusi      Satuan       Besaran", "1     Pelayanan pasar             per hari     12.000",
            "2     Pelayanan parkir            per jam      13.500", "3     Pelayanan terminal          per bulan    14.250",
            "4     Pelayanan pemakaman         per makam    15.750"))
        regulation, _ = build(digital(1, body))
        self.assertEqual(1, len(regulation["tables"]))
        self.assertIn("2     Pelayanan parkir            per jam      13.500", regulation["text"])

    def test_row_with_a_label_over_many_lines_stays_in_its_table(self):
        rows = ["No    Uraian tarif retribusi      Satuan       Besaran"]
        for n, wrapped in ((1, 0), (2, 0), (3, 0), (4, 0), (5, 5), (6, 5)):
            rows.append(f"{n}     Pelayanan pasar             per hari     12.{n}00")
            rows.extend(["      untuk umum"] * wrapped)
        body = "\n".join(rows)
        regulation, _ = build(digital(1, body + "\n\nKetentuan ini berlaku."))
        self.assertEqual(1, len(regulation["tables"]))
        self.assertEqual(f"```\n{body}\n```\n\nKetentuan ini berlaku.", regulation["text"])

    def test_label_and_its_text_after_a_colon_are_not_a_table(self):
        regulation, _ = build(digital(1, "\n".join((
            "Menimbang  :    bahwa untuk memperpanjang lagi waktu berlakunya", "                peraturan itu;",
            "Mengingat  :    Pasal 3 peraturan yang lama;", "Mendengar  :    Dewan Menteri dalam rapatnya;",
            "Menetapkan :    PERATURAN TENTANG WAKTU"))))
        self.assertEqual([], regulation["tables"])
        self.assertIn("waktu berlakunya peraturan itu;", regulation["text"])

    def test_entries_of_a_list_with_amounts_stay_apart(self):
        regulation, _ = build(digital(1, "\n".join((
            "Penerimaan dari pengangkutan ........ 300.000", "Uang pemeriksaan hewan .............. 415.000"))))
        self.assertEqual(2, len(regulation["text"].split("\n\n")))

    def test_amounts_side_by_side_outside_a_table_make_the_page_doubtful(self):
        _, evidence = build(digital(1, "Tanah 1.100.000 950.000 dan seterusnya."))
        self.assertEqual([["figures_without_table"]], doubts(evidence))

    def test_quoted_and_letter_spaced_headings_are_headings(self):
        regulation, _ = build(digital(1, "\n".join((
            "                         B A B  I", "", '                        "Pasal 1', "",
            "Izin diberikan oleh bupati."))))
        self.assertEqual([("bab", "I"), ("pasal", "1")], kinds(regulation))

    def test_reference_at_a_line_start_is_not_a_clause(self):
        regulation, evidence = build(digital(1, "\n".join((
            "                              Pasal 4", "",
            "(1) Izin diberikan oleh bupati kepada setiap orang yang memohonnya itu.", "",
            f"(2) Permohonan {FILL} pada ayat", "    (1) diajukan secara tertulis.", "",
            "(3) Izin berlaku untuk lima tahun."))))
        self.assertEqual([("pasal", "4"), ("ayat", "1"), ("ayat", "2"), ("ayat", "3")], kinds(regulation))
        self.assertIn("pada ayat (1) diajukan secara tertulis.", regulation["text"])
        self.assertEqual([[]], doubts(evidence))

    def test_skipped_clause_or_article_makes_the_page_doubtful(self):
        article = "                    Pasal {}\n\n(1) Satu berlaku di sini.\n\n({}) Dua berlaku di sini.\n\n"
        self.assertEqual([[]], doubts(build(digital(1, article.format(1, 2)))[1]))
        self.assertEqual([["clause_number_skipped"]], doubts(build(digital(1, article.format(1, 3)))[1]))
        _, evidence = build(digital(1, article.format(1, 2) + article.format(3, 2)))
        self.assertEqual([["article_number_skipped"]], doubts(evidence))
        self.assertEqual("doubtful", evidence[0]["quality"])

    def test_a_misread_article_heading_needs_the_number_and_a_witness_not_a_known_spelling(self):
        article = "                    {}\n\nIzin diberikan oleh bupati kepada pemohon.\n\n"
        regulation, _ = build(digital(1, article.format("Pasal 1") + article.format("Xqzal 2") + article.format("Pasal 3")))
        self.assertEqual([("pasal", "1"), ("pasal", "2"), ("pasal", "3")], kinds(regulation))
        self.assertIn("Xqzal 2", regulation["text"])
        regulation, _ = build(digital(1, article.format("Pasal 1") + article.format("Gambar 2") + article.format("Pasal 2")))
        self.assertEqual([("pasal", "1"), ("pasal", "2")], kinds(regulation))

    def test_misread_article_shape_number_and_witness(self):
        for line, expected, next_article, found in (
            ("Paeal 29", 29, 30, True), ("Paeal 29", 29, 32, True), ("Paeal 29", 29, 33, False),
            ("Paeal 29", 29, None, False), ("Paeal 30", 29, 30, False), ("Ayat (3)", 3, 4, False),
            ("Pasal 33…", 33, None, True), ("Pasal28", 28, None, True), ("Gambar 1.", 1, 1, False),
            ("Angka 2 yang", 2, 3, False),
        ):
            with self.subTest(line=line):
                self.assertEqual(found, text.misread_article(line, expected, next_article) is not None)

    def test_letter_l_read_as_a_one_makes_the_page_doubtful(self):
        items = "\n".join(f"{mark}. barang {mark}{mark};" for mark in "abcdefghijk1")
        _, evidence = build(digital(1, "                    Pasal 1\n\nBarang itu adalah:\n" + items))
        self.assertEqual([["clause_number_skipped"]], doubts(evidence))

    def test_number_with_an_unread_digit_makes_the_page_doubtful(self):
        _, evidence = build(digital(1, "Peraturan Daerah Nomor 7/Pd/?4 dicabut."))
        self.assertEqual([["unreadable_number"]], doubts(evidence))

    def test_two_readers_that_disagree_on_a_number_make_the_page_doubtful_and_both_values_stay(self):
        lines = [("Keputusan Menteri Nomor 107/Menkes/SK/XII/1995", 100, 100, 1500), (f"Tentang {FILL}", 100, 160, 1500)]
        page = scanned(1, [plain(lines)])
        _, quiet = build(page)
        self.assertEqual([[]], doubts(quiet))
        self.assertIsNone(quiet[0]["second_reading"])
        page["second_reading"] = {"engine": "pp_ocrv5_latin_mobile", "model_sha256": "abc", "lines": {
            "0": {"text": "Keputusan Menteri Nomor 107/Menkes/SK/XI/1995", "conf": 0.97}}}
        regulation, evidence = build(page)
        self.assertEqual([["two_readers_disagree_on_a_number"]], doubts(evidence))
        self.assertEqual("doubtful", evidence[0]["quality"])
        self.assertIn("107/Menkes/SK/XII/1995", regulation["text"])
        shown = evidence[0]["second_reading"]
        self.assertEqual(["0"], list(shown["lines"]))
        self.assertEqual([(0, "Keputusan Menteri Nomor 107/Menkes/SK/XII/1995", "Keputusan Menteri Nomor 107/Menkes/SK/XI/1995")],
                         [(d["line"], d["indra"], d["second"]) for d in shown["disagreements"]])

    def test_second_reading_that_agrees_on_the_numbers_leaves_the_page_alone(self):
        page = scanned(1, [plain([("Nomor 5 Tahun 1974 tentang Pokok", 100, 100, 1500)])])
        page["second_reading"] = {"engine": "pp_ocrv5_latin_mobile", "model_sha256": "abc", "lines": {
            "0": {"text": "Nomor 5 Tahun 1974 tentang Pokck", "conf": 0.9}}}
        _, evidence = build(page)
        self.assertEqual([[]], doubts(evidence))
        self.assertEqual([], evidence[0]["second_reading"]["disagreements"])

    def test_letterhead_page_number_and_catchword_are_removed_and_kept_as_evidence(self):
        def page(n, body, foot=""):
            return digital(n, f"                    PRESIDEN\n               REPUBLIK INDONESIA\n\n"
                              f"                      - {n} -\n\n{body}\n\n{foot}")
        regulation, evidence = build(
            page(1, "Peraturan ini mengatur izin usaha.", " " * 40 + "Bupati …"),
            page(2, "Bupati memberi izin usaha."), page(3, "Peraturan ini berlaku sejak diundangkan."))
        self.assertEqual("Peraturan ini mengatur izin usaha.\n\nBupati memberi izin usaha.\n\n"
                         "Peraturan ini berlaku sejak diundangkan.", regulation["text"])
        self.assertEqual({"PRESIDEN", "REPUBLIK INDONESIA", "- 1 -", "Bupati …"},
                         {row["text"] for row in evidence[0]["removed"]})

    def test_penjelasan_is_a_division_with_its_own_articles(self):
        regulation, _ = build(
            digital(1, "                    Pasal 1\n\nPeraturan ini berlaku."),
            digital(2, "                   PENJELASAN\n                      ATAS\n\n                    Pasal 1\n\nCukup jelas."))
        nodes = regulation["structure"]
        self.assertEqual(["file", "pasal", "penjelasan", "pasal"], [node["type"] for node in nodes])
        self.assertEqual("pp_7_2001/penjelasan", nodes[3]["parent"])
        self.assertEqual("pp_7_2001/penjelasan/pasal-1", nodes[3]["id"])
        for node in nodes:
            self.assertLess(node["start"], node["end"])
        self.assertTrue(regulation["text"][nodes[1]["start"]:nodes[1]["end"]].startswith("##### Pasal 1\n"))

    def test_penjelasan_starts_in_mid_page_when_its_title_lines_are_centred(self):
        def middle(line):
            return line.center(70).rstrip()
        regulation, _ = build(digital(1, "\n".join((
            middle("Pasal 9"), "", *[f"{FILL}." for _ in range(6)], "",
            middle("PENJELASAN"), middle("ATAS"), middle("PERATURAN PEMERINTAH"), middle("NOMOR 7 TAHUN 2001"), "",
            f"{FILL}."))))
        self.assertIn("penjelasan", [kind for kind, _ in kinds(regulation)])

    def test_a_title_line_that_goes_on_after_the_word_is_a_heading_a_sentence_is_not(self):
        for line in ("PENJELASAN UMUM.", "PENJELASAN PASAL DEMI PASAL", "LAMPIRAN I : PERATURAN MENTERI DALAM NEGERI",
                     "LAMPIRAN : Peraturan Daerah Tingkat I Kalimantan Barat"):
            self.assertIsNotNone(text.heading(line), line)
        for line in ("Penjelasan pasal demi pasal kiranya tidak diperlukan.", "Lampiran II Undang-undang ini.",
                     "lampiran A-1, A-2, A-3 dan A-4."):
            self.assertIsNone(text.heading(line), line)

    def test_a_heading_after_a_closing_quotation_mark_is_a_heading(self):
        regulation, _ = build(digital(1, "\n".join((
            f"{FILL}.\u201d", "", "                   Paragraf 5", "                  Pemberhentian",
            "                      Pasal 29", "", "Isi pasal ini."))))
        self.assertEqual([("paragraf", "5"), ("pasal", "29")], kinds(regulation))

    def test_a_heading_left_at_the_foot_is_a_heading_not_a_catchword(self):
        regulation, _ = build(
            digital(1, "\n".join(("                      Pasal 11", "", f"{FILL}.", "", "                      Pasal 12", "", "7"))),
            digital(2, "\n".join(("                      Pasal 13", "", f"{FILL}."))))
        self.assertEqual([("pasal", "11"), ("pasal", "12"), ("pasal", "13")], kinds(regulation))

    def test_a_catchword_printed_above_its_own_heading_is_removed(self):
        regulation, evidence = build(digital(1, "\n".join((
            "                    Pasal 9 \u2026", "", "                    Pasal 9", "", f"{FILL}."))))
        self.assertEqual([("pasal", "9")], kinds(regulation))
        self.assertEqual([("Pasal 9 \u2026", "catchword_of_next_page")],
                         [(row["text"], row["why"]) for row in evidence[0]["removed"]])

    def test_page_spans_cut_the_text_of_the_page(self):
        regulation, _ = build(digital(1, "Kalimat pertama."), digital(2, "Kalimat kedua."))
        self.assertEqual(["Kalimat pertama.", "Kalimat kedua."],
                         [regulation["text"][page["start"]:page["end"]].strip() for page in regulation["pages"]])


class Amends(unittest.TestCase):
    def test_bpk_relations_say_it_and_unknown_stays_unknown(self):
        self.assertIs(dataset.amends({"relations": {"Mengubah": [{"bpk_id": 1}], "Mencabut": []}}), True)
        self.assertIs(dataset.amends({"relations": {"Mencabut": [{"bpk_id": 1}]}}), False)
        self.assertIsNone(dataset.amends({"relations": None}))
        self.assertIsNone(dataset.amends(None))


class Scan(unittest.TestCase):
    def test_block_printed_above_another_comes_first(self):
        low = plain([("Kalimat bawah yang panjang sekali untuk satu baris penuh.", 100, 800, 2000)])
        high = plain([("Kalimat atas yang panjang sekali untuk satu baris penuh.", 100, 200, 2000)])
        regulation, _ = build(scanned(1, [low, high]))
        self.assertLess(regulation["text"].index("atas"), regulation["text"].index("bawah"))

    def test_nested_blocks_keep_every_line_in_printed_order(self):
        labels = ["Garis pertama.", "Garis kedua.", "Garis ketiga.", "Garis keempat.", "Garis kelima."]
        lines = [(label, 100, 200 + 80 * i, 800) for i, label in enumerate(labels)]
        outer = plain([lines[0], lines[4]])
        inner = plain([lines[1], lines[3]])
        middle = plain([lines[2]])
        regulation, _ = build(scanned(1, [outer, middle, inner]))
        self.assertEqual(" ".join(labels), " ".join(regulation["text"].split()))

    def test_sentences_in_a_table_block_are_text(self):
        lines = [("Pemerintah daerah menyelenggarakan urusan pemerintahan yang menjadi", 100, 200, 2000),
                 ("kewenangannya sesuai dengan peraturan perundang-undangan yang ada", 100, 260, 2000),
                 ("serta melaksanakan pembinaan atas penyelenggaraan pemerintahan.", 100, 320, 1900)]
        markup = "<table>" + "".join(f"<tr><td>{l[0]}</td></tr>" for l in lines) + "</table>"
        regulation, _ = build(scanned(1, [("Table", markup, lines)]))
        self.assertEqual([], regulation["tables"])
        self.assertIn("yang menjadi kewenangannya sesuai", regulation["text"])

    def test_real_table_keeps_its_cells(self):
        cells = [("No", "Uraian", "Tarif"), ("1", "Parkir", "2.000"), ("2", "Pasar", "3.000")]
        lines = [(cell, 100 + 700 * c, 200 + 100 * r, 400 + 700 * c)
                 for r, row in enumerate(cells) for c, cell in enumerate(row)]
        markup = "<table>" + "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in cells) + "</table>"
        regulation, evidence = build(scanned(1, [("Table", markup, lines)]))
        self.assertIn("| 2 | Pasar | 3.000 |", regulation["text"])
        self.assertEqual(3, regulation["tables"][0]["columns"])
        self.assertEqual([[]], doubts(evidence))

    def test_page_the_reader_doubts_stays_doubtful(self):
        page = scanned(1, [plain([("Kalimat yang diragukan.", 100, 200, 900)])], status="needs_review")
        regulation, evidence = build(page)
        self.assertEqual(["reader_check"], evidence[0]["doubts"])
        self.assertEqual(1, regulation["quality"]["pages_doubtful"])

    def test_ocr_only_clears_the_image_body_doubt_when_it_covers_the_ink(self):
        page = scanned(1, [plain([("Rincian lampiran.", 100, 200, 900)])])
        page["pdf_facts_v1"] = {"ink_all": 0.024, "ink_layer": 0.020, "ink_out": 0.012, "ink": "0" * 192}
        before, evidence = build(page)
        self.assertIn("image_body_partly_unread", evidence[0]["doubts"])
        self.assertEqual("doubtful", evidence[0]["quality"])
        page["pdf_facts_v1"]["ink_out"] = 0.001
        after, evidence = build(page)
        self.assertEqual("no_problem_found", evidence[0]["quality"])
        self.assertEqual(before["text"], after["text"])


class GuidedReading(unittest.TestCase):
    """The guided reading of an Indra page is the text of the page; the raw reading stays as evidence."""

    SHA = "a" * 64
    LINES = [("Setiap orang waji membayar pajak sebesar 15 persen.", 100, 100, 1500), ("Pasal 3 berlaku sejak 1 Januari 1999.", 100, 160, 1500)]

    def guided_page(self, new="wajib", extra=None):
        from idn_dharmasastra_archive.ocr.read import guided_reading
        page = scanned(1, [plain(self.LINES)])
        raw = page["candidates"]["indra_tiny"]
        edit = {"line": 0, "token": 2, "box": raw["lines"][0]["box"], "old": "waji", "new": new, "min_p": .9, "support_p": .8}
        page["candidates"]["indra_tiny_lm"] = guided_reading.apply_edits(raw, [edit, *(extra or [])], self.SHA)
        return page

    def test_published_text_follows_the_guided_reading_and_the_page_row_names_it(self):
        page = self.guided_page()
        raw_before = json.dumps(page["candidates"]["indra_tiny"], sort_keys=True)
        regulation, evidence = build(page)
        self.assertIn("Setiap orang wajib membayar pajak", regulation["text"])
        self.assertNotIn("waji ", regulation["text"])
        self.assertEqual("indra_tiny_lm", evidence[0]["reader"])
        self.assertEqual(["indra_tiny_lm"], [row["reader"] for row in regulation["pages"]])
        self.assertEqual([{"line": 0, "word": 2, "box": [100, 100, 1500, 140], "read": "waji", "published": "wajib"}],
                         evidence[0]["changed_words"])
        self.assertIn("waji", evidence[0]["readings"]["indra_tiny"])
        self.assertEqual(raw_before, json.dumps(page["candidates"]["indra_tiny"], sort_keys=True))
        self.assertEqual("indra_tiny", page["selected_engine"])

    def test_a_page_without_edits_reads_as_before(self):
        plain_page = scanned(1, [plain(self.LINES)])
        page = self.guided_page()
        page["candidates"]["indra_tiny_lm"]["edits"] = []
        again, evidence = build(page)
        self.assertEqual(build(plain_page)[0]["text"], again["text"])
        self.assertEqual("indra_tiny", evidence[0]["reader"])
        self.assertEqual([], evidence[0]["changed_words"])

    def test_a_page_the_gpu_reader_took_over_is_left_alone(self):
        page = self.guided_page()
        page["candidates"]["lightonocr_2_1b"] = {"text": "Setiap orang waji membayar pajak sebesar 15 persen."}
        page["selected_engine"] = "lightonocr_2_1b"
        regulation, evidence = build(page)
        self.assertEqual("lightonocr_2_1b", evidence[0]["reader"])
        self.assertEqual([], evidence[0]["changed_words"])
        self.assertIn("waji", regulation["text"])

    def test_edits_never_change_a_digit_and_a_reading_that_did(self):
        regulation, evidence = build(self.guided_page())
        digits = lambda value: "".join(c for c in value if c.isdigit())
        self.assertEqual(digits(" ".join(text for text, *_ in self.LINES)), digits(regulation["text"]))
        broken = self.guided_page()
        broken["candidates"]["indra_tiny_lm"]["lines"][1]["text"] = "Pasal 3 berlaku sejak 1 Januari 1989."
        regulation, evidence = build(broken)
        self.assertIn("1999", regulation["text"])
        self.assertEqual("indra_tiny", evidence[0]["reader"])


    def test_the_mixed_reading_is_shown_in_the_place_of_the_guided_one_and_disputed_digits_make_the_page_doubtful(self):
        from idn_dharmasastra_archive.ocr.judge import mixed
        from idn_dharmasastra_archive.ocr.read import guided_reading
        page = self.guided_page()
        raw = page["candidates"]["indra_tiny"]
        found = mixed.edits(raw["lines"], ["Setiap orang wajib membayar pajak sebesar 15 persen.", "Pasal 3 berlaku sejak 1 Januari 1999."])
        dispute = {"line": 1, "box": raw["lines"][1]["box"], "stock": raw["lines"][1]["text"],
                   "mixed": "Pasal 3 berlaku sejak 1 Januari 1989.", "words": [["1999.", "1989."]]}
        page["candidates"]["indra_mixed"] = {**guided_reading.rewrite(raw, {0: found}, self.SHA),
                                              "recognizer_sha256": mixed.RECOGNIZER_SHA256, "disputed": [dispute]}
        regulation, evidence = build(page)
        self.assertEqual("indra_mixed", evidence[0]["reader"])
        self.assertIn("wajib membayar", regulation["text"])
        self.assertIn("1999", regulation["text"])
        self.assertEqual(["mixed_reader_disputes_digits"], evidence[0]["doubts"])
        self.assertEqual("doubtful", evidence[0]["quality"])
        self.assertEqual([dispute], evidence[0]["disputed_digits"])
        self.assertEqual(["waji"], [word["read"] for word in evidence[0]["changed_words"]])
        page["selected_engine"] = "lightonocr_2_1b"   # the GPU reader took the page: nothing of this applies
        page["candidates"]["lightonocr_2_1b"] = {"text": "Setiap orang wajib membayar pajak."}
        _, evidence = build(page)
        self.assertEqual(([], []), (evidence[0]["disputed_digits"], evidence[0]["changed_words"]))


class Opening(unittest.TestCase):
    """The labelled blocks before the first heading: a node each, with their items under them."""

    OPENING = f"""                     PERATURAN PEMERINTAH REPUBLIK INDONESIA
                              NOMOR 7 TAHUN 2001

Menimbang : a. bahwa {FILL}
               ketentuan yang lama perlu diganti;
            b. bahwa berdasarkan pertimbangan itu perlu menetapkan peraturan;
Mengingat : 1. Pasal 5 ayat (2) Undang-Undang Dasar 1945;
            2. Undang-Undang Nomor 1 Tahun 2000 tentang Contoh
               (Lembaran Negara Tahun 2000 Nomor
               23);
                                 MEMUTUSKAN:
Menetapkan : PERATURAN PEMERINTAH TENTANG CONTOH.

                                    Pasal 1
Dalam peraturan ini yang dimaksud dengan contoh adalah contoh.
"""

    @staticmethod
    def tree(regulation):
        return {node["id"].split("/", 1)[1]: regulation["text"][node["start"]:node["end"]]
                for node in regulation["structure"][1:]}

    def test_each_label_is_a_block_and_the_item_behind_its_colon_is_a_node(self):
        regulation, _ = build(digital(1, self.OPENING))
        nodes = self.tree(regulation)
        self.assertEqual(["pembuka-Menimbang", "pembuka-Menimbang/huruf-a", "pembuka-Menimbang/huruf-b",
                          "pembuka-Mengingat", "pembuka-Mengingat/angka-1", "pembuka-Mengingat/angka-2",
                          "pembuka-Menetapkan", "pasal-1"], list(nodes))
        self.assertTrue(nodes["pembuka-Menimbang/huruf-a"].startswith("a. bahwa"))
        self.assertEqual(["Menimbang", "Mengingat", "Menetapkan"],
                         [node["label"] for node in regulation["structure"] if node["type"] == "pembuka"])
        # the centred line after the last item is in no block; "23);" ends a line, it is no item
        self.assertTrue(nodes["pembuka-Mengingat"].rstrip().endswith("23);"))
        self.assertNotIn("MEMUTUSKAN", "".join(nodes.values()))

    def test_a_label_alone_on_its_line_holds_the_text_under_it(self):
        body = f"""          PERATURAN PEMERINTAH NOMOR 43 TAHUN 1948

Menimbang:
Bahwa perlu mengubah peraturan itu.
Mengingat:
Peraturan Pemerintah Nomor 11 tahun 1948.
Menetapkan peraturan sebagai berikut:

                    Pasal 1
Isi pasal ini {FILL} {FILL}.
"""
        regulation, _ = build(digital(1, body))
        nodes = self.tree(regulation)
        self.assertEqual(["pembuka-Menimbang", "pembuka-Mengingat", "pasal-1"], list(nodes))   # a sentence, no label
        self.assertIn("Bahwa perlu", nodes["pembuka-Menimbang"])
        self.assertNotIn("Menetapkan", nodes["pembuka-Mengingat"])

    def test_labels_of_an_old_print_flush_at_the_margin(self):
        body = """                 PERATURAN PEMERINTAH NOMOR 21 TAHUN 1951
                     PRESIDEN REPUBLIK INDONESIA,

Menimbang :
Perlu diadakan peraturan sementara tentang pemberian tunjangan
kepada para Menteri Negara Republik Indonesia, yang telah
meletakkan jabatan, sebelum hal ini diatur dengan Undang-undang;

Mengingat :
Peraturan Pemerintah Republik Indonesia tertanggal 31 Mei 1950 No.
22;

Mendengar :
Pertimbangan Dewan Menteri dalam sidangnya tanggal 30 Januari 1951
dan Dewan Keuangan dalam sidangnya tanggal 2 Februari 1951 itu;

                                MEMUTUSKAN

Menetapkan
"PERATURAN SEMENTARA TENTANG PEMBERIAN TUNJANGAN KEPADA MENTERI".

                                  Pasal 1.
Untuk menjalankan peraturan ini, maka yang dimaksudkan adalah contoh.
"""
        regulation, _ = build(digital(1, body))
        nodes = self.tree(regulation)
        self.assertEqual(["pembuka-Menimbang", "pembuka-Mengingat", "pembuka-Mendengar", "pembuka-Menetapkan",
                          "pasal-1"], list(nodes))
        # "Mengingat :" was joined to the paragraph before it, "MEMUTUSKAN" to the one before it
        self.assertTrue(nodes["pembuka-Menimbang"].rstrip().endswith("Undang-undang;"))
        self.assertTrue(nodes["pembuka-Mendengar"].rstrip().endswith("1951 itu;"))
        self.assertIn('"PERATURAN SEMENTARA', nodes["pembuka-Menetapkan"])   # its colon lost

    def test_a_lost_sign_a_label_over_a_label_and_a_number_cut_from_the_title(self):
        body = """            PERATURAN PRESIDEN REPUBLIK INDONESIA
                    NOMOR 165 TAHUN 2014
                          TENTANG
PENATAAN TUGAS DAN FUNGSI KABINET KERJA SERTA PENARIKAN KEMBALI
                "ORDONANSI PAJAK UPAH" (STAATSBLAD 1934 NO.
                611) SEBAGAIMANA TELAH DIUBAH DAN DITAMBAH

Menimbang : a. bahwa dengan adanya pembentukan dan
                       pengubahan kementerian pada Kabinet Kerja
                       mengakibatkan terjadinya pergeseran tugas dan
                       fungsi antar kementerian dan lembaga;
                 b. bahwa mengingat terjadinya pergeseran tugas dan
                       fungsi maka perlu dilakukan penataan sementara
                       untuk menjaga harmonisasi kerja pada Kabinet
                       kerja kementerian dan lembaga pada Kabinet Kerja;
                 c. bahwa kementerian dan lembaga dalam Kabinet
                       Kerja perlu segera melaksanakan tugas dan
                       fungsinya;
                 d bahwa berdasarkan pertimbangan sebagaimana
                       dimaksud dalam huruf a, huruf b, dan huruf c perlu
                       menetapkan Peraturan Presiden tentang Penataan
                       Tugas dan Fungsi Kabinet Kerja;

Mengingat : 1. Pasal 4 ayat (1) Undang-Undang Dasar Negara
                Republik Indonesia Tahun 1945;
          2. Undang-Undang Nomor 39 Tahun 2008 tentang
                Kementerian Negara;

                          MEMUTUSKAN:
Kedua : Menetapkan :
                 PERATURAN PRESIDEN TENTANG PENATAAN.

                            Pasal 1
Isi pasal ini.
"""
        regulation, _ = build(digital(1, body))
        nodes = self.tree(regulation)
        # a title in capitals whose second line hangs is no label; "611)" ends the line before it, it is no item
        self.assertEqual(["pembuka-Menimbang", *(f"pembuka-Menimbang/huruf-{x}" for x in "abcd"), "pembuka-Mengingat",
                          "pembuka-Mengingat/angka-1", "pembuka-Mengingat/angka-2", "pembuka-Kedua", "pasal-1"],
                         list(nodes))
        self.assertTrue(nodes["pembuka-Menimbang/huruf-d"].startswith("d bahwa"))   # its dot lost
        self.assertIn("PERATURAN PRESIDEN TENTANG PENATAAN.", nodes["pembuka-Kedua"])

    def test_a_misread_colon_still_opens_a_block_when_the_list_goes_on_at_its_column(self):
        lines = [("PERATURAN PEMERINTAH REPUBLIK INDONESIA", 700, 100, 1700),
                 ("Menimbang : bahwa untuk melaksanakan ketentuan pasal itu perlu", 300, 300, 2200),
                 ("menetapkan peraturan pemerintah;", 860, 360, 1700),
                 ("Mengingat • 1. Pasal 5 ayat (2) Undang-Undang Dasar 1945;", 300, 420, 2000),
                 ("2. Undang-Undang Nomor 1 Tahun 2000 tentang Contoh;", 780, 480, 2100),
                 ("Menetapkan : PERATURAN PEMERINTAH TENTANG CONTOH.", 300, 600, 1900),
                 ("Pasal 1", 1150, 700, 1350), ("Isi pasal ini.", 300, 760, 800)]
        regulation, _ = build(scanned(1, [plain(lines)]))
        self.assertEqual(["pembuka-Menimbang", "pembuka-Mengingat", "pembuka-Mengingat/angka-1",
                          "pembuka-Mengingat/angka-2", "pembuka-Menetapkan", "pasal-1"], list(self.tree(regulation)))

    def test_a_file_without_a_heading_has_no_opening(self):
        body = "Telepon : 021 123 456\nFaks : 021 654 321\nAlamat : Jalan Contoh Nomor 1, Jakarta\n"
        regulation, _ = build(digital(1, body))
        self.assertNotIn("pembuka", [node["type"] for node in regulation["structure"]])

    def test_a_layout_block_is_read_row_by_row(self):
        def line(raw, page=1):
            indent = len(raw) - len(raw.lstrip())
            return text.Line(raw, indent, 0, len(raw), 1, page)

        rows = ["Menimbang    : bahwa perlu menetapkan peraturan;",
                "Mengingat    : 1. Pasal   5   ayat   (2)   Undang-Undang Dasar;",
                "               2. Undang-Undang    Nomor   12   Tahun   2012;",
                "                              MEMUTUSKAN:",
                "Menetapkan : PERATURAN PEMERINTAH TENTANG CONTOH."]
        found = [["centred", [(1, "PERATURAN PEMERINTAH")], line("          PERATURAN PEMERINTAH")],
                 ["pre", [(1, raw) for raw in rows], line(rows[0])],
                 [("h", "pasal", "1"), [(1, "Pasal 1")], line("                    Pasal 1")]]
        held = text.opening(found)[1]
        self.assertEqual([("block", 0, 0, "Menimbang"), ("block", 1, 0, "Mengingat"), ("item", 1, 15, "1.", None),
                          ("item", 2, 15, "2."), ("close", 3, 30), ("block", 4, 0, "Menetapkan")],
                         [event[:4] if event[0] == "item" and event[4] else event for event in held])


class ListItems(unittest.TestCase):
    def test_a_mark_at_the_column_of_another_kind_is_its_sibling(self):
        items = "\n".join(f"{mark}. barang {mark}{mark};" for mark in "abcdefghijk1")
        regulation, _ = build(digital(1, "                    Pasal 1\n\nBarang itu adalah:\n" + items),
                              digital(2, "m. barang mm;\nn. barang nn."))
        parents = {node["number"]: node["parent"] for node in regulation["structure"] if node["type"] in ("huruf", "angka")}
        self.assertEqual("pp_7_2001/pasal-1", parents["1"])   # "1." is an "l." misread, not a list inside k
        self.assertEqual("pp_7_2001/pasal-1", parents["m"])   # and the list goes on after it, on the next page
        self.assertEqual("pp_7_2001/pasal-1", parents["n"])

    def test_a_mark_that_follows_an_open_one_is_its_sibling_over_an_amended_article(self):
        nodes = [{"type": "file", "label": "f", "level": 0, "start": 0, "page": 1, "file": "f"},
                 {"type": "pasal", "label": "Pasal I", "number": "I", "level": 5, "start": 1, "page": 1, "file": "f"},
                 {"type": "angka", "label": "1.", "number": "1", "level": 6, "start": 2, "page": 1, "file": "f"},
                 {"type": "pasal", "label": "Pasal 5", "number": "5", "level": 5, "start": 3, "page": 1, "file": "f"},
                 {"type": "ayat", "label": "(1)", "number": "1", "level": 6, "start": 4, "page": 1, "file": "f"},
                 {"type": "angka", "label": "2.", "number": "2", "level": 6, "start": 5, "page": 2, "file": "f"}]
        self.assertEqual("f/pasal-I", text.tree(nodes, 6)[-1]["parent"])


class AmendingLaw(unittest.TestCase):
    H = " " * 20   # a centred heading

    def parents(self, *pages):
        regulation, _ = build(*pages)
        return {node["id"].removeprefix("pp_7_2001/"): node.get("parent", "").removeprefix("pp_7_2001")
                for node in regulation["structure"][1:]}

    def test_a_point_holds_the_chapter_and_article_it_quotes_until_the_next_point(self):
        H = self.H
        parents = self.parents(digital(1, (
            f"{H}Pasal I\n\nBeberapa ketentuan dalam Peraturan itu diubah sebagai berikut:\n"
            "1. Ketentuan Pasal 5 diubah sehingga berbunyi sebagai berikut:\n\n"
            f"{H}Pasal 5\n\n(1) Barang itu disimpan.\n(2) Barang itu adalah:\n    1. barang satu;\n    2. barang dua.\n"
            "2. Ketentuan BAB III diubah sehingga berbunyi sebagai berikut:\n\n"
            f"{H}BAB III\n{H}PENYIMPANAN\n\n{H}Pasal 7A\n\nBarang itu dijaga.\n\n"
            f"3. Pasal 8 dihapus.\n\n{H}Pasal II\n\nPeraturan ini mulai berlaku pada tanggal diundangkan.")))
        self.assertEqual("/pasal-I/angka-1", parents["pasal-I/angka-1/pasal-5"])
        self.assertEqual("/pasal-I/angka-1/pasal-5/ayat-2", parents["pasal-I/angka-1/pasal-5/ayat-2/angka-2"])
        self.assertEqual("/pasal-I", parents["pasal-I/angka-2"])   # the "2." of the list inside is not a point
        self.assertEqual("/pasal-I/angka-2", parents["pasal-I/angka-2/bab-III"])
        self.assertEqual("/pasal-I/angka-2/bab-III", parents["pasal-I/angka-2/pasal-7A"])
        self.assertEqual("/pasal-I", parents["pasal-I/angka-3"])
        self.assertEqual("", parents["pasal-II"])

    def test_each_roman_article_has_its_own_points(self):
        H = self.H
        parents = self.parents(digital(1, (
            f"{H}Pasal I\n\nPeraturan A diubah sebagai berikut:\n1. Pasal 2 dihapus.\n2. Pasal 3 dihapus.\n\n"
            f"{H}Pasal II\n\nPeraturan B diubah sebagai berikut:\n1. Di antara Bagian Kesatu dan Pasal 9 disisipkan:\n\n"
            f"{H}Bagian Kedua\n{H}Umum\n\n{H}Pasal 8A\n\nIsi.\n2. Pasal 10 dihapus.\n\n{H}Pasal III\n\nBerlaku.")))
        self.assertEqual("/pasal-I", parents["pasal-I/angka-2"])
        self.assertEqual("/pasal-II", parents["pasal-II/angka-1"])
        self.assertEqual("/pasal-II/angka-1", parents["pasal-II/angka-1/bagian-Kedua"])
        self.assertEqual("/pasal-II/angka-1/bagian-Kedua", parents["pasal-II/angka-1/pasal-8A"])
        self.assertEqual("/pasal-II", parents["pasal-II/angka-2"])
        self.assertEqual("", parents["pasal-III"])

    def test_a_list_inside_a_point_that_starts_again_on_the_next_page_stays_in_the_point(self):
        H = self.H
        parents = self.parents(
            digital(1, f"{H}Pasal I\n\nPeraturan A diubah sebagai berikut:\n1. Pasal 2 dihapus.\n"
                       f"2. Pasal 3 diubah sehingga berbunyi:\n\n{H}Pasal 3\n\n(1) Dana terdiri atas:\n"
                       "    a. dana A yang terdiri atas:"),
            digital(2, f"          1. dana satu; dan\n          2. dana dua.\n    b. dana B.\n3. Pasal 4 dihapus.\n\n"
                       f"{H}Pasal II\n\nBerlaku."))
        self.assertEqual("/pasal-I/angka-2/pasal-3/ayat-1/huruf-a", parents["pasal-I/angka-2/pasal-3/ayat-1/huruf-a/angka-1"])
        self.assertEqual("/pasal-I/angka-2/pasal-3/ayat-1", parents["pasal-I/angka-2/pasal-3/ayat-1/huruf-b"])
        self.assertEqual("/pasal-I", parents["pasal-I/angka-3"])

    def test_a_list_behind_a_colon_is_inside_the_point_when_the_next_point_comes_back_further_left(self):
        H = self.H
        parents = self.parents(digital(1, (
            f"{H}Pasal I\n\nPeraturan A diubah sebagai berikut:\n1. Ketentuan Pasal 4 diubah sehingga berbunyi:\n\n"
            f"{H}Pasal 4\n\nTim terdiri atas:\na. Ketua : Menteri A;\nb. Anggota : 1. Menteri B;\n"
            "              2. Menteri C;\n              3. Menteri D.\n"
            f"2. Di antara Pasal 9 dan Pasal 10 disisipkan 1 (satu) pasal:\n\n{H}Pasal 9A\n\nIsi.\n3. Pasal 11 dihapus.\n\n"
            f"{H}Pasal II\n\nBerlaku.")))
        self.assertEqual("/pasal-I/angka-1/pasal-4/huruf-b", parents["pasal-I/angka-1/pasal-4/huruf-b/angka-3"])
        self.assertEqual("/pasal-I/angka-2", parents["pasal-I/angka-2/pasal-9A"])
        self.assertEqual("/pasal-I", parents["pasal-I/angka-3"])

    def test_a_list_behind_a_colon_right_of_its_point_is_not_the_point_printed_twice(self):
        H = self.H
        parents = self.parents(digital(1, (
            f"{H}Pasal I\n\nPeraturan A diubah sebagai berikut:\n1. Pasal 2 dihapus.\n"
            f"2. Ketentuan Pasal 4 diubah sehingga berbunyi:\n\n{H}Pasal 4\n\n"
            f"Anggota : 1. Menteri B;\n              2. Menteri C;\n              3. Menteri D.\n\n{H}Pasal II\n\nBerlaku.")))
        self.assertEqual("/pasal-I/angka-2/pasal-4", parents["pasal-I/angka-2/pasal-4/angka-2"])
        self.assertEqual("/pasal-I/angka-2/pasal-4", parents["pasal-I/angka-2/pasal-4/angka-3"])

    def test_points_stay_points_when_a_list_inside_the_last_one_takes_up_their_numbers(self):
        H = self.H
        parents = self.parents(digital(1, (
            f"{H}Pasal I\n\nPeraturan A diubah sebagai berikut:\n1. Pasal 2 dihapus.\n2. Pasal 3 dihapus.\n3. Pasal 4 dihapus.\n"
            f"4. Ketentuan Pasal 5 diubah sehingga berbunyi:\n\n{H}Pasal 5\n\n"
            f"Anggota : 1. Menteri B;\n              2. Menteri C;\n              3. Menteri D.\n\n{H}Pasal II\n\nBerlaku.")))
        self.assertEqual(["/pasal-I"] * 4, [parents[f"pasal-I/angka-{n}"] for n in range(1, 5)])
        self.assertEqual("/pasal-I/angka-4/pasal-5", parents["pasal-I/angka-4/pasal-5/angka-3"])

    def test_definitions_that_go_on_over_the_page_at_the_points_column_stay_in_their_article(self):
        H = self.H
        parents = self.parents(
            digital(1, f"{H}Pasal I\n\nPeraturan A diubah sebagai berikut:\n    1. Ketentuan Pasal 1 diubah sehingga berbunyi:"
                       f"\n\n{H}Pasal 1\n\nDalam Peraturan ini yang dimaksud dengan:\n       1. Menteri adalah menteri itu."),
            digital(2, "2. Dewan adalah dewan yang dibentuk.\n3. Badan adalah badan yang dibentuk."),
            digital(3, f"2. Ketentuan Pasal 4 diubah sehingga berbunyi:\n\n{H}Pasal 4\n\nIsi.\n3. Pasal 5 dihapus.\n\n"
                       f"{H}Pasal II\n\nBerlaku."))
        self.assertEqual("/pasal-I/angka-1/pasal-1", parents["pasal-I/angka-1/pasal-1/angka-3"])
        self.assertEqual("/pasal-I/angka-2", parents["pasal-I/angka-2/pasal-4"])
        self.assertEqual("/pasal-I", parents["pasal-I/angka-3"])

    def test_a_law_without_two_roman_articles_is_built_as_without_the_rule(self):
        H = self.H
        laws = [f"{H}BAB I\n{H}UMUM\n\n{H}Pasal 1\n\nIsi:\n1. satu;\n2. dua.\n\n{H}Bagian Kesatu\n{H}Umum\n\n{H}Pasal 2\n\nIsi.",
                f"{H}Pasal I\n\nIsi:\n1. Pasal 2 diubah:\n\n{H}Bagian Kesatu\n{H}Umum\n\n{H}Pasal 2\n\nIsi.\n2. dua."]
        for law in laws:   # the second "Pasal I" stands alone: a misread "Pasal 1"
            with self.subTest(law=law[:30]):
                with_rule = self.parents(digital(1, law))
                with patch.object(text, "amended", lambda stack, node, later=(): None):
                    self.assertEqual(self.parents(digital(1, law)), with_rule)


class NoLostCharacters(unittest.TestCase):
    def test_a_dropped_line_stops_the_build(self):
        whole = text.page_lines
        with patch.object(dataset, "page_lines", lambda page, doubts: whole(page, doubts)[1:]):
            with self.assertRaises(text.LostCharacters):
                build(digital(1, "Kalimat pertama.\n\nKalimat kedua."))


class Command(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.root = Path(folder.name)
        os.chdir(self.root)   # the facts are read from data/facts of the current directory
        dataset.facts_of.cache_clear()
        self.addCleanup(dataset.facts_of.cache_clear)
        for bpk_id in (7, 8):
            self.save(bpk_id, record(digital(1, f"Peraturan nomor {bpk_id}."), bpk_id=bpk_id, file_id=f"pp_{bpk_id}_2001"))

    def save(self, bpk_id, content, folder="run/batch-1"):
        path = self.root / folder / "regulations" / f"{bpk_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
        return path

    def run_command(self):
        dataset.facts_of.cache_clear()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            status = dataset.main(["out", "run"])
        return status, out.getvalue()

    def lines(self, name):
        return [json.loads(line) for line in gzip.open(self.root / "out" / name, "rt", encoding="utf-8")]

    def test_three_outputs_and_facts(self):
        Path("data/facts").mkdir(parents=True)
        Path("data/facts/pp.jsonl").write_text(json.dumps({
            "bpk_id": 7, "read_at": "2026-12-28", "meta": {"Judul": "Peraturan tujuh", "Status": "Berlaku", "Sumber": ""},
            "relations": None, "uji_materi": None}) + "\n")
        self.assertEqual(0, self.run_command()[0])
        seven, eight = self.lines("regulations/pp.jsonl.gz")
        self.assertEqual(("Peraturan tujuh", "Berlaku", None, None),
                         tuple(seven["bpk"][key] for key in ("title", "status", "gazette", "relations")))
        self.assertEqual({None}, set(eight["bpk"].values()))
        self.assertEqual("Peraturan nomor 7.", self.lines("pages/pp.jsonl.gz")[0]["readings"]["text_layer"])
        rows = list(csv.DictReader(Path("out/index.csv").read_text(encoding="utf-8").splitlines()))
        self.assertEqual([("pp_7_2001", "Peraturan tujuh", "1"), ("pp_8_2001", "", "1")],
                         [(row["id"], row["title"], row["pages_no_problem_found"]) for row in rows])

    def test_the_text_of_a_file_that_belongs_to_another_law_is_listed_and_left_out(self):
        for bpk_id, sha in ((7, "0"), (7, "s"), (8, "s")):
            path = Path(f"data/mapping/pp/{bpk_id}-{sha}.yaml")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"id: pp_{bpk_id}_2001\nbpk_id: {bpk_id}\nsha256: {sha}\n"
                            f"bpk_detail_url: https://x/Details/{bpk_id}/pp-no-{bpk_id}-tahun-2001\n")
        own = record(digital(1, "PERATURAN PEMERINTAH\nNOMOR 7 TAHUN 2001\nTENTANG\nPAJAK\n\nPasal 1\nIsi tujuh."), bpk_id=7, file_id="pp_7_2001")
        strange = record(digital(1, "PERATURAN PEMERINTAH\nNOMOR 8 TAHUN 2001\nTENTANG\nCUKAI\n\nPasal 1\nIsi delapan."), bpk_id=7, file_id="pp_7_2001_2")
        own["files"].append({**strange["files"][0], "sha256": "s", "part": 2})
        own["files"][0]["sha256"] = "0"
        self.save(7, own)
        self.assertEqual(0, self.run_command()[0])
        seven = self.lines("regulations/pp.jsonl.gz")[0]
        self.assertNotIn("delapan", seven["text"])
        self.assertIn("tujuh", seven["text"])
        self.assertEqual("belongs_here", seven["files"][0]["owner"]["outcome"])
        (left,) = seven["files_of_other_laws"]
        self.assertEqual(("pp_7_2001_2", "belongs_to_another_law", 8),
                         (left["id"], left["owner"]["outcome"], left["owner"]["belongs_to"]))
        self.assertEqual(["https://archive.org/x.pdf"], [left["archive_url"]])
        pages = self.lines("pages/pp.jsonl.gz")
        self.assertEqual([None, "belongs_to_another_law"], [row.get("left_out") for row in pages if row["regulation"] == "pp_7_2001"])
        rows = list(csv.DictReader(Path("out/index.csv").read_text(encoding="utf-8").splitlines()))
        self.assertEqual(("1", "0"), (rows[0]["files_of_other_laws"], rows[0]["files_cannot_tell"]))

    def test_a_regulation_whose_every_file_belongs_to_another_law_keeps_only_the_listing(self):
        for bpk_id in (7, 8):
            path = Path(f"data/mapping/pp/{bpk_id}.yaml")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"id: pp_{bpk_id}_2001\nbpk_id: {bpk_id}\nsha256: s\n"
                            f"bpk_detail_url: https://x/Details/{bpk_id}/pp-no-{bpk_id}-tahun-2001\n")
        wrong = record(digital(1, "PERATURAN PEMERINTAH\nNOMOR 8 TAHUN 2001\nTENTANG\nCUKAI\n"), bpk_id=7, file_id="pp_7_2001")
        wrong["files"][0]["sha256"] = "s"
        self.save(7, wrong)
        self.assertEqual(0, self.run_command()[0])
        seven = self.lines("regulations/pp.jsonl.gz")[0]
        self.assertEqual(("", [], [], 0), (seven["text"], seven["files"], seven["structure"], seven["quality"]["pages"]))
        self.assertEqual([("pp_7_2001", 8)], [(file["id"], file["owner"]["belongs_to"]) for file in seven["files_of_other_laws"]])
        self.assertEqual(["belongs_to_another_law"], [row["left_out"] for row in self.lines("pages/pp.jsonl.gz") if row["regulation"] == "pp_7_2001"])

    def test_goes_on_where_it_stopped_and_builds_only_what_changed(self):
        real = dataset.build

        def stopped(content, facts, **options):
            if content["bpk_id"] == 8:
                raise KeyboardInterrupt
            return real(content, facts, **options)

        with patch.object(dataset, "build", stopped), self.assertRaises(KeyboardInterrupt):
            self.run_command()
        self.assertIn("1 built now, 1 unchanged", self.run_command()[1])
        self.assertIn("0 built now, 2 unchanged", self.run_command()[1])
        Path("data/facts").mkdir(parents=True)
        Path("data/facts/pp.jsonl").write_text(json.dumps({"bpk_id": 8, "meta": {"Judul": "Baru"}}) + "\n")
        self.assertIn("1 built now, 1 unchanged", self.run_command()[1])
        self.assertEqual("Baru", self.lines("regulations/pp.jsonl.gz")[1]["bpk"]["title"])

    def test_packaged_heading_model_is_on_and_its_mode_is_part_of_what_is_built(self):
        self.assertEqual(0, self.run_command()[0])
        self.assertEqual([[], []], [row["possible_missed_headings"] for row in self.lines("pages/pp.jsonl.gz")])
        seen = []
        real = dataset.build

        def watching(content, facts, **options):
            seen.append((type(options["model"]).__name__, options["in_structure"]))
            return real(content, facts, **options)

        with patch.object(dataset, "build", watching), contextlib.redirect_stdout(io.StringIO()) as out:
            dataset.main(["out", "run", "--headings-in-structure"])
        self.assertEqual([("HeadingModel", True)] * 2, seen)
        self.assertIn("2 built now", out.getvalue())

    def test_failed_regulation_is_left_out_and_reported(self):
        self.save(8, record(bpk_id=8, file_id="pp_8_2001"))   # a file without pages
        status, out = self.run_command()
        self.assertEqual(1, status)
        self.assertIn("8: no page was read", out)
        self.assertEqual(["pp_7_2001"], [row["id"] for row in self.lines("regulations/pp.jsonl.gz")])

    def test_removed_record_leaves_the_dataset(self):
        self.run_command()
        (self.root / "run/batch-1/regulations/8.json").unlink()
        self.run_command()
        self.assertEqual(["pp_7_2001"], [row["id"] for row in self.lines("regulations/pp.jsonl.gz")])

    def test_two_records_of_one_regulation_stop_the_command(self):
        self.save(8, record(digital(1, "Lain."), bpk_id=8), folder="run/batch-2")
        with self.assertRaises(SystemExit):
            self.run_command()


if __name__ == "__main__":
    unittest.main()
