import unittest

from idn_dharmasastra_archive.page_quality import assess_page, historical_spelling, known


class PageQualityTests(unittest.TestCase):
    def test_historical_digraphs_are_mapped_once(self):
        self.assertEqual(historical_spelling("jang mendjadi banjak masjarakat achir boeat"),
                         "yang menjadi banyak masyarakat akhir buat")
        self.assertTrue(known("dibentoek", historical=True))
        self.assertFalse(known("dibentoek", historical=False))

    def test_productive_affixes(self):
        for word in ("dibayarkan", "pembayaran", "keadilan", "mengukur", "menulis",
                     "membayarnya", "berlaku", "tersusun"):
            with self.subTest(word=word):
                self.assertTrue(known(word, historical=False))

    def test_clean_historical_native_accepts_proper_nouns_and_numbers(self):
        text = ("UNDANG-UNDANG REPUBLIK INDONESIA NOMOR 24 TAHUN 1956\n"
                "Pasal IV\n"
                "Djika daerah jang dimaksud dalam undang-undang ini dibentoek, "
                "pemerintah berhak mengatoer daerahnja di Aceh Darussalam, 2/6/1956.")
        result = assess_page(text, source="native", year=1956)
        self.assertEqual(result["route"], "accept_native")
        self.assertEqual(result["metrics"]["glyph_anomaly_rate"], 0)

    def test_clean_local_ocr_accepts_high_confidence_prose(self):
        text = "Peraturan daerah ini berlaku pada tanggal ditetapkan oleh Bupati di Kabupaten Sragen."
        result = assess_page(text, year=2020, line_confidences=[0.99])
        self.assertEqual(result["route"], "accept_local_ocr")
        self.assertEqual(result["reasons"], [])

    def test_legal_typos_can_override_high_confidence(self):
        text = 'Meneingat boberapa ketentuan dalam Peraturan Daerah habupaten "ragen ini berlaku pada tanggal ditetapkan.'
        result = assess_page(text, line_confidences=[0.99])
        self.assertEqual(result["route"], "retry_contrast")
        self.assertIn("suspect_legal_words", result["reasons"])
        self.assertIn("boberapa", result["metrics"]["suspect_legal_tokens"])
        self.assertEqual(result["metrics"]["below_070_fraction"], 0)

    def test_bleed_and_glyph_anomalies(self):
        text = "Ketentuan ini berlaku pada tanggal ditetapkan.\nRAMYWAR\nHAREA VASTAS\n¡entang “abupaten\nPasal i"
        result = assess_page(text, line_confidences=[0.99, 0.99, 0.66, 0.99, 0.99])
        self.assertEqual(result["metrics"]["bleed_candidate_lines"], 2)
        self.assertGreaterEqual(result["metrics"]["anomalous_tokens"], 2)
        self.assertIn("lowercase_roman_article", result["reasons"])

    def test_confidence_tails_filter_invalid_values(self):
        result = assess_page("Peraturan daerah ini mulai berlaku pada tanggal ditetapkan di Kabupaten Sragen.",
                             line_confidences=[None, 0.69, 0.70, 0.79, 0.80, 1, float("nan"), 2, True])
        self.assertEqual(result["metrics"]["confidence_lines"], 5)
        self.assertEqual(result["metrics"]["below_070_fraction"], 0.2)
        self.assertEqual(result["metrics"]["below_080_fraction"], 0.6)
        self.assertIn("low_confidence_tail", result["reasons"])

    def test_structural_escalation(self):
        result = assess_page("Pasal 3\nPasal 5\nRp. 200 m?\nLuas ≥ 50\nBagian ..... 2\n1/2",
                             blocks=[{"label": "Table", "text": "| Pasal 5 | 100 |"}])
        self.assertEqual(result["route"], "escalate_hard_page")
        self.assertTrue(set(("possible_article_number_gap", "legal_headings_inside_table_candidate",
                             "currency", "measurement", "comparison", "dot_leader_values", "fraction"))
                        <= set(result["reasons"]))

    def test_article_continuity_can_use_the_previous_page(self):
        self.assertIn("possible_article_number_gap",
                      assess_page("Pasal 7\nPasal 8", previous_article=5)["reasons"])
        self.assertNotIn("possible_article_number_gap",
                         assess_page("Pasal 7\nPasal 8", previous_article=6)["reasons"])

    def test_no_confidence_uses_none_and_input_is_unchanged(self):
        text = "Peraturan daerah ini berlaku pada tanggal ditetapkan.\n"
        blocks = [{"label": "Text", "text": text}]
        result = assess_page(text, source="text", blocks=blocks)
        self.assertIsNone(result["metrics"]["below_080_fraction"])
        self.assertEqual(blocks, [{"label": "Text", "text": text}])

    def test_short_fragments_and_digit_fusions(self):
        result = assess_page("Peraturan daerah ini ber1aku ab qz zx tq zz pada tanggal ditetapkan.")
        self.assertIn("short_fragments", result["reasons"])
        self.assertIn("glyph_anomalies", result["reasons"])

    def test_packaged_lexicon_includes_mined_words(self):
        from idn_dharmasastra_archive.page_quality import LEXICON
        self.assertGreaterEqual(len(LEXICON), 3000)
        self.assertIn("akreditasi", LEXICON)

    def test_uppercase_headers_without_bleed(self):
        for heading in ("KABUPATEN WAKATOBI", "PERATURAN DAERAH KABUPATEN PASAMAN"):
            result = assess_page(heading + "\nPeraturan daerah ini mulai berlaku pada tanggal ditetapkan oleh Bupati.",
                                 line_confidences=[0.99, 0.99])
            self.assertEqual(result["route"], "accept_local_ocr")
            self.assertEqual(result["metrics"]["bleed_candidate_lines"], 0)

    def test_recital_prose_classified_as_table_by_ocr(self):
        text = ("Menimbang : bahwa diperlukan peraturan daerah tentang pendidikan.\n"
                "Mengingat : Pasal 5 ayat (2) Undang-Undang Dasar.\n"
                "Pasal 1\nPeraturan ini berlaku pada tanggal ditetapkan.")
        result = assess_page(text, blocks=[{"label": "Table", "text": text}],
                             layout="<table><tr><td>Mengingat</td><td>:</td><td>Pasal 5 ayat (2)</td></tr></table>")
        self.assertEqual(result["route"], "accept_local_ocr")
        self.assertNotIn("table_candidate", result["reasons"])

    def test_html_table_with_numbers_and_standalone_article_cell(self):
        layout = ("<table><tr><td>Pasal 2</td><td>500</td></tr>"
                  "<tr><td>Pasal 3</td><td>600</td></tr></table>")
        result = assess_page("Pasal 2 dan besaran tarif yang ditetapkan dalam lampiran berlaku.",
                             layout=layout)
        self.assertIn("legal_headings_inside_table_candidate", result["reasons"])
