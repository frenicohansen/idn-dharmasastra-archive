import unittest

from idn_dharmasastra_archive.ocr.judge.vlm_guard import check_page

PAGE = """LEMBARAN DAERAH KABUPATEN KAMPAR TAHUN 2021 NOMOR 1
PERATURAN DAERAH KABUPATEN KAMPAR NOMOR 1 TAHUN 2021
TENTANG PERUSAHAAN PERSEROAN DAERAH BANK PEMBIAYAAN RAKYAT SYARIAH"""

ARTICLES = """perpindahan intra dan antar moda transportasi.
Pasal 32
: Dalam penunjukan lokasi parkir harus diperhatikan situasi dan kondisi lingkungan.
Pasal 33 s/d Pasal 44 : Cukup jelas."""


class VlmGuardTests(unittest.TestCase):
    def test_markup_and_case_differences_agree(self):
        vlm = PAGE.replace("LEMBARAN", "# Lembaran").replace("TENTANG", "**TENTANG**")
        result = check_page(vlm, PAGE)
        self.assertEqual((result["status"], result["flags"]), ("agree", []))

    def test_repeated_line_and_tail_reject(self):
        loop = ARTICLES + "\nPasal 33 s/d Pasal 44 : Cukup jelas." * 20
        result = check_page(loop, ARTICLES)
        self.assertIn("vlm_repetition_loop", result["flags"])
        self.assertEqual(result["status"], "reject_fallback_to_ocr")
        same_line = check_page(PAGE + " dan seterusnya" * 12, PAGE)
        self.assertIn("vlm_repetition_loop", same_line["flags"])

    def test_identical_table_cells_are_not_a_loop(self):
        rows = "".join(f"<tr>\n<td>kelas {name}</td>\n<td>100.000,00</td>\n<td>100.000,00</td>\n</tr>\n"
                       for name in ("satu", "dua", "tiga", "empat", "lima", "enam"))
        ocr = "\n".join(f"kelas {name} 100.000,00 100.000,00"
                        for name in ("satu", "dua", "tiga", "empat", "lima", "enam"))
        result = check_page(f"<table>\n{rows}</table>", ocr)
        self.assertNotIn("vlm_repetition_loop", result["flags"])

    def test_token_cap_alone_rejects(self):
        result = check_page(PAGE, PAGE, token_cap_reached=True)
        self.assertEqual(result["flags"], ["vlm_repetition_loop"])

    def test_repetition_present_in_ocr_is_not_a_loop(self):
        table = "Cukup jelas.\n" * 8
        self.assertEqual(check_page(table, table)["status"], "agree")

    def test_english_note_rejects_and_marker_only_needs_review(self):
        note = PAGE + "\n> **Note**: The image placeholders are used to represent the coat of arms."
        result = check_page(note, PAGE)
        self.assertIn("vlm_meta_commentary_or_placeholder", result["flags"])
        self.assertEqual(result["status"], "reject_fallback_to_ocr")

    def test_english_is_found_by_the_language_models_not_by_phrases(self):
        sentence = "The scan shows a round stamp at the lower edge, and the writer left it out of the transcription."
        result = check_page(PAGE + "\n" + sentence, PAGE)
        meta = next(diff for diff in result["diffs"] if diff["type"] == "vlm_meta_commentary_or_placeholder")
        self.assertEqual(meta["vlm_only"], [sentence])
        self.assertEqual(result["status"], "reject_fallback_to_ocr")
        # The same English printed in the document, a treaty text, is not commentary.
        self.assertEqual(check_page(PAGE + "\n" + sentence, PAGE + "\n" + sentence)["status"], "agree")
        # Printed names and a script the models do not cover are not English either.
        for line in ("R. SOEMADJI PARTOATMODJO", "Представление информации, документов и предметов сторонами"):
            self.assertEqual(check_page(PAGE + "\n" + line, PAGE)["flags"], [], line)

    def test_crest_marker_beside_text_agrees(self):
        crest = '<div style="text-align: center;">\n  ![image](image_1.png)\n</div>\n' + PAGE
        self.assertEqual(check_page(crest, PAGE)["status"], "agree")

    def test_page_heavy_with_image_markers_needs_review(self):
        markers = "".join(f"![image](image_{n}.png)\n" for n in range(1, 9))
        result = check_page(markers + "Gambar", "Gambar")
        self.assertEqual(result["flags"], ["vlm_meta_commentary_or_placeholder"])
        self.assertEqual(result["status"], "needs_review")
        # A cut loop of markers still fills a quarter of the page; a crest on a short page does not.
        cut = "".join(f"![image](image_{n}.png)\n" for n in range(1, 17)) + PAGE
        self.assertEqual(check_page(cut, PAGE)["flags"], ["vlm_meta_commentary_or_placeholder"])
        self.assertEqual(check_page("![image](image_1.png)\n" + PAGE, PAGE)["flags"], [])
        # Against a full page of OCR text the missing words reject it as well.
        self.assertEqual(check_page(markers, PAGE)["status"], "reject_fallback_to_ocr")

    def test_repeat_the_cpu_reading_prints_joined_on_one_line_is_not_a_loop(self):
        letters = "abcdefghijkl"
        vlm = "\n".join(f"Huruf {letter}\nCukup jelas." for letter in letters)
        ocr = "\n".join(f"Huruf {letter} Cukup jelas." for letter in letters)
        self.assertEqual(check_page(vlm, ocr)["status"], "agree")
        # The same twelve repeats are a loop when the CPU reading shows one of them.
        loop = check_page("\n".join(["Cukup jelas."] * 12), "Cukup jelas.")
        self.assertIn("vlm_repetition_loop", loop["flags"])

    def test_a_cpu_reading_missing_some_repeats_still_counts_them_as_printed(self):
        vlm = "\n".join(["Cukup jelas."] * 12)
        ocr = "\n".join(["Cukup jelas."] * 8 + ["Cukup jclas."] * 4)
        self.assertEqual(check_page(vlm, ocr)["status"], "agree")

    def test_loop_stop_rejects_like_the_token_cap(self):
        result = check_page(PAGE, PAGE, loop_stopped=True)
        self.assertEqual(result["flags"], ["vlm_repetition_loop"])
        self.assertTrue(result["diffs"][0]["loop_stopped"])
        self.assertEqual(result["status"], "reject_fallback_to_ocr")

    def test_inflated_and_truncated_pages_reject(self):
        for vlm in (PAGE + " " + " ".join(f"kata{i}" for i in range(40)), "LEMBARAN DAERAH", ""):
            with self.subTest(vlm=vlm[:20]):
                result = check_page(vlm, PAGE)
                self.assertIn("vlm_length_divergence", result["flags"])
                self.assertEqual(result["status"], "reject_fallback_to_ocr")

    def test_month_unsupported_by_noisy_ocr_is_flagged(self):
        for ocr in ("tanggal 9 penber 198l.", "tanggal 9 Jopember 1984."):
            with self.subTest(ocr=ocr):
                result = check_page("tanggal 9 September 1984.", ocr)
                self.assertIn("vlm_date_or_month_mismatch", result["flags"])
                self.assertIn("9 september", result["diffs"][0]["vlm_only"])

    def test_historical_month_spellings_match(self):
        result = check_page("1 Djanuari, 2 Pebruari, 3 Nopember", "1 Januari, 2 Februari, 3 November")
        self.assertEqual(result["status"], "agree")

    def test_dates_are_compared_by_shape_not_by_month_name(self):
        for vlm, ocr in (("pada 17 Agustus 1945", "pada 17 Agustus 1945"), ("5 Mei 1959", "5 Mei 1959"),
                         ("31 Desember 2024", "31 Des 2024"), ("9 September 1984", "9 Septembor 1984"),
                         ("Nomor 4 Tahun 1978", "Nomor 4 Tahun 1978")):
            with self.subTest(vlm=vlm):
                self.assertEqual(check_page(vlm, ocr)["status"], "agree")
        for vlm, ocr in (("17 Juni 1945", "17 Juli 1945"), ("17 Juni 1945", "11 Juni 1945"),
                         ("17 Juni 1945", "17 Juni 1946"), ("9 September 1984", "9 Oktober 1984")):
            with self.subTest(vlm=vlm, ocr=ocr):
                self.assertEqual(check_page(vlm, ocr)["flags"], ["vlm_date_or_month_mismatch"])

    def test_amounts_are_compared_whatever_stands_before_them(self):
        for vlm, ocr in (("Rp. 8.450.000,00", "p8.450.000,00"), ("IDR 8.450.000", "$8.450.000"),
                         ("Rp.5.000.000,-", "Rp 5.000.000,-")):
            with self.subTest(vlm=vlm):
                self.assertEqual(check_page(vlm, ocr)["status"], "agree")
        for vlm, ocr in (("sebesar 1.253.646.000", "sebesar 1.253.645.000"), ("Rp8.450.000", "Rp450.000")):
            with self.subTest(vlm=vlm):
                self.assertEqual(check_page(vlm, ocr)["flags"], ["vlm_numeric_or_currency_mismatch"])

    def test_a_small_amount_that_changes_where_the_words_agree_needs_review(self):
        for vlm, ocr in (("Retribusi pasar Rp. 100", "Retribusi pasar Rp. 900"), ("tarif sebesar Rp.500,-", "tarif sebesar Rp.600,-")):
            with self.subTest(vlm=vlm):
                self.assertEqual(check_page(vlm, ocr)["flags"], ["vlm_numeric_or_currency_mismatch"])
        # the sign is no evidence: a misread "Rp" with the same number is the same amount
        self.assertEqual(check_page("Retribusi pasar Rp. 100", "Retribusi pasar Rpe 100")["status"], "agree")

    def test_altered_amount_and_article_number_need_review(self):
        for vlm, ocr in (("Rp. 1.253.646.000,-", "Rp. 1.253.645.000,-"), ("Pasal 12", "Pasal 13")):
            with self.subTest(vlm=vlm):
                result = check_page(vlm, ocr)
                self.assertEqual(result["flags"], ["vlm_numeric_or_currency_mismatch"])
                self.assertEqual(result["status"], "needs_review")

    def test_article_labels_moved_to_page_end_are_flagged(self):
        moved = ARTICLES.replace("Pasal 32\n: ", "") + "\nPasal 32"
        result = check_page(moved, ARTICLES)
        self.assertEqual(result["flags"], ["vlm_heading_order_mismatch"])
        self.assertEqual(result["diffs"][0]["headings"][0]["heading"], "pasal 32")

    def test_ocr_noise_after_a_short_article_does_not_hide_the_move(self):
        moved = ARTICLES.replace("Pasal 33 s/d Pasal 44 : ", "") + "\nPasal 33 s/d Pasal 44"
        result = check_page(moved, ARTICLES + " 1AE naenidm")
        headings = [item["heading"] for item in result["diffs"][-1]["headings"]]
        self.assertEqual(headings, ["pasal 44"])


if __name__ == "__main__":
    unittest.main()
