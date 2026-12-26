import unittest

from idn_dharmasastra_archive.ocr.vlm_guard import check_page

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
        marker = check_page("![image](image_1.png)\n" + PAGE, PAGE)
        self.assertEqual(marker["flags"], ["vlm_meta_commentary_or_placeholder"])
        self.assertEqual(marker["status"], "needs_review")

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
                self.assertIn("september", result["diffs"][0]["vlm_only"])

    def test_historical_month_spellings_match(self):
        result = check_page("1 Djanuari, 2 Pebruari, 3 Nopember", "1 Januari, 2 Februari, 3 November")
        self.assertEqual(result["status"], "agree")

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
        self.assertEqual(headings, ["pasal 33 s d pasal 44"])


if __name__ == "__main__":
    unittest.main()
