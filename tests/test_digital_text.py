import copy
import unittest

from idn_dharmasastra_archive.ocr.judge.digital_text import (
    cross_source_quality,
    layer_matches_reading,
    unicode_guard,
)
from idn_dharmasastra_archive.ocr.judge.native import load_packaged_native, native_quality
from idn_dharmasastra_archive.ocr.judge.ocr_router import load_packaged_router
from idn_dharmasastra_archive.ocr.judge.page import native_page, reroute_file
from idn_dharmasastra_archive.ocr.record import INDRA, POPPLER, SCRIPT_READER

ENGLISH_PROSE = (
    "Article 12\n"
    "Each Contracting Party shall ensure that the competent authorities exchange information "
    "that is foreseeably relevant for carrying out the provisions of this Agreement or to the "
    "administration or enforcement of the domestic laws concerning taxes of every kind."
)

FRENCH_PROSE = (
    "Article 5\n"
    "Les Parties contractantes conviennent de promouvoir la coopération technique et scientifique "
    "dans le domaine de la gestion des ressources naturelles conformément à leurs législations "
    "nationales respectives en vigueur à la date de signature."
)

RUSSIAN_PROSE = (
    "Решение XXVIII/1: Внесение дополнительных изменений в Монреальский протокол. "
    "Принять в соответствии с процедурой, предусмотренной в пункте 4 статьи 9 Венской конвенции "
    "об охране озонового слоя, поправку к Монреальскому протоколу."
)

CHINESE_PROSE = (
    "第三条 证书系指根据本公约的规定颁发或承认的任何名称的有效证件，"
    "该证件允许其持有人担任其中所指定的或国家规章所规定的职务。"
    "第四条 具有证书系指恰当地持有有效证书，并符合本公约附件第一部分规定的各项标准和要求。"
)


def indra_reading(markdown: str) -> dict:
    lines = [{"text": line, "conf": 0.96, "box": [10, 40 * i, 500, 40 * i + 30]}
             for i, line in enumerate(markdown.splitlines()) if line.strip()]
    return {"markdown": markdown, "lines": lines,
            "blocks": [{"label": "Text", "text": markdown, "bbox": [10, 0, 500, 400]}]}


class UnicodeGuardTests(unittest.TestCase):
    def test_clean_indonesian_and_wingdings_bullets_pass(self):
        with_bullets = (
            "Pasal 3\n"
            "\uf0b7 Ketentuan ini berlaku untuk seluruh instansi pemerintah daerah.\n"
            "\uf0a7 Pengawasan dilaksanakan oleh pejabat yang berwenang setiap tahun."
        )
        self.assertEqual(unicode_guard(with_bullets), (True, "ok"))
        quality = native_quality(with_bullets, 2015, 0.0)
        self.assertEqual(quality["route"], "accept_native")

    def test_broken_chinese_tounicode_rejected_before_tier1(self):
        # Shifted ToUnicode sprays characters across 4+ non-Latin script families (like perpres_92_2021_6)
        broken = (
            "ᴰਾ᮷Ԧ ⴞᖅ ц⭼ᰐ㓯⭥䙊ؑབྷՊ (WRC-19) 2019 ᒤ ⋉Ժ䎛 䄔㕌 ࡽ䀰 "
            "ਭ䱵䗮ؑ㚄ⴏ 2019 ᒪь⮂ᰖ㓵⭫䙐ؗཝՐ ᮽԬ"
        )
        ok, reason = unicode_guard(broken)
        self.assertFalse(ok)
        self.assertEqual(reason, "mixed_nonlatin_scripts")
        self.assertEqual(native_quality(broken, 2021, 0.0)["route"], "retry_contrast")

    def test_arabic_presentation_forms_rejected_before_tier1(self):
        # Presentation forms drop letters in Poppler (like perpres_92_2021_5:p397)
        broken_arabic = "اﻟﻤﺠﻤﻮع اﻟﻜﻠﻲ ﻟﻠﻘﺮارات واﻟﺘﻮﺻﻴﺎت اﻟﺼﺎدرة ﻋﻦ اﻟﻤﺆﺗﻤﺮ اﻟﻌﺎﻟﻤﻲ"
        ok, reason = unicode_guard(broken_arabic)
        self.assertFalse(ok)
        self.assertEqual(reason, "arabic_presentation_forms")
        page = {"page": 1, "raster_axis_coverage": 0.0, "candidates": {POPPLER: {"text": broken_arabic}}}
        self.assertIsNone(native_page(page, 2021))

    def test_replacement_non_wingdings_pua_and_c0_controls_rejected(self):
        self.assertEqual(unicode_guard("Pasal 1 besarnya pensiun 2\ufffd%"), (False, "replacement_chars"))
        self.assertEqual(unicode_guard("HEA = \uf8eb 1 / (1 + KP) \uf8f8 * HP"), (False, "pua_chars"))
        self.assertEqual(unicode_guard("A" * 100 + "\x03\n\x03"), (False, "c0_controls"))
        self.assertEqual(unicode_guard("A" * 100 + "\n\x01\x02\x03\n"), (True, "ok"))  # one stamp in a broken font


class UnifiedCrossSourceTests(unittest.TestCase):
    def test_clean_foreign_prose_promoted_over_indra(self):
        for prose in (ENGLISH_PROSE, FRENCH_PROSE):
            ok, reason, metrics = layer_matches_reading(prose, f"## {prose}", raster=0.0)
            self.assertTrue(ok, (reason, metrics))
            self.assertEqual(reason, "accept_cross_source")

    def test_same_function_verifies_cyrillic_and_chinese_against_script_reader(self):
        for prose in (RUSSIAN_PROSE, CHINESE_PROSE):
            ok, reason, metrics = layer_matches_reading(prose, prose, raster=0.0)
            self.assertTrue(ok, (reason, metrics))
            self.assertEqual(reason, "accept_cross_source")

    def test_same_function_rejects_legacy_arabic_and_reordered_vertical_japanese(self):
        pop_legacy = "على كل طرؼ ينتج ادلواد اخلاضعة للرقابة يف ادلرفق كاك أف يضمن بالنسبة لفًتة اإلثين عشر شهرا التالية" * 2
        sr_clean = "على كل طرف ينتج المواد الخاضعة للرقابة في المرفق واو أن يضمن بالنسبة لفترة الإثني عشر شهرا التالية" * 2
        ok, reason, _ = layer_matches_reading(pop_legacy, sr_clean, raster=0.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "low_token_agreement")

        # Vertical Japanese reordered horizontally across columns loses character bigram order
        jp_sr = "第六条各締約国は要請があった場合には入国の許可及び一時的な滞在の許可又は一時的な滞在に係る期間の更新の許可についての不備のない申請を受理した後合理的な期間内に申請者に対して次の事項を通知する"
        jp_reordered = "".join(jp_sr[i::4] for i in range(4))
        ok_jp, reason_jp, _ = layer_matches_reading(jp_reordered, jp_sr, raster=0.0)
        self.assertFalse(ok_jp)
        self.assertIn(reason_jp, ("content_loss", "reading_order_mismatch"))

    def test_wrapped_html_table_stays_on_indra(self):
        cells = "".join(f"<tr><td>Row {i}</td><td>Value {i}</td></tr>" for i in range(5))
        table_html = f"<table>{cells}</table>"
        plain = "\n".join(f"Row {i}   Value {i}" for i in range(5)) + "\n" + ENGLISH_PROSE
        ok, reason, _ = layer_matches_reading(plain, table_html + "\n" + ENGLISH_PROSE, raster=0.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "keep_structured_table")

    def test_two_column_interleaved_text_rejected_by_order_excess(self):
        left = [f"Article {i} establishes mutual cooperation between states." for i in range(1, 11)]
        right = [f"Pasal {i} mengatur kerja sama timbal balik antar negara." for i in range(1, 11)]
        indra_col_order = "\n".join(left + right)
        poppler_interleaved = "\n".join(f"{a}    {b}" for a, b in zip(left, right))
        ok, reason, metrics = layer_matches_reading(poppler_interleaved, indra_col_order, raster=0.0)
        self.assertFalse(ok, metrics)
        self.assertEqual(reason, "reading_order_mismatch")

    def test_content_loss_and_digit_loss_rejected(self):
        # Missing paragraph from Poppler
        extra = " Additional annex values 100 200 300 400 500 600 700 800 900."
        ok, reason, _ = layer_matches_reading(ENGLISH_PROSE, ENGLISH_PROSE + extra, raster=0.0)
        self.assertFalse(ok)
        self.assertIn(reason, ("low_token_agreement", "content_loss", "digit_loss"))

        # Missing digits while word F1 and recall stay >= 0.95
        base = " ".join([ENGLISH_PROSE] * 4)
        with_digits = base + " 11 22 33 44 55 66"
        ok_d, reason_d, _ = layer_matches_reading(base, with_digits, raster=0.0)
        self.assertFalse(ok_d)
        self.assertEqual(reason_d, "digit_loss")

    def test_hidden_ocr_raster_requires_tighter_agreement(self):
        # Slight typos pass born-digital (raster=0) but fail scanned hidden-OCR (raster=0.20)
        words = ENGLISH_PROSE.split()
        noisy = " ".join(words[:-2] + ["typokind", "other"])
        ok_dig, _, _ = layer_matches_reading(noisy, ENGLISH_PROSE, raster=0.0)
        ok_scan, reason_scan, _ = layer_matches_reading(noisy, ENGLISH_PROSE, raster=0.20)
        self.assertTrue(ok_dig)
        self.assertFalse(ok_scan)
        self.assertEqual(reason_scan, "low_token_agreement")

    def test_reroute_promotes_stored_foreign_and_nonlatin_without_reading_pdf(self):
        model = load_packaged_router()
        # Page 1: French prose rejected by ml_native but proved by stored Indra reading -> promoted to poppler
        # Page 2: Russian prose rejected by ml_native but proved by stored script_reader -> promoted to poppler
        # Page 3: broken Arabic presentation forms wrongly accepted by Tier 1 -> demoted (needs_ocr_pages)
        broken_arabic = "اﻟﻤﺠﻤﻮع اﻟﻜﻠﻲ ﻟﻠﻘﺮارات واﻟﺘﻮﺻﻴﺎت اﻟﺼﺎدرة ﻋﻦ اﻟﻤﺆﺗﻤﺮ اﻟﻌﺎﻟﻤﻲ"
        french_rejected = (
            "RES248 (WRC-19) Conférence mondiale des radiocommunications.\n"
            "Considérant qu'il convient d'examiner les attributions de fréquences aux services mobiles "
            "par satellite dans la bande 1 518-1 559 MHz conformément aux dispositions du Règlement "
            "des radiocommunications adoptées à Charm el-Cheikh.\n"
            "L'Assemblée des radiocommunications (AR-19) décide d'inviter l'UIT-R à achever les études "
            "de partage et de compatibilité entre les systèmes IMT et les réseaux géostationnaires."
        )
        file = {
            "id": "perpres_99_2022",
            "pages": [
                {
                    "page": 1, "raster_axis_coverage": 0.15,
                    "candidates": {POPPLER: {"text": french_rejected}, INDRA: indra_reading(french_rejected)},
                    "tier": 3, "selected_engine": INDRA, "status": "tier3_queued",
                    "quality": {"route": "escalate_hard_page", "reasons": ["ml_router_flagged"]},
                },
                {
                    "page": 2, "raster_axis_coverage": 0.0,
                    "candidates": {
                        POPPLER: {"text": RUSSIAN_PROSE},
                        INDRA: indra_reading("PeweHne XXVIII/1 BHecenne"),
                        SCRIPT_READER: {"script": "cyrillic", "reader": "pp_ocrv5_cyrillic_mobile",
                                        "model_sha256": "0" * 64, "conf": 0.98, "text": RUSSIAN_PROSE, "lines": []},
                    },
                    "tier": 3, "selected_engine": INDRA, "status": "tier3_queued",
                    "quality": {"route": "escalate_hard_page", "reasons": ["ml_router_flagged"]},
                },
                {
                    "page": 3, "raster_axis_coverage": 0.0,
                    "candidates": {POPPLER: {"text": broken_arabic}},
                    "tier": 1, "selected_engine": POPPLER, "status": "auto_accepted",
                    "quality": {"router": "ml_native", "route": "accept_native", "reasons": []},
                },
            ],
        }
        self.assertIsNone(native_page(file["pages"][0], 2022))
        self.assertIsNone(native_page(file["pages"][1], 2022))
        stats = reroute_file(file, model)
        p1, p2, p3 = file["pages"]
        self.assertEqual((p1["tier"], p1["selected_engine"], p1["status"]), (1, POPPLER, "auto_accepted"))
        self.assertEqual(p1["quality"]["metrics"]["verified_by"], INDRA)
        self.assertEqual((p2["tier"], p2["selected_engine"], p2["status"]), (1, POPPLER, "auto_accepted"))
        self.assertEqual(p2["quality"]["metrics"]["verified_by"], SCRIPT_READER)
        self.assertEqual(stats["dequeued_pages"], 2)
        self.assertEqual(stats["needs_ocr_pages"], 1)
        self.assertIsNotNone(cross_source_quality(copy.deepcopy(p1)))
        self.assertIsNotNone(cross_source_quality(copy.deepcopy(p2)))


if __name__ == "__main__":
    unittest.main()
