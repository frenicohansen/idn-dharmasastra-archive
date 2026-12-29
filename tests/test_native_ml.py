import json
import sys
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.judge.native import (
    assess_native_page,
    extract_native_features,
    load_packaged_native,
)
from idn_dharmasastra_archive.ocr.judge.ocr_router import CharNGramLM, LinearRouter

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import distill_native as distill

PROSE = ("Peraturan daerah ini mulai berlaku pada tanggal diundangkan. "
         "Setiap orang wajib menaati ketentuan yang diatur dalam peraturan ini.\n"
         "Bupati menetapkan pedoman pelaksanaan peraturan daerah ini dengan peraturan bupati.")


def fitted_lm() -> CharNGramLM:
    return CharNGramLM.fit([PROSE] * 20)


def router(feature: str, threshold: float = 0.5) -> LinearRouter:
    return LinearRouter([feature], [0.0], [1.0], [1.0], -2.0, threshold)


class NativeFeatureTests(unittest.TestCase):
    def setUp(self):
        self.lm = fitted_lm()

    def test_features_are_stable_floats_for_any_text(self):
        keys = None
        for text in (PROSE, "", "   \n", "12 34 56", "\ufffd\ufffd\ufffd"):
            features = extract_native_features(text, lm=self.lm, year=2001)
            self.assertTrue(all(isinstance(value, float) for value in features.values()))
            keys = keys or list(features)
            self.assertEqual(list(features), keys)

    def test_spaced_letters_and_replacement_characters_show_in_character_features(self):
        clean = extract_native_features(PROSE, lm=self.lm)
        spaced = extract_native_features(" ".join(PROSE), lm=self.lm)
        broken = extract_native_features(PROSE.replace("a", "\ufffd"), lm=self.lm)
        self.assertGreater(spaced["single_letter_run"], clean["single_letter_run"] + 20)
        self.assertGreater(spaced["single_char_token_frac"], 0.5)
        self.assertGreater(broken["replacement_frac"], 0.05)
        self.assertGreater(broken["page_bpc"], clean["page_bpc"])

    def test_a_script_the_model_never_saw_scores_worse_than_the_prose_it_learned(self):
        clean = extract_native_features(PROSE, lm=self.lm)
        mojibake = extract_native_features("Ã¢â‚¬ Ã© Ã¶ Â§ Ã¼ Ã¤ Ã¯", lm=self.lm)
        self.assertGreater(mojibake["token_bpc_mean"], clean["token_bpc_mean"])
        self.assertGreater(mojibake["non_ascii_frac"], 0.3)

    def test_the_old_spelling_year_flag_follows_the_year(self):
        self.assertEqual(extract_native_features(PROSE, lm=self.lm, year=1950)["is_pre_1973"], 1.0)
        self.assertEqual(extract_native_features(PROSE, lm=self.lm, year=1990)["is_pre_1973"], 0.0)
        self.assertEqual(extract_native_features(PROSE, lm=self.lm)["is_pre_1973"], 0.0)


class NativeRoutingTests(unittest.TestCase):
    def setUp(self):
        self.lm = fitted_lm()

    def test_a_layer_with_no_text_is_never_accepted(self):
        for text in ("", "  \n\n \t"):
            result = assess_native_page(text, lm=self.lm, router=router("n_lines"), year=2001)
            self.assertEqual((result["route"], result["reasons"]), ("retry_contrast", ["empty_text_layer"]))

    def test_the_router_threshold_decides_and_the_score_is_recorded(self):
        low = assess_native_page(PROSE, lm=self.lm, router=router("single_letter_run"), year=2001)
        high = assess_native_page(" ".join(PROSE), lm=self.lm, router=router("single_letter_run"), year=2001)
        self.assertEqual((low["route"], low["reasons"]), ("accept_native", []))
        self.assertEqual((high["route"], high["reasons"]), ("retry_contrast", ["ml_native_flagged"]))
        self.assertLess(low["score"], low["threshold"])
        self.assertGreaterEqual(high["score"], high["threshold"])
        self.assertEqual(low["router"], "ml_native")


class PackagedNativeModelTests(unittest.TestCase):
    def test_model_data_ships_with_the_package(self):
        lm, model = load_packaged_native()
        data = files("idn_dharmasastra_archive.ocr").joinpath("data")
        self.assertEqual(json.loads(data.joinpath("native_router_model.json").read_text(encoding="utf-8"))["threshold"],
                         model.threshold)
        self.assertGreater(lm.bits_per_char("Peraturan daerah"), 0)
        self.assertTrue(0 < model.threshold <= 1)

    def test_packaged_model_accepts_clean_prose_and_rejects_fragmented_words(self):
        lm, model = load_packaged_native()
        clean = "\n".join([
            "                         PRESIDEN REPUBLIK INDONESIA",
            "Pasal 5",
            "(1) Setiap orang yang melakukan kegiatan usaha wajib memiliki izin yang diberikan oleh Bupati",
            "     sesuai dengan ketentuan peraturan perundang-undangan yang berlaku pada saat peraturan",
            "     daerah ini diundangkan, dan dilaporkan kepada Dinas yang membidangi urusan tersebut.",
            "(2) Ketentuan lebih lanjut mengenai tata cara pemberian izin diatur dengan Peraturan Bupati.",
        ] * 3)
        fragmented = "\n".join(
            "Pen yesu aian pen siu n pok ok sebagaim an a dim ak su d dalam Pasal 2, dit et apk an den gan Kepu t u san"
            for _ in range(18))
        self.assertEqual(assess_native_page(clean, lm=lm, router=model, year=2015)["route"], "accept_native")
        self.assertNotEqual(assess_native_page(fragmented, lm=lm, router=model, year=2015)["route"], "accept_native")


class NativeLabelTests(unittest.TestCase):
    def test_agreement_ignores_punctuation_spacing_and_marks_split_words(self):
        same = distill.agreement("PRESIDEN -3- Pasal 1", "PRESIDEN - 3 - Pasal 1")
        split = distill.agreement("Pen yesu aian pen siu n pok ok", "Penyesuaian pensiun pokok")
        self.assertEqual((same["cer"], same["token_f1"]), (0.0, 1.0))
        self.assertLess(split["cer"], 0.05)
        self.assertEqual(split["token_f1"], 0.0)

    def test_labels_need_the_two_readings_to_agree_or_clearly_differ(self):
        self.assertEqual(distill.label({"cer": 0.02, "token_f1": 0.97}, 3.0), 0)
        self.assertEqual(distill.label({"cer": 0.02, "token_f1": 0.30}, 3.0), 1)
        # Same words in another order is not a bad layer: Indra's order model is the likelier one to be wrong.
        self.assertIsNone(distill.label({"cer": 0.60, "token_f1": 0.95}, 3.0))
        # A reading that does not look like text cannot condemn the layer.
        self.assertIsNone(distill.label({"cer": 0.90, "token_f1": 0.10}, 7.0))

    def test_split_follows_the_regulation_and_wilson_interval_brackets_the_rate(self):
        self.assertEqual({distill.split_of(7) for _ in range(3)}, {distill.split_of(7)})
        self.assertEqual({distill.split_of(n) for n in range(40)}, {0, 1})
        low, high = distill.wilson(2, 87)
        self.assertTrue(low < 2 / 87 < high)
        self.assertEqual(distill.wilson(0, 0), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
