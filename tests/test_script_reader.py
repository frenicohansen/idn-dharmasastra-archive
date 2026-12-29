import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.read import script_reader as sr


class ScriptClassifierDecisionTests(unittest.TestCase):
    def test_latin_pages_do_not_trigger(self):
        self.assertIsNone(sr.classify_decision({"Latn": 0.92, "Cyrl": 0.10}, indra_mean_conf=0.80))
        self.assertIsNone(sr.classify_decision({"Latn": 0.48, "Arab": 0.46}, indra_mean_conf=0.65))
        self.assertIsNone(sr.classify_decision({"Latn": 0.20, "Arab": 0.38}, indra_mean_conf=0.75))

    def test_all_eight_configured_scripts_route_correctly(self):
        for code, expected in (
            ("Cyrl", "cyrillic"), ("Hani", "chinese"), ("Hang", "korean"),
            ("Arab", "arabic"), ("Deva", "devanagari"), ("Khmr", "khmer"),
            ("Geor", "georgian"), ("Jpan", "japanese_vertical"),
        ):
            probs = {"Latn": 0.10, code: 0.85}
            self.assertEqual(sr.classify_decision(probs, indra_mean_conf=0.60), expected, code)

    def test_vertical_japanese_with_kanji_is_japanese_not_multi_script(self):
        probs = {"Hani": 0.569, "Jpan": 0.443, "Latn": 0.249}
        self.assertEqual(sr.classify_decision(probs, indra_mean_conf=0.55), "japanese_vertical")

    def test_multilingual_un_cover_routes_to_multi_unread(self):
        probs = {"Arab": 0.48, "Cyrl": 0.42, "Hani": 0.41, "Latn": 0.30}
        self.assertEqual(sr.classify_decision(probs, indra_mean_conf=0.50), "multi")

    def test_low_confidence_fallback_triggers_when_latin_is_low(self):
        probs = {"Latn": 0.15, "Geor": 0.38}
        self.assertEqual(sr.classify_decision(probs, indra_mean_conf=0.62), "georgian")

    def test_unconfigured_script_returns_script_code_for_unread(self):
        probs = {"Latn": 0.05, "Hebr": 0.82}
        self.assertEqual(sr.classify_decision(probs, indra_mean_conf=0.50), "hebr")


class ConfidenceAndValidationTests(unittest.TestCase):
    def test_confidence_thresholds_gate_readable_vs_unread(self):
        base = {"script": "arabic", "reader": "tesseract_ara", "model_sha256": "a" * 64, "text": "نص", "lines": []}
        self.assertTrue(sr.is_readable({**base, "conf": 0.75}))
        self.assertFalse(sr.is_readable({**base, "conf": 0.749}))
        self.assertFalse(sr.is_readable({**base, "conf": 0.99, "text": "   "}))
        self.assertFalse(sr.is_readable({**base, "conf": 0.99, "reader": None}))

        jp = {**base, "script": "japanese_vertical", "reader": "tesseract_jpn_vert", "text": "第六条"}
        self.assertFalse(sr.is_readable({**jp, "conf": 0.84}))
        self.assertTrue(sr.is_readable({**jp, "conf": 0.85}))

    def test_candidate_and_gate_validators(self):
        good = {
            "script": "cyrillic", "reader": "pp_ocrv5_cyrillic_mobile",
            "model_sha256": "a" * 64, "conf": 0.95, "text": "Статья 1",
            "lines": [{"text": "Статья 1", "box": [1, 2, 30, 20], "conf": 0.95}],
        }
        self.assertIsNone(sr.invalid_script_reading(good))
        self.assertIsNotNone(sr.invalid_script_reading({**good, "conf": 1.5}))
        self.assertIsNotNone(sr.invalid_script_reading({**good, "model_sha256": "short"}))
        self.assertIsNotNone(sr.invalid_script_reading({**good, "lines": [{"text": "x", "box": [1, 2], "conf": 0.9}]}))

        gate = {"model_sha256": sr.CLASSIFIER_SHA256, "top_script": "Latn", "top_prob": 0.91, "routed": None}
        self.assertIsNone(sr.invalid_script_gate(gate))
        self.assertIsNotNone(sr.invalid_script_gate({**gate, "model_sha256": "0" * 64}))


class RequirementVerificationTests(unittest.TestCase):
    def test_verify_models_fails_loudly_when_missing_or_wrong_hash_or_missing_tesseract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                sr.verify_models(root / "missing", check_tesseract=False)
            with self.assertRaises(FileNotFoundError):
                sr.verify_models(root, check_tesseract=False)

            fake_models = {}
            for name in sr.MODELS:
                data = f"fake:{name}".encode()
                (root / name).write_bytes(data)
                fake_models[name] = {**sr.MODELS[name], "sha256": hashlib.sha256(data).hexdigest()}

            with patch.dict(sr.MODELS, fake_models, clear=True):
                verified = sr.verify_models(root, check_tesseract=False)
                self.assertEqual(set(verified), set(fake_models))
                # Tamper one file
                (root / "ara.traineddata").write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    sr.verify_models(root, check_tesseract=False)

            with patch.object(sr, "load_tesseract_lib", side_effect=RuntimeError("no libtesseract")):
                with self.assertRaises(RuntimeError):
                    sr.verify_models(root, check_tesseract=True)


if __name__ == "__main__":
    unittest.main()
