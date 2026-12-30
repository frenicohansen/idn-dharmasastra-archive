import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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
        # Strong single-script Arabic page with minor runner-up noise stays Arabic
        self.assertEqual(sr.classify_decision({"Arab": 0.89, "Hebr": 0.38, "Latn": 0.15}, indra_mean_conf=0.55), "arabic")
        # A plain Arabic page can get a strong second script (perpres_95_2016_2 page 111)
        self.assertEqual(sr.classify_decision({"Arab": 0.8293, "Cyrl": 0.6561, "Latn": 0.26}, indra_mean_conf=0.55), "arabic")
        # Horizontal layout disambiguates Chinese from vertical Japanese even with Jpan bleed
        self.assertEqual(sr.classify_decision({"Hani": 0.65, "Jpan": 0.35, "Latn": 0.10}, vertical=False), "chinese")
        self.assertEqual(sr.classify_decision({"Hani": 0.78, "Jpan": 0.20, "Latn": 0.10}, vertical=True), "japanese_vertical")

    def test_low_confidence_fallback_triggers_when_latin_is_low(self):
        probs = {"Latn": 0.15, "Geor": 0.38}
        self.assertEqual(sr.classify_decision(probs, indra_mean_conf=0.62), "georgian")

    def test_unconfigured_script_returns_script_code_for_unread(self):
        probs = {"Latn": 0.05, "Hebr": 0.82}
        self.assertEqual(sr.classify_decision(probs, indra_mean_conf=0.50), "hebr")


class ScriptReaderSuiteTests(unittest.TestCase):
    def suite(self, probs, **readings):
        suite = sr.ScriptReaderSuite.__new__(sr.ScriptReaderSuite)
        suite.classifier = Mock(sha256=sr.CLASSIFIER_SHA256)
        suite.classifier.predict.return_value = probs
        suite.ppocr = suite.tesseract = Mock()
        suite.ppocr.read.side_effect = lambda gray, script: readings[script]
        return suite

    def test_map_reader_confirms_latin_but_does_not_supply_the_published_text(self):
        text = "PRESIDEN REPUBLIK INDONESIA\nPROV. PAPUA BARAT DAYA"
        for code, prob, latn, extra in (
            ("Hani", 0.53, 0.28, {}),
            ("Armn", 0.64, 0.28, {}),
            ("Mymr", 0.55, 0.46, {}),
            ("Khmr", 0.56, 0.45, {"khmer": {"script": "khmer", "reader": "tesseract_khm",
                                            "conf": 0.30, "text": "កម្ពុជា"}}),
        ):
            with self.subTest(script=code), patch.object(sr, "is_vertical_layout", return_value=False):
                probe = {"script": "chinese", "reader": "pp_ocrv5_chinese_mobile", "conf": 0.82, "text": text}
                suite = self.suite({code: prob, "Latn": latn}, chinese=probe, **extra)
                candidate, gate = suite.read_page(None, indra_text=text)
                self.assertIsNone(gate["routed"])
                self.assertEqual(gate["revision"], sr.GATE_REVISION)
                self.assertIn(probe, [candidate, *candidate.get("alternatives", [])])

    def test_sparse_map_uses_a_matching_latin_line(self):
        probe = {"script": "chinese", "reader": "pp_ocrv5_chinese_mobile", "conf": 0.63,
                 "text": "II 178 2 24\nLAUT HALMAHERA\n信",
                 "lines": [{"text": "LAUT HALMAHERA", "conf": 0.98}]}
        suite = self.suite({"Hani": 0.81, "Latn": 0.12}, chinese=probe)
        with patch.object(sr, "is_vertical_layout", return_value=False):
            candidate, gate = suite.read_page(None, indra_text="II 178 2 24\nL A U T H A L M A H E R A")
        self.assertIsNone(gate["routed"])
        self.assertEqual(candidate, probe)

    def test_uncertain_japanese_body_stays_unread_despite_latin_heading(self):
        japanese = {"script": "japanese_vertical", "reader": "tesseract_jpn_vert",
                    "text": "日本国とインドネシア共和国", "conf": 0.80}
        suite = self.suite({"Jpan": 0.62, "Latn": 0.26}, japanese_vertical=japanese)
        with patch.object(sr, "is_vertical_layout", return_value=True):
            candidate, gate = suite.read_page(None, indra_text="REPUBLIK INDONESIA")
        self.assertEqual(gate["routed"], "japanese_vertical")
        self.assertFalse(sr.is_readable(candidate))
        suite.ppocr.read.assert_called_once_with(None, "japanese_vertical")

    def test_serbian_title_called_greek_is_read_as_cyrillic(self):
        cyrillic = {"script": "cyrillic", "reader": "pp_ocrv5_cyrillic_mobile",
                    "text": "МЕМОРАНДУМ О РАЗУМЕВАЊУ", "conf": 0.78}
        suite = self.suite({"Grek": 0.52, "Cyrl": 0.186, "Latn": 0.20}, cyrillic=cyrillic)
        candidate, gate = suite.read_page(None, indra_text="PEПYБЛNKA")
        self.assertEqual(candidate, cyrillic)
        self.assertEqual(gate["routed"], "cyrillic")

    def test_competing_foreign_alphabets_keep_the_unread_warning(self):
        suite = self.suite({"Hebr": 0.52, "Grek": 0.37, "Cyrl": 0.13, "Latn": 0.40})
        candidate, gate = suite.read_page(None, indra_text="KOH3YnAPHE MnCUJE")
        self.assertEqual(gate["routed"], "hebr")
        self.assertFalse(sr.is_readable(candidate))
        suite.ppocr.read.assert_not_called()

    def test_latin_noise_does_not_unlock_an_unread_foreign_page(self):
        probe = {"script": "chinese", "reader": "pp_ocrv5_chinese_mobile",
                 "text": "SOME LATIN LETTERS FROM A HEADER", "conf": 0.93}
        suite = self.suite({"Hani": 0.61, "Latn": 0.26}, chinese=probe)
        with patch.object(sr, "is_vertical_layout", return_value=False):
            candidate, gate = suite.read_page(None, indra_text="HJI LLI HLKH HKO LJKI WIIK")
        self.assertEqual(gate["routed"], "chinese")
        self.assertFalse(sr.is_readable(candidate))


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

    def test_script_property_majority_counts_letters_only(self):
        candidate = {"script": "chinese", "reader": "pp_ocrv5_chinese_mobile", "conf": 0.99}
        self.assertTrue(sr.is_readable({**candidate, "text": "中文𠀀 123 / A"}))
        self.assertFalse(sr.is_readable({**candidate, "text": "中 A 123"}))
        self.assertFalse(sr.is_readable({**candidate, "text": "345 678"}))
        self.assertFalse(sr.is_readable({**candidate, "text": "MAP OF PAPUA 中文"}))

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


class ScriptPipelineIntegrationTests(unittest.TestCase):
    def _indra_garbage(self, conf: float = 0.52):
        lines = [
            {"text": "CTATb4 1 Ha3eMHLIe H KOCMHHeCKHe CJIyKOBBI", "conf": conf, "box": [10, 10, 500, 40]},
            {"text": "COBMeCTHO HCHOIL3yIOIIHe NOoCbI HacTOT", "conf": conf, "box": [10, 50, 500, 80]},
            {"text": "BLIe 1 rrL Pa3neJI II npeacraBIaer", "conf": conf, "box": [10, 90, 500, 120]},
            {"text": "coGo ycHeHHe aHTeHHM nHeMHHKa", "conf": conf, "box": [10, 130, 500, 160]},
        ]
        md = "\n".join(line["text"] for line in lines)
        return {"markdown": md, "lines": lines, "blocks": [{"label": "Text", "text": md, "bbox": [10, 10, 500, 160]}]}

    def _page(self, number: int, *, poppler: str = "", indra: dict | None = None, raster: float = 1.0):
        cands = {"poppler": {"text": poppler}}
        if indra is not None:
            cands["indra_tiny"] = indra
        return {
            "page": number,
            "source_url": f"https://archive.org/download/x/perpres_9_2022.pdf#page={number}",
            "raster_axis_coverage": raster,
            "candidates": cands,
            "tier": 3 if indra else 1,
            "selected_engine": "indra_tiny" if indra else "poppler",
            "status": "tier3_queued" if indra else "auto_accepted",
            "quality": {"route": "escalate_hard_page" if indra else "accept_native", "reasons": []},
            "markdown": "", "lines": [], "blocks": [],
            "pdf_facts_v1": {"size": "595 842 0", "ink": "0" * 192, "ink_all": 0.05,
                             "ink_out": 0.0, "ink_layer": 0.0, "rules": {"h": [], "v": []}, "words": []},
        }

    def test_text_gate_selects_nonlatin_scans_and_rejected_digital_layers_only(self):
        from idn_dharmasastra_archive.ocr.judge.digital_text import wants_script_gate
        from idn_dharmasastra_archive.ocr.judge.ocr_router import load_packaged_router

        lm, _ = load_packaged_router()
        scan_nl = self._page(1, indra=self._indra_garbage(0.55), raster=1.0)
        self.assertTrue(wants_script_gate(scan_nl, lm)[0])

        # Already classified by pinned classifier -> skipped
        scan_checked = {**scan_nl, "script_gate": {"model_sha256": sr.CLASSIFIER_SHA256, "top_script": "Latn", "top_prob": 0.9}}
        self.assertFalse(wants_script_gate(scan_checked, lm)[0])

        # Clean Indonesian scan -> skipped (high conf / low bpc)
        clean_id = self._page(2, indra={
            "markdown": "Pasal 1\nPeraturan Pemerintah ini mulai berlaku.\nSetiap orang wajib menaati ketentuan ini.",
            "lines": [
                {"text": "Pasal 1", "conf": 0.97, "box": [0, 0, 100, 20]},
                {"text": "Peraturan Pemerintah ini mulai berlaku.", "conf": 0.96, "box": [0, 30, 400, 50]},
                {"text": "Setiap orang wajib menaati ketentuan ini.", "conf": 0.95, "box": [0, 60, 400, 80]},
            ],
            "blocks": [],
        })
        self.assertFalse(wants_script_gate(clean_id, lm)[0])

        # Rejected digital page with Arabic presentation forms -> always enters gate
        broken_ar = "اﻟﻤﺠﻤﻮع اﻟﻜﻠﻲ ﻟﻠﻘﺮارات واﻟﺘﻮﺻﻴﺎت اﻟﺼﺎدرة ﻋﻦ اﻟﻤﺆﺗﻤﺮ اﻟﻌﺎﻟﻤﻲ"
        dig_ar = self._page(3, poppler=broken_ar, indra=self._indra_garbage(0.91), raster=0.0)
        self.assertTrue(wants_script_gate(dig_ar, lm)[0])

    def test_restore_stored_indra_and_plan_ambiguous_legacy_verdicts_again(self):
        from idn_dharmasastra_archive.ocr.judge.digital_text import wants_script_gate
        from idn_dharmasastra_archive.ocr.judge.ocr_router import load_packaged_router
        from idn_dharmasastra_archive.ocr.judge.page import reroute_file

        indra = self._indra_garbage(conf=0.95)
        texts = ["PRESIDEN", "REPUBLIK INDONESIA", "PROVINSI PAPUA BARAT DAYA", "KABUPATEN RAJA AMPAT"]
        for line, text in zip(indra["lines"], texts):
            line["text"] = text
        indra["markdown"] = indra["blocks"][0]["text"] = "\n".join(texts)
        page = self._page(1, indra=indra)
        page["script_gate"] = {"model_sha256": sr.CLASSIFIER_SHA256, "top_script": "Hani",
                               "top_prob": 0.53, "latn_prob": 0.28, "routed": "chinese"}
        wrong = {"script": "chinese", "reader": "pp_ocrv5_chinese_mobile", "conf": 0.85,
                 "text": indra["markdown"]}
        page["candidates"]["script_reader"] = wrong
        page["selected_engine"] = "script_reader"
        model = load_packaged_router()
        self.assertTrue(wants_script_gate(page, model[0])[0])
        stats = reroute_file({"id": "perpres_81_2023_3", "pages": [page]}, model)
        self.assertEqual(stats["engine_changes"], 1)
        self.assertEqual(page["selected_engine"], "indra_tiny")
        self.assertEqual(page["candidates"]["script_reader"], wrong)
        self.assertIsNone(page["script_gate"]["routed"])
        self.assertFalse(wants_script_gate(page, model[0])[0])

    def test_apply_outcome_reroute_and_publish_for_readable_verified_and_unread_pages(self):
        from idn_dharmasastra_archive.ocr.convert import apply_outcome, plan_record, summarize
        from idn_dharmasastra_archive.ocr.judge.ocr_router import load_packaged_router
        from idn_dharmasastra_archive.ocr.judge.page import reroute_file
        from idn_dharmasastra_archive.ocr.publish import dataset, export
        from idn_dharmasastra_archive.ocr.convert.pass_jobs import check_outcome, empty_outcome

        model = load_packaged_router()
        ru_prose = (
            "Решение XXVIII/1: Внесение дополнительных изменений в Монреальский протокол. "
            "Принять в соответствии с процедурой, предусмотренной в пункте 4 статьи 9 Венской конвенции "
            "об охране озонового слоя, поправку к Монреальскому протоколу."
        )
        p1 = self._page(1, indra=self._indra_garbage(0.55), raster=1.0)  # scanned Cyrillic -> doubtful script_reader
        p2 = self._page(2, poppler=ru_prose, indra=self._indra_garbage(0.55), raster=0.0)  # digital Russian -> verified poppler
        p3 = self._page(3, indra=self._indra_garbage(0.50), raster=1.0)  # faint Georgian conf=0.61 -> unread
        p4 = self._page(4, indra=self._indra_garbage(0.50), raster=1.0)  # vertical Japanese conf=0.81 (<0.85) -> unread

        file = {
            "id": "perpres_9_2022", "bpk_id": 999, "bpk_detail_url": None, "bpk_url": None,
            "bpk_filename": "perpres_9_2022.pdf", "archive_url": "https://archive.org/download/x/perpres_9_2022.pdf",
            "sha256": "a" * 64, "format": "pdf", "part": 1, "inner": None, "inner_path": None,
            "status": "processed", "page_count": 4, "pages": [p1, p2, p3, p4], "outline": [], "table_links": [],
        }
        record = {"schema_version": 2, "pipeline_version": 1, "bpk_id": 999, "files": [file]}
        summarize(record)

        work = plan_record(record, set(), set(), script=True, lm=model[0])
        self.assertEqual(work["perpres_9_2022"]["script"], [1, 2, 3, 4])

        got = empty_outcome()
        gate_ok = {"model_sha256": sr.CLASSIFIER_SHA256, "top_script": "Cyrl", "top_prob": 0.94, "latn_prob": 0.1, "routed": "cyrillic"}
        got["script_gate"] = {1: gate_ok, 2: gate_ok, 3: gate_ok, 4: gate_ok}
        got["script"] = {
            1: {"script": "cyrillic", "reader": "pp_ocrv5_cyrillic_mobile",
                "model_sha256": sr.MODELS["cyrillic_PP-OCRv5_mobile_rec.onnx"]["sha256"],
                "conf": 0.96, "text": "Статья 1\nСоглашение между Правительством.",
                "lines": [
                    {"text": "Статья 1", "box": [10, 10, 200, 40], "conf": 0.97},
                    {"text": "Соглашение между Правительством.", "box": [10, 50, 500, 80], "conf": 0.95},
                ]},
            2: {"script": "cyrillic", "reader": "pp_ocrv5_cyrillic_mobile",
                "model_sha256": sr.MODELS["cyrillic_PP-OCRv5_mobile_rec.onnx"]["sha256"],
                "conf": 0.98, "text": ru_prose,
                "lines": [{"text": ru_prose, "box": [10, 10, 500, 80], "conf": 0.98}]},
            3: {"script": "georgian", "reader": "tesseract_kat",
                "model_sha256": sr.MODELS["kat.traineddata"]["sha256"],
                "conf": 0.61, "text": "შეთანხმება",
                "lines": [{"text": "შეთანხმება", "box": [10, 10, 300, 40], "conf": 0.61}]},
            4: {"script": "japanese_vertical", "reader": "tesseract_jpn_vert",
                "model_sha256": sr.MODELS["jpn_vert.traineddata"]["sha256"],
                "conf": 0.81, "text": "第六条",
                "lines": [{"text": "第六条", "box": [10, 10, 100, 200], "conf": 0.81}]},
        }
        check_outcome(work, {"perpres_9_2022": got})
        stats, queued = apply_outcome(record, {"perpres_9_2022": got}, model)
        self.assertEqual(stats["script_pages"], 4)
        self.assertEqual(queued, [])

        # Verify page verdicts & Indra preserved under candidates
        self.assertEqual((p1["selected_engine"], p1["status"], p1["tier"]), ("script_reader", "needs_review", 2))
        self.assertIn("indra_tiny", p1["candidates"])
        self.assertEqual((p2["selected_engine"], p2["status"], p2["tier"]), ("poppler", "auto_accepted", 1))
        self.assertEqual(p2["quality"]["metrics"]["verified_by"], "script_reader")
        self.assertEqual((p3["selected_engine"], p3["status"], p3["tier"]), (None, "needs_review", 2))
        self.assertEqual((p4["selected_engine"], p4["status"], p4["tier"]), (None, "needs_review", 2))
        self.assertIn("indra_tiny", p3["candidates"])

        # Reroute preserves all 4 verdicts without PDF rereads and never publishes Indra's Latin nonsense
        reroute_file(file, model)
        self.assertEqual([p["selected_engine"] for p in file["pages"]], ["script_reader", "poppler", None, None])

        # Dataset build: p1 doubtful (script_reader), p2 text_layer (only other_script), p3 & p4 unread with PDF link
        reg, evidence = dataset.build(record, None)
        self.assertEqual([row["quality"] for row in evidence], ["doubtful", "doubtful", "unread", "unread"])
        self.assertEqual(evidence[1]["reader"], "text_layer")
        reasons = [[mark["reason"] for mark in row["doubts"]] for row in evidence]
        self.assertEqual(reasons[1], ["other_script"])
        self.assertIn("non_latin_script_ocr", reasons[0])
        self.assertIn("non_latin_script_unread", reasons[2])
        self.assertIn("non_latin_script_unread", reasons[3])
        self.assertIn("Статья 1", reg["text"])
        self.assertIn("Монреальский протокол", reg["text"])
        self.assertIn("[Halaman 3 tidak terbaca](https://archive.org/download/x/perpres_9_2022.pdf#page=3)", reg["text"])
        self.assertIn("[Halaman 4 tidak terbaca](https://archive.org/download/x/perpres_9_2022.pdf#page=4)", reg["text"])
        self.assertNotIn("CTATb4", reg["text"])  # Indra's Latin nonsense never published
        self.assertIn("indra_tiny", evidence[0]["readings"])
        self.assertIn("script_reader", evidence[2]["readings"])

        # Export is cut from the published regulation: the script reader's text and the PDF link of an unread page
        chunks = export.regulation_chunks(reg)
        self.assertTrue(chunks)
        exported = "\n".join(chunk["text"] for chunk in chunks)
        self.assertIn("Статья 1", exported)
        figures = {chunk["sources"][0]["page"]: chunk for chunk in chunks if chunk["kind"] == "figure"}
        self.assertEqual({3, 4}, set(figures))   # an unread page is a chunk of its own with the link to its PDF page
        self.assertEqual("https://archive.org/download/x/perpres_9_2022.pdf#page=3", figures[3]["sources"][0]["url"])
        self.assertEqual("unread", figures[4]["quality_status"])
        self.assertEqual({"ru"}, {chunk["language"] for chunk in chunks if chunk["kind"] == "clause"})
        self.assertNotIn("CTATb4", exported)

    def test_records_pass_fails_loudly_at_startup_when_script_model_missing(self):
        from idn_dharmasastra_archive.ocr.run import records_pass as rp

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "data/mapping").mkdir(parents=True)
            missing_dir = base / "no-models"
            with patch("pathlib.Path.cwd", return_value=base):
                with self.assertRaises(SystemExit) as ctx:
                    rp.main(["--no-second-reading", "--script-models", str(missing_dir), "--plan"])
            self.assertEqual(ctx.exception.code, rp.EXIT_MODEL)

    def test_colab_remote_fails_loudly_when_script_models_missing(self):
        import json
        from idn_dharmasastra_archive.ocr.run import records_pass as rp

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            unit = base / "unit.json"
            unit.write_text(json.dumps([{
                "reg": {"bpk_id": 1, "path": "a/regulations/1.json", "jenis": "pp", "year": 2020, "size": 100},
                "work": {"pp_1_2020": {"entry": {"id": "pp_1_2020", "format": "pdf", "sha256": "a" * 64, "archive_url": "u"},
                                       "facts": [], "indra": [], "tables": [], "gpu": [], "second": [], "mixed": [], "script": [1]}},
                "info": {},
            }]))
            code = rp.remote(unit, base / "result.tgz", base / "scratch")
            self.assertEqual(code, rp.EXIT_MODEL)
