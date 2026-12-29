import argparse
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.judge.ocr_router import (
    CharNGramLM,
    DualCharLM,
    LinearRouter,
    TreeEnsembleRouter,
    extract_page_features,
    furniture_line_indices,
    load_packaged_router,
    load_router,
)

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import distill_router as distill


ID_TEXT = "Peraturan ini berlaku sejak tanggal diundangkan dan mengatur hak warga negara."
EN_TEXT = "The parties to this agreement shall cooperate in accordance with the terms of this treaty."


def line(text, box=None, conf=0.95):
    return {"text": text, "box": box, "conf": conf}


def page(lines=(), blocks=(), **meta):
    return {"candidates": {"indra_tiny": {"lines": list(lines), "blocks": list(blocks)}}, **meta}


class RouterFeatureTests(unittest.TestCase):
    def test_dual_char_lm_learns_both_languages_and_round_trips(self):
        id_lm = CharNGramLM.fit([ID_TEXT, "Pemerintah daerah melaksanakan peraturan tentang pengadaan barang."] * 8)
        en_lm = CharNGramLM.fit([EN_TEXT, "The terms of this treaty shall remain in force."] * 8)
        lm = DualCharLM.from_dict(json.loads(json.dumps(DualCharLM(id_lm, en_lm).to_dict())))
        for text, language in [(ID_TEXT, "id_bpc"), (EN_TEXT, "en_bpc")]:
            score = lm.bits_per_char(text)
            self.assertEqual(score, DualCharLM(id_lm, en_lm).bits_per_char(text))
            self.assertEqual(score["min_bpc"], score[language])
            for junk in ("RAMYWAR", "¡entang", "ber1aku"):
                self.assertGreater(lm.bits_per_char(junk)["min_bpc"], score["min_bpc"] + 1)
        self.assertEqual(id_lm.bits_per_char("  "), 0)
        self.assertEqual(DualCharLM(id_lm).bits_per_char(ID_TEXT)["min_bpc"], id_lm.bits_per_char(ID_TEXT))

    def test_furniture_uses_repeated_margin_bands_and_labeled_blocks(self):
        pages = []
        for i in range(5):
            lines = [
                line(("PRE", "SIDEN", "REPLBLIK INDONESIA")[i % 3], [900, 685, 1400, 715]),
                line("Pasal", [50, 1450, 200, 1500]),
                line("body", [100, 2200, 2400, 2320]),
                line("bleed-through", [200 + 400 * i, 280 + 60 * i, 350 + 400 * i, 300 + 60 * i]),
                line("page footer", [1100, 3200, 1200, 3290]),
            ]
            blocks = [{"label": "Page-Footer", "bbox": [1000, 3100, 1400, 3300]},
                      {"label": "Text", "bbox": [0, 1100, 2600, 3821]}]
            pages.append(page(lines, blocks))
        self.assertEqual(furniture_line_indices(pages), [{0, 4}] * 5)
        self.assertEqual(furniture_line_indices(pages[:3]), [{4}] * 3)

    def test_furniture_matches_block_text_when_either_box_is_missing(self):
        item = page([line("The header"), line("The footer", [0, 3100, 200, 3200]), line("Body")], [
            {"label": "Page-Header", "bbox": [0, 0, 200, 100], "text": "The header"},
            {"label": "Page-Footer", "text": "The footer"},
        ])
        self.assertEqual(furniture_line_indices([item, {}]), [{0, 1}, set()])

    def test_repeated_band_votes_are_counted_once_per_page(self):
        line_box = [10, 10, 20, 20]
        blocks = [{"label": "Text", "bbox": [0, 0, 100, 100]}]
        pages = [page([line("Header", line_box)] * 4, blocks)]
        pages.extend(page([line("Body", [0, 40, 100, 100])], blocks) for _ in range(4))
        self.assertEqual(furniture_line_indices(pages), [set()] * 5)

    def test_features_use_body_lines_and_handle_missing_readings(self):
        item = page([line("TITLE", conf=0.4), line("A Rp20, é", conf=0.7),
                     line("Long text about the treaty", conf=0.9)],
                    [{"label": "Table", "text": "A Rp20, é"}], raster_axis_coverage=0.82)
        empty = extract_page_features({})
        self.assertEqual(empty, extract_page_features(page()))
        self.assertTrue(all(type(value) is float and value == 0.0 for value in empty.values()))
        features = extract_page_features(item, furniture_lines={0}, year=1950)
        self.assertEqual(list(features), sorted(empty))
        self.assertAlmostEqual(features["conf_mean"], 0.8)
        self.assertAlmostEqual(features["conf_p10"], 0.72)
        self.assertEqual(features["frac_conf_lt_70"], 0)
        self.assertEqual(features["frac_conf_lt_80"], 0.5)
        self.assertEqual(features["all_frac_conf_lt_80"], 2 / 3)
        self.assertEqual(features["n_body_lines"], 2)
        self.assertEqual(features["furniture_line_frac"], 1 / 3)
        self.assertEqual(features["has_table_block"], 1)
        self.assertEqual(features["table_char_frac"], 7 / features["n_body_chars"])
        self.assertEqual(features["short_line_frac"], 0.5)
        self.assertEqual(features["mixed_alnum_token_frac"], 1 / 8)
        self.assertEqual(features["non_ascii_frac"], 1 / features["n_body_chars"])
        self.assertEqual(features["raster_axis_coverage"], 0.82)
        self.assertEqual(features["is_pre_1973"], 1)
        self.assertEqual(features["body_min_bpc"], 0)
        lm = DualCharLM(CharNGramLM.fit([ID_TEXT]))
        features = extract_page_features(item, lm=lm, furniture_lines={0})
        self.assertGreater(features["body_min_bpc"], 0)
        self.assertGreater(features["line_bpc_max"], 0)


class RouterInferenceTests(unittest.TestCase):
    def round_trip(self, kind, router):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "model.json"
            path.write_text(json.dumps({"kind": kind, **asdict(router)}))
            return load_router(path)

    def test_linear_probability_and_threshold(self):
        router = self.round_trip("linear", LinearRouter(["x"], [2.0], [4.0], [3.0], -2.0, 0.6))
        self.assertEqual(router.predict_proba({"x": 6.0}), 1 / (1 + math.exp(-1)))
        self.assertEqual(router.route({"x": 6.0}), "escalate_hard_page")
        self.assertEqual(router.route({"x": 2.0}), "accept_local_ocr")

    def test_tree_probability_float32_split_and_inclusive_threshold(self):
        tree = {"left": [1, -1, -1], "right": [2, -1, -1], "feature": [0, -2, -2],
                "threshold": [0.5, -2.0, -2.0], "value": [0.0, -2.0, 4.0]}
        router = self.round_trip("tree_ensemble", TreeEnsembleRouter(["x"], 1.0, 0.25, [tree, tree], 0.5))
        self.assertEqual(router.predict_proba({"x": 0.500000001}), 0.5)
        self.assertEqual(router.route({"x": 0.5}), "escalate_hard_page")
        self.assertEqual(router.predict_proba({"x": 1.0}), 1 / (1 + math.exp(-3)))


def scan_row(text, **overrides):
    return {
        "indra_tiny": {"lines": [line(part) for part in text.splitlines()], "blocks": []},
        "furniture_lines": [], **overrides,
    }


class DistillTests(unittest.TestCase):
    def test_fit_and_sample_exclude_entire_eval_documents_by_either_identifier(self):
        held_out = distill.EvalDocuments.load()
        bad_bpk, bad_file = min(held_out.bpk_ids), min(held_out.file_ids)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            records = root / "regulations"
            records.mkdir()
            (records / "999.json").write_text("{")
            native = {"tier": 1, "selected_engine": "poppler", "status": "auto_accepted", "page": 1,
                      "candidates": {"poppler": {"text": ID_TEXT}}}
            scan = page([line(ID_TEXT)], tier=2, status="auto_accepted", page=2,
                        quality={"route": "accept_local_ocr"})
            for number, (bpk_id, ids) in enumerate([(12, ["uu_2_2018"]), (bad_bpk, ["uu_3_2019"]),
                                                    (13, ["uu_4_2019", bad_file]), (14, ["uu_1_2018"])]):
                pages = [{**native, "candidates": {"poppler": {"text": EN_TEXT * 2}}}, scan] if bpk_id == 14 else [native, scan]
                record = {"bpk_id": bpk_id, "files": [
                    {"id": file_id, "status": "processed", "pages": pages, "sha256": "", "archive_url": ""}
                    for file_id in ids
                ]}
                (records / f"{number}.json").write_text(json.dumps(record))
            fit_args = argparse.Namespace(records_dir=[root], out=root / "lm.json", max_pages=5000, seed_lm=None)
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                report = distill.fit_lm(fit_args)
                found = list(distill.candidates([records], held_out))
            self.assertIn("Skipping unreadable record", errors.getvalue())
            self.assertEqual((report["id_pages"], report["en_pages"]), (1, 1))
            self.assertLess(report["model_bytes"], 250_000)
            self.assertEqual({entry["bpk_id"] for _, _, entry in found}, {12, 14})

    def test_english_pages_are_found_by_the_seed_models_not_by_words(self):
        seed, _ = load_packaged_router()
        table = " ".join(f"{n} KODIM-{n} KAB. BOGOR 6H" for n in range(1000, 1040))
        for name, page, english in (("english", EN_TEXT * 2, True), ("indonesian", ID_TEXT * 2, False),
                                    ("short", EN_TEXT[:40], False), ("table", table, False)):
            with self.subTest(name):
                self.assertEqual(english, distill.english_page(page, seed))
        self.assertFalse(distill.english_page(EN_TEXT * 2, DualCharLM(seed.id)))

    def test_train_rejects_manifests_overlapping_either_eval_identifier(self):
        held_out = distill.EvalDocuments.load()
        for bpk_id, file_id in [(min(held_out.bpk_ids), "uu_9999_2023"), (12, min(held_out.file_ids))]:
            with self.subTest(bpk_id=bpk_id, file_id=file_id):
                with self.assertRaisesRegex(ValueError, "held-out"):
                    distill.training_pages([{"bpk_id": bpk_id, "file_id": file_id}], held_out)

    def test_sampling_balances_strata_and_caps_each_regulation(self):
        pool = [(("scan", i % 2), Path("records"), {"bpk_id": bpk_id, "i": i})
                for bpk_id in (1, 2) for i in range(6)]
        picks = distill.stratified_pages(pool, 10, 42)
        self.assertEqual(picks, distill.stratified_pages(pool, 10, 42))
        self.assertEqual([sum(row["bpk_id"] == bpk for _, row in picks) for bpk in (1, 2)], [3, 3])
        self.assertEqual({row["i"] % 2 for _, row in picks[:2]}, {0, 1})

    def test_labels_remove_markup_and_similar_furniture(self):
        entry = scan_row("REPLBLIK INDONESIA\n" + ID_TEXT, furniture_lines=[0])
        label = distill.page_label(entry, "<h1>REPUBLIK INDONESIA</h1>\n**" + ID_TEXT + "**",
                                   cer_threshold=0.05)
        self.assertEqual(label["cer"], 0)
        self.assertEqual(label["needs_tier3"], 0)

    def test_labels_remove_split_ocr_furniture_from_combined_vlm_heading(self):
        entry = scan_row("PRE\nSIDEN\nREPLBLIK INDONESIA\n" + ID_TEXT, furniture_lines=[0, 1, 2])
        label = distill.page_label(entry, "PRESIDEN REPUBLIK INDONESIA\n" + ID_TEXT, cer_threshold=0.05)
        self.assertEqual(label["cer"], 0)

    def test_labels_use_cer_unmatched_tables_and_amounts(self):
        entry = scan_row(ID_TEXT + " Rp 50.000")
        same_amount = distill.page_label(entry, ID_TEXT + " Rp 50000", cer_threshold=0.8)
        self.assertFalse(same_amount["numeric_mismatch"])
        different_amount = distill.page_label(entry, ID_TEXT + " Rp 50.800", cer_threshold=0.8)
        self.assertTrue(different_amount["numeric_mismatch"])
        self.assertEqual(different_amount["needs_tier3"], 1)
        new_table = distill.page_label(entry, ID_TEXT + " <table><tr><td>Rp 50000</td></tr></table>",
                                       cer_threshold=0.8)
        self.assertTrue(new_table["new_numeric_table"])
        self.assertEqual(new_table["needs_tier3"], 1)
        different_prose = distill.page_label(entry, ID_TEXT.replace("mengatur", "menetapkan") + " Rp 50.000",
                                             cer_threshold=0.05)
        self.assertGreaterEqual(different_prose["cer"], 0.05)
        self.assertEqual(different_prose["needs_tier3"], 1)

    def test_material_numeric_mismatch_ignores_page_numbers_and_order(self):
        self.assertFalse(distill.material_numeric_mismatch("Page 12. Rp 50.000 in 2023", "2023 Rp 50000 page 13"))
        for local, predicted in [
            ("Rp 50.000", "Rp 50.800"),
            ("2023", "2024"),
            ("5%", "6%"),
            ("2,5", "2,6"),
            ("5000 5000", "5000"),
        ]:
            with self.subTest(local=local, predicted=predicted):
                self.assertTrue(distill.material_numeric_mismatch(local, predicted))

    def test_rejected_vlm_reading_supplies_no_label(self):
        verdict = distill.page_label(scan_row(ID_TEXT), ID_TEXT + "\nNote: this image contains a law",
                                     cer_threshold=0.05)
        self.assertEqual(verdict, {"needs_tier3": None, "guard_status": "reject_fallback_to_ocr"})
        self.assertIsNone(distill.page_label(scan_row(ID_TEXT), ID_TEXT, cer_threshold=0.05,
                                            token_cap_reached=True)["needs_tier3"])


if __name__ == "__main__":
    unittest.main()
