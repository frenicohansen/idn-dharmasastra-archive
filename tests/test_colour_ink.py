"""Tests for coloured-ink detection, selective fading, line-level merge, records-pass and published dataset output."""

import contextlib
import gzip
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from idn_dharmasastra_archive.ocr import convert as conversion
from idn_dharmasastra_archive.ocr.judge import faded
from idn_dharmasastra_archive.ocr.judge.page import shown_reading
from idn_dharmasastra_archive.ocr.publish import dataset
from idn_dharmasastra_archive.ocr.read import colour_ink, guided_reading
from idn_dharmasastra_archive.ocr.convert.pass_jobs import check_outcome, outcome_from_json, outcome_to_json
from test_dataset import plain, record, scanned
from test_dataset_schema import SCHEMA_PATH, validate


def _line(text: str, y0: int, *, conf: float = 0.90, x0: int = 100, x1: int = 900, h: int = 40) -> dict:
    return {"text": text, "conf": conf, "box": [x0, y0, x1, y0 + h]}


@unittest.skipIf(cv2 is None, "OpenCV is not installed")
class ColourInkPixelsTests(unittest.TestCase):
    def _blank(self, h: int = 1200, w: int = 900, bgr=(248, 248, 248)):
        img = np.empty((h, w, 3), dtype=np.uint8)
        img[:, :] = bgr
        return img

    def test_clean_bw_page_skips_fast_and_yellowed_paper_has_no_touched_lines(self):
        bw = self._blank()
        cv2.putText(bw, "Pasal 1 Peraturan Daerah", (120, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
        self.assertFalse(colour_ink.has_colour_fast(bw))

        # Heavily yellowed aged paper (R=240, G=220, B=175) with black print
        yellow = self._blank(bgr=(175, 220, 240))
        cv2.putText(yellow, "Pasal 1 Peraturan Daerah", (120, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (25, 28, 30), 3)
        col, blk, _ = colour_ink.colour_masks(yellow)
        lines = [_line("Pasal 1 Peraturan Daerah", 360, x0=110, x1=760, h=55)]
        self.assertEqual({}, colour_ink.touched_lines(col, blk, lines, yellow.shape[:2]))

    def test_blue_url_without_black_ink_and_narrow_vertical_streak_are_ignored(self):
        # Pure blue text (like jdih.kemenkeu.go.id) has no neutral black ink underneath
        img = self._blank()
        cv2.putText(img, "jdih.kemenkeu.go.id", (120, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (210, 60, 40), 3)
        col, blk, _ = colour_ink.colour_masks(img)
        lines = [_line("jdih.kemenkeu.go.id", 360, x0=110, x1=700, h=55)]
        self.assertEqual({}, colour_ink.touched_lines(col, blk, lines, img.shape[:2]))

        # Narrow 2px vertical scanner streak crossing black print is filtered out
        streak = self._blank()
        cv2.putText(streak, "Pasal 23 diubah", (120, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
        streak[100:1000, 250:252] = (210, 60, 50)
        col_s, blk_s, _ = colour_ink.colour_masks(streak)
        self.assertFalse(col_s.any())

    def test_blue_stamp_over_black_text_is_detected_and_faded_without_touching_clean_text(self):
        img = self._blank(h=1800, w=1200)
        # Clean line far above stamp
        cv2.putText(img, "Pasal 1", (120, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (18, 18, 18), 4)
        # Stamped line below: black print + blue circular stamp overlapping it
        cv2.putText(img, "MUHARRAM", (120, 1100), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (18, 18, 18), 5)
        cv2.circle(img, (280, 1080), 120, (205, 70, 45), 10)
        cv2.circle(img, (280, 1080), 90, (205, 70, 45), 6)

        self.assertTrue(colour_ink.has_colour_fast(img))
        col, blk, tiles = colour_ink.colour_masks(img)
        lines = [
            _line("Pasal 1", 190, x0=110, x1=420, h=65),
            _line("HARRAM", 1040, x0=110, x1=520, h=75),
        ]
        touched = colour_ink.touched_lines(col, blk, lines, img.shape[:2])
        self.assertNotIn("0", touched)
        self.assertIn("1", touched)

        orig_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faded_gray = colour_ink.fade_image(img, orig_gray, col, tiles)
        # Clean region at top stays bit-for-bit identical
        self.assertTrue(np.array_equal(orig_gray[:500, :], faded_gray[:500, :]))
        # Blue ring pixel away from black text faded close to paper white (>= 220)
        self.assertGreaterEqual(int(faded_gray[960, 280]), 220)
        # Black text inside the stamp stayed dark
        self.assertLess(int(faded_gray[1045:1105, 120:200].min()), 60)

    def test_fade_memory_stays_bounded_per_pixel_so_the_page_limit_keeps_a_worker_below_3_gb(self):
        import tracemalloc

        img = self._blank(h=2400, w=1700)
        cv2.putText(img, "MUHARRAM", (120, 1100), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (18, 18, 18), 5)
        cv2.circle(img, (280, 1080), 120, (205, 70, 45), 10)
        cv2.circle(img, (1500, 2300), 60, (205, 70, 45), 10)   # coloured ink at both ends: the box is the whole page
        orig_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        col, _, tiles = colour_ink.colour_masks(img)
        tracemalloc.start()
        colour_ink.fade_image(img, orig_gray, col, tiles)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertLess(peak / img.shape[0] / img.shape[1], 40)
        self.assertLess(40 * colour_ink.MAX_PIXELS, 3e9)


class FadedCombineTests(unittest.TestCase):
    def _touch(self, *indices, colour=0.10, black=0.14, pixels=120, overlap=30):
        return {str(i): {"colour": colour, "black": black, "pixels": pixels, "overlap": overlap} for i in indices}

    def test_only_touched_lines_with_better_evidence_change_and_untouched_stay(self):
        base = [
            _line("Pasal 1 berlaku.", 100, conf=0.90),
            _line("HARRAM", 200, conf=0.88),
            _line("BAKHTIẠR", 300, conf=0.84),
            _line("SEKRETARIAT KABINET RI", 400, conf=0.90),
            _line("tanggal Sumpah/ Janji.", 500, conf=0.97),
            _line("SEREHARSAERAH", 600, conf=0.85),
        ]
        other = [
            _line("Pasal 2 berubah.", 100, conf=0.99),          # untouched -> ignored
            _line("MUHARRAM", 200, conf=0.96),                  # touched, gained letters + higher conf -> taken
            _line("BAKHT", 300, conf=0.99),                     # truncated -> rejected
            _line("SEKRẸTARIAT KABINET RI", 400, conf=0.94),    # added non-ASCII diacritic -> rejected
            _line("tanggal Sunpah/Janji.", 500, conf=0.985),    # +0.015 < 0.02 margin -> rejected
            _line("SEKRETARIS DAERAH", 600, conf=0.97),         # 1->2 words, higher conf -> taken
        ]
        replacements, disputes = faded.combine(base, other, self._touch(1, 2, 3, 4, 5))
        self.assertEqual({1: "MUHARRAM", 5: "SEKRETARIS DAERAH"}, replacements)
        self.assertEqual([], disputes)

    def test_digit_difference_always_disputes_never_drops_number_and_takes_only_when_pp_confirms(self):
        base = [
            _line("pada tanggal 26 Desember 2019", 100, conf=0.88),
            _line("NIP,,1971602 200604 1 005", 200, conf=0.89),
            _line("pada tanggal 12 Agustus 2019", 300, conf=0.88),
        ]
        other = [
            _line("pada tanggal Desember 2019", 100, conf=0.97),     # lost blue date 26 -> never dropped
            _line("NIP. 19710602 200604 1 005", 200, conf=0.98),     # PP confirms 19710602 -> taken + disputed
            _line("pada tanggal 18 Agustus 2019", 300, conf=0.97),   # PP disagrees -> keep 12 + disputed
        ]
        second = {
            "0": {"text": "pada tanggal 26 Desember 2019", "conf": 0.96},
            "1": {"text": "NIP. 19710602 200604 1 005", "conf": 0.95},
            "2": {"text": "pada tanggal 12 Agustus 2019", "conf": 0.96},
        }
        replacements, disputes = faded.combine(base, other, self._touch(0, 1, 2), second)
        self.assertEqual({1: "NIP. 19710602 200604 1 005"}, replacements)
        self.assertEqual([0, 1, 2], [d["line"] for d in disputes])
        self.assertEqual([False, True, False], [d["taken"] for d in disputes])

    def test_faded_line_covering_two_raw_lines_is_rejected_to_prevent_duplication(self):
        base = [
            _line("Deputi", 200, conf=0.86, x0=100, x1=320),
            _line("idang Perekonomian,", 200, conf=0.92, x0=330, x1=850),
        ]
        other = [_line("Deputi Bidang Perekonomian,", 200, conf=0.99, x0=100, x1=850)]
        replacements, _ = faded.combine(base, other, self._touch(0, 1))
        self.assertEqual({}, replacements)


class DatasetUserVisibleFadedTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path.cwd()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, self.cwd)
        self.root = Path(folder.name)
        os.chdir(self.root)
        dataset.facts_of.cache_clear()
        self.addCleanup(dataset.facts_of.cache_clear)
        self.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def test_dataset_publishes_faded_fixes_records_changed_words_keeps_raw_and_flags_digit_doubt(self):
        raw_lines = [
            ("Pasal 1", 100, 100, 350),
            ("Peraturan Daerah ini mulai berlaku pada tanggal diundangkan.", 100, 180, 1400),
            ("BUPATI BERAU,", 600, 280, 1000),
            ("HARRAM", 600, 360, 950),
            ("NIP,,1971602 200604 1 005", 100, 460, 900),
            ("pada tanggal 26 Desember 2019", 100, 540, 900),
        ]
        page = scanned(1, [plain(raw_lines)])
        for line in page["candidates"]["indra_tiny"]["lines"]:
            line["conf"] = 0.88
        page["candidates"]["indra_tiny_faded"] = {
            "markdown": "Pasal 1\nPeraturan Daerah ini mulai berlaku pada tanggal diundangkan.\n"
                        "BUPATI BERAU,\nMUHARRAM\nNIP. 19710602 200604 1 005\npada tanggal Desember 2019",
            "lines": [
                {"text": "Pasal 1", "conf": 0.99, "box": [100, 100, 350, 140]},
                {"text": "Peraturan Daerah ini mulai berlaku pada tanggal diundangkan.", "conf": 0.99, "box": [100, 180, 1400, 220]},
                {"text": "BUPATI BERAU,", "conf": 0.99, "box": [600, 280, 1000, 320]},
                {"text": "MUHARRAM", "conf": 0.97, "box": [600, 360, 950, 400]},
                {"text": "NIP. 19710602 200604 1 005", "conf": 0.98, "box": [100, 460, 900, 500]},
                {"text": "pada tanggal Desember 2019", "conf": 0.98, "box": [100, 540, 900, 580]},
            ],
            "blocks": [],
            "touched": {
                "3": {"colour": 0.12, "black": 0.16, "pixels": 120, "overlap": 35},
                "4": {"colour": 0.10, "black": 0.15, "pixels": 140, "overlap": 40},
                "5": {"colour": 0.08, "black": 0.14, "pixels": 90, "overlap": 20},
            },
            "version": colour_ink.VERSION,
        }
        page["second_reading"] = {
            "engine": "pp_ocrv5_latin_mobile",
            "model_sha256": "a" * 64,
            "lines": {
                "0": {"text": "Pasal 1", "conf": 0.99},
                "4": {"text": "NIP. 19710602 200604 1 005", "conf": 0.96},
                "5": {"text": "pada tanggal 26 Desember 2019", "conf": 0.96},
            },
        }
        rec = record(page, bpk_id=501, file_id="perda-kab-berau_20_2019")
        reg_path = self.root / "run/regulations/501.json"
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        reg_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")

        out_dir = self.root / "dataset"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, dataset.main([str(out_dir), str(self.root / "run")]))

        with gzip.open(out_dir / "regulations/perda.jsonl.gz", "rt", encoding="utf-8") as handle:
            reg_out = json.loads(handle.readline())
        with gzip.open(out_dir / "pages/perda.jsonl.gz", "rt", encoding="utf-8") as handle:
            page_out = json.loads(handle.readline())

        # Schema validation on both regulation and page evidence records
        self.assertEqual([], validate(reg_out, self.schema, self.schema))
        self.assertEqual([], validate(page_out, self.schema, self.schema))

        # User sees MUHARRAM and NIP. 19710602 fixed, and date 26 NOT lost!
        self.assertIn("MUHARRAM", reg_out["text"])
        self.assertNotIn(" HARRAM", reg_out["text"])
        self.assertIn("NIP. 19710602 200604 1 005", reg_out["text"])
        self.assertIn("pada tanggal 26 Desember 2019", reg_out["text"])

        # Page evidence keeps both raw readings, records changed_words, and keeps digit doubt
        self.assertEqual("indra_tiny_faded", page_out["reader"])
        self.assertEqual("doubtful", page_out["quality"])
        disputes = {tuple(d["box"]): reg_out["text"][d["start"]:d["end"]].strip() for d in page_out["doubts"]
                    if d["reason"] == "faded_reader_disputes_digits"}   # each doubt names the line it is about
        self.assertEqual({(100, 460, 900, 500): "NIP. 19710602 200604 1 005",
                          (100, 540, 900, 580): "pada tanggal 26 Desember 2019"}, disputes)
        self.assertIn("HARRAM", page_out["readings"]["indra_tiny"])
        self.assertIn("MUHARRAM", page_out["readings"]["indra_tiny_faded"])
        changed = {(c["line"], c["read"], c["published"]) for c in page_out["changed_words"]}
        self.assertIn((3, "HARRAM", "MUHARRAM"), changed)
        self.assertIn((4, "NIP,,1971602", "NIP. 19710602"), changed)
        # First reading untouched on stored record
        self.assertEqual("HARRAM", rec["files"][0]["pages"][0]["candidates"]["indra_tiny"]["lines"][3]["text"])

    def test_records_pass_outcome_roundtrip_and_apply_stores_faded_candidate_without_touching_first(self):
        page = scanned(1, [plain([("HARRAM", 100, 100, 500)])])
        page["candidates"]["indra_tiny"]["lines"][0]["conf"] = 0.88
        rec = record(page, bpk_id=502, file_id="perda-kab-berau_10_2017")
        work = {"perda-kab-berau_10_2017": {"entry": {"id": "perda-kab-berau_10_2017", "format": "pdf", "sha256": "a" * 64, "archive_url": "u"},
                                            "facts": [], "indra": [], "tables": [], "gpu": [], "second": [1], "mixed": [], "script": [], "guided": []}}
        faded_reading = {
            "markdown": "MUHARRAM",
            "lines": [{"text": "MUHARRAM", "conf": 0.97, "box": [100, 100, 500, 140]}],
            "blocks": [{"label": "Text", "text": "MUHARRAM", "bbox": [100, 100, 500, 140]}],
            "touched": {"0": {"colour": 0.12, "black": 0.16, "pixels": 120, "overlap": 35}},
            "version": colour_ink.VERSION,
        }
        outcome = {"perda-kab-berau_10_2017": {
            "indra": {}, "guided": {}, "ruled": {}, "facts": {}, "second": {}, "mixed": {},
            "faded": {1: faded_reading}, "orientation": {}, "turn": {}, "script": {}, "script_gate": {},
            "again": {}, "unlike": set(), "poppler": None, "png": set(), "errors": [],
        }}
        roundtripped = outcome_from_json(json.loads(json.dumps(outcome_to_json(outcome))))
        check_outcome(work, roundtripped)
        stats, _ = conversion.apply_outcome(rec, roundtripped, None)
        self.assertEqual(1, stats["faded_pages"])
        saved_page = rec["files"][0]["pages"][0]
        self.assertEqual("HARRAM", saved_page["candidates"]["indra_tiny"]["lines"][0]["text"])
        self.assertEqual("MUHARRAM", saved_page["candidates"]["indra_tiny_faded"]["lines"][0]["text"])
        engine, cand, _ = shown_reading(saved_page)
        self.assertEqual("indra_tiny_faded", engine)
        self.assertEqual("MUHARRAM", cand["lines"][0]["text"])


if __name__ == "__main__":
    unittest.main()
