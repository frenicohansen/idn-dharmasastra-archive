import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from idn_dharmasastra_archive.ocr import evaluate

REFERENCES = evaluate.REFERENCES


def cell(r, c, text, **extra):
    return {"r": r, "c": c, "rs": 1, "cs": 1, "text": text, **extra}


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        evaluate.main(list(argv))
    return out.getvalue()


class AlignmentTests(unittest.TestCase):
    def test_distance_and_matched_runs(self):
        distance, blocks = evaluate.equal_blocks("Pasal 12", "Pasal 17")
        self.assertEqual(distance, 1)
        self.assertEqual(blocks, [(0, 7, 0)])

    def test_field_is_exact_only_inside_a_matched_run_with_bounded_edges(self):
        reference = "Nomor 5 Tahun 1974"
        fields = [{"kind": "number", "text": "5"}, {"kind": "number", "text": "1974"}]
        for guess, expected in (("Nomor 5 Tahun 1974", [True, True]), ("Nomor 5 Tahun 1914", [True, False]),
                                ("Nomor 58 Tahun 1974", [False, True])):
            _, blocks = evaluate.equal_blocks(reference, guess)
            self.assertEqual([exact for _, exact in evaluate.field_results(reference, guess, fields, blocks)],
                             expected, guess)

    def test_numeric_tokens_keep_separators_but_not_words(self):
        self.assertEqual(evaluate.numeric_tokens("Rp 1.250,50 pada 9-9-1984, Pasal 3."), ["1.250,50", "9-9-1984", "3"])

    def test_lines_are_grouped_and_scored(self):
        rows = [{"id": 1, "file_id": "perda-a_1_1980", "bpk_id": 1, "tier": 3, "raster": True,
                 "text": "Nomor 5 Tahun 1974", "fields": [{"kind": "number", "text": "1974"}]},
                {"id": 2, "file_id": "pp_1_2010", "bpk_id": 2, "tier": 1, "raster": False,
                 "text": "Pasal 1", "fields": []}]
        result = evaluate.score_lines(rows, {"1": {"text": "Nomor 5 Tahun 1914"}, "2": {"text": "Pasal 1"}})
        self.assertEqual(result["all"]["edits"], 1)
        self.assertEqual(result["scanned"]["fields"]["number"], {"total": 1, "exact": 0})
        self.assertEqual(result["scanned"]["numeric_mismatch_lines"], 1)
        self.assertEqual(result["clean"]["cer"], 0)
        self.assertEqual(result["perda"]["lines"], 1)


class TableTests(unittest.TestCase):
    def test_reference_rows_spans_and_ragged_rows(self):
        with tempfile.TemporaryDirectory() as path:
            file = Path(path) / "t.txt"
            file.write_text("@A\nNo|Nama\n~2x1~1|Budi\n^|Rp 5\n", encoding="utf-8")
            self.assertEqual(evaluate.read_table_references(file)["A"],
                             {(0, 0): "No", (0, 1): "Nama", (1, 0): "1", (1, 1): "Budi", (2, 1): "Rp 5"})
            file.write_text("@A\nNo|Nama\n1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate.read_table_references(file)

    def test_table_score_counts_exact_digits_and_token_differences(self):
        reference = {(0, 0): "Tarif", (0, 1): "Rp 1.000", (1, 0): "Izin", (1, 1): "35", (2, 0): ""}
        got = {(0, 0): "Tarif", (0, 1): "Rp 1.900", (1, 0): "Izin baru", (1, 1): "35", (2, 0): "x"}
        score = evaluate.score_table(reference, got)
        self.assertEqual((score["cells"], score["exact"]), (4, 2))
        self.assertEqual((score["wrong_values"], score["wrong_digits"], score["digit_errors"]), (1, 1, 1))
        self.assertEqual((score["tokens"], score["missing"], score["invented"]), (5, 1, 3))
        self.assertEqual(evaluate.score_table({(0, 0): "1.000"}, {(0, 0): "1.900"})["wrong_values"], 1)

    def test_abstaining_grid_falls_back_to_the_stored_reading_and_support_is_counted(self):
        reference = {"A": {(0, 0): "Izin", (0, 1): "35"}}
        page = {"page": {"id": "A"}, "current": [{"cells": [cell(0, 0, "Izin"), cell(0, 1, "36")]}],
                "split": [], "combined": [{"cells": [cell(0, 0, "Izin", supported=True),
                                                     cell(0, 1, "36", supported=True)]}]}
        result = evaluate.score_tables(reference, {"A": page})
        self.assertEqual(result["grids"], 0)
        self.assertEqual(result["totals"]["split"]["exact"], result["totals"]["current"]["exact"])
        self.assertEqual(result["support"]["combined"], {"proposed": 2, "accepted": 2, "errors": 1})
        page["split"] = [{"cells": [cell(0, 0, "Izin", confidence=0.9), cell(0, 1, "36", confidence=0.5)]}]
        self.assertEqual(evaluate.split_support(page, reference["A"]), (2, 1, 0))


class PilotTests(unittest.TestCase):
    def test_guard_decision_is_set_against_the_grade(self):
        page = "Pasal 1\nTarif Rp 5.000 berlaku pada 1 Maret 2020 untuk semua pemohon izin."
        readings = [{"key": "C_a", "vlm": page, "cpu": page, "capped": False},
                    {"key": "C_b", "vlm": page, "cpu": page, "capped": True},
                    {"key": "A_c", "vlm": page, "cpu": page, "capped": False},
                    {"key": "C_unlisted", "vlm": page, "cpu": page}]
        result = evaluate.score_pilot({"C_a": "A", "C_b": "C", "A_c": "A"}, readings)
        self.assertEqual(result["by_grade"], {"A": {"agree": 1}, "A (CPU grade A)": {"agree": 1},
                                              "C": {"reject_fallback_to_ocr": 1}})
        self.assertEqual(result["pages"], 3)


class ReferenceTests(unittest.TestCase):
    def test_references_stay_small_and_outside_the_held_out_documents(self):
        self.assertLess(sum(path.stat().st_size for path in REFERENCES.iterdir()), 1_000_000)
        exclusion = evaluate.Exclusion()
        lines = evaluate.read_jsonl(REFERENCES / "lines.jsonl")
        grades = evaluate.read_jsonl(REFERENCES / "pilot-grades.jsonl")
        self.assertEqual((len(lines), len(grades)), (288, 95))
        self.assertTrue(all(exclusion.keep("x", row) for row in lines + grades))
        self.assertEqual(exclusion.dropped, {})

    def test_exclusion_drops_by_file_id_or_bpk_id_and_counts(self):
        exclusion = evaluate.Exclusion()
        held_file = sorted(exclusion.file_ids)[0]
        held_bpk = sorted(exclusion.bpk_ids)[0]
        self.assertFalse(exclusion.keep("lines", {"file_id": held_file, "bpk_id": 0}))
        self.assertFalse(exclusion.keep("lines", {"file_id": "other_1_2000", "bpk_id": held_bpk}))
        self.assertTrue(exclusion.keep("lines", {"file_id": "other_1_2000", "bpk_id": 0}))
        self.assertEqual(exclusion.dropped, {"lines": 2})

    def test_perfect_readings_score_zero_character_errors_end_to_end(self):
        rows = evaluate.read_jsonl(REFERENCES / "lines.jsonl")
        predictions = {str(row["id"]): {"text": row["text"]} for row in rows}
        with tempfile.TemporaryDirectory() as path:
            readings = Path(path) / "baseline.json"
            readings.write_text(json.dumps({"engine": {"predictions": predictions}}), encoding="utf-8")
            report = json.loads(run("--lines", str(readings), "--json"))
            text = run("--lines", str(readings))
            first = Path(path) / "first.json"
            first.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(run("--lines", str(readings), "--baseline", str(first)).strip(), "no figure moved")
            predictions["1"]["text"] = "x"
            readings.write_text(json.dumps({"engine": {"predictions": predictions}}), encoding="utf-8")
            self.assertIn("lines.engine.all.edits:", run("--lines", str(readings), "--baseline", str(first)))
        total = report["lines"]["engine"]["all"]
        self.assertEqual((total["lines"], total["edits"]), (288, 0))
        for kind in total["fields"].values():
            self.assertEqual(kind["exact"], kind["total"])
        self.assertIn("CER 0.00%", text)

    def test_the_command_needs_a_reading(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            evaluate.main([])


if __name__ == "__main__":
    unittest.main()
