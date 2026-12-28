import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from idn_dharmasastra_archive.ocr.ruled_tables import (
    ENGINE, _cells, add_candidate, repair_records, review_candidate, set_cell_text, split_regions,
)


class RuledTableTests(unittest.TestCase):
    def test_crossed_lines_are_read_at_their_printed_rows_and_columns(self):
        rectangles = [(40, 30, 40, 30), (0, 0, 40, 30), (40, 0, 40, 30), (0, 30, 40, 30)]
        cells = _cells(rectangles)
        # Each line spans both columns. The detector returns the bottom line first.
        regions = list(split_regions(cells, [(8, 70, 155, 91), (8, 12, 155, 28)],
                                     lambda box: True, lambda box: box))
        self.assertEqual([box for _, box, _ in regions],
                         [(8, 12, 80, 29), (80, 12, 156, 29), (8, 70, 80, 92), (80, 70, 156, 92)])
        set_cell_text(regions, [(s, 0.99, []) for s in ("A1", "B1", "A2", "B2")])
        self.assertEqual([(c["row"], c["column"], c["text"]) for c in cells],
                         [(0, 0, "A1"), (0, 1, "B1"), (1, 0, "A2"), (1, 1, "B2")])

    def test_merged_cells_keep_the_first_row_and_column(self):
        cells = _cells([(0, 0, 30, 20), (30, 0, 30, 20),
                        (0, 20, 30, 40), (30, 20, 30, 20), (30, 40, 30, 20)])
        self.assertEqual([(c["row"], c["column"], c["rowspan"]) for c in cells],
                         [(0, 0, 1), (0, 1, 1), (1, 0, 2), (1, 1, 1), (2, 1, 1)])

    def test_candidate_preserves_all_existing_readings_and_marks_doubts(self):
        baseline = "<table><tr><td>O,80</td><td>2,01</td><td>500.</td></tr></table>"
        page = {"selected_engine": "indra_tiny", "text": "old text",
                "candidates": {"indra_tiny": {"markdown": baseline}, "poppler": {"text": "native"},
                               "indra_tiny_ruled_v1": {"status": "needs_review"}}}
        original = copy.deepcopy(page)
        cells = [{"row": 0, "column": c, "text": text, "confidence": confidence}
                 for c, (text, confidence) in enumerate((("O,80", .95), ("2,01", .79), ("500,", .98), ("", None)))]
        reading = review_candidate([{"cells": cells}], baseline)
        self.assertTrue(add_candidate(page, reading))
        self.assertFalse(add_candidate(page, {"replacement": 1}))
        self.assertEqual(page["candidates"].pop(ENGINE), reading)
        self.assertEqual(page, original)
        self.assertEqual([cell["review_status"] for cell in cells],
                         ["supported", "doubtful", "doubtful", "doubtful"])
        self.assertEqual([cell["text"] for cell in cells], ["O,80", "2,01", "500,", ""])

    def test_saved_text_recovery_preserves_row_and_rejects_digit_changes(self):
        cells = [
            {"row": 0, "column": 0, "box": [0, 0, 80, 40], "text": "berlku 2040", "confidence": .81},
            {"row": 0, "column": 1, "box": [80, 0, 160, 40], "text": "25.000", "confidence": .99},
            {"row": 1, "column": 0, "box": [0, 40, 80, 80], "text": "akhir", "confidence": .998},
            {"row": 1, "column": 1, "box": [80, 40, 160, 80], "text": "tahun", "confidence": .998},
        ]
        lines = [
            {"box": [3, 45, 70, 70], "text": "akhir", "conf": .999},
            {"box": [8, 4, 67, 25], "text": "berlaku 2040", "conf": .95},
            {"box": [85, 4, 140, 25], "text": "35.000", "conf": .99},
            {"box": [41, 47, 125, 68], "text": "akhir tahun", "conf": 1.0},
        ]
        review_candidate([{"cells": cells}], "", lines)
        self.assertEqual([(c["row"], c["column"], c["text"]) for c in cells],
                         [(0, 0, "berlaku 2040"), (0, 1, "25.000"), (1, 0, "akhir"), (1, 1, "tahun")])
        self.assertEqual(cells[0]["split_text"], "berlku 2040")
        self.assertEqual([c["text_source"] for c in cells], ["saved_lines", "split", "saved_lines", "split"])
        self.assertEqual([c["review_status"] for c in cells], ["doubtful", "doubtful", "supported", "doubtful"])

    def test_resume_reuses_page_checks_and_publishes_only_a_complete_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, out = root / "input", root / "output"
            source.mkdir()
            pdf = root / "a.pdf"
            pdf.write_bytes(b"fixture")
            sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
            pages = [{"page": n, "candidates": {"indra_tiny": {"markdown": str(n)}}} for n in (1, 2, 3)]
            record = {"files": [{"id": "a", "sha256": sha, "format": "pdf", "pages": pages}]}
            path = source / "10.json"
            original = json.dumps(record)
            path.write_text(original)
            reading = {"status": "needs_review", "tables": [{"cells": []}]}
            attempted = []

            def interrupted(pdf, page):
                number = page["page"]
                attempted.append(number)
                if number == 3:
                    raise KeyboardInterrupt
                return reading if number == 1 else None

            with self.assertRaises(KeyboardInterrupt):
                repair_records(source, root, out, interrupted)
            self.assertEqual(attempted, [1, 2, 3])
            self.assertFalse((out / path.name).exists())
            retried = []

            def complete(pdf, page):
                retried.append(page["page"])
                return reading

            repair_records(source, root, out, complete)
            repair_records(source, root, out, complete)
            self.assertEqual(retried, [3])
            self.assertEqual(path.read_text(), original)
            result = json.loads((out / path.name).read_text())
            self.assertEqual([p["candidates"].get(ENGINE) for p in result["files"][0]["pages"]],
                             [reading, None, reading])


if __name__ == "__main__":
    unittest.main()
