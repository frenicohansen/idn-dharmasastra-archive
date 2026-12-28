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
                "candidates": {"indra_tiny": {"markdown": baseline}, "poppler": {"text": "native"}}}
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
