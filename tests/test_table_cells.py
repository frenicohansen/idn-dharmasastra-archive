"""The automatic tables as the user of the dataset sees them, and the rule that lets a table through.

Nothing here needs the three model files. The rule is tested on grids that stand in for what the models return."""

import contextlib
import copy
import gzip
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from idn_dharmasastra_archive.ocr.publish import dataset, export, search
from idn_dharmasastra_archive.ocr.read import table_cells
from test_dataset import digital, record, scanned

try:
    import cv2
    import numpy as np
except ImportError:   # the first environment has no OpenCV
    cv2 = np = None

ROWS = [("No", "Uraian", "Tarif"), ("1", "Parkir", "2.000"), ("2", "Pasar", "3.000")]
LINES = [(cell, 100 + 700 * c, 200 + 100 * r, 400 + 700 * c) for r, row in enumerate(ROWS) for c, cell in enumerate(row)]
MARKUP = "<table>" + "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in ROWS) + "</table>"
MODELS = {name: model["sha256"] for name, model in table_cells.MODELS.items()}


def automatic(rows=ROWS, spans=()):
    """What the pass stores under ``candidates[ENGINE]`` for a grid of ``rows``; ``spans`` are (row, column, rowspan, colspan)."""
    cells = [{"row": r, "column": c, "rowspan": 1, "colspan": 1, "box": [c * 700, r * 100, c * 700 + 600, r * 100 + 90],
              "text": text} for r, row in enumerate(rows) for c, text in enumerate(row)]
    for r, c, rowspan, colspan in spans:
        next(cell for cell in cells if (cell["row"], cell["column"]) == (r, c)).update(rowspan=rowspan, colspan=colspan)
    return {"dpi": 300, "models": MODELS, "tables": [{
        "box": [0.0, 0.0, 2100.0, 300.0], "agreement": ["structure"], "rows": len(rows), "columns": len(rows[0]),
        "cells": cells}]}


def page(number=1, found=None, note=None):
    made = scanned(number, [("Table", MARKUP, LINES)])
    if found is not None:
        made["candidates"][table_cells.ENGINE] = found
    if note is not None:
        made[table_cells.NOTE] = note
    return made


class InTheDataset(unittest.TestCase):
    def test_the_text_and_all_that_goes_with_it_are_the_same_with_and_without_the_extra(self):
        without, without_pages = dataset.build(record(page()), None)
        extra, extra_pages = dataset.build(record(page(found=automatic(), note={table_cells.ENGINE: 1})), None)
        self.assertEqual([], without["automatic_tables"])
        self.assertEqual(1, len(extra["automatic_tables"]))
        for field in without.keys() - {"automatic_tables"}:
            self.assertEqual(without[field], extra[field], field)
        self.assertEqual(without_pages, extra_pages)   # readings, doubts and page labels too
        self.assertIn("| 2 | Pasar | 3.000 |", extra["text"])

    def test_a_table_has_its_mark_its_link_and_rows_in_the_shape_of_tables(self):
        regulation, _ = dataset.build(record(page(found=automatic(spans=[(0, 1, 1, 2)]))), None)
        (entry,) = regulation["automatic_tables"]
        self.assertEqual(("pp_7_2001:p1:auto0", "pp_7_2001", 1, 3, table_cells.ENGINE, "https://archive.org/x.pdf#page=1"),
                         (entry["id"], entry["file"], entry["page"], entry["columns"], entry["method"], entry["url"]))
        self.assertEqual(regulation["pages"][0]["url"], entry["url"])
        self.assertEqual(set(regulation["tables"][0]["rows"][0][0]), set(entry["rows"][0][0]))   # the same cell fields
        self.assertEqual([("No", 0), ("Uraian", 1), ("Tarif", 2)], [(c["text"], c["column"]) for c in entry["rows"][0]])
        self.assertEqual((1, 2), (entry["rows"][0][1]["rowspan"], entry["rows"][0][1]["colspan"]))
        self.assertEqual([["1", "Parkir", "2.000"], ["2", "Pasar", "3.000"]], [[c["text"] for c in row] for row in entry["rows"][1:]])
        self.assertEqual({False}, {c["header"] for row in entry["rows"] for c in row})   # the method does not tell headers

    def test_a_cell_that_spans_rows_is_listed_once_and_its_row_below_can_be_empty(self):
        rows = [("A", "B"), ("C", "D")]
        grid = automatic(rows, spans=[(0, 0, 2, 1)])
        grid["tables"][0]["cells"] = [c for c in grid["tables"][0]["cells"] if (c["row"], c["column"]) != (1, 0)]
        regulation, _ = dataset.build(record(page(found=grid)), None)
        self.assertEqual([["A", "B"], ["D"]], [[c["text"] for c in row] for row in regulation["automatic_tables"][0]["rows"]])

    def test_a_table_that_failed_the_rule_is_absent_whether_or_not_the_page_was_looked_at(self):
        for made in (page(), page(note={table_cells.ENGINE: 0}), page(note={"indra_tiny_table_agree_v3": 1})):
            regulation, _ = dataset.build(record(made), None)
            self.assertEqual([], regulation["automatic_tables"])

    def test_the_extra_is_not_a_reading_of_the_page(self):
        _, pages = dataset.build(record(page(found=automatic())), None)
        self.assertNotIn(table_cells.ENGINE, pages[0]["readings"])

    def test_a_digital_page_gets_none(self):
        self.assertFalse(table_cells.wants({"selected_engine": "poppler", "status": "auto_accepted",
                                            "candidates": {"poppler": {"text": "Pasal 1"}}}))

    def test_the_schema_and_the_export_and_the_search_take_the_new_field(self):
        schema = json.loads((Path(__file__).parent.parent / "docs/dataset/schema.json").read_text())
        self.assertIn("automatic_tables", schema["$defs"]["regulation"]["required"])
        plain, _ = dataset.build(record(page()), None)
        extra, _ = dataset.build(record(page(found=automatic())), None)
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            chunks = []
            for name, regulation in (("plain", plain), ("extra", extra)):
                (temp / name / "regulations").mkdir(parents=True)
                (temp / name / "regulations" / "pp.jsonl.gz").write_bytes(dataset.packed([regulation]))
                export.export(temp / name, temp / f"{name}-out")
                with gzip.open(temp / f"{name}-out" / "records.jsonl.gz", "rt") as stream:
                    chunks.append(stream.read())
            self.assertEqual(chunks[0], chunks[1])   # nothing of the extra reaches a chunk
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(0, search.main(["build", str(temp / "extra-out" / "records.jsonl.gz"), "--out", str(temp / "corpus.sqlite")]))


class OfAnotherLaw(unittest.TestCase):
    def test_a_file_that_belongs_to_another_law_gives_no_entry(self):
        with tempfile.TemporaryDirectory() as temp:
            previous = os.getcwd()
            os.chdir(temp)
            self.addCleanup(os.chdir, previous)
            dataset.facts_of.cache_clear()
            self.addCleanup(dataset.facts_of.cache_clear)
            for bpk_id, sha in ((7, "0"), (7, "s"), (8, "s")):
                path = Path(f"data/mapping/pp/{bpk_id}-{sha}.yaml")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"id: pp_{bpk_id}_2001\nbpk_id: {bpk_id}\nsha256: {sha}\n"
                                f"bpk_detail_url: https://x/Details/{bpk_id}/pp-no-{bpk_id}-tahun-2001\n")
            own = record(digital(1, "PERATURAN PEMERINTAH\nNOMOR 7 TAHUN 2001\nTENTANG\nPAJAK\n\nPasal 1\nIsi tujuh."), bpk_id=7, file_id="pp_7_2001")
            made = digital(1, "PERATURAN PEMERINTAH\nNOMOR 8 TAHUN 2001\nTENTANG\nCUKAI\n\nPasal 1\nIsi delapan.")
            made["candidates"][table_cells.ENGINE] = automatic()   # found on a page of the other law's file
            strange = record(made, bpk_id=7, file_id="pp_7_2001_2")
            own["files"].append({**strange["files"][0], "sha256": "s", "part": 2})
            own["files"][0]["sha256"] = "0"
            path = Path("run/regulations/7.json")
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(own))
            self.assertEqual(0, dataset.main(["out", "run"]))
            with gzip.open("out/regulations/pp.jsonl.gz", "rt", encoding="utf-8") as stream:
                (seven,) = [json.loads(line) for line in stream]
            self.assertEqual("belongs_to_another_law", seven["files_of_other_laws"][0]["owner"]["outcome"])
            self.assertEqual([], seven["automatic_tables"])


def grid(rows, boxes=None):
    """The cells of a detector grid for ``rows`` (text left empty), each 600 wide and 90 high."""
    return [{"row": r, "column": c, "rowspan": 1, "colspan": 1, "box": boxes or [c * 700.0, r * 100.0, c * 700.0 + 600, r * 100.0 + 90],
             "text": ""} for r in range(rows) for c in range(3)]


def lines(rows=ROWS):
    return [{"text": text, "box": [c * 700 + 10, r * 100 + 10, c * 700 + 590, r * 100 + 80]}
            for r, row in enumerate(rows) for c, text in enumerate(row)]


@unittest.skipIf(cv2 is None, "OpenCV is not installed")
class TheRule(unittest.TestCase):
    """``publish``: the detector's grid must equal another method's grid, with the text in it, and no guard may object."""

    def setUp(self):
        self.page = np.full((400, 2200), 255, np.uint8)
        self.table = [0.0, 0.0, 2100.0, 300.0]

    def test_two_methods_that_agree_publish_the_table_with_the_saved_text(self):
        found = table_cells.publish({"cells": grid(3), "structure": grid(3)}, self.table, self.page, lines())
        self.assertEqual(["structure"], found["agreement"])
        self.assertEqual((3, 3), (found["rows"], found["columns"]))
        self.assertEqual(["No", "Uraian", "Tarif", "1", "Parkir", "2.000", "2", "Pasar", "3.000"], [c["text"] for c in found["cells"]])
        self.assertIsNone(table_cells.invalid_reading({"dpi": 300, "models": MODELS, "tables": [found]}))

    def test_the_cell_detector_alone_is_not_enough(self):
        self.assertIsNone(table_cells.publish({"cells": grid(3)}, self.table, self.page, lines()))

    def test_a_method_that_sees_another_grid_does_not_agree(self):
        shifted = grid(3)
        shifted[4].update(rowspan=1, colspan=2)   # a cell wider than the detector's
        self.assertIsNone(table_cells.publish({"cells": grid(3), "structure": shifted}, self.table, self.page, lines()))
        self.assertIsNone(table_cells.publish({"cells": grid(3), "structure": grid(2)}, self.table, self.page, lines()))

    def test_text_inside_the_table_that_no_cell_takes_makes_it_abstain(self):
        stray = [*lines(), {"text": "Catatan", "box": [10, 91, 590, 99]}]   # a line in the gap between two rows
        self.assertIsNone(table_cells.publish({"cells": grid(3), "structure": grid(3)}, self.table, self.page, stray))

    def test_a_table_without_any_text_is_not_published(self):
        self.assertIsNone(table_cells.publish({"cells": grid(3), "structure": grid(3)}, self.table, self.page, []))

    def test_an_empty_cell_that_holds_ink_needs_the_second_reader(self):
        page = self.page.copy()
        page[130:170, 300:340] = 0                      # a mark in the empty cell of row 1, column 0
        rows = [ROWS[0], ("", "Parkir", "2.000"), ROWS[2]]
        both = {"cells": grid(3), "structure": grid(3)}

        class Second:
            def __init__(self, text, confidence):
                self.answer = (text, confidence)

            def read(self, crops):
                return [self.answer for _ in crops]

        for second in (None, Second("", 0.99), Second("-", 0.5)):   # none, nothing read, not sure
            self.assertIsNone(table_cells.publish(both, self.table, page, lines(rows), second))
        found = table_cells.publish(both, self.table, page, lines(rows), Second("-", 0.95))
        self.assertEqual("-", found["cells"][3]["text"])
        self.assertEqual("second_reader", found["cells"][3]["source"])


class Selection(unittest.TestCase):
    def test_the_reader_wants_the_pages_the_measurement_drew_from(self):
        self.assertTrue(table_cells.wants(page()))
        self.assertFalse(table_cells.wants({**page(), "status": "failed"}))
        self.assertFalse(table_cells.wants({**page(), "selected_engine": "lightonocr_2_1b"}))
        self.assertFalse(table_cells.wants(page(found=automatic())))
        self.assertTrue(table_cells.wants({**page(), "status": "tier3_queued"}))
        text_only = scanned(1, [("Text", "Pasal 1", [("Pasal 1", 100, 100, 900)])])
        self.assertFalse(table_cells.wants(text_only))


if __name__ == "__main__":
    unittest.main()
