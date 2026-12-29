import unittest

from idn_dharmasastra_archive.ocr import record as rec
from idn_dharmasastra_archive.ocr.read import word_tables as wt
from idn_dharmasastra_archive.ocr.structure import text as structure_text
from test_word_tables import COLUMNS, FEES, words_of


class Placement(unittest.TestCase):
    @staticmethod
    def page(rows, columns, with_table=True):
        layout = "\n".join("  ".join(row) for row in rows)
        page = {"page": 1, "candidates": {rec.POPPLER: {"text": "Pasal 1\n" + layout + "\nPasal 2\n"}}}
        if with_table:
            page["candidates"][rec.POPPLER_WORDS] = wt.candidate(*words_of(rows, columns), {})
        return page

    def test_a_table_replaces_exactly_the_layout_lines_it_was_made_from(self):
        page = self.page(FEES, COLUMNS)
        doubts = []
        lines = structure_text.text_layer_lines(page, doubts)
        self.assertEqual(doubts, [])
        [table] = [line for line in lines if line.label == "Table"]
        self.assertEqual([row[0]["text"] for row in table.table["table"]["rows"]], ["No", "1", "2", "3", "4"])
        self.assertEqual(sorted("".join(line.raw for line in lines).replace(" ", "")),
                         sorted(("Pasal 1" + "".join("".join(row) for row in FEES) + "Pasal 2").replace(" ", "")))

    def test_cells_that_do_not_match_the_layout_text_leave_the_text_as_printed_with_a_doubt(self):
        page = self.page(FEES, COLUMNS)
        page["candidates"][rec.POPPLER]["text"] = page["candidates"][rec.POPPLER]["text"].replace("Sewa", "Sewx")
        doubts = []
        lines = structure_text.text_layer_lines(page, doubts)
        self.assertEqual(doubts, ["table_cells_unplaced"])
        self.assertFalse([line for line in lines if line.label == "Table"])

    def test_a_region_that_is_not_clear_is_a_doubt_and_no_table(self):
        page = self.page(FEES, COLUMNS, with_table=False)
        page["candidates"][rec.POPPLER_WORDS] = {"version": 1, "tables": [], "doubts": [{"reason": "x", "box": [0, 0, 1, 1]}]}
        doubts = []
        structure_text.text_layer_lines(page, doubts)
        self.assertEqual(doubts, ["table_rows_unclear"])


if __name__ == "__main__":
    unittest.main()
