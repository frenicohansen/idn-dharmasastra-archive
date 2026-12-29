import unittest

from idn_dharmasastra_archive.ocr.read import word_tables as wt

CHAR = 5.0       # points per character
HEIGHT = 10.0
STEP = 12.0


def words_of(rows, columns, top=100.0, step=STEP):
    """Boxes and texts for ``rows`` of cell texts, each cell starting at the x of its column."""
    boxes, texts = [], []
    for number, row in enumerate(rows):
        y = top + number * step
        for x, cell in zip(columns, row):
            at = x
            for word in cell.split():
                boxes.append((at, y, at + CHAR * len(word), y + HEIGHT))
                texts.append(word)
                at += CHAR * (len(word) + 1)
    return boxes, texts


def found(rows, columns, rules=None, **options):
    boxes, texts = words_of(rows, columns, **options)
    return wt.find_tables([wt.Word(*box, text) for box, text in zip(boxes, texts)], rules)


def cells(table):
    return [[cell["text"] for cell in row] for row in table["rows"]]


FEES = [["No", "Jenis", "Tarif"], ["1", "Sewa", "10.000"], ["2", "Izin", "20.000"], ["3", "Ujian", "30.000"],
        ["4", "Kartu", "40.000"]]
COLUMNS = [72, 200, 400]


class UnruledTables(unittest.TestCase):
    def test_words_in_columns_become_rows_and_cells(self):
        tables, doubts = found(FEES, COLUMNS)
        self.assertEqual(doubts, [])
        [table] = tables
        self.assertEqual(cells(table), FEES)
        self.assertFalse(table["ruled"])

    def test_a_line_that_goes_on_in_small_letters_is_the_wrap_of_the_row_above(self):
        rows = FEES[:3] + [["", "dan lainnya", ""]] + FEES[3:]
        [table] = found(rows, COLUMNS)[0]
        self.assertEqual(cells(table)[2], ["2", "Izin dan lainnya", "20.000"])
        self.assertEqual(len(table["rows"]), 5)

    def test_prose_that_is_spread_over_the_measure_is_not_a_table(self):
        row = ["Penambahan", "modal", "asing", "pada", "perusahaan", "pers"]
        rows = [row[k:] + row[:k] for k in range(6)]
        columns = [72 + 60 * k for k in range(6)]
        self.assertEqual(found(rows, columns), ([], []))

    def test_a_list_of_marks_beside_one_column_of_text_is_not_a_table(self):
        rows = [["a.", "Pertama"], ["b.", "Kedua"], ["c.", "Ketiga"], ["d.", "Keempat"], ["e.", "Kelima"]]
        self.assertEqual(found(rows, [72, 110]), ([], []))

    def test_a_page_of_a_single_column_has_no_table(self):
        self.assertEqual(found([[w] for w in "satu dua tiga empat lima enam".split()], [72]), ([], []))

    def test_the_candidate_is_none_without_a_table_and_keeps_every_cell_with_one(self):
        self.assertIsNone(wt.candidate(*words_of([["Pasal"], ["isi"], ["isi"]], [72]), {}))
        got = wt.candidate(*words_of(FEES, COLUMNS), {})
        self.assertEqual(got["doubts"], [])
        self.assertEqual(sum(len(row) for row in got["tables"][0]["rows"]), 15)
        self.assertEqual(got["version"], wt.VERSION)


class RuledTables(unittest.TestCase):
    @staticmethod
    def drawn(frame_top, frame_bottom, *inner):
        """Rules in the ``"x y w h"`` form at 100 DPI of a frame from x=60 to x=520 pt and of column lines."""
        scale = 100 / 72
        horizontal = [f"{round(60 * scale)} {round(y * scale)} {round(460 * scale)} 1"
                      for y in (frame_top, frame_bottom, *inner)]
        vertical = [f"{round(x * scale)} {round(frame_top * scale)} 1 {round((frame_bottom - frame_top) * scale)}"
                    for x in (60, 190, 390, 520)]
        return {"h": horizontal, "v": vertical}

    def test_a_cell_that_runs_over_many_lines_is_one_row_when_the_rules_say_so(self):
        rows = [["No", "Isi", "Tarif"], ["1", "Satu baris", "10"], ["", "dan sambungan", ""], ["", "Lagi", ""]]
        rules = self.drawn(90, 160, 112)
        [table], doubts = found(rows, COLUMNS, rules)
        self.assertEqual(doubts, [])
        self.assertTrue(table["ruled"])
        self.assertEqual(cells(table), [["No", "Isi", "Tarif"], ["1", "Satu baris dan sambungan Lagi", "10"]])

    def test_columns_drawn_for_a_single_column_of_words_are_not_a_table(self):
        rows = [["", "satu dua", ""], ["", "tiga empat", ""], ["", "lima enam", ""]]
        self.assertEqual(found(rows, COLUMNS, self.drawn(90, 140)), ([], []))


if __name__ == "__main__":
    unittest.main()
