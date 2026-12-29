import unittest
from unittest.mock import patch

from idn_dharmasastra_archive.ocr import convert
from idn_dharmasastra_archive.ocr.judge import mixed
from idn_dharmasastra_archive.ocr.judge.page import shown_engine


def lines(*texts, conf=0.5):
    return [{"text": text, "conf": conf, "box": [0, 100 * number, 500, 100 * number + 50]}
            for number, text in enumerate(texts)]


def page(year_selected="indra_tiny", **candidates):
    return {"selected_engine": year_selected, "candidates": {"indra_tiny": {"lines": lines("Pasal 1", "tahun 1965")},
                                                             **candidates}}


class Combine(unittest.TestCase):
    def test_the_mixed_line_is_taken_only_where_every_part_of_the_gate_holds(self):
        stock = lines("aku dan kamu", "", "satu dua tiga", "empat lima")
        stock[0]["conf"], stock[2]["conf"], stock[3]["conf"] = 0.5, 0.9, 0.4
        other = lines("aku dan kami", "noise noise", "satu dua", "empat limo")
        other[0]["conf"], other[1]["conf"], other[2]["conf"], other[3]["conf"] = 0.6, 0.9, 0.95, 0.3
        texts, disputed = mixed.combine(stock, other)
        self.assertEqual(["aku dan kami", "", "satu dua tiga", "empat lima"], texts)
        self.assertEqual([], disputed)

    def test_a_line_only_the_mixed_reading_has_is_dropped(self):
        other = lines("aku dan kamu", "only here", conf=0.9)
        other[1]["box"] = [0, 900, 500, 950]
        self.assertEqual((["aku dan kamu"], []), mixed.combine(lines("aku dan kamu"), other))

    def test_a_word_whose_digits_change_stays_and_its_line_is_disputed_but_the_other_words_are_taken(self):
        stock, other = lines("tahun 1965 Dfamuai-1967 itu"), lines("tahun 1985 Djamuari-1967 ini", conf=0.9)
        texts, disputed = mixed.combine(stock, other)
        self.assertEqual(["tahun 1965 Djamuari-1967 ini"], texts)
        self.assertEqual([{"line": 0, "box": [0, 0, 500, 50], "stock": "tahun 1965 Dfamuai-1967 itu",
                           "mixed": "tahun 1985 Djamuari-1967 ini", "words": [["1965", "1985"]], "second": None,
                           "taken": False}], disputed)

    def test_the_second_reader_settles_a_disputed_line_when_it_prints_the_same_ordered_numbers_as_the_mixed_reader(self):
        stock, other = lines("tahun 1965 Dfamuai-1967 itu"), lines("tahun 1985 Djamuari-1967 ini", conf=0.9)
        texts, disputed = mixed.combine(stock, other, {0: "tahun 1985 Januari-1967 ini"})
        self.assertEqual(["tahun 1985 Djamuari-1967 ini"], texts)
        self.assertEqual((True, "tahun 1985 Januari-1967 ini"), (disputed[0]["taken"], disputed[0]["second"]))
        for read in ("tahun 1965 Januari-1967 ini", "1967 tahun 1985", "tahun Januari ini"):   # other numbers, order, none
            texts, disputed = mixed.combine(stock, other, {0: read})
            self.assertEqual(["tahun 1965 Djamuari-1967 ini"], texts, read)
            self.assertFalse(disputed[0]["taken"])
        self.assertEqual([0], mixed.disputed_lines(stock, other))
        self.assertEqual([], mixed.disputed_lines(lines("aku dan kamu"), lines("aku dan kami", conf=0.9)))

    def test_lines_are_matched_by_their_boxes_not_their_order(self):
        stock, other = lines("aku dan kamu", "dia dan dika"), lines("dia dan dika", "aku dan kami", conf=0.9)
        other[0]["box"], other[1]["box"] = stock[1]["box"], stock[0]["box"]
        self.assertEqual((["aku dan kami", "dia dan dika"], []), mixed.combine(stock, other))

    def test_the_changed_words_are_listed_as_guided_edits_of_the_raw_lines(self):
        raw = lines("FRESIDEN REPUBLIK", "tuas Nenteri", "sama")
        got = mixed.edits(raw, ["PRESIDEN REPUBLIK", "tuas Menteri", "sama"])
        self.assertEqual([("line", 0, "token", 0, "FRESIDEN", "PRESIDEN"), ("line", 1, "token", 1, "Nenteri", "Menteri")],
                         [("line", e["line"], "token", e["token"], e["old"], e["new"]) for e in got])
        self.assertEqual(raw[1]["box"], got[1]["box"])


class Covers(unittest.TestCase):
    def test_only_a_page_of_an_early_law_that_shows_its_indra_reading(self):
        self.assertTrue(mixed.covered(page(), mixed.YEAR_BEFORE - 1))
        self.assertFalse(mixed.covered(page(), mixed.YEAR_BEFORE))
        self.assertFalse(mixed.covered(page("lightonocr_2_1b"), 1960))
        self.assertFalse(mixed.covered({"selected_engine": "poppler", "candidates": {"poppler": {"text": "x"}}}, 1960))

    def test_the_language_label_must_be_indonesian_and_a_finished_page_is_not_read_again(self):
        one = page()
        for label, wanted in (("id", True), ("en", False), ("undetermined", False)):
            with patch.object(mixed, "page_label", lambda reading, label=label: label):
                self.assertEqual(wanted, mixed.wants(one, 1960, "a" * 64), label)
        done = page(indra_mixed={"recognizer_sha256": mixed.RECOGNIZER_SHA256, "model_sha256": "a" * 64, "edits": []})
        with patch.object(mixed, "page_label", lambda reading: "id"):
            self.assertFalse(mixed.wants(done, 1960, "a" * 64))
            self.assertTrue(mixed.wants(done, 1960, "b" * 64))   # another language model is a new reading

    def test_the_year_limit_is_one_constant(self):
        with patch.object(mixed, "YEAR_BEFORE", 1999), patch.object(mixed, "page_label", lambda reading: "id"):
            self.assertTrue(mixed.wants(page(), 1998, "a" * 64))
            self.assertFalse(mixed.wants(page(), 1999, "a" * 64))


class Shown(unittest.TestCase):
    def reading(self, text, edits=True):
        return {"lines": lines("Pasal 1", text), "edits": [{"line": 1}] if edits else []}

    def test_the_mixed_reading_is_shown_before_the_guided_one_and_never_with_another_digit(self):
        both = page(indra_mixed=self.reading("tahun 1965"), indra_tiny_lm=self.reading("tahun 1965"))
        self.assertEqual("indra_mixed", shown_engine(both))
        both["candidates"]["indra_mixed"]["lines"] = lines("Pasal 1", "tahun 1985")   # a digit changed: not shown
        self.assertEqual("indra_tiny_lm", shown_engine(both))
        both["candidates"]["indra_mixed"]["disputed"] = [{"line": 1}]   # unless the reading says the line is disputed
        self.assertEqual("indra_mixed", shown_engine(both))
        both["candidates"]["indra_mixed"]["disputed"] = [{"line": 0}]
        self.assertEqual("indra_tiny_lm", shown_engine(both))
        both["candidates"]["indra_tiny_lm"]["edits"] = []
        self.assertEqual("indra_tiny", shown_engine(both))

    def test_a_page_the_gpu_reader_took_over_is_not_changed(self):
        taken = page("lightonocr_2_1b", indra_mixed=self.reading("tahun 1965"))
        self.assertEqual("lightonocr_2_1b", shown_engine(taken))


class Candidate(unittest.TestCase):
    def test_a_line_whose_words_cannot_be_written_keeps_the_guided_reading_of_stock(self):
        raw_lines = lines("Pasaf menjadi mem-", "bantu orang")
        raw = {"lines": raw_lines, "markdown": "Pasaf menjadi membantu orang", "blocks": [{"label": "Text", "text": "Pasaf menjadi mem-\nbantu orang"}]}
        other_lines = lines("Pasal menjadi mem.", "bantu orang", conf=0.9)
        other = {"lines": other_lines, "markdown": "Pasal menjadi mem. bantu orang",
                 "blocks": [{"label": "Text", "text": "Pasal menjadi mem.\nbantu orang"}]}
        stock_edit = {"line": 0, "token": 0, "box": raw_lines[0]["box"], "old": "Pasaf", "new": "Pasal"}
        found = {"stock_edits": [stock_edit], "reading": other, "edits": [], "second": {}}
        candidate = convert.mixed_candidate(raw, found, "a" * 64, set())
        self.assertEqual(["Pasal menjadi mem-", "bantu orang"], [line["text"] for line in candidate["lines"]])
        self.assertEqual(["Pasal"], [edit["new"] for edit in candidate["edits"]])
        self.assertEqual("Pasal menjadi membantu orang", candidate["markdown"])

    def test_the_edits_of_the_mixed_reading_count_though_its_markup_does_not_hold_its_lines(self):
        raw = {"lines": lines("Menimbung : babwa orang"), "markdown": "Menimbung : babwa orang",
               "blocks": [{"label": "Text", "text": "Menimbung : babwa orang"}]}
        other = {"lines": lines("Menimbang : babwa orang", conf=0.9), "markdown": "<table><tr><td>Menimbang</td><td>: babwa orang</td></tr></table>",
                 "blocks": [{"label": "Table", "text": "Menimbang : babwa orang"}]}
        edit = {"line": 0, "token": 2, "box": other["lines"][0]["box"], "old": "babwa", "new": "bahwa"}
        candidate = convert.mixed_candidate(raw, {"stock_edits": [], "reading": other, "edits": [edit], "second": {}},
                                            "a" * 64, set())
        self.assertEqual(["Menimbang : bahwa orang"], [line["text"] for line in candidate["lines"]])
        self.assertEqual(["Menimbang", "bahwa"], [edit["new"] for edit in candidate["edits"]])
        self.assertEqual("Menimbang : bahwa orang", candidate["markdown"])
        protected = convert.mixed_candidate(raw, {"stock_edits": [], "reading": other, "edits": [edit], "second": {}},
                                            "a" * 64, {"babwa"})
        self.assertEqual(["Menimbang : babwa orang"], [line["text"] for line in protected["lines"]])


if __name__ == "__main__":
    unittest.main()
