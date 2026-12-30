"""When a scanned page is called good and when it is not (``judge.page.sound_scan``, ``stamped``, ``clause_gaps``)."""

import unittest

from idn_dharmasastra_archive.ocr.judge.page import clause_gaps, page_doubts, sound_scan, stamp_boxes, stamped
from idn_dharmasastra_archive.ocr.read.page_facts import KEY
from idn_dharmasastra_archive.ocr.record import INDRA


def scan(status="tier3_queued", score=0.2, ink="0" * 192, rules=None, size="595.0 842.0 0", **more) -> dict:
    return {"page": 1, "status": status, "selected_engine": INDRA, "quality": {"score": score},
            "candidates": {INDRA: {"text": "Pasal 1", "lines": [], "blocks": [{"label": "Text"}]}}, "second_reading": {"lines": {}},
            KEY: {"size": size, "ink": ink, "ink_all": 0.05, "ink_out": 0.001, "rules": rules or {"h": [], "v": []}}, **more}


def doubts(page: dict) -> list[str]:
    return page_doubts(page, picture=False, scripts=["LATIN"], skipped=[False, False], unreadable=False, differing=[])


class PageLabelTest(unittest.TestCase):
    def test_a_queued_page_of_plain_prose_is_no_longer_doubtful(self):
        self.assertTrue(sound_scan(scan()))
        self.assertEqual([], doubts(scan()))
        self.assertTrue(sound_scan(scan(ink="9" * 48 + "0" * 144)))   # the state emblem at the top is no evidence

    def test_any_evidence_against_a_queued_page_keeps_its_doubt(self):
        table = scan()
        table["candidates"][INDRA]["blocks"] = [{"label": "Table"}]
        for name, page in {"score": scan(score=0.35), "ink": scan(ink="0" * 100 + "1" + "0" * 91), "table": table,
                           "ruled": scan(ruled_tables={"indra_tiny_ruled_v2": 1}), "landscape": scan(size="842.0 595.0 0"),
                           "turned": scan(size="595.0 842.0 90"), "no second reading": scan(second_reading=None),
                           "long line": scan(rules={"h": ["100 300 210 2"], "v": []}),
                           "tall line": scan(rules={"h": [], "v": ["100 300 2 130"]})}.items():
            with self.subTest(name):
                self.assertFalse(sound_scan(page))
                self.assertEqual(["reader_check"], doubts(page))
        self.assertTrue(sound_scan(scan(rules={"h": ["100 300 100 2"], "v": []})))   # a short line under a title

    def test_a_stamp_over_an_accepted_scan_makes_it_doubtful(self):
        page = scan("auto_accepted", ink="0" * 150 + "3" + "0" * 41)
        self.assertTrue(stamped(page))
        self.assertEqual(["ink_outside_the_text"], doubts(page))
        self.assertEqual([], doubts(scan("auto_accepted", ink="0" * 150 + "2" + "0" * 41)))

    def test_dense_ink_has_a_box_even_when_no_line_was_read_there(self):
        page = scan("auto_accepted", ink="0" * 150 + "3" + "0" * 41)
        self.assertEqual([(1240, 2597, 1438, 2807)], stamp_boxes(page))

    def test_a_long_border_only_clears_ink_outside_the_printed_lines(self):
        page = scan("auto_accepted", ink="0" * 144 + "3" + "0" * 47, rules={"h": [], "v": ["24 100 6 1000"]})
        line = {"text": "Pasal 1", "box": [350, 2600, 1700, 2650]}
        page["candidates"][INDRA]["lines"] = [line]
        self.assertEqual([], stamp_boxes(page))
        line["box"][0] = 65
        self.assertEqual([(50, 2597, 248, 2807)], stamp_boxes(page))

    def test_a_one_after_k_is_the_letter_l_unless_a_colon_opens_a_list(self):
        def gaps(text: str):
            node = lambda ident, parent, kind, number, start: {"id": ident, "parent": parent, "type": kind, "number": number,
                                                               "start": start, "file": "a", "page": 3}
            return clause_gaps([node("p", None, "pasal", "1", 0), node("k", "p", "huruf", "k", 0),
                                node("one", "k", "angka", "1", len(text))], text + "1. isi", ("huruf", "angka"))
        self.assertEqual({("a", 3)}, gaps("k. tugas lain; dan\n"))
        self.assertEqual({("a", 3)}, gaps("k. tugas lain;\n"))
        self.assertEqual(set(), gaps("k. tugas lain:\n"))


if __name__ == "__main__":
    unittest.main()
