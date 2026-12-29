import importlib.util
import unittest

from idn_dharmasastra_archive.ocr.judge import page as judge_page
from idn_dharmasastra_archive.ocr.read import page_facts as pf

XHTML = """<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" "x"><html><body><doc>
  <page width="595.000000" height="842.000000">
    <flow>
      <block xMin="72.0" yMin="50.0" xMax="200.0" yMax="80.0">
        <line xMin="72.0" yMin="50.0" xMax="150.0" yMax="62.04">
          <word xMin="72.0" yMin="50.0" xMax="100.55" yMax="62.04">Pasal</word>
          <word xMin="104.0" yMin="50.0" xMax="150.0" yMax="62.04">A&amp;B</word>
        </line>
        <line xMin="72.0" yMin="64.0" xMax="120.0" yMax="76.0">
          <word xMin="72.0" yMin="64.0" xMax="120.0" yMax="76.0">dua</word>
        </line>
      </block>
      <block xMin="72.0" yMin="700.0" xMax="200.0" yMax="710.0">
        <line xMin="72.0" yMin="700.0" xMax="90.0" yMax="710.0">
          <word xMin="72.0" yMin="700.0" xMax="90.0" yMax="710.0">3</word>
        </line>
      </block>
    </flow>
  </page>
  <page width="595.000000" height="842.000000">
  </page>
</doc></body></html>
"""
HAVE_IMAGE_TOOLS = all(importlib.util.find_spec(name) for name in ("numpy", "cv2"))


def facts(**changes):
    return {"size": "595.3 841.9 0", "ink": "0" * 192, "ink_all": 0.01, "ink_out": 0.0,
            "rules": {"h": [], "v": []}, **changes}


class TextLayerTests(unittest.TestCase):
    def test_lines_come_as_strings_with_block_breaks_and_word_boxes_in_points(self):
        pages = pf.parse_words(XHTML)
        lines, boxes, texts = pages[1]
        self.assertEqual(lines, ["", "50.0 62.0 72.0 100.5 Pasal 104.0 150.0 A&B", "64.0 76.0 72.0 120.0 dua",
                                 "", "700.0 710.0 72.0 90.0 3"])
        self.assertEqual(boxes[0], (72.0, 50.0, 100.55, 62.04))
        self.assertEqual(len(boxes), 4)
        self.assertEqual(texts, ["Pasal", "A&B", "dua", "3"])
        self.assertEqual(pages[2], ([], [], []))    # a page with no text layer has no words and no boxes
        self.assertEqual(pf.parse_words(""), {})

    def test_page_sizes_and_rotation_come_from_pdfinfo(self):
        info = ("Page    1 size: 595.276 x 841.89 pts (A4)\nPage    1 rot: 0\n"
                "Page    2 size: 612 x 792 pts (letter)\nPage    2 rot: 90\n")
        self.assertEqual(pf.page_sizes(info), {1: "595.3 841.9 0", 2: "612.0 792.0 90"})


class FactTests(unittest.TestCase):
    def test_a_cell_digit_grows_with_the_share_of_ink(self):
        self.assertEqual([pf.digit(share) for share in (0, 0.001, 0.05, 0.25, 0.5, 1)], [0, 0, 2, 4, 6, 9])

    def test_valid_facts_pass_and_each_field_is_checked(self):
        self.assertIsNone(pf.invalid_facts(facts()))
        self.assertIsNone(pf.invalid_facts(facts(ink_layer=0.2, words=["", "1.0 2.0 3.0 4.0 x"])))
        for bad in ({"size": "x"}, {"ink": "1" * 191}, {"ink": "a" * 192}, {"ink_all": 2}, {"ink_out": "0"},
                    {"ink_layer": -0.1}, {"rules": {"h": []}}, {"rules": {"h": ["1 2 3"], "v": []}},
                    {"rules": {"h": ["1 2 3 4"] * 401, "v": []}}, {"words": "x"}, {"words": [1]}, {"other": 1}):
            self.assertIsNotNone(pf.invalid_facts(facts(**bad)), bad)
        self.assertIsNotNone(pf.invalid_facts(None))

    def test_ink_outside_the_text_boxes_is_a_drawn_visual(self):
        def page(ink_out):
            return {pf.KEY: {"ink_out": ink_out}}

        self.assertTrue(judge_page.drawn_visual(page(0.0357)))   # an organisation chart, perda-kab-magelang_20_2000 p22
        self.assertTrue(judge_page.drawn_visual(page(0.007)))
        self.assertFalse(judge_page.drawn_visual(page(0.0018)))  # printed text with a stamp
        self.assertFalse(judge_page.drawn_visual({}))

    def test_a_page_is_an_image_body_when_the_text_layer_leaves_most_of_the_ink_unread(self):
        def page(layer, ink):
            return {pf.KEY: facts(ink_layer=layer, ink_all=ink)}
        self.assertTrue(judge_page.image_body(page(0.0431, 0.0435)))     # a header over a scanned body, uu_13_2022_2 p25
        self.assertTrue(judge_page.image_body(page(0.0147, 0.0153)))     # the thinnest known case, pp_5_2021 p503
        self.assertFalse(judge_page.image_body(page(0.025, 0.039)))      # the most unread ink on any good page: 65%
        self.assertFalse(judge_page.image_body(page(0.004, 0.004)))      # nearly blank
        self.assertFalse(judge_page.image_body({pf.KEY: facts()}))       # no text layer, nothing to compare with
        self.assertFalse(judge_page.image_body({}))


@unittest.skipUnless(HAVE_IMAGE_TOOLS, "needs numpy and opencv, as in `uv run --with indra-ocr==1.3.1`")
class ImageTests(unittest.TestCase):
    def page(self):
        import numpy as np

        return np.full((1169, 827), 255, np.uint8)

    def test_ink_outside_the_text_boxes_lands_in_its_cells_only(self):
        gray = self.page()
        gray[100:130, 100:400] = 0          # a line of text, covered by its box
        gray[600:900, 400:800] = 0          # a picture nobody read
        found = pf.ink_facts(gray, [(98, 98, 402, 132)], [(98, 98, 402, 132)])
        grid = [found["ink"][row * 12:(row + 1) * 12] for row in range(16)]
        self.assertEqual(grid[1], "0" * 12)                                  # the text row is clean
        self.assertGreater(int(grid[10][8]), 0)                              # the picture is not
        self.assertEqual(grid[10][0], "0")
        self.assertGreater(found["ink_out"], 0.1)
        self.assertGreater(found["ink_all"], found["ink_out"])
        self.assertEqual(found["ink_layer"], found["ink_out"])

    def test_a_blank_page_has_no_ink_and_the_margin_is_ignored(self):
        gray = self.page()
        gray[:5, :] = 0                        # a scanner edge in the outer 2%
        found = pf.ink_facts(gray, [])
        self.assertEqual((found["ink_all"], found["ink_out"], found["ink"]), (0.0, 0.0, "0" * 192))
        self.assertNotIn("ink_layer", found)

    def test_ruling_lines_are_boxes_and_a_page_without_any_has_empty_lists(self):
        gray = self.page()
        gray[300:302, 100:700] = 0             # a horizontal rule
        gray[300:700, 100:102] = 0             # a vertical one
        gray[500:503, 200:210] = 0             # too short
        gray[800:840, 300:340] = 0             # a filled block, not a line
        rules = pf.find_rules(gray)
        self.assertEqual(len(rules["h"]), 1)
        self.assertEqual(len(rules["v"]), 1)
        x, y, w, h = map(int, rules["h"][0].split())
        self.assertEqual((x, y, h), (100, 300, 2))
        self.assertGreaterEqual(w, 600)
        self.assertEqual(pf.find_rules(self.page()), {"h": [], "v": []})

    def test_the_facts_of_a_page_are_valid_and_use_indra_boxes_at_300_dpi(self):
        gray = self.page()
        gray[100:130, 100:400] = 0
        found = pf.page_facts(gray, "595.3 841.9 0", None, [[300, 300, 1200, 390]])   # 300 DPI box = 100..400 x 100..130
        self.assertIsNone(pf.invalid_facts(found))
        self.assertEqual(found["ink_out"], 0.0)
        self.assertNotIn("words", found)
        withwords = pf.page_facts(gray, "595.3 841.9 0", (["", "1.0 2.0 3.0 4.0 x"], [(72.0, 72.0, 288.0, 93.6)]), None)
        self.assertEqual(withwords["words"], ["", "1.0 2.0 3.0 4.0 x"])
        self.assertIn("ink_layer", withwords)


if __name__ == "__main__":
    unittest.main()
