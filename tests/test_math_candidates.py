import unittest

from idn_dharmasastra_archive.ocr.math_candidates import math_targets, suggestion


def page(lines: list[dict], **fields) -> dict:
    return {
        "rotation": 0, "skew": 0.0, "vertical": False,
        "blocks": [{"label": "Table", "bbox": [20, 20, 300, 300]}],
        "lines": lines, **fields,
    }


def comparison(operator: str = ">", numeral: str = "6") -> dict:
    return {
        "box": [30, 60, 170, 80], "text": f"Kelebihan luas {operator} {numeral}",
        "words": [
            {"text": "luas", "box": [70, 60, 115, 80]},
            {"text": operator, "box": [125, 60, 139, 80]},
            {"text": numeral, "box": [147, 60, 160, 80]},
        ],
    }


class MathCandidatesTests(unittest.TestCase):
    def test_selects_word_pair_and_isolated_unit_inside_tables(self):
        unit = {"text": "m?", "box": [241, 61, 260, 81]}
        outside = {"text": "m", "box": [2, 60, 15, 80]}
        candidates = math_targets(page([comparison(), unit, outside, comparison("luas>")]))
        self.assertEqual(candidates, [
            {"kind": "comparison", "bbox": [125, 60, 160, 80], "original": "> 6"},
            {"kind": "unit", "bbox": [241, 61, 260, 81], "original": "m?"},
        ])

    def test_skips_unsupported_geometry(self):
        for fields in ({"rotation": 90}, {"skew": 0.5}, {"vertical": True}, {"blocks": []}):
            with self.subTest(fields=fields):
                self.assertEqual(math_targets(page([comparison()], **fields)), [])

    def test_only_same_numeral_and_direction_survive(self):
        [target] = math_targets(page([comparison(numeral="6,5")]))
        result = suggestion(target, r"$\geq 6,5$", 0.87474)
        self.assertEqual(result["suggestion"], "≥ 6,5")
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["confidence"], 0.8747)
        for reading in (r"$\leq 6,5$", r"$\geq 6.5$", r"$\geq 65$", r"$\log _ 2 2$", r"$> 6,5$"):
            with self.subTest(reading=reading):
                self.assertIsNone(suggestion(target, reading, 0.99))
        self.assertIsNone(suggestion(target, r"$\geq 6,5$", 0.5))

    def test_unit_filter_accepts_only_standalone_meter_powers(self):
        unit = {"kind": "unit", "bbox": [20, 20, 40, 35], "original": "m"}
        result = suggestion(unit, r"$\mathbf { m } ^ { 2 }$", 0.88)
        self.assertEqual(result["suggestion"], "m²")
        self.assertIsNone(suggestion(unit, "112", 0.95))
        self.assertIsNone(suggestion(unit, r"$\text { cm } ^ 2$", 0.95))
        self.assertIsNone(suggestion({**unit, "original": "m2"}, r"$m ^ 2$", 0.95))


if __name__ == "__main__":
    unittest.main()
