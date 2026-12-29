import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "scripts" / "indra_finetune"


def load(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(f"indra_ft_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    import PIL  # noqa: F401  (page_diff draws sheets with it)
except ImportError:  # the fine-tune tools run in their own environment, not in the archiver's
    PIL = None

try:
    import numpy as np
except ImportError:
    np = None


def page(*lines):
    return dict(k=0, file_id="f", page=1, lines=[dict(box=[0, 100 * i, 500, 100 * i + 50], text=t, conf=c) for i, (t, c) in enumerate(lines)])


@unittest.skipIf(PIL is None, "Pillow is not installed")
class MergeTests(unittest.TestCase):
    def merged(self, stock, variant, rule):
        judge = load("combine_judge")
        return [[line["text"] for line in p["lines"]] for p in judge.merge([stock], [variant], rule)]

    def test_variant_replaces_stock_only_where_every_rule_holds(self):
        stock = page(("aku dan kamu", 0.5), ("", 0.0), ("satu dua tiga", 0.9), ("empat lima", 0.4))
        variant = page(("aku dan kami", 0.6), ("noise noise", 0.9), ("satu dua", 0.95), ("empat limo", 0.3))
        got = self.merged(stock, variant, "nonempty,conf,words")
        self.assertEqual(got, [["aku dan kami", "", "satu dua tiga", "empat lima"]])

    def test_a_line_only_the_variant_has_is_dropped(self):
        stock = page(("aku dan kamu", 0.5))
        variant = page(("aku dan kamu", 0.5), ("only here", 0.9))
        variant["lines"][1]["box"] = [0, 900, 500, 950]
        self.assertEqual(self.merged(stock, variant, "nonempty"), [["aku dan kamu"]])

    def test_nodigit_keeps_a_digit_change_as_stock_has_it(self):
        stock = page(("tahun 1965 itu", 0.5))
        variant = page(("tahun 1985 itu", 0.9))
        self.assertEqual(self.merged(stock, variant, "nodigit"), [["tahun 1965 itu"]])
        self.assertEqual(self.merged(stock, variant, ""), [["tahun 1985 itu"]])

    def test_guided_edits_are_written_into_the_word_they_name(self):
        judge = load("combine_judge")
        p = page(("FRESIDEN REPUBLIK", 0.9), ("tuas Nenteri", 0.9))
        p["edits"] = [dict(line=0, token=0, old="FRESIDEN", new="PRESIDEN"), dict(line=1, token=1, old="Nenteri", new="Menteri"), dict(line=1, token=0, old="zzz", new="x")]
        out = judge.apply_edits([p])[0]
        self.assertEqual([l["text"] for l in out["lines"]], ["PRESIDEN REPUBLIK", "tuas Menteri"])
        self.assertEqual(p["lines"][0]["text"], "FRESIDEN REPUBLIK")

    def test_score_credits_a_group_to_the_side_a_judge_found_right(self):
        judge, pd = load("combine_judge"), load("page_diff")
        stock = page(("Kamtor Urusan", 0.5), ("tahun 1965", 0.5))
        var = page(("Kantor Urusan", 0.6), ("tahun 1985", 0.6))
        store = {(0, "Kamtor", "Kantor"): "b", (0, "1965", "1985"): "a"}
        t, pending = judge.score([stock], [var], store)
        self.assertEqual((t["fixed"], t["damaged"], t["num_fixed"], t["num_damaged"], t["unjudged"]), (1, 1, 0, 1, 0))
        t, pending = judge.score([stock], [var], {})
        self.assertEqual((t["unjudged"], len(pending)), (2, 2))


@unittest.skipIf(PIL is None, "Pillow is not installed")
class OldRuleTests(unittest.TestCase):
    def setUp(self):
        self.rule = load("old_rule")

    def test_year_comes_from_the_file_id_the_way_the_archiver_reads_it(self):
        self.assertEqual(self.rule.year_of("uu_5_1960"), 1960)
        self.assertEqual(self.rule.year_of("keppres_12_1971_2"), 1971)
        self.assertEqual(self.rule.YEAR_BOUNDARY, 1973)

    def test_a_changed_digit_keeps_stock_and_is_disputed_but_the_other_words_are_taken(self):
        text, disputed = self.rule.keep_stock_digits("tahun 1965 Dfamuai-1967 itu", "tahun 1985 Djamuari-1967 ini")
        self.assertEqual(text, "tahun 1965 Djamuari-1967 ini")
        self.assertEqual(disputed, [("1965", "1985")])

    def test_only_an_indonesian_page_is_changed(self):
        stock = page(("aku dan kamu", 0.5), ("tahun 1965 itu", 0.5))
        mix = page(("aku dan kami", 0.9), ("tahun 1985 itu", 0.9))
        for label in ("en", "undetermined", "nl"):
            out, used, disputed = self.rule.apply_page(stock, mix, label)
            self.assertFalse(used)
            self.assertEqual([l["text"] for l in out["lines"]], ["aku dan kamu", "tahun 1965 itu"])
        out, used, disputed = self.rule.apply_page(stock, mix, "id")
        self.assertTrue(used)
        self.assertEqual([l["text"] for l in out["lines"]], ["aku dan kami", "tahun 1965 itu"])
        self.assertEqual(len(disputed), 1)

    def test_the_gate_still_holds_inside_the_rule(self):
        stock = page(("satu dua tiga", 0.9), ("", 0.0))
        mix = page(("satu dua", 0.95), ("noise noise", 0.9))
        out, used, disputed = self.rule.apply_page(stock, mix, "id")
        self.assertEqual([l["text"] for l in out["lines"]], ["satu dua tiga", ""])


@unittest.skipIf(np is None, "numpy is not installed")
class MixTests(unittest.TestCase):
    def test_probability_average_of_two_recognizers(self):
        mod = load("combine_page")
        a = np.log(np.array([[[0.9, 0.1], [0.2, 0.8]]], np.float32))
        b = np.log(np.array([[[0.1, 0.9], [0.2, 0.8]]], np.float32))
        host = lambda names, feed, opts=None: (np.array([[0, 1]]), np.array([2]), a)
        other = lambda names, feed, opts=None: (np.array([[1, 1]]), np.array([2]), b)
        ids, lengths, logits = mod.mixing_hook(host, other, 0.5)(["ids", "lengths", "logits"], {})
        p = np.exp(logits)
        self.assertTrue(np.allclose(p[0, 0], [0.5, 0.5], atol=1e-5))
        self.assertTrue(np.allclose(p[0, 1], [0.2, 0.8], atol=1e-5))
        self.assertEqual(lengths.tolist(), [2])

    def test_greedy_decode_drops_blanks_and_repeats(self):
        mod = load("combine_lines")
        import os
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "meta.json").write_text(json.dumps(dict(vocab=json.dumps(dict(chars=["a", "b"])))))
            os.environ["INDRA_TINY_DIR"] = tmp
            p = np.eye(3, dtype=np.float32)[[1, 1, 0, 1, 2]]
            text, conf = mod.greedy(p)
        self.assertEqual(text, "aab")
        self.assertAlmostEqual(conf, 1.0)


if __name__ == "__main__":
    unittest.main()
