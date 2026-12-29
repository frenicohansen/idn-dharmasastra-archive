"""Tests for guarded language-guided reading, no-pickle LM building, and worker invariants."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.structure.view import set_view
from idn_dharmasastra_archive.ocr.read import guided_reading as gr
from idn_dharmasastra_archive.ocr.read import indra_worker as iw

ROOT = Path(__file__).resolve().parents[1]


class _FakeVocab:
    def __init__(self):
        self.chars = [chr(c) for c in range(32, 127)]
        self.n_classes = len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        return [self.chars.index(ch) + 1 for ch in text if ch in self.chars]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i - 1] for i in ids if 1 <= i <= len(self.chars))


class _FakeModel:
    """Minimal pure-Python stand-in for GuidedLM to test every guard rule deterministically."""

    def __init__(self, word_dfs: dict[str, int]):
        self.vocab = _FakeVocab()
        self.char_to_id = {ch: i + 1 for i, ch in enumerate(self.vocab.chars)}
        self._dfs = {k.lower(): v for k, v in word_dfs.items()}
        self.sha256 = "a" * 64
        self._np = None

    def word_df(self, word_lower: str) -> int:
        return self._dfs.get(word_lower, 0)

    def text_bpc(self, text: str) -> float:
        toks = [w.lower() for w in text.split() if w.isalpha()]
        if not toks:
            return 5.0
        known = sum(self.word_df(w) >= 3 for w in toks) / len(toks)
        return 1.8 if known >= 0.5 else 4.2

    fits = iw.GuidedLM.fits


def _make_logits_for_line(vocab: _FakeVocab, text: str, per_char_p: list[float],
                          alt_support: dict[int, tuple[str, float]] | None = None):
    """Build synthetic CTC logits [T, V] with exact peak probs and optional alt-char support."""
    import numpy as np

    T = len(text)
    V = vocab.n_classes
    logits = np.full((T, V), -12.0, dtype=np.float32)
    alt_support = alt_support or {}
    for t, (ch, p1) in enumerate(zip(text, per_char_p)):
        cid = vocab.chars.index(ch) + 1
        # Assign probabilities summing to 1: p1 on cid, optional p2 on alt_cid, remainder on blank
        p2_info = alt_support.get(t)
        rem = max(1e-5, 1.0 - p1)
        probs = np.full(V, 1e-7, dtype=np.float64)
        probs[cid] = p1
        if p2_info is not None:
            alt_ch, p2 = p2_info
            alt_id = 0 if alt_ch == "" else vocab.chars.index(alt_ch) + 1
            p2 = min(p2, rem - 1e-6)
            probs[alt_id] = max(1e-6, p2)
            rem = max(1e-6, rem - p2)
        if p2_info is None or p2_info[0] != "":
            probs[0] = rem
        probs /= probs.sum()
        logits[t] = np.log(probs).astype(np.float32)
    return logits


class WorkerImportAndNoWordListTests(unittest.TestCase):
    def test_indra_worker_imports_only_stdlib_indra_ocr_and_cv2(self):
        source = (ROOT / "src/idn_dharmasastra_archive/ocr/read/indra_worker.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        allowed = set(sys.stdlib_module_names) | {"indra_ocr", "cv2"}
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
        self.assertEqual(found - allowed, set(), f"Unexpected imports in indra_worker.py: {found - allowed}")

    def test_no_negation_word_list_in_worker_or_guided_reading(self):
        for rel in ("src/idn_dharmasastra_archive/ocr/read/indra_worker.py",
                    "src/idn_dharmasastra_archive/ocr/read/guided_reading.py"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("NEGATION_WORDS", text, rel)
            self.assertNotIn('"tidak"', text.lower(), rel)
            self.assertNotIn("'tidak'", text.lower(), rel)


class PurePythonHelpersTests(unittest.TestCase):
    def test_verify_lm_file_checks_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.npz"
            p.write_bytes(b"hello-lm")
            good = hashlib.sha256(b"hello-lm").hexdigest()
            self.assertEqual(iw.verify_lm_file(p, good), good)
            with self.assertRaises(ValueError):
                iw.verify_lm_file(p, "0" * 64)
            with self.assertRaises(OSError):
                iw.verify_lm_file(Path(tmp) / "missing.npz")

    def test_bpk_protected_tokens_extracts_region_and_title(self):
        toks = gr.bpk_protected_tokens(
            "perda-kab-bantaeng_1_1984",
            "https://peraturan.bpk.go.id/Details/123/perda-kab-bantaeng-no-1-tahun-1984-tentang-retribusi",
        )
        self.assertEqual({"perda", "kab", "bantaeng", "tentang", "retribusi", "tahun"}, toks)

    def test_law_words_trust_text_layers_and_repeated_clear_lines_only(self):
        def page(*lines, conf=0.98):
            return {"tier": 2, "status": "auto_accepted", "candidates": {
                "indra_tiny": {"lines": [{"text": text, "conf": conf} for text in lines]}}}

        words = gr.law_words([
            {"tier": 1, "status": "auto_accepted", "candidates": {"poppler": {"text": "Gedung SOEMARDJO"}}},
            page("BUPATI BANTAENG DAN DAERAE", "KABUPATEN BANTAENG"),
            page("garbled kopala line", conf=0.70),
            page("garbled kopala line"),
        ])
        self.assertIn("soemardjo", words)    # a text layer vouches at once
        self.assertIn("bantaeng", words)     # two clear lines show it
        self.assertNotIn("daerae", words)    # a misread on one clear line does not protect itself
        self.assertNotIn("kopala", words)    # one clear line, the other is unclear

    def test_invalid_guided_reading_validation(self):
        good = {
            "markdown": "Daerah", "lines": [{"text": "Daerah", "conf": 0.9, "box": [0, 0, 10, 10]}],
            "blocks": [], "model_sha256": "b" * 64,
            "edits": [{"line": 0, "token": 0, "box": [0, 0, 10, 10], "old": "Dacrah", "new": "Daerah", "min_p": 0.5, "support_p": 0.2}],
        }
        self.assertIsNone(gr.invalid_guided_reading(good, "b" * 64))
        self.assertIsNotNone(gr.invalid_guided_reading(good, "c" * 64))
        bad = {**good, "edits": [{"line": 0, "token": 0, "old": "a", "new": "a"}]}
        self.assertIsNotNone(gr.invalid_guided_reading(bad))

    def test_set_view_supports_indra_tiny_lm_without_changing_default_selection(self):
        page = {
            "page": 1,
            "selected_engine": "indra_tiny",
            "candidates": {
                "indra_tiny": {"markdown": "Dacrah", "lines": [{"text": "Dacrah", "conf": 0.9, "box": [0, 0, 10, 10]}],
                               "blocks": [{"label": "Text", "text": "Dacrah"}]},
                "indra_tiny_lm": {"markdown": "Daerah", "lines": [{"text": "Daerah", "conf": 0.9, "box": [0, 0, 10, 10]}],
                                  "blocks": [{"label": "Text", "text": "Daerah"}], "model_sha256": "a" * 64, "edits": []},
            },
        }
        set_view("f_1_2000", page)
        self.assertEqual(page["markdown"], "Dacrah")
        page["selected_engine"] = "indra_tiny_lm"
        set_view("f_1_2000", page)
        self.assertEqual(page["markdown"], "Daerah")


def _line(text: str, row: int = 0) -> dict:
    return {"text": text, "conf": 0.9, "box": [0, row * 10, 90, row * 10 + 9]}


def _edit(line: int, token: int, old: str, new: str) -> dict:
    return {"line": line, "token": token, "box": None, "old": old, "new": new, "min_p": 0.5, "support_p": 0.3}


class ApplyEditsTests(unittest.TestCase):
    def apply(self, texts, markdown, blocks, edits, protected=frozenset()):
        reading = {"markdown": markdown, "lines": [_line(t, n) for n, t in enumerate(texts)],
                   "blocks": [{"label": "Text", "text": b} for b in blocks]}
        before = json.dumps(reading)
        out = gr.apply_edits(reading, edits, "a" * 64, protected)
        self.assertEqual(json.dumps(reading), before)   # the greedy reading is not changed
        return out

    def assertAgree(self, out, lines, markdown, blocks):
        self.assertEqual([line["text"] for line in out["lines"]], lines)
        self.assertEqual(out["markdown"], markdown)
        self.assertEqual([block["text"] for block in out["blocks"]], blocks)

    def test_an_edit_lands_at_its_own_line_when_a_short_line_also_sits_inside_an_earlier_one(self):
        out = self.apply(["Dan Kopala Daerah", "Kopala"], "Dan Kopala Daerah Kopala", ["Dan Kopala Daerah\nKopala"],
                         [_edit(1, 0, "Kopala", "Kepala")])
        self.assertAgree(out, ["Dan Kopala Daerah", "Kepala"], "Dan Kopala Daerah Kepala", ["Dan Kopala Daerah\nKepala"])
        self.assertEqual(len(out["edits"]), 1)

    def test_an_edit_lands_at_its_own_line_when_the_same_line_is_printed_twice(self):
        out = self.apply(["Kopala", "Daerah", "Kopala"], "Kopala\n\nDaerah\n\nKopala", ["Kopala", "Daerah", "Kopala"],
                         [_edit(2, 0, "Kopala", "Kepala")])
        self.assertAgree(out, ["Kopala", "Daerah", "Kepala"], "Kopala\n\nDaerah\n\nKepala", ["Kopala", "Daerah", "Kepala"])

    def test_two_edits_on_one_line_keep_the_spacing(self):
        out = self.apply(["Ke  Kopala  Daerae"], "Ke  Kopala  Daerae", ["Ke  Kopala  Daerae"],
                         [_edit(0, 1, "Kopala", "Kepala"), _edit(0, 2, "Daerae", "Daerah")])
        self.assertAgree(out, ["Ke  Kepala  Daerah"], "Ke  Kepala  Daerah", ["Ke  Kepala  Daerah"])

    def test_pictures_and_joined_hyphen_lines_do_not_shift_the_edit(self):
        blocks = [{"label": "Text", "text": "Kepa-\nla Daerae"}, {"label": "Picture", "text": ""},
                  {"label": "Text", "text": "Kepala Daerae"}]
        reading = {"markdown": "Kepala Daerae\n\n![](picture-0)\n\nKepala Daerae",
                   "lines": [_line("Kepa-"), _line("la Daerae", 1), _line("Kepala Daerae", 2)], "blocks": blocks}
        out = gr.apply_edits(reading, [_edit(2, 1, "Daerae", "Daerah")], "a" * 64)
        self.assertEqual(out["markdown"], "Kepala Daerae\n\n![](picture-0)\n\nKepala Daerah")
        self.assertEqual([b["text"] for b in out["blocks"]], ["Kepa-\nla Daerae", "", "Kepala Daerah"])

    def test_a_hyphen_joined_line_and_an_empty_line_block_keep_their_places(self):
        blocks = [{"label": "Text", "text": ""}, {"label": "Text", "text": "Saat Palan-\nnomor Daerae"}]
        reading = {"markdown": "Saat Palannomor Daerae", "lines": [_line(""), _line("Saat Palan-", 1), _line("nomor Daerae", 2)],
                   "blocks": blocks}
        out = gr.apply_edits(reading, [_edit(1, 0, "Saat", "Saut"), _edit(2, 1, "Daerae", "Daerah")], "a" * 64)
        self.assertEqual(out["markdown"], "Saut Palannomor Daerah")
        self.assertEqual([b["text"] for b in out["blocks"]], ["", "Saut Palan-\nnomor Daerah"])

    def test_an_edit_whose_line_is_not_in_the_markdown_is_dropped_everywhere(self):
        out = self.apply(["Kopala", "Daerae"], "<table>Daerae</table>", ["Kopala", "Daerae"],
                         [_edit(0, 0, "Kopala", "Kepala"), _edit(1, 0, "Daerae", "Daerah")])
        self.assertAgree(out, ["Kopala", "Daerah"], "<table>Daerah</table>", ["Kopala", "Daerah"])
        self.assertEqual([e["new"] for e in out["edits"]], ["Daerah"])

    def test_blocks_that_do_not_lie_over_the_lines_leave_the_reading_as_it_is(self):
        out = self.apply(["Kopala", "Daerah"], "Kopala Daerah", ["Kopala Daerah"], [_edit(0, 0, "Kopala", "Kepala")])
        self.assertAgree(out, ["Kopala", "Daerah"], "Kopala Daerah", ["Kopala Daerah"])
        self.assertEqual(out["edits"], [])

    def test_protected_words_and_stale_edits_are_dropped(self):
        out = self.apply(["Bantaeng Kopala"], "Bantaeng Kopala", ["Bantaeng Kopala"],
                         [_edit(0, 0, "Bantaeng", "Bantang"), _edit(0, 1, "Kopale", "Kepala")], protected={"bantaeng"})
        self.assertAgree(out, ["Bantaeng Kopala"], "Bantaeng Kopala", ["Bantaeng Kopala"])
        self.assertEqual(out["edits"], [])


class AttachTests(unittest.TestCase):
    def test_attach_stores_a_candidate_beside_the_greedy_reading_and_protects_the_names_of_the_law(self):
        def page(number, text, conf):
            reading = {"markdown": text, "lines": [_line(text)], "blocks": [{"label": "Text", "text": text}]}
            return {"page": number, "tier": 2, "status": "auto_accepted", "candidates": {"indra_tiny": reading}}

        pages = [page(1, "BANTAENG DAERAE", 0.97), page(2, "BANTAENG", 0.97)]
        for each in pages:
            each["candidates"]["indra_tiny"]["lines"][0]["conf"] = 0.97
        edits = {1: [_edit(0, 0, "BANTAENG", "BANTANG"), _edit(0, 1, "DAERAE", "DAERAH")], 2: []}
        greedy = json.dumps(pages[0]["candidates"]["indra_tiny"])
        problems = gr.attach(pages, edits, "b" * 64, "perda-kab-lain_1_1984", None)
        self.assertEqual(problems, [])
        self.assertEqual(json.dumps(pages[0]["candidates"]["indra_tiny"]), greedy)
        candidate = pages[0]["candidates"][iw.GUIDED_ENGINE]
        self.assertEqual(candidate["markdown"], "BANTAENG DAERAH")   # two clear lines show BANTAENG, one shows DAERAE
        self.assertEqual([e["new"] for e in candidate["edits"]], ["DAERAH"])
        self.assertIsNone(gr.invalid_guided_reading(candidate, "b" * 64))
        self.assertEqual(pages[1]["candidates"][iw.GUIDED_ENGINE]["edits"], [])


class GuardRuleTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            raise unittest.SkipTest("numpy not installed in base project env")
        self.np = np
        self.model = _FakeModel({
            "daerah": 500, "adalah": 600, "tidak": 800, "bukan": 400, "tuhan": 300,
            "tuan": 15, "tahun": 900, "bupati": 400, "sebagian": 300, "jalan": 300,
            "milik": 200, "pasal": 900, "tentang": 900, "pemerintah": 800, "boleh": 200,
            "diubah": 200, "dengan": 900, "hadir": 100, "kecil": 100, "nomor": 900,
        })
        self.model._np = np

    def _run(self, greedy: str, beam: str, probs: list[float], alt: dict | None = None, prot: set[str] | None = None):
        logits = _make_logits_for_line(self.model.vocab, greedy, probs, alt)
        steps = list(range(len(greedy)))
        edits = iw.guard_line_edits(greedy, beam, probs, steps, logits, self.model, prot or set())
        words = greedy.split()
        for edit in edits:
            words[edit["token"]] = edit["new"]
        return " ".join(words), edits

    def test_fixes_visually_uncertain_supported_ocr_typo(self):
        g = "Jalan adalsh milik"
        b = "Jalan adalah milik"
        p = [0.99] * len(g)
        p[10] = 0.52  # 's' in adalsh
        out, edits = self._run(g, b, p, alt={10: ("a", 0.35)})
        self.assertEqual(out, b)
        self.assertEqual(len(edits), 1)
        self.assertEqual((edits[0]["old"], edits[0]["new"]), ("adalsh", "adalah"))

    def test_blocks_change_when_exact_changed_char_is_confident(self):
        g = "Jalan adalsh milik"
        b = "Jalan adalah milik"
        p = [0.99] * len(g)
        p[0] = 0.30   # uncertain char elsewhere on the line, NOT on 's'
        p[10] = 0.95  # 's' itself is confident!
        out, edits = self._run(g, b, p, alt={10: ("a", 0.04)})
        self.assertEqual((out, edits), (g, []))

    def test_blocks_change_when_image_lacks_visual_support_for_replacement(self):
        g = "Jalan adalsh milik"
        b = "Jalan adalah milik"
        p = [0.99] * len(g)
        p[10] = 0.50
        out, edits = self._run(g, b, p, alt={10: ("a", 0.001)})
        self.assertEqual((out, edits), (g, []))

    def test_never_touches_digits_or_digit_adjacent_tokens(self):
        for g, b in (("SK No 099895 A", "SK No 09895 A"), ("Pulau2 kecil", "Pulau kecil"), ("Tahun 197h", "Tahun 1974")):
            p = [0.40] * len(g)
            out, edits = self._run(g, b, p)
            self.assertEqual((out, edits), (g, []), g)

    def test_never_drops_line_end_hyphen_or_trailing_sign(self):
        for g, b in (("Nomor 5 Ta-", "Nomor 5 Ta"), ("Pemerintah adalsh-", "Pemerintah adalah"), ("Bupati' hadir", "Bupati hadir")):
            p = [0.40] * len(g)
            out, edits = self._run(g, b, p)
            self.assertEqual((out, edits), (g, []), g)

    def test_never_overwrites_real_words_including_negations_without_word_list(self):
        g = "tidak boleh diubah"
        b = "bukan boleh diubah"
        p = [0.45] * len(g)
        out, edits = self._run(g, b, p, alt={0: ("b", 0.3), 1: ("u", 0.3)})
        self.assertEqual((out, edits), (g, []))

    def test_protects_all_caps_proper_names_and_acronyms(self):
        # BANTAENG -> BANTANG blocked because df(bantang)==0 AND via protected_words
        g = "BUPATI BANTAENG"
        b = "BUPATI BANTANG"
        p = [0.99] * len(g)
        p[11] = 0.45  # 'E'
        out, edits = self._run(g, b, p, alt={11: ("", 0.40)})
        self.assertEqual((out, edits), (g, []))

        # Even if replacement had high df, protected_words from BPK/law blocks it
        g2 = "DENGAN BANTAENG"
        b2 = "DENGAN DAERAH"
        out2, edits2 = self._run(g2, b2, [0.45] * len(g2), prot={"bantaeng"})
        self.assertEqual((out2, edits2), (g2, []))

    def test_never_collapses_letter_spaced_headings(self):
        g = "T E N T A N G"
        b = "TENTANG"
        out, edits = self._run(g, b, [0.50] * len(g))
        self.assertEqual((out, edits), (g, []))

    def test_protects_english_and_mixed_lines_from_indonesian_lm(self):
        # Pure English line: uncertain word "tuanz" must NOT be pulled to Indonesian "tuhan"
        g_en = "Each Contracting Party tuanz accord"
        b_en = "Each Contracting Party tuhan accord"
        p_en = [0.99] * len(g_en)
        idx = g_en.index("tuanz") + 4
        p_en[idx] = 0.45
        out, edits = self._run(g_en, b_en, p_en, alt={idx: ("n", 0.35)})
        self.assertEqual((out, edits), (g_en, []))

        # Mixed Indonesian + English line: English phrase around uncertain word stays untouched
        g_mix = "Pasal tentang Mutual Party tuanz Agreement"
        b_mix = "Pasal tentang Mutual Party tuhan Agreement"
        p_mix = [0.99] * len(g_mix)
        idx2 = g_mix.index("tuanz") + 4
        p_mix[idx2] = 0.45
        out2, edits2 = self._run(g_mix, b_mix, p_mix, alt={idx2: ("n", 0.35)})
        self.assertEqual((out2, edits2), (g_mix, []))

    def test_non_latin_script_lines_are_left_untouched(self):
        for text in (
            "الاتفاقية الدولية بين الحكومتين",
            "Соглашение между Правительством",
            "中华人民共和国政府和印度尼西亚",
            "条約第一条の規定により",
            "Pasal 1 Agreement 条約第一条",
        ):
            self.assertTrue(iw.line_has_non_latin(text, [0.95] * len(text)), text)
        # Single low-confidence non-Latin smudge on Latin line does not trigger, high-conf does
        self.assertFalse(iw.line_has_non_latin("Pasal 1 α daerah", [0.95] * 8 + [0.40] + [0.95] * 7))
        self.assertTrue(iw.line_has_non_latin("Pasal 1 α daerah", [0.95] * 8 + [0.90] + [0.95] * 7))
        # Accented Latin letters (like Á in PBRATURÁN) are LATIN, not non-Latin
        self.assertFalse(iw.line_has_non_latin("PBRATURÁN PEMERINTAH", [0.95] * 20))


class BuildModelScriptTests(unittest.TestCase):
    def test_build_model_rejects_bad_ocr_layer_and_writes_no_pickle_digit_neutral_npz(self):
        try:
            import numpy as np
        except ImportError:
            raise unittest.SkipTest("numpy not installed in base project env")
        import importlib.util

        spec = importlib.util.spec_from_file_location("build_ocr_lm", str(ROOT / "scripts/build_ocr_lm.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        vocab = _FakeVocab()

        clean_text = (
            "PERATURAN PEMERINTAH REPUBLIK INDONESIA NOMOR 5 TAHUN 2020\n"
            "Menimbang bahwa peraturan daerah ini perlu ditetapkan dengan rahmat Tuhan Yang Maha Esa\n"
            "Pasal 1 Dalam Peraturan Pemerintah ini yang dimaksud dengan pemerintah daerah adalah\n"
            "kepala daerah sebagai unsur penyelenggara pemerintahan daerah yang memimpin pelaksanaan\n"
            "urusan pemerintahan yang menjadi kewenangan daerah otonom tidak boleh bertentangan.\n"
        )
        bad_ocr_layer = "P e m e r i n t a h a n \ufffd d a e r a h x y z q w e r t y"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reg_dir = tmp_path / "regulations"
            reg_dir.mkdir()
            rec = {
                "bpk_id": 999001,
                "files": [{
                    "id": "pp_5_2020",
                    "format": "pdf",
                    "status": "processed",
                    "pages": [
                        {"page": 1, "tier": 1, "selected_engine": "poppler", "status": "auto_accepted",
                         "raster_axis_coverage": 0.0, "markdown": clean_text, "candidates": {"poppler": {"text": clean_text}}},
                        {"page": 2, "tier": 1, "selected_engine": "poppler", "status": "auto_accepted",
                         "raster_axis_coverage": 0.80, "markdown": clean_text, "candidates": {"poppler": {"text": clean_text}}},
                        {"page": 3, "tier": 1, "selected_engine": "poppler", "status": "auto_accepted",
                         "raster_axis_coverage": 0.0, "markdown": bad_ocr_layer, "candidates": {"poppler": {"text": bad_ocr_layer}}},
                    ],
                }],
            }
            (reg_dir / "999001.json").write_text(json.dumps(rec), encoding="utf-8")
            lines, word_df, trained_bpk, stats = mod.harvest_corpus([tmp_path], set(), set(), max_raster=0.15)
            self.assertEqual(trained_bpk, [999001])
            self.assertEqual(stats["total_pages"], 1)
            self.assertEqual(stats["rejected_pages_by_reason"].get("raster_too_high"), 1)
            self.assertEqual(stats["rejected_pages_by_reason"].get("replacement_char"), 1)

            out_npz = tmp_path / "model.npz"
            sidecar = mod.build_model(lines, word_df, trained_bpk, stats, vocab, out_npz, order=3, min_counts=(1, 1, 1))
            self.assertEqual(sidecar["model_sha256"], iw.verify_lm_file(out_npz))
            with np.load(out_npz, allow_pickle=False) as z:
                self.assertEqual(int(z["digit_neutral"]), 1)
                self.assertIn("word_hashes", z)
                self.assertIn("word_df", z)
            # Check digit neutrality if indra_ocr is available
            try:
                from indra_ocr.lm import NgramLM
            except ImportError:
                return
            dn = iw._DigitNeutralLM(NgramLM(out_npz), vocab)
            digs = [vocab.chars.index(d) + 1 for d in "0123456789"]
            lps = [dn.logp((vocab.chars.index("a") + 1, vocab.chars.index(" ") + 1), d) for d in digs]
            self.assertLess(max(lps) - min(lps), 1e-12)


if __name__ == "__main__":
    unittest.main()
