import unittest

from idn_dharmasastra_archive.ocr.structure.heading_model import (
    HeadingModel, has_number_slot, mark_possible_missed_headings, numeral, printed_number)


def page(index, *blocks, status="needs_review"):
    return {
        "page": index,
        "status": status,
        "blocks": [
            {"id": f"p{index}b{number}", "label": label, "text": text}
            for number, (label, text) in enumerate(blocks, 1)
        ],
    }


class HeadingModelTests(unittest.TestCase):
    def test_the_packaged_model_is_round_three(self):
        from idn_dharmasastra_archive.ocr.structure.heading_model import packaged
        model = packaged()
        self.assertEqual(model.sha256, "6a3ab325748a95a1c4bd98889e49175a2fd286a587a1ff1c8d9d4f5b488e57e1")
        self.assertEqual(set(model.thresholds.values()), {0.93150701})
        self.assertTrue(model.requires_number_slot)

    @staticmethod
    def proposals(pages, model, amends=None):
        for current in pages:
            current.setdefault("selected_engine", "indra_tiny")
            for block in current["blocks"]:
                block["bbox"] = [25, 30, 55, 40]
        mark_possible_missed_headings(pages, model, amends)
        return [[hit["text"] for hit in current["possible_missed_headings"]] for current in pages]

    def test_learned_heading_does_not_promote_amendment_quotation(self):
        class FixtureModel(HeadingModel):
            thresholds = {"pasal": 0.9}

            def __init__(self):
                pass

            def score(self, row):
                return "pasal", 0.99

        def source():
            return page(1, ("Section-Header", "PERUBAHAN KETIGA ATAS UNDANG-UNDANG"),
                        ("Section-Header", "Pasal I"), ("Text", "Pasa1 9"))

        self.assertEqual([[]], self.proposals([source()], FixtureModel()))
        # BPK's own list of the regulations it changes settles it either way, whatever the title says
        self.assertEqual([[]], self.proposals([source()], FixtureModel(), amends=True))
        self.assertEqual([["PERUBAHAN KETIGA ATAS UNDANG-UNDANG", "Pasa1 9"]],
                         self.proposals([source()], FixtureModel(), amends=False))
        plain = lambda: page(1, ("Section-Header", "Pasal 1"), ("Text", "Pasa1 9"))
        self.assertEqual([["Pasa1 9"]], self.proposals([plain()], FixtureModel()))
        self.assertEqual([[]], self.proposals([plain()], FixtureModel(), amends=True))

    def test_catchword_at_page_foot_is_not_a_learned_heading(self):
        class FixtureModel(HeadingModel):
            thresholds = {"pasal": 0.9, "bab": 0.9}

            def __init__(self):
                pass

            def score(self, row):
                return ("none", 1.0) if row.text.startswith(("isi", "ss")) else ("bab" if row.text.startswith("BA") else "pasal", 0.99)

        def build(foot, opening, letterhead=(), speck=()):
            first = page(1, ("Section-Header", "Pasal 1"), ("Text", "isi satu dua"), ("Text", foot),
                         *speck, ("Page-Footer", "1"))
            second = page(2, ("Page-Header", "Perda"), *(("Text", line) for line in letterhead),
                          ("Text", opening), ("Text", "isi dua tiga"))
            return sum(self.proposals([first, second], FixtureModel()), [])

        self.assertEqual([], build("Paacl 3 .", "Pasal 3"))   # exact opening, garbled catchword
        self.assertEqual(["Pasai 3"], build("Paacl 3 .", "Pasai 3"))   # both garbled: the opening stays, the catchword goes
        self.assertEqual(["Pasai Z"], build("Paacl 3 .", "Pasai Z"))   # the opening's number cannot be read
        self.assertEqual(["Paacl 3 ."], build("Paacl 3 .", "Pasal 4"))   # another number
        self.assertEqual(["Paacl 3 ."], build("Paacl 3 .", "isi baru"))   # no heading on the next page
        self.assertEqual([], build("Paacl 3 .", "Pasal 3", letterhead=("isi kop", "isi kop dua")))
        self.assertEqual(["Paacl 3 ."], build("Paacl 3 .", "Pasal 3", letterhead=("isi kop",) * 3))
        self.assertEqual([], build("Paacl 3 .", "Pasal 3", speck=(("Text", "ss( 3 )."),)))
        self.assertEqual([], build("BAB 3", "Pasal 3"))   # a line the exact parser reads is never a proposal

    def test_number_field_survives_heading_spacing_errors(self):
        self.assertEqual(printed_number("BA B XI", "bab"), "XI")
        self.assertEqual(printed_number("Paragraf5", "paragraf"), "5")

    def test_a_number_is_read_as_digits_ordinal_word_or_roman_numeral(self):
        self.assertEqual([12, 2, 3, 1, 14, 9, None], [numeral(text) for text in ("12", "Kedua", "ke tiga", "kesatu", "XIV", "ix", "bukan")])

    def test_number_gate_tolerates_ocr_errors_and_rejects_bare_words(self):
        for text, kind in (("Pasal .", "pasal"), ("Pasal ini", "pasal"), ("BAB ...", "bab"), ("Bagian", "bagian")):
            with self.subTest(text=text):
                self.assertFalse(has_number_slot(text, kind))
        for text, kind in (("Paeal 45", "pasal"), ("Pasal é", "pasal"), ("BAN YI", "bab"),
                           ("Dngien Koonen", "bagian"), ("Pargraf8", "paragraf")):
            with self.subTest(text=text):
                self.assertTrue(has_number_slot(text, kind))

    def test_learned_heading_keeps_ocr_number_apart_from_sequence(self):
        class FixtureModel(HeadingModel):
            thresholds = {"bab": 0.9}

            def __init__(self):
                pass

            def score(self, row):
                return ("bab", 0.99) if row.text == "BMB VIIl" else ("none", 1.0)

        source = page(1, ("Section-Header", "BAB VI"), ("Text", "BMB VIIl"), ("Section-Header", "BAB VIII"))
        native = page(2, ("Text", "BMB VIIl"))
        native["selected_engine"] = "poppler"
        self.assertEqual([["BMB VIIl"], []], self.proposals([source, native], FixtureModel()))
        self.assertEqual({"kind": "bab", "score": 0.99, "block_id": "p1b2", "line": 1, "text": "BMB VIIl",
                          "number_implied_by_sequence": 7}, source["possible_missed_headings"][0])


if __name__ == "__main__":
    unittest.main()
