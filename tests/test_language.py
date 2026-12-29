import unittest

from idn_dharmasastra_archive.ocr.judge import language
from test_dataset import build, digital

INDONESIAN = (
    "Setiap pihak wajib memberikan pemberitahuan kepada pihak lainnya "
    "sebelum melakukan perubahan terhadap perjanjian ini."
)
ENGLISH = (
    "Each party shall notify the other party before making any "
    "amendment to this agreement between the two governments."
)


class LanguageTests(unittest.TestCase):
    def test_passages_with_clear_prose_and_with_only_a_number(self):
        classify = language.packaged().passage
        self.assertEqual("id", classify(INDONESIAN))
        self.assertEqual("en", classify(ENGLISH))
        self.assertEqual("undetermined", classify("3.714 | 75% | 7/2026"))
        self.assertEqual("undetermined", classify("Siti Aminah"))

    def test_page_with_parallel_columns_does_not_pass_language_to_blocks(self):
        left = ("Kedua pihak sepakat untuk meningkatkan", "kerja sama antara kedua negara melalui",
                "pertukaran informasi mengenai kebijakan", "yang berkaitan dengan pelaksanaan",
                "ketentuan yang tercantum dalam perjanjian ini.")
        right = ("The parties agree to strengthen", "cooperation between the two countries",
                 "through the exchange of information on", "policies relating to the implementation",
                 "of the provisions contained in this agreement.")
        body = "\n".join(f"{a:48}    {b}" for a, b in zip(left, right))
        columns_block = f"```\n{body}\n```"
        heading = "CHAPTER II – DEFINITIONS"
        page_text = f"{INDONESIAN}\n\n{columns_block}\n\n{heading}"
        identify = language.packaged()
        page_language = identify.page(page_text)
        self.assertEqual("undetermined", page_language)
        self.assertEqual("undetermined", identify.passage(columns_block))
        page = {"file": "treaty", "page": 1, "start": 0, "end": len(page_text), "language": page_language}
        blocks = [
            {"file": "treaty", "page": 1, "start": 0, "end": len(INDONESIAN)},
            {"file": "treaty", "page": 1, "start": page_text.index("```"),
             "end": page_text.index("```") + len(columns_block)},
            {"file": "treaty", "page": 1, "start": page_text.index(heading), "end": len(page_text)},
        ]
        language.label_blocks(page_text, [page], blocks)
        self.assertEqual([("id", "text"), ("undetermined", None), ("undetermined", None)],
                         [(b["language"], b["language_from"]) for b in blocks])

    def test_builder_labels_existing_blocks_and_page_evidence(self):
        clause = "(1) " + INDONESIAN
        body = ENGLISH + "\n\n" + clause
        regulation, evidence = build(digital(1, body))
        self.assertEqual(body, regulation["text"])
        self.assertEqual(body, evidence[0]["readings"]["text_layer"])
        self.assertEqual(regulation["pages"][0]["language"], evidence[0]["language"])
        self.assertEqual([(ENGLISH, "en"), (clause, "id")], [
            (body[block["start"]:block["end"]], block["language"]) for block in regulation["blocks"]
        ])
        self.assertEqual(["text", "text"], [block["language_from"] for block in regulation["blocks"]])

    def test_short_passages_use_the_page_with_provenance(self):
        identify = language.packaged()
        self.assertEqual(("en", "page"), identify.contextual_passage("CHAPTER II – DEFINITIONS", "en"))
        self.assertEqual(("id", "page"), identify.contextual_passage("RINCIAN HIBAH KEPADA DAERAH", "id"))
        self.assertEqual(("en", "text"), identify.contextual_passage(ENGLISH, "id"))
        self.assertEqual(("undetermined", None), identify.contextual_passage("3.714 | 75% | 7/2026", "en"))
        self.assertEqual(("undetermined", None), identify.contextual_passage("Cukup jelas", "undetermined"))

    def test_cross_page_passage_has_no_page_provenance(self):
        passage = "CHAPTER II – DEFINITIONS"
        block = {"file": "treaty", "page": 1, "start": 0, "end": len(passage)}
        page = {"file": "treaty", "page": 1, "start": 0, "end": 7, "language": "en"}
        language.label_blocks(passage, [page], [block])
        self.assertEqual(("undetermined", None), (block["language"], block["language_from"]))

    def test_generated_unread_notice_is_not_indonesian_evidence(self):
        regulation, evidence = build(digital(1, ""))
        self.assertIn("tidak terbaca", regulation["text"])
        self.assertEqual([], regulation["blocks"])
        self.assertEqual("undetermined", evidence[0]["language"])


if __name__ == "__main__":
    unittest.main()
