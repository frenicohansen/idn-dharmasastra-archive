import unittest

from idn_dharmasastra_archive.ocr.heading_model import HeadingModel, has_number_slot, printed_number
from idn_dharmasastra_archive.ocr.structure import attach_legal_structure, list_structure, possible_unmapped_annex


def page(index, *blocks, status="needs_review"):
    return {
        "page": index,
        "status": status,
        "blocks": [
            {"id": f"p{index}b{number}", "label": label, "text": text}
            for number, (label, text) in enumerate(blocks, 1)
        ],
    }


class LegalStructureTests(unittest.TestCase):
    def test_the_packaged_model_is_round_three(self):
        from idn_dharmasastra_archive.ocr.heading_model import packaged
        model = packaged()
        self.assertEqual(model.sha256, "6a3ab325748a95a1c4bd98889e49175a2fd286a587a1ff1c8d9d4f5b488e57e1")
        self.assertEqual(set(model.thresholds.values()), {0.93150701})
        self.assertTrue(model.requires_number_slot)

    def test_learned_heading_does_not_promote_amendment_quotation(self):
        class FixtureModel(HeadingModel):
            thresholds = {"pasal": 0.9}

            def __init__(self):
                pass

            def score(self, row):
                return "pasal", 0.99

        source = page(1, ("Section-Header", "PERUBAHAN KETIGA ATAS UNDANG-UNDANG"),
                      ("Section-Header", "Pasal I"), ("Text", "Pasa1 9"))
        source["selected_engine"] = "indra_tiny"
        for block in source["blocks"]:
            block["bbox"] = [25, 30, 55, 40]
        baseline = attach_legal_structure([source])
        self.assertEqual(attach_legal_structure([source], model=FixtureModel()), baseline)
        # BPK's own list of the regulations it changes settles it either way, whatever the title says
        self.assertEqual(attach_legal_structure([source], model=FixtureModel(), amends=True), baseline)
        self.assertEqual(len(attach_legal_structure([source], model=FixtureModel(), amends=False)), 3)
        plain = page(1, ("Section-Header", "Pasal 1"), ("Text", "Pasa1 9"))
        plain["selected_engine"] = "indra_tiny"
        for block in plain["blocks"]:
            block["bbox"] = [25, 30, 55, 40]
        self.assertEqual(len(attach_legal_structure([plain], model=FixtureModel())), 2)
        self.assertEqual(len(attach_legal_structure([plain], model=FixtureModel(), amends=True)), 1)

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
            for current in (first, second):
                current["selected_engine"] = "indra_tiny"
                for block in current["blocks"]:
                    block["bbox"] = [25, 30, 55, 40]
            return [node["label"] for node in attach_legal_structure([first, second], model=FixtureModel())]

        self.assertEqual(build("Paacl 3 .", "Pasal 3"), ["Pasal 1", "Pasal 3"])   # exact opening, garbled catchword
        self.assertEqual(build("Paacl 3 .", "Pasai 3"), ["Pasal 1", "Pasai 3"])   # both garbled: the opening stays, the catchword goes
        self.assertEqual(build("Paacl 3 .", "Pasai Z"), ["Pasal 1", "Pasai Z"])   # the opening's number cannot be read
        self.assertEqual(build("Paacl 3 .", "Pasal 4"), ["Pasal 1", "Paacl 3 .", "Pasal 4"])   # another number
        self.assertEqual(build("Paacl 3 .", "isi baru"), ["Pasal 1", "Paacl 3 ."])   # no heading on the next page
        self.assertEqual(build("Paacl 3 .", "Pasal 3", letterhead=("isi kop", "isi kop dua")), ["Pasal 1", "Pasal 3"])
        self.assertEqual(build("Paacl 3 .", "Pasal 3", letterhead=("isi kop",) * 3), ["Pasal 1", "Paacl 3 .", "Pasal 3"])
        self.assertEqual(build("Paacl 3 .", "Pasal 3", speck=(("Text", "ss( 3 )."),)), ["Pasal 1", "Pasal 3"])
        self.assertEqual(build("BAB 3", "Pasal 3"), ["Pasal 1", "BAB 3", "Pasal 3"])   # another kind

    def test_number_field_survives_heading_spacing_errors(self):
        self.assertEqual(printed_number("BA B XI", "bab"), "XI")
        self.assertEqual(printed_number("Paragraf5", "paragraf"), "5")

    def test_number_gate_tolerates_ocr_errors_and_rejects_bare_words(self):
        for text, kind in (("Pasal .", "pasal"), ("Pasal ini", "pasal"), ("BAB ...", "bab"), ("Bagian", "bagian")):
            with self.subTest(text=text):
                self.assertFalse(has_number_slot(text, kind))
        for text, kind in (("Paeal 45", "pasal"), ("Pasal é", "pasal"), ("BAN YI", "bab"),
                           ("Dngien Koonen", "bagian"), ("Pargraf8", "paragraf")):
            with self.subTest(text=text):
                self.assertTrue(has_number_slot(text, kind))

    def test_learned_sequence_score_needs_both_clean_anchors(self):
        class FixtureModel(HeadingModel):
            thresholds = {"pasal": 0.99}
            sequence = {"threshold": 0.8, "bias": 2.0, "weights": {}}

            def __init__(self):
                pass

            def score(self, row):
                return "pasal", 0.94

        source = page(1, ("Section-Header", "Pasal 5"), ("List-Group", "Pasal é."),
                      ("Section-Header", "Pasal 7"), ("Text", "Posal 8"))
        source["selected_engine"] = "indra_tiny"
        for block in source["blocks"]:
            block["bbox"] = [25, 30, 55, 40] if block["label"] != "Text" else [0, 50, 100, 60]
        first, recovered, last = attach_legal_structure([source], model=FixtureModel())
        self.assertEqual([first["label"], recovered["label"], last["label"]], ["Pasal 5", "Pasal é.", "Pasal 7"])
        self.assertEqual(recovered["number_as_read"], "é")
        self.assertEqual(recovered["review"]["number_implied_by_sequence"], 6)
        self.assertEqual(recovered["review"]["base_score"], 0.94)

    def test_learned_heading_keeps_ocr_number_apart_from_sequence(self):
        class FixtureModel(HeadingModel):
            thresholds = {"bab": 0.9}

            def __init__(self):
                pass

            def score(self, row):
                return ("bab", 0.99) if row.text == "BMB VIIl" else ("none", 1.0)

        source = page(1, ("Section-Header", "BAB VI"), ("Text", "BMB VIIl"), ("Section-Header", "BAB VIII"))
        native = page(2, ("Text", "BMB VIIl"))
        source["selected_engine"], native["selected_engine"] = "indra_tiny", "poppler"
        for current in (source, native):
            for block in current["blocks"]:
                block["bbox"] = [25, 30, 55, 40]
        before = attach_legal_structure([source, native])
        first, learned, last = attach_legal_structure([source, native], model=FixtureModel())
        self.assertEqual([first, last], before)
        self.assertEqual(learned["label"], "BMB VIIl")
        self.assertEqual(learned["number_as_read"], "VIIl")
        self.assertEqual(learned["review"], {"reason": "heading_found_by_model", "score": 0.99,
                                             "number_implied_by_sequence": 7})

    def test_multiple_headings_in_one_block_and_running_reference(self):
        pages = [page(
            1,
            ("Text", "Pasal 1 ayat (1) mengatur pemungutan."),
            ("Section-Header", "BABVII"),
            ("Section-Header", "Bagian Kesatu\nWilayah Pemungutan\nPasal 10"),
            ("Text", "Retribusi dipungut di wilayah Daerah."),
        )]
        chapter, part, article = attach_legal_structure(pages)
        self.assertEqual(chapter["type"], "chapter")
        self.assertEqual(part["parent"], chapter["id"])
        self.assertEqual(article["parent"], part["id"])
        self.assertEqual(article["label"], "Pasal 10")
        self.assertEqual(article["line"], 3)
        self.assertEqual(pages[0]["blocks"][-1]["heading_id"], article["id"])

    def test_list_retains_nested_run_and_intro_for_restart(self):
        first, second = list_structure(
            "1. Tim Perumus:\n1) Nama A\n2) Nama B\n"
            "Dan dua makalah lainnya:\n1) Nama C\n2) Nama D\n"
            "2. Semua pihak:\n1) Hal pertama"
        )
        self.assertEqual(
            [child.get("marker", child["type"]) for child in first["children"]],
            ["1)", "2)", "intro", "1)", "2)"],
        )
        self.assertEqual(second["children"][0]["text"], "Hal pertama")

    def test_possible_article_gap_is_reviewable_and_stops_at_failed_page(self):
        articles = attach_legal_structure([
            page(1, ("Section-Header", "Pasal 3"), ("Section-Header", "Pasal 5")),
            page(2, status="failed"),
            page(3, ("Section-Header", "Pasal 10")),
        ])
        self.assertEqual(articles[1]["review"]["after"], articles[0]["id"])
        self.assertNotIn("review", articles[2])
        self.assertTrue(all(article["status"] == "needs_review" for article in articles))

    def test_roman_article_can_contain_legislative_replacements(self):
        roman, first, second = attach_legal_structure([
            page(1, ("Section-Header", "Pasal I"), ("Section-Header", "Pasal 12"),
                 ("Section-Header", "Pasal 25")),
        ])
        self.assertEqual(first["parent"], roman["id"])
        self.assertEqual(second["parent"], roman["id"])
        self.assertNotIn("review", second)

    def test_punctuation_and_ordinal_chapters_keep_explanation_separate(self):
        chapters = attach_legal_structure([
            page(1, ("Section-Header", "BAB 1."), ("Section-Header", "Pasal 1.")),
            page(2, ("Section-Header", "PENJELASAN."), ("Section-Header", "BAB KETIGA"),
                 ("Section-Header", "Pasal 1.")),
        ])
        self.assertEqual(chapters[1]["parent"], chapters[0]["id"])
        self.assertEqual(chapters[3]["parent"], chapters[2]["id"])
        self.assertEqual(chapters[4]["parent"], chapters[3]["id"])

    def test_indentation_outranks_marker_style_for_lists(self):
        first, second = list_structure(
            "1. Pelaksanaan\n1) pelelangan umum\na. Jenis pelelangan\n2. Persiapan\na. Produksi",
            {0: 350, 1: 500, 2: 620, 3: 350, 4: 501}, 25,
        )
        self.assertEqual(first["children"][0]["children"][0]["marker"], "a.")
        self.assertEqual(second["marker"], "2.")
        self.assertEqual(second["children"][0]["marker"], "a.")
        ordinal = list_structure("(1) Yang dimaksud\nke-1. Daerah\nke-2. Barang")
        self.assertEqual([x["marker"] for x in ordinal[0]["children"]], ["ke-1.", "ke-2."])

    def test_centered_heading_recovers_a_prose_block_mislabeled_as_table(self):
        source = page(1, ("Table", "BAB I\nKETENTUAN UMUM\nPasal 1\nDalam peraturan ini:"))
        block = source["blocks"][0]
        block["bbox"] = [0, 0, 100, 100]
        source["lines"] = [
            {"text": "BAB I", "box": [40, 4, 60, 12]},
            {"text": "Pasal 1", "box": [38, 40, 62, 48]},
        ]
        chapter, article = attach_legal_structure([source])
        self.assertEqual(article["parent"], chapter["id"])
        self.assertEqual(block["structure_warning"], "legal_headings_inside_table_candidate")

    def test_self_referenced_annex_is_flagged_on_a_single_mapped_file(self):
        source = page(3, ("Text", "sebagaimana tercantum dalam Lampiran qanun ini\nmerupakan bagian"))
        source["source_url"] = "https://archive.org/download/item/file.pdf#page=3"
        file = {"outline": [], "pages": [source]}
        [flag] = possible_unmapped_annex([file])
        self.assertEqual(flag["source_url"], source["source_url"])
        self.assertFalse(possible_unmapped_annex([{**file, "outline": [{"type": "component", "label": "Lampiran I"}]}]))

    def test_article_at_top_of_scan_can_be_mislabeled_as_page_header(self):
        pages = [
            page(8, ("Section-Header", "Pasal 19")),
            page(9, ("Page-Header", "Pasal 20"), ("Text", "Isi pasal.")),
            page(10, ("Page-Header", "Pasal 20."), ("Text", "Lanjutan."), ("Section-Header", "Pasal 21")),
        ]
        outline = attach_legal_structure(pages)
        self.assertEqual([item["label"] for item in outline], ["Pasal 19", "Pasal 20", "Pasal 21"])
        self.assertEqual(pages[1]["blocks"][1]["heading_id"], outline[1]["id"])

    def test_a_misread_article_heading_is_flagged_and_keeps_its_text(self):
        source = page(
            6, ("Section-Header", "Pasal 3"), ("Section-Header", "Fasal 4"),
            ("Text", "Isi pasal."), ("Section-Header", "Pasal 5"),
            ("Section-Header", "Tasal 7"),
        )
        outline = attach_legal_structure([source])
        self.assertEqual([item["label"] for item in outline], ["Pasal 3", "Fasal 4", "Pasal 5"])
        review = outline[1]["review"]
        self.assertEqual((review["reason"], review["original"], review["evidence"]),
                         ("possible_misread_article_heading", "Fasal 4", ["next_article_follows"]))
        self.assertEqual(source["blocks"][1]["text"], "Fasal 4")

    def test_a_misread_heading_with_low_confidence_needs_no_article_after_it(self):
        def lines(confidence):
            return [{"text": "Pasal 3", "conf": 0.99}, {"text": "Isi pasal.", "conf": 0.98},
                    {"text": "Rasal 4", "conf": confidence}, {"text": "Isi lagi.", "conf": 0.97}]

        for confidence, expected in ((0.6, ["Pasal 3", "Rasal 4"]), (0.99, ["Pasal 3"])):
            source = page(2, ("Section-Header", "Pasal 3"), ("Text", "Isi pasal."),
                          ("Section-Header", "Rasal 4"), ("Text", "Isi lagi."))
            source["lines"] = lines(confidence)
            with self.subTest(confidence=confidence):
                self.assertEqual([item["label"] for item in attach_legal_structure([source])], expected)

    def test_a_word_and_a_number_that_is_not_the_next_article_stays_text(self):
        source = page(2, ("Section-Header", "Pasal 3"), ("Section-Header", "Bagian 4"),
                      ("Section-Header", "Pasal 5"), ("Section-Header", "Ayat 9"))
        self.assertEqual([item["label"] for item in attach_legal_structure([source])], ["Pasal 3", "Pasal 5"])


if __name__ == "__main__":
    unittest.main()
