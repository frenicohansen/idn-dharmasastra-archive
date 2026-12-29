import unittest

from idn_dharmasastra_archive.ocr.read.office_odf import COMBINED_RATE
from idn_dharmasastra_archive.ocr.structure.tables import attach_tables, has_amount_unit_columns, parse_table


def block(identifier, label, bbox, text):
    return {"id": identifier, "label": label, "bbox": bbox, "text": text}


def page(number, blocks, markdown):
    return {"page": number, "status": "needs_review", "blocks": blocks, "markdown": markdown}


class TableStructureTests(unittest.TestCase):
    def test_continuation_can_have_fewer_visible_columns(self):
        first = block("first", "Table", [100, 550, 500, 700], "Type Price Unit a 1.000 m² b 2.000 m²")
        second = block("second", "Table", [250, 50, 503, 270], "c 3.000 m² d 4.000 m²")
        distinct = block("summary", "Table", [150, 500, 500, 650], "Index Use 0.7")
        pages = [
            page(13, [first], """
<table>
<tr><th>Type</th><th></th><th>Price</th><th>Unit</th></tr>
<tr><td rowspan="2">a</td><td></td><td>1.000</td><td>m²</td></tr>
<tr><td>b</td><td>2.000</td><td>m²</td></tr>
</table>
"""),
            page(14, [second, distinct], """
<table>
<tr><td>c</td><td>3.000</td><td>m²</td></tr>
<tr><td>d</td><td>4.000</td><td>m²</td></tr>
</table>

<table>
<tr><th colspan="2">Index</th></tr>
<tr><td>Use</td><td>0.7</td></tr>
</table>
"""),
        ]

        links = attach_tables(pages)

        self.assertEqual([(link["from"], link["to"], link["status"]) for link in links],
                         [("first", "second", "needs_review")])
        self.assertEqual(first["table"]["rows"][1][0]["rowspan"], 2)
        self.assertEqual(first["table"]["rows"][2][0]["column"], 1)
        self.assertEqual(second["table"]["rows"][0][1]["text"], "3.000")
        self.assertEqual(distinct["table"]["rows"][0][0]["colspan"], 2)

    def test_does_not_guess_which_source_block_owns_identical_tables(self):
        a = block("a", "Table", [10, 10, 50, 50], "Type 1")
        b = block("b", "Table", [10, 100, 50, 150], "Type 1")
        table = "<table><tr><th>Type</th><td>1</td></tr></table>"

        attach_tables([page(1, [a, b], f"{table}\n{table}")])

        for candidate in (a, b):
            self.assertNotIn("table", candidate)
            self.assertEqual(candidate["table_warning"], "rendered_table_alignment_unconfirmed")

    def test_missing_html_is_visible(self):
        candidate = block("a", "Table", [10, 10, 50, 50], "recognized lines")

        attach_tables([page(1, [candidate], "No rendered table.")])

        self.assertNotIn("table", candidate)
        self.assertEqual(candidate["table_warning"], "rendered_table_count_mismatch")

    def test_numbered_column_guide_links_without_asserting_a_split_cell(self):
        first = block("first", "Table", [10, 50, 90, 100], "Category Old New Unit")
        second = block("second", "Table", [10, 10, 90, 50], "1 2 3 4 Hall 250.000 350.000 /hari")
        link, = attach_tables([
            page(3, [first], "<table><tr><th>Category</th><th>Old</th><th>New</th><th>Unit</th></tr></table>"),
            page(4, [second], """
<table>
<tr><td>1</td><td colspan="2">2 3</td><td>4</td><td></td></tr>
<tr><td>Hall</td><td>250.000</td><td>350.000 /hari</td><td></td><td></td></tr>
</table>
"""),
        ])
        self.assertEqual(link["reason"], "adjacent_boundary_tables_with_numbered_column_guide")
        cell = second["table"]["rows"][1][2]
        self.assertEqual(cell["text"], "350.000 /hari")
        self.assertEqual(cell["review"]["amount"], "350.000")
        self.assertEqual(cell["review"]["unit"], "/hari")
        self.assertEqual(cell["review"]["status"], "needs_review")

    def test_a_rate_is_an_amount_then_a_slash_and_letters_whatever_the_unit(self):
        for text, amount, unit in (("350.000 /hari", "350.000", "/hari"), ("Rp. 1.250.000,50 /orang", "Rp. 1.250.000,50", "/orang"),
                                   ("20.000 /m²", "20.000", "/m²"), ("IDR 20.000 /m²", "IDR 20.000", "/m²"),
                                   ("Rp20.000 /m²", "Rp20.000", "/m²")):
            with self.subTest(text=text):
                self.assertEqual(COMBINED_RATE.fullmatch(text).groups(), (amount, unit))
        for text in ("350.000", "350 /hari", "350.000 /2", "350.000 per hari", "350.000 /"):
            with self.subTest(text=text):
                self.assertIsNone(COMBINED_RATE.fullmatch(text))

    def test_a_table_that_is_never_closed_is_not_a_table(self):
        self.assertTrue(parse_table("<table><tr><td>a</td></tr></table>"))
        with self.assertRaises(ValueError):
            parse_table("<table><tr><td>a</td></tr>")

    def test_a_unit_column_is_told_by_short_repeated_texts_beside_amounts(self):
        def table(*rows):
            html = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
            return parse_table(f"<table>{html}</table>")

        self.assertTrue(has_amount_unit_columns(table(("a", "1.000", "lembar"), ("b", "2.000", "Lembar"))))
        self.assertTrue(has_amount_unit_columns(table(("a", "1", "%"), ("b", "2", "kg"), ("c", "3", "%"))))
        # an amount is a number after any short run of letters or none: the sign is no word the code knows
        self.assertTrue(has_amount_unit_columns(table(("a", "Rp. 5.000", "m²"), ("b", "IDR 6.000", "m²"))))
        self.assertFalse(has_amount_unit_columns(table(("a", "1.000", "lembar"), ("b", "2.000", "paket"))))
        self.assertFalse(has_amount_unit_columns(table(("a", "1.000", "ya"), ("b", "2.000", "ya"), ("c", "3.000", "tidak"),
                                                       ("d", "4.000", "-"), ("e", "5.000", "-"))))
        self.assertFalse(has_amount_unit_columns(table(("a", "1.000", "2.000"), ("b", "3.000", "4,5%"), ("c", "5", "-"))))
        self.assertFalse(has_amount_unit_columns(table(("a", "1.000", "keterangan yang panjang"),
                                                       ("b", "2.000", "keterangan yang panjang"))))

    def test_partial_failed_page_does_not_contribute_a_table_or_link(self):
        first = block("first", "Table", [10, 50, 90, 100], "a 1.000 m² b 2.000 m²")
        failed = block("failed", "Table", [10, 10, 90, 50], "a 1.000 m² b 2.000 m²")
        table = (
            "<table><tr><td>a</td><td>1.000</td><td>m²</td></tr>"
            "<tr><td>b</td><td>2.000</td><td>m²</td></tr></table>"
        )
        failed_page = page(2, [failed], table)
        failed_page["status"] = "failed"

        links = attach_tables([page(1, [first], table), failed_page])

        self.assertIn("table", first)
        self.assertNotIn("table", failed)
        self.assertEqual(links, [])
