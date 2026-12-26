import unittest

from idn_dharmasastra_archive.semantic_tables import attach_tables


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
