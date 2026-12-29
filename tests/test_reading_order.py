import copy
import unittest

from idn_dharmasastra_archive.ocr.structure.view import set_view
from idn_dharmasastra_archive.ocr.structure.reading_order import restore_order


def reading(rows, label="List-Group", tables=()):
    """A stored Indra reading from (text, x0, y0, x1, y1) rows in Indra's order."""
    lines = [{"text": text, "box": [x0, y0, x1, y1], "conf": 0.9} for text, x0, y0, x1, y1 in rows]
    texts = [line["text"] for line in lines]
    box = [min(r[1] for r in rows), min(r[2] for r in rows), max(r[3] for r in rows), max(r[4] for r in rows)]
    blocks = [{"label": label, "bbox": box, "text": "\n".join(texts)}, *tables]
    return {"markdown": " ".join(text for text in texts if text), "lines": lines, "blocks": blocks}


# Page 36 of PP 54/2017: "mengenai" is printed on the "perundang-undangan yang mengatur" row.
PP_54 = [
    ("(2) Pengurusan oleh Direksi perusahaan perseroan Daerah", 705.9, 2784.0, 2247.0, 2833.3),
    ("dilaksanakan sesuai", 827.4, 2867.0, 1388.2, 2915.2),
    ("dengan ketentuan peraturan", 1448.1, 2867.0, 2246.8, 2915.2),
    ("perundang-undangan", 820.9, 2950.3, 1357.3, 2999.7),
    ("", 1388.4, 2951.5, 1426.4, 3001.6),
    ("yang mengatur", 1450.1, 2950.4, 1917.2, 2998.1),
    ("perseroan terbatas.", 821.2, 3034.8, 1295.7, 3082.4),
    ("mengenai", 2028.4, 2950.4, 2246.8, 2998.1),
]

# Page 24 of Perppu 2/2022: "Ruang ditetapkan oleh" is on the row of "rencana detail Tata".
PERPPU_2 = [
    ("(4) Dalam hal bupati/wali kota tidak menetapkan", 880, 2576, 2255, 2624),
    ("rencana detail Tata Ruang setelah jangka waktu", 994, 2635, 2255, 2683),
    ("sebagaimana yang dimaksud pada ayat (3),", 1002, 2693, 2255, 2742),
    ("rencana detail Tata", 1002, 2752, 1570, 2801),
    ("Pemerintah Pusat.", 1003, 2811, 1459, 2851),
    ("Ruang ditetapkan oleh", 1630, 2752, 2255, 2801),
    ("(5) Ketentuan", 880, 2896, 1260, 2943),
    ("lebih lanjut mengenai muatan,", 1325, 2896, 2255, 2943),
]

# Page 11 of PP 96/2021: two printed rows are each cut in pieces and the pieces are interleaved.
PP_96 = [
    ("(4) Persyaratan administratif sebagaimana dimaksud pada", 703, 3006, 2260, 3056),
    ("ayat (3) dilaksanakan", 824, 3065, 1427, 3114),
    ("sesuai", 819, 3123, 975, 3162),
    ("dengan", 1168, 3122, 1359, 3171),
    ("perundang-undangan.", 810, 3181, 1374, 3230),
    ("terintegrasi secara elektronik", 1471, 3065, 2260, 3114),
    ("ketentuan", 1559, 3124, 1808, 3166),
    ("peraturan", 2009, 3130, 2259, 3176),
    ("(5) Persyaratan teknis sebagaimana dimaksud pada ayat (2)", 695, 3265, 2260, 3316),
]


def two_columns(heading=True):
    rows = [("TENTANG PERDA", 100, 40, 1000, 80)] if heading else []
    rows += [(f"kiri {n}", 100, 100 + 60 * n, 500, 140 + 60 * n) for n in range(5)]
    rows += [(f"kanan {n}", 600, 100 + 60 * n, 1000, 140 + 60 * n) for n in range(5)]
    rows.append(("Pasal penutup", 100, 440, 1000, 480))
    return rows


class RestoreOrderTests(unittest.TestCase):
    def test_pp_54_moves_the_late_fragment_back_into_its_row(self):
        fixed = restore_order(reading(PP_54))
        self.assertEqual(fixed["markdown"], "(2) Pengurusan oleh Direksi perusahaan perseroan Daerah dilaksanakan sesuai "
                         "dengan ketentuan peraturan perundang-undangan yang mengatur mengenai perseroan terbatas.")
        self.assertTrue(fixed["blocks"][0]["text"].endswith("yang mengatur\nmengenai\nperseroan terbatas."))
        self.assertEqual([line["text"] for line in fixed["lines"]][-3:], ["yang mengatur", "mengenai", "perseroan terbatas."])

    def test_perppu_2_moves_the_second_half_of_the_row(self):
        fixed = restore_order(reading(PERPPU_2))
        self.assertIn("rencana detail Tata Ruang ditetapkan oleh Pemerintah Pusat. (5)", fixed["markdown"])

    def test_pp_96_untangles_two_interleaved_rows(self):
        fixed = restore_order(reading(PP_96))
        self.assertIn("(3) dilaksanakan terintegrasi secara elektronik sesuai dengan ketentuan peraturan "
                      "perundang-undangan. (5)", fixed["markdown"])

    def test_only_whitespace_changes(self):
        for rows in (PP_54, PERPPU_2, PP_96):
            before = reading(rows)
            fixed = restore_order(before)
            self.assertNotEqual(fixed["markdown"], before["markdown"])
            self.assertEqual(sorted("".join(fixed["markdown"].split())), sorted("".join(before["markdown"].split())))
            self.assertEqual(sorted("".join(fixed["blocks"][0]["text"].split())),
                             sorted("".join(before["blocks"][0]["text"].split())))

    def test_the_input_reading_is_left_alone(self):
        before = reading(PP_54)
        snapshot = copy.deepcopy(before)
        restore_order(before)
        self.assertEqual(before, snapshot)

    def test_columns_keep_their_order_under_a_full_width_heading(self):
        for heading in (True, False):
            page = reading(two_columns(heading))
            self.assertIs(restore_order(page), page)

    def test_table_lines_keep_their_order(self):
        rows = [("kiri", 100, 100, 500, 140), ("baris dua kiri", 100, 160, 500, 200), ("kanan", 600, 100, 1000, 140)]
        table = {"label": "Table", "bbox": [90, 90, 1010, 210], "text": "<table></table>"}
        page = reading(rows, tables=[table])
        page["blocks"][0]["label"] = "Table"
        self.assertIs(restore_order(page), page)

    def test_a_fragment_that_is_not_found_once_leaves_the_page_alone(self):
        page = reading(PP_54)
        page["markdown"] = page["markdown"].replace("perseroan terbatas.", "perseroan ## terbatas.")
        self.assertIs(restore_order(page), page)
        page = reading(PP_54)
        page["markdown"] += " " + page["markdown"]
        self.assertIs(restore_order(page), page)

    def test_set_view_repairs_the_view_and_keeps_the_candidate(self):
        candidate = reading(PP_54)
        snapshot = copy.deepcopy(candidate)
        page = {"page": 1, "selected_engine": "indra_tiny", "candidates": {"indra_tiny": candidate}}
        set_view("pp_54_2017", page)
        self.assertIn("yang mengatur mengenai perseroan terbatas.", page["markdown"])
        self.assertEqual(candidate, snapshot)


if __name__ == "__main__":
    unittest.main()
