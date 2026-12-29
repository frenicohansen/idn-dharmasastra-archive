import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

from idn_dharmasastra_archive.ocr.publish import search
from idn_dharmasastra_archive.ocr.publish.export import search_text


def chunk(file_id, kind="clause", text="", *, bpk_id=1, jenis=None, tahun=2020, status="no_problem_found",
          number=1, page=1, **extra):
    jenis = jenis or file_id.split("_")[0]
    return {"kind": kind, "id": f"{file_id}:{number}", "bpk_id": bpk_id, "regulation_id": file_id, "jenis": jenis,
            "nomor": "1", "tahun": tahun, "part_role": "body", "breadcrumb": [jenis.upper(), "Pasal 1"],
            "text": text, "search_text": search_text(text, tahun), "quality_status": status,
            "reader": "indra_tiny", "language": "id",
            "sources": [{"file_id": file_id, "sha256": "a" * 64, "page": page,
                         "url": f"https://archive.org/download/item/{file_id}.pdf#page={page}"}], **extra}


RECORDS = [
    chunk("pp_40_1950", text="Orang jang berhak menerima pensiun dibayar tiap bulan.", bpk_id=1, tahun=1950),
    chunk("perda-kab-a_1_1990", text="Retribusi pelayanan tera 5.000,00 per buah.", bpk_id=2, tahun=1990,
          kind="table_row", fields=[{"label": "Tarif", "value": "5.000,00"}], page=25),
    chunk("perda-prov-b_2_2005", text="Retribusi daerah provinsi (pasal-pasal) diatur lebih lanjut.", bpk_id=3,
          tahun=2005, status="doubtful"),
    chunk("perda-istimewa-prov-diy_3_1999", text="Retribusi tanah kasultanan.", bpk_id=4, tahun=1999,
          status="doubtful"),
    chunk("perbup-kab-c_4_2000", kind="figure", text="STRUKTUR ORGANISASI KECAMATAN", bpk_id=5, tahun=2000,
          status="unread", caption="STRUKTUR ORGANISASI KECAMATAN"),
    chunk("perda-kab-d_5_2010", text="Retribusi retribusi retribusi", bpk_id=6, tahun=2010, number=2),
    chunk("perda-kab-d_5_2010", text="Retribusi disebut dalam peraturan daerah ini sebagai pungutan atas pelayanan "
                                     "yang diberikan oleh pemerintah daerah kepada orang pribadi atau badan.",
          bpk_id=6, tahun=2010, number=3),
]


class SearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.jsonl = self.write(self.dir / "records.jsonl", RECORDS)
        self.db = self.dir / "corpus.sqlite"

    def write(self, path, records):
        lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        if path.suffix == ".gz":
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(lines)
        else:
            path.write_text(lines, encoding="utf-8")
        return path

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = search.main([*map(str, argv)])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def build(self):
        code, out, err = self.run_main("build", self.jsonl, "--out", self.db)
        self.assertEqual((code, err), (0, ""))
        return json.loads(out)

    def hits(self, *argv):
        code, out, err = self.run_main("query", self.db, *argv, "--json")
        self.assertEqual((code, err), (0, ""))
        return json.loads(out)["hits"]

    def ids(self, *argv):
        return [hit["id"] for hit in self.hits(*argv)]

    def test_builds_from_plain_and_gzipped_jsonl(self):
        summary = self.build()
        self.assertEqual((summary["chunks"], summary["regulations"]), (7, 6))
        self.assertEqual(summary["by_kind"], {"clause": 5, "table_row": 1, "figure": 1})
        zipped = self.write(self.dir / "records.jsonl.gz", RECORDS)
        other = self.dir / "other.sqlite"
        self.assertEqual(self.run_main("build", zipped, "--out", other)[0], 0)
        self.assertEqual(json.loads(self.run_main("build", zipped, "--out", other)[1])["chunks"], 7)

    def test_a_failed_rebuild_leaves_the_earlier_index_and_no_temp_files(self):
        self.build()
        before = self.ids("retribusi")
        bad = self.dir / "bad.jsonl"
        bad.write_text(json.dumps(RECORDS[0]) + "\n{not json\n", encoding="utf-8")
        empty = self.dir / "empty.jsonl"
        empty.write_text("\n", encoding="utf-8")
        unknown = self.write(self.dir / "unknown.jsonl", [{**RECORDS[0], "quality_status": "bogus"}])
        missing_key = self.write(self.dir / "missing.jsonl", [{k: v for k, v in RECORDS[0].items() if k != "text"}])
        for source in (bad, empty, unknown, missing_key):
            with self.subTest(source=source.name):
                code, _, err = self.run_main("build", source, "--out", self.db)
                self.assertEqual(code, 2)
                self.assertIn(source.name, err)
        self.assertEqual(self.ids("retribusi"), before)
        self.assertEqual(sorted(path.name for path in self.dir.iterdir() if "tmp" in path.name), [])
        with self.assertRaises(ValueError):
            search.build(empty, self.dir / "never.sqlite")
        self.assertFalse((self.dir / "never.sqlite").exists())

    def test_rebuild_replaces_the_index_atomically(self):
        self.build()
        self.write(self.jsonl, RECORDS[:2])
        self.assertEqual(self.build()["chunks"], 2)
        self.assertEqual(self.ids("retribusi"), ["perda-kab-a_1_1990:1"])

    def test_old_spelling_is_found_through_search_text_and_text_stays_verbatim(self):
        self.build()
        hit = self.hits("pensiun yang")[0]
        self.assertEqual(hit["id"], "pp_40_1950:1")
        self.assertEqual(hit["text"], RECORDS[0]["text"])
        self.assertIn("jang", hit["text"])
        self.assertEqual(hit["sources"][0]["url"].rsplit("#", 1)[1], "page=1")
        self.assertEqual(self.ids("jang"), ["pp_40_1950:1"])

    def test_punctuated_queries_never_reach_fts_syntax(self):
        self.build()
        data = json.loads(self.run_main("query", self.db, "tera 5.000", "--json")[1])
        self.assertEqual(data["fts_query"], '"tera" "5.000"')
        hit = data["hits"][0]
        self.assertEqual((hit["id"], hit["kind"]), ("perda-kab-a_1_1990:1", "table_row"))
        self.assertEqual(hit["fields"], [{"label": "Tarif", "value": "5.000,00"}])
        self.assertTrue(hit["sources"][0]["url"].endswith("#page=25"))
        for query in ("pasal-pasal", "(pasal-pasal)", "retribusi AND", 'retribusi "tanah kasultanan"', '"retribusi'):
            with self.subTest(query=query):
                self.assertEqual(self.run_main("query", self.db, query)[0], 0)
        self.assertEqual(self.ids('"tanah kasultanan"'), ["perda-istimewa-prov-diy_3_1999:1"])
        self.assertEqual(self.run_main("query", self.db, "--- ()")[0], 2)

    def test_raw_fts_passes_syntax_through_and_reports_errors(self):
        self.build()
        self.assertEqual(sorted(self.ids("tanah OR pensiun", "--raw-fts")),
                         ["perda-istimewa-prov-diy_3_1999:1", "pp_40_1950:1"])
        code, _, err = self.run_main("query", self.db, '"tanah', "--raw-fts")
        self.assertEqual(code, 2)
        self.assertIn("fts5", err.lower())

    def test_filters(self):
        self.build()
        everything = "retribusi"
        self.assertEqual(sorted(self.ids(everything, "--jenis", "perda")),
                         ["perda-kab-a_1_1990:1", "perda-kab-d_5_2010:2", "perda-kab-d_5_2010:3",
                          "perda-prov-b_2_2005:1"])
        self.assertEqual(self.ids(everything, "--jenis", "perda-istimewa"), ["perda-istimewa-prov-diy_3_1999:1"])
        self.assertEqual(self.ids(everything, "--jenis", "perda-prov-b"), ["perda-prov-b_2_2005:1"])
        self.assertEqual(sorted(self.ids(everything, "--jenis", "perda-prov-b", "--jenis", "perda-kab-a")),
                         ["perda-kab-a_1_1990:1", "perda-prov-b_2_2005:1"])
        self.assertEqual(self.ids(everything, "--tahun", "2005"), ["perda-prov-b_2_2005:1"])
        self.assertEqual(sorted(self.ids(everything, "--min-year", "1999", "--max-year", "2005")),
                         ["perda-istimewa-prov-diy_3_1999:1", "perda-prov-b_2_2005:1"])
        self.assertEqual(self.ids("struktur", "--kind", "figure"), ["perbup-kab-c_4_2000:1"])
        self.assertEqual(self.ids(everything, "--kind", "figure"), [])
        self.assertEqual(self.ids(everything, "--bpk-id", "3"), ["perda-prov-b_2_2005:1"])
        self.assertEqual(sorted(self.ids(everything, "--min-quality", "no_problem_found")),
                         ["perda-kab-a_1_1990:1", "perda-kab-d_5_2010:2", "perda-kab-d_5_2010:3"])
        self.assertEqual(sorted(self.ids(everything, "--min-quality", "doubtful")),
                         ["perda-istimewa-prov-diy_3_1999:1", "perda-kab-a_1_1990:1", "perda-kab-d_5_2010:2",
                          "perda-kab-d_5_2010:3", "perda-prov-b_2_2005:1"])
        self.assertEqual(self.ids("struktur", "--min-quality", "unread"), ["perbup-kab-c_4_2000:1"])
        self.assertEqual(self.ids("struktur", "--min-quality", "doubtful"), [])
        figure = self.hits("struktur")[0]
        self.assertEqual((figure["caption"], figure["quality_status"]), ("STRUKTUR ORGANISASI KECAMATAN", "unread"))
        self.assertNotIn("fields", figure)
        self.assertEqual(len(self.hits(everything, "--limit", "2")), 2)

    def test_bm25_ranks_the_denser_shorter_chunk_first(self):
        self.build()
        ranked = self.hits("retribusi")
        self.assertEqual(ranked[0]["id"], "perda-kab-d_5_2010:2")
        self.assertEqual(ranked[-1]["id"], "perda-kab-d_5_2010:3")
        self.assertEqual([hit["score"] for hit in ranked], sorted(hit["score"] for hit in ranked))

    def test_human_output_cites_the_source_page(self):
        self.build()
        code, out, _ = self.run_main("query", self.db, "tera 5.000")
        self.assertEqual(code, 0)
        self.assertIn("1. PERDA-KAB-A > Pasal 1  [table_row, no_problem_found, indra_tiny, id]", out)
        self.assertIn("#page=25", out)

    def test_a_missing_index_is_an_error_and_is_not_created(self):
        code, _, err = self.run_main("query", self.db, "retribusi")
        self.assertEqual(code, 2)
        self.assertIn("does not exist", err)
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
