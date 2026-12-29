"""The facts of BPK's regulation pages: reading them, keeping them, and the backfill.

tests/fixtures/bpk holds six real pages (saved from the Wayback Machine in December 2026, scripts,
styles and the abstract cut out): Perpres 72/2022, Perda Purbalingga 2/1981, PP 63/2023,
UU 28/2014, UU 17/1965 and PP 32/1957.
"""
import contextlib
import json
import os
import re
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from idn_dharmasastra_archive import archive_bpk, backfill_facts, facts, peraturan_bpk as bpk
from idn_dharmasastra_archive.bpk_session import Challenged

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bpk"
PATHS = {
    "207827": "/Details/207827/perpres-no-72-tahun-2022",
    "259094": "/Details/259094/perda-kab-purbalingga-no-2-tahun-1981",
    "274234": "/Details/274234/pp-no-63-tahun-2023",
    "38690": "/Details/38690/uu-no-28-tahun-2014",
    "50205": "/Details/50205/uu-no-17-tahun-1965",
    "76725": "/Details/76725/pp-no-32-tahun-1957",
}
NOW = "2026-12-28T10:00:00+00:00"


def page(key):
    return (FIXTURES / f"{key}.html").read_text(encoding="utf-8")


def record(key, text=None):
    text = page(key) if text is None else text
    return facts.record(PATHS[key], text, bpk.parse_detail(text), NOW)


@contextlib.contextmanager
def chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class RecordTests(unittest.TestCase):
    def test_the_fields_are_kept_as_printed(self):
        meta = record("207827")["meta"]
        self.assertEqual(meta["Judul"], "Peraturan Presiden (Perpres) Nomor 72 Tahun 2022 tentang Tunjangan "
                         "Jabatan Fungsional Asesor Sumber Daya Manusia Aparatur")
        self.assertEqual(meta["T.E.U."], "Indonesia, Pemerintah Pusat")
        self.assertEqual((meta["Tanggal Penetapan"], meta["Tanggal Pengundangan"], meta["Tanggal Berlaku"]),
                         ("27 April 2022",) * 3)
        self.assertEqual(meta["Sumber"], "LN.2022/No.112, jdih.setneg.go.id: 5 hlm.")
        self.assertEqual(meta["Status"], "Berlaku")
        self.assertEqual(meta["Bidang"], "")   # printed, and printed empty

    def test_the_three_dates_are_not_merged_or_guessed(self):
        meta = record("76725")["meta"]
        self.assertEqual((meta["Tanggal Penetapan"], meta["Tanggal Pengundangan"], meta["Tanggal Berlaku"]),
                         ("23 Agustus 1957", "26 Agustus 1957", "26 Agustus 1957"))
        self.assertEqual(record("259094")["meta"]["Tanggal Penetapan"], "14 Februari 1981")

    def test_every_label_on_the_page_is_kept(self):
        self.assertEqual(set(record("38690")["meta"]), set(bpk.parse_detail(page("38690"))["meta"]))
        self.assertEqual(record("38690")["meta"]["Alias"], "UU No. 28 Tahun 2014 • UU 28/2014 • UU Nomor 28 Tahun 2014")

    def test_the_record_names_the_page_and_when_it_was_read(self):
        rec = record("38690")
        self.assertEqual((rec["bpk_id"], rec["path"], rec["read_at"]), (38690, PATHS["38690"], NOW))

    def test_relations_keep_their_printed_headings_and_the_linked_ids(self):
        rel = record("50205")["relations"]
        self.assertEqual({h: [e["bpk_id"] for e in v] for h, v in rel.items()},
                         {"Dicabut dengan": [47432], "Mencabut": [53742], "Menetapkan": [53786]})
        self.assertEqual(rel["Dicabut dengan"], [{"bpk_id": 47432, "citation": "UU No. 5 Tahun 1973",
                                                  "tentang": "Badan Pemeriksa Keuangan"}])
        self.assertEqual(record("76725")["relations"]["Diubah dengan"][0]["bpk_id"], 76734)
        self.assertEqual(record("207827")["relations"], {"Mencabut": [{
            "bpk_id": 41015, "citation": "PERPRES No. 111 Tahun 2016",
            "tentang": "Tunjangan Jabatan Fungsional Assessor Sumber Daya Manusia Aparatur"}]})

    def test_a_relation_without_a_link_has_no_id_and_keeps_its_text(self):
        rel = record("259094")["relations"]["Mengubah"]
        self.assertEqual([e["bpk_id"] for e in rel], [None, None])
        self.assertTrue(rel[1]["citation"].endswith("Nomor 9/1972"))

    def test_relations_BPK_does_not_have_read_unknown_never_none(self):
        rec = record("274234")   # "Belum Tersedia": not available
        self.assertIsNone(rec["relations"])
        self.assertNotIn(rec["relations"], ({}, []))
        self.assertIsNone(rec["uji_materi"])
        self.assertIsNone(record("207827")["uji_materi"])   # a section that is not there is unknown too

    def test_court_rulings_are_kept(self):
        rulings = record("38690")["uji_materi"]
        self.assertEqual(len(rulings), 1)
        self.assertEqual(rulings[0]["putusan"], "84/PUU-XXI/2023")
        self.assertTrue(rulings[0]["url"].startswith("/DownloadUjiMateri/"))
        self.assertIn("bertentangan dengan Undang-Undang Dasar 1945", rulings[0]["amar"])

    def test_a_record_is_plain_json_of_about_a_kilobyte(self):
        for key in PATHS:
            line = json.dumps(record(key), ensure_ascii=False, separators=(",", ":"))
            self.assertEqual(json.loads(line), record(key))
            self.assertLess(len(line.encode()), 3000, key)

    def test_a_page_that_is_not_the_known_layout_gives_nothing(self):
        text = page("274234")
        for broken in (text.replace("STATUS <span", "STATUT <span"),                       # no STATUS section
                       text.replace('<div class="text-danger">Belum Tersedia</div>', ""),     # says neither
                       re.sub(r'<div class="col-lg-3 fw-bold">', '<div class="x">', text),    # no labels
                       text.replace('<div class="text-danger">Belum Tersedia</div>', "<ol><li>x</li></ol>", 1)):
            with self.assertRaises(facts.FactsError):
                record("274234", broken)

    def test_the_uji_materi_message_does_not_stand_in_for_the_status_one(self):
        text = page("274234")
        first = text.index('<div class="text-danger">Belum Tersedia</div>')   # the STATUS one comes first
        broken = text[:first] + text[first:].replace('<div class="text-danger">Belum Tersedia</div>', "", 1)
        with self.assertRaises(facts.FactsError):
            record("274234", broken)


class StoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "facts"

    def test_the_file_is_that_of_the_listing_scope(self):
        store = facts.Store(self.root)
        self.assertEqual(store.file("uu"), self.root / "uu.jsonl")
        self.assertEqual(store.file("perda", "kab-kudus"), self.root / "perda" / "kab-kudus.jsonl")

    def test_a_save_appends_one_line_and_a_second_one_for_the_same_regulation_nothing(self):
        store = facts.Store(self.root)
        text = page("50205")
        detail = bpk.parse_detail(text)
        self.assertTrue(store.save("uu", None, PATHS["50205"], text, detail, NOW))
        self.assertFalse(store.save("uu", None, PATHS["50205"], text, detail, "2027-01-01T00:00:00+00:00"))
        lines = (self.root / "uu.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(l)["read_at"] for l in lines], [NOW])

    def test_a_new_process_goes_on_where_the_last_one_ended(self):
        text = page("50205")
        facts.Store(self.root).save("uu", None, PATHS["50205"], text, bpk.parse_detail(text), NOW)
        again = facts.Store(self.root)
        self.assertTrue(again.has("uu", None, 50205))
        self.assertFalse(again.has("uu", None, 38690))
        self.assertFalse(again.save("uu", None, PATHS["50205"], text, bpk.parse_detail(text), NOW))

    def test_a_line_cut_short_by_a_crash_is_skipped_and_does_not_swallow_the_next(self):
        store = facts.Store(self.root)
        store.add("uu", None, {"bpk_id": 1})
        with (self.root / "uu.jsonl").open("a") as f:
            f.write('{"bpk_id":2,"me')   # no newline: the process died here
        again = facts.Store(self.root)
        self.assertEqual(set(facts.load(self.root / "uu.jsonl")), {1})
        again.add("uu", None, {"bpk_id": 3})
        self.assertEqual(set(facts.load(self.root / "uu.jsonl")), {1, 3})

    def test_the_newest_line_of_a_regulation_wins(self):
        store = facts.Store(self.root)
        store.add("uu", None, {"bpk_id": 1, "read_at": "a"})
        store.add("uu", None, {"bpk_id": 1, "read_at": "b"})
        self.assertEqual(facts.load(self.root / "uu.jsonl")[1]["read_at"], "b")

    def test_a_regional_scope_gets_its_own_file(self):
        store = facts.Store(self.root)
        store.add("perda", "kab-kudus", {"bpk_id": 1})
        store.add("perda", "kab-pati", {"bpk_id": 1})
        self.assertEqual(sorted(p.name for p in (self.root / "perda").iterdir()), ["kab-kudus.jsonl", "kab-pati.jsonl"])

    def test_the_facts_are_where_no_reader_of_the_mapping_looks(self):
        self.assertEqual(facts.FACTS.parts[:2], ("data", "facts"))
        self.assertTrue(facts.Store().file("uu").name.endswith(".jsonl"))
        self.assertNotIn(facts.FACTS, [archive_bpk.MAPPING, archive_bpk.LISTING])

    def test_git_merges_two_appends_by_keeping_both(self):
        text = (Path(__file__).resolve().parents[1] / ".gitattributes").read_text()
        self.assertRegex(text, r"(?m)^data/facts/\*\* merge=union$")


class FakeSession:
    """Serves the saved pages, and PDFs for the downloads; fails the way a test says."""

    def __init__(self, pages, fail=None):
        self.pages, self.fail, self.requests = pages, fail or {}, []

    def get(self, url, retries=5, timeout=300):
        self.requests.append(url)
        if url in self.fail:
            raise self.fail[url]
        if url.startswith("/Details/"):
            return types.SimpleNamespace(text=self.pages[url])
        return types.SimpleNamespace(content=b"%PDF-1.4\n" + url.encode())


class ProcessTests(unittest.TestCase):
    def run_process(self, text, jenis="pp", region=None, store=True, key="207827", done=None):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            session = FakeSession({PATHS[key]: text})
            facts_store = facts.Store() if store else None
            with mock.patch.object(archive_bpk, "upload_batch", lambda j, y, files: (f"peraturan-indonesia-{j}-{y}", set())), \
                 mock.patch.object(archive_bpk, "item_is_dark", lambda item: False):
                lines, tag = archive_bpk.process(session, bpk.Listing(PATHS[key], int(key)), jenis, region, done or {}, facts_store)
            mappings = {p.stem: p.read_text() for p in Path("data/mapping").rglob("*.yaml")}
            saved = {p.relative_to("data/facts").as_posix(): p.read_text() for p in Path("data/facts").rglob("*.jsonl")} \
                if Path("data/facts").exists() else {}
        return lines, tag, mappings, saved

    def test_the_facts_are_saved_while_the_regulation_is_archived(self):
        lines, tag, mappings, saved = self.run_process(page("207827"), "perpres")
        self.assertEqual(tag, "")
        self.assertEqual(list(mappings), ["perpres_72_2022"])
        self.assertNotIn("bpk_nomor", mappings["perpres_72_2022"])
        rec = json.loads(saved["perpres.jsonl"])
        self.assertEqual((rec["bpk_id"], rec["meta"]["Nomor"], rec["relations"]["Mencabut"][0]["bpk_id"]), (207827, "72", 41015))
        self.assertRegex(rec["read_at"], r"^20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$")

    def test_a_regional_regulation_is_saved_under_its_region(self):
        _, _, mappings, saved = self.run_process(page("259094"), "perda", "kab-purbalingga", key="259094")
        self.assertEqual(list(saved), ["perda/kab-purbalingga.jsonl"])
        self.assertEqual(list(mappings), ["perda-kab-purbalingga_2_1981"])

    def test_a_regulation_without_files_still_has_its_facts(self):
        text = re.sub(r'data-kategori="Peraturan"', 'data-kategori="Lain"', page("207827"))
        lines, tag, mappings, saved = self.run_process(text, "perpres")
        self.assertEqual((tag, mappings), ("no-files", {}))
        self.assertEqual(list(saved), ["perpres.jsonl"])

    def test_a_facts_failure_never_stops_the_archiving(self):
        broken = page("207827").replace("STATUS <span", "STATUT <span")
        lines, tag, mappings, saved = self.run_process(broken, "perpres")
        self.assertEqual((tag, list(mappings), saved), ("", ["perpres_72_2022"], {}))
        self.assertTrue(any(l.startswith("facts FAIL") for l in lines), lines)
        self.assertTrue(any(l.startswith("ok") for l in lines), lines)

    def test_without_a_store_nothing_is_written_and_the_archiving_is_the_same(self):
        _, tag, mappings, saved = self.run_process(page("207827"), "perpres", store=False)
        self.assertEqual((tag, list(mappings), saved), ("", ["perpres_72_2022"], {}))

    def test_a_number_with_a_slash_is_archived_under_its_id_next_to_its_exact_number(self):
        text = re.sub(r'(<div class="col-lg-3 fw-bold">Nomor</div>\s*<div class="col-lg-9">)72(</div>)',
                      r"\g<1>148/PMK.02/2021\g<2>", page("207827"))
        self.assertIn("148/PMK.02/2021", text)
        lines, tag, mappings, saved = self.run_process(text, "peraturan-menteri-keuangan")
        self.assertEqual(tag, "")
        self.assertEqual(list(mappings), ["peraturan-menteri-keuangan_148-pmk-02-2021_2022"])
        entry = mappings["peraturan-menteri-keuangan_148-pmk-02-2021_2022"]
        self.assertRegex(entry, r"(?m)^bpk_nomor: 148/PMK.02/2021$")
        self.assertRegex(entry, r"(?m)^id: peraturan-menteri-keuangan_148-pmk-02-2021_2022$")
        self.assertEqual(json.loads(saved["peraturan-menteri-keuangan.jsonl"])["meta"]["Nomor"], "148/PMK.02/2021")

    def test_a_number_that_still_has_no_id_keeps_its_facts_and_gets_the_new_tag(self):
        text = re.sub(r'(<div class="col-lg-3 fw-bold">Nomor</div>\s*<div class="col-lg-9">)72(</div>)',
                      r"\g<1>4-5\g<2>", page("207827"))
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            session = FakeSession({PATHS["207827"]: text})
            with mock.patch.object(archive_bpk, "item_is_dark", lambda item: False):
                with self.assertRaises(ValueError) as caught:
                    archive_bpk.process(session, bpk.Listing(PATHS["207827"], 207827), "pp", None, {}, facts.Store())
            self.assertEqual(archive_bpk.permanent_tag(caught.exception), "no-id")
            self.assertEqual(set(facts.load(Path("data/facts/pp.jsonl"))), {207827})
            self.assertEqual(list(Path("data/mapping").rglob("*.yaml")) if Path("data/mapping").exists() else [], [])


class BackfillTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.mapping = self.tmp / "mapping"
        self.store = facts.Store(self.tmp / "facts")

    def map_file(self, jenis, file_id, bpk_id, slug):
        year = file_id.split("_")[2]
        path = self.mapping / jenis / year / f"{file_id}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"id: {file_id}\nbpk_id: {bpk_id}\nbpk_detail_url: https://peraturan.bpk.go.id/Details/{bpk_id}/{slug}\n")

    def fill(self):
        self.map_file("pp", "pp_32_1957", 76725, "pp-no-32-tahun-1957")
        self.map_file("pp", "pp_32_1957_2", 76725, "pp-no-32-tahun-1957")       # a second file of the same regulation
        self.map_file("uu", "uu_17_1965", 50205, "uu-no-17-tahun-1965")
        self.map_file("perda", "perda-kab-purbalingga_2_1981", 259094, "perda-kab-purbalingga-no-2-tahun-1981")
        self.map_file("peraturan-menteri-keuangan", "peraturan-menteri-keuangan_148-pmk-02-2021_2021", 1, "x")

    def pages(self):
        return {PATHS[k]: page(k) for k in ("76725", "50205", "259094")}

    def todo(self):
        return [t for t in backfill_facts.targets(self.mapping) if not self.store.has(t.jenis, t.region, t.bpk_id)]

    def test_each_regulation_is_listed_once_central_types_first_regional_last(self):
        self.fill()
        self.assertEqual([(t.jenis, t.region, t.bpk_id) for t in backfill_facts.targets(self.mapping)], [
            ("pp", None, 76725), ("uu", None, 50205), ("peraturan-menteri-keuangan", None, 1),
            ("perda", "kab-purbalingga", 259094)])
        self.assertEqual(backfill_facts.targets(self.mapping, "uu").__next__().path, "/Details/50205/uu-no-17-tahun-1965")

    def test_it_reads_each_page_once_and_saves_what_it_read(self):
        self.fill()
        session = FakeSession(self.pages())
        todo = [t for t in self.todo() if t.bpk_id != 1]
        saved, why = backfill_facts.backfill(session, self.store, todo, log=lambda m: None)
        self.assertEqual((saved, why), (3, ""))
        self.assertEqual(session.requests, [t.path for t in todo])
        self.assertEqual(set(facts.load(self.store.file("pp"))), {76725})
        self.assertEqual(set(facts.load(self.store.file("perda", "kab-purbalingga"))), {259094})

    def test_it_goes_on_where_it_stopped(self):
        self.fill()
        first = FakeSession(self.pages(), {PATHS["50205"]: RuntimeError("giving up")})
        todo = [t for t in self.todo() if t.bpk_id != 1]
        saved, why = backfill_facts.backfill(first, self.store, todo, log=lambda m: None)
        self.assertEqual(saved, 1)                                  # pp 76725; stopped at uu 50205
        second = FakeSession(self.pages())
        again = [t for t in self.todo() if t.bpk_id != 1]
        self.assertEqual([t.bpk_id for t in again], [50205, 259094])
        self.assertEqual(backfill_facts.backfill(second, self.store, again, log=lambda m: None), (2, ""))
        self.assertEqual(second.requests, [PATHS["50205"], PATHS["259094"]])

    def test_it_stops_at_once_when_cloudflare_challenges_again(self):
        self.fill()
        session = FakeSession(self.pages(), {PATHS["50205"]: Challenged("Cloudflare challenged 1 times; stopping")})
        todo = [t for t in self.todo() if t.bpk_id != 1]
        saved, why = backfill_facts.backfill(session, self.store, todo, log=lambda m: None)
        self.assertEqual(saved, 1)
        self.assertIn("Cloudflare", why)
        self.assertEqual(session.requests, [PATHS["76725"], PATHS["50205"]])   # nothing after the refusal

    def test_it_stops_at_once_on_any_refusal_but_gone(self):
        def http_error(status):
            e = RuntimeError(f"HTTP {status}")
            e.response = types.SimpleNamespace(status_code=status)
            return e
        self.fill()
        todo = [t for t in self.todo() if t.bpk_id != 1]
        for status in (403, 429, 500):
            store = facts.Store(self.tmp / f"facts{status}")
            session = FakeSession(self.pages(), {PATHS["76725"]: http_error(status)})
            saved, why = backfill_facts.backfill(session, store, todo, log=lambda m: None)
            self.assertEqual((saved, len(session.requests)), (0, 1), status)
            self.assertIn("refused", why)
        for text_error in (RuntimeError("giving up on x: HTTP 503"), OSError("connection reset")):
            session = FakeSession(self.pages(), {PATHS["76725"]: text_error})
            self.assertEqual(backfill_facts.backfill(session, facts.Store(self.tmp / "f2"), todo, log=lambda m: None)[0], 0)
            self.assertEqual(len(session.requests), 1)

    def test_a_page_that_is_gone_is_passed_over(self):
        gone = RuntimeError("HTTP 404")
        gone.response = types.SimpleNamespace(status_code=404)
        self.fill()
        session = FakeSession(self.pages(), {PATHS["76725"]: gone})
        todo = [t for t in self.todo() if t.bpk_id != 1]
        saved, why = backfill_facts.backfill(session, self.store, todo, log=lambda m: None)
        self.assertEqual((saved, why), (2, ""))
        self.assertFalse(self.store.has("pp", None, 76725))

    def test_it_stops_when_five_pages_in_a_row_are_not_the_known_layout(self):
        for n in range(8):
            self.map_file("uu", f"uu_{n + 1}_2000", 1000 + n, f"uu-no-{n + 1}-tahun-2000")
        changed = page("50205").replace("STATUS <span", "STATUT <span")
        session = FakeSession({f"/Details/{1000 + n}/uu-no-{n + 1}-tahun-2000": changed for n in range(8)})
        saved, why = backfill_facts.backfill(session, self.store, self.todo(), log=lambda m: None)
        self.assertEqual((saved, len(session.requests)), (0, 5))
        self.assertIn("changed its page", why)

    def test_limit_and_budget(self):
        self.fill()
        todo = [t for t in self.todo() if t.bpk_id != 1]
        self.assertEqual(backfill_facts.backfill(FakeSession(self.pages()), self.store, todo, limit=2, log=lambda m: None), (2, ""))
        with mock.patch.object(backfill_facts.time, "monotonic", return_value=100.0):
            session = FakeSession(self.pages())
            self.assertEqual(backfill_facts.backfill(session, facts.Store(self.tmp / "f3"), todo, deadline=50.0, log=lambda m: None), (0, ""))
            self.assertEqual(session.requests, [])

    def test_the_delay_cannot_go_below_three_seconds(self):
        self.assertEqual(backfill_facts.delay_arg("3"), 3.0)
        self.assertEqual(backfill_facts.delay_arg("7.5"), 7.5)
        for text in ("2.9", "0", "-1"):
            with self.assertRaises(Exception):
                backfill_facts.delay_arg(text)

    def test_it_reaches_the_site_only_through_the_projects_session(self):
        import ast
        tree = ast.parse(Path(backfill_facts.__file__).read_text())
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertEqual(imported - {"argparse", "os", "re", "sys", "time", "collections.abc", "datetime", "pathlib",
                                     "typing", "", "__future__", "bpk_session"}, set())
        self.assertIn("Session(delay=args.delay, state=", Path(backfill_facts.__file__).read_text())

    def test_only_cloudflare_after_saved_pages_ends_the_run_well(self):
        target = backfill_facts.Target("uu", None, 1, "/Details/1/x")
        for result, status in (((3, "Cloudflare: challenged"), 0), ((0, "Cloudflare: challenged"), 1),
                               ((3, "the site refused"), 1), ((3, ""), 0)):
            with mock.patch.object(backfill_facts, "targets", lambda *a: [target]), \
                 mock.patch.object(backfill_facts, "Session", lambda **kw: None), \
                 mock.patch.object(backfill_facts, "backfill", lambda *a, **kw: result), \
                 mock.patch.object(backfill_facts.facts, "Store", lambda: mock.Mock(has=lambda *a: False)), \
                 mock.patch("sys.argv", ["backfill-facts"]), mock.patch("builtins.print"):
                self.assertEqual(backfill_facts.main(), status, result)


class MainTests(unittest.TestCase):
    """archive-bpk itself, on a listing with tags, against the saved pages."""

    def test_the_next_run_reads_an_invalid_id_again_and_leaves_the_other_tags(self):
        from datetime import date
        slash = re.sub(r'(<div class="col-lg-3 fw-bold">Nomor</div>\s*<div class="col-lg-9">)63(</div>)',
                       r"\g<1>63/PP.01/2023\g<2>", page("274234"))
        pages = {PATHS["274234"]: slash, PATHS["207827"]: page("207827"), PATHS["76725"]: page("76725")}
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("data/listing").mkdir(parents=True)
            Path("data/regions.yaml").write_text("{}\n")
            Path("data/listing/pp.txt").write_text(
                f"{PATHS['274234']} invalid-id\n{PATHS['207827']} no-id\n{PATHS['76725']} no-files\n"
                f"#complete\n#checked {date.today().isoformat()}\n")
            session = FakeSession(pages)
            with mock.patch.object(archive_bpk, "Session", lambda **kw: session), \
                 mock.patch.object(archive_bpk, "upload_batch", lambda j, y, files: (f"peraturan-indonesia-{j}-{y}", set())), \
                 mock.patch.object(archive_bpk, "item_is_dark", lambda item: False), \
                 mock.patch("sys.argv", ["archive-bpk", "pp"]), contextlib.redirect_stdout(types.SimpleNamespace(write=lambda t: 0, flush=lambda: None)):
                self.assertEqual(archive_bpk.main(), 0)
            pages_read = [r for r in session.requests if r.startswith("/Details/")]
            mappings = sorted(p.stem for p in Path("data/mapping").rglob("*.yaml"))
            listing = Path("data/listing/pp.txt").read_text().splitlines()
            saved = set(facts.load(Path("data/facts/pp.jsonl")))
        self.assertEqual(pages_read, [PATHS["274234"]])                      # only the old tag was read again
        self.assertEqual(mappings, ["pp_63-pp-01-2023_2023"])
        self.assertEqual(saved, {274234})
        self.assertEqual(listing[:3], [PATHS["274234"], f"{PATHS['207827']} no-id", f"{PATHS['76725']} no-files"])


if __name__ == "__main__":
    unittest.main()
