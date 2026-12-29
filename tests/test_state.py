import contextlib
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.convert import summarize
from idn_dharmasastra_archive.ocr.run.state import queue_entries, write_queue
from idn_dharmasastra_archive.ocr.structure.view import annotate
from idn_dharmasastra_archive.ocr import convert as converter
from idn_dharmasastra_archive.ocr.run import tiered as pipeline
from idn_dharmasastra_archive.ocr.judge.ocr_router import LinearRouter
from idn_dharmasastra_archive.ocr.record import VLM, base_jenis, write_record
from idn_dharmasastra_archive.ocr.run.state import StateStore

HARD, RETRY = "escalate_hard_page", "retry_contrast"
HEADER = {"schema_version": 2, "pipeline_version": 1, "engine": {"indra": "indra-ocr 1.3.1", "variant": "tiny", "dpi": 300}}


def page(number, route=None, merged=False):
    text = f"Pasal {number}\nPemerintah daerah menyelenggarakan urusan pemerintahan daerah kabupaten sesuai dengan peraturan yang berlaku."
    reading = {"markdown": text, "lines": [{"text": line, "conf": 0.99} for line in text.splitlines()],
               "blocks": [{"label": "Text", "text": text, "bbox": [0, 0, 100, 100]}]}
    value = {"page": number, "candidates": {"indra_tiny": reading}, "selected_engine": "indra_tiny",
             "quality": {"route": route or "accept_local_ocr", "reasons": [f"reason {number}"]}}
    if merged:
        value["candidates"][VLM] = {"text": text}
    if route and not merged:
        return {**value, "tier": 3, "status": "tier3_queued"}
    return {**value, "tier": 3 if merged else 2, "status": "auto_accepted"}


def file(file_id, pages, bpk_id, status="processed"):
    value = {"id": file_id, "bpk_id": bpk_id, "format": "pdf", "sha256": "a" * 64, "part": 1, "inner": None,
            "archive_url": f"https://archive.org/download/item/{file_id}.pdf", "status": status, "page_count": len(pages),
            "pages": pages, "outline": [], "table_links": []}
    annotate(value)
    return value


def record(bpk_id, *files):
    value = {**HEADER, "bpk_id": bpk_id, "files": list(files)}
    summarize(value)
    return value


def entries_of(value):
    keys = ("id", "bpk_id", "format", "sha256", "part", "inner", "archive_url")
    return [{key: item[key] for key in keys} for item in value["files"]]


ACCEPT = (pipeline.load_packaged_router()[0], LinearRouter(["n_body_lines"], [0], [1], [0], -5, 0.5))


class StateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        (self.out / "regulations").mkdir()

    def save(self, value):
        write_record(self.out / "regulations" / f"{value['bpk_id']}.json", value)
        return value

    def corpus(self):
        """Two files of one regulation tie on turn, so file order has to decide, not page number."""
        return [
            self.save(record(1, file("perda-kab-a_1_1990", [page(1, RETRY), page(2, HARD), page(3)], 1))),
            self.save(record(2, file("perda-prov-b_2_2005", [page(5, "retry_zoom")], 2),
                             file("perda-prov-b_2_2005_1", [page(1, RETRY), page(2, merged=True)], 2))),
            self.save(record(3, file("perda-istimewa-prov-diy_3_1999", [page(1, HARD)], 3))),
            self.save(record(4, file("perbup-kab-c_4_1980", [page(7, HARD), page(8, HARD)], 4))),
        ]

    def store(self):
        store = StateStore(self.out)
        self.addCleanup(store.close)
        store.ensure_bootstrapped()
        return store

    def test_regional_slugs_fold_to_their_base_jenis(self):
        self.assertEqual([base_jenis(name) for name in
                          ("perda-kab-majalengka", "perda-istimewa-prov-diy", "perda-kota-bandung", "pp")],
                         ["perda", "perda-istimewa", "perda", "pp"])

    def test_a_legacy_json_directory_bootstraps_into_a_byte_identical_queue(self):
        records = self.corpus()
        expected = json.dumps(queue_entries(records), ensure_ascii=False, indent=2) + "\n"
        self.assertFalse((self.out / "state.sqlite").exists())
        queue = write_queue(self.out)
        self.assertEqual((self.out / "tier3_queue.json").read_text(encoding="utf-8"), expected)
        self.assertEqual([item["page_key"] for item in queue][-2:],
                         ["perda-prov-b_2_2005:p5", "perda-prov-b_2_2005_1:p1"])
        self.assertEqual(write_queue(self.out), queue)

    def test_resume_trusts_the_ledger_and_never_opens_the_record(self):
        value = self.corpus()[0]
        store = self.store()
        path = self.out / "regulations" / "1.json"
        header = {**HEADER, "bpk_id": 1}
        with patch.object(Path, "read_text", side_effect=AssertionError("record opened")), \
                patch.object(pipeline, "reusable", side_effect=AssertionError("record parsed")):
            hit = pipeline.reuse(store, header, entries_of(value), path)
        self.assertEqual(hit, (value["status"], value["tier_summary"]))

    def test_resume_rejects_changed_inputs_and_deleted_records(self):
        value = self.corpus()[0]
        store = self.store()
        path = self.out / "regulations" / "1.json"
        header = {**HEADER, "bpk_id": 1}
        changed = [{**entries_of(value)[0], "sha256": "b" * 64}]
        newer = {**header, "engine": {**HEADER["engine"], "indra": "indra-ocr 9"}}
        self.assertIsNone(pipeline.reuse(store, header, changed, path))
        self.assertIsNone(pipeline.reuse(store, newer, entries_of(value), path))
        self.assertIsNone(pipeline.reuse(store, header, entries_of(value) * 2, path))
        path.unlink()
        self.assertFalse(store.check_reusable(1, header, entries_of(value), path)[0])
        self.assertIsNone(pipeline.reuse(store, header, entries_of(value), path))

    def test_a_record_the_ledger_missed_is_reused_and_backfilled(self):
        self.corpus()
        store = self.store()
        with store.db:
            store.db.execute("DELETE FROM regulations WHERE bpk_id = 1")
        value = json.loads((self.out / "regulations" / "1.json").read_text(encoding="utf-8"))
        path = self.out / "regulations" / "1.json"
        self.assertEqual(store.check_reusable(1, {**HEADER, "bpk_id": 1}, entries_of(value), path), (False, None, None))
        hit = pipeline.reuse(store, {**HEADER, "bpk_id": 1}, entries_of(value), path)
        self.assertEqual(hit[0], value["status"])
        self.assertTrue(store.check_reusable(1, {**HEADER, "bpk_id": 1}, entries_of(value), path)[0])

    def test_local_resume_converts_only_what_the_ledger_cannot_vouch_for(self):
        source = file("perda-kab-a_1_1990", [], 1)
        groups = {1: entries_of({"files": [source]})}
        converted = []

        def convert(item, year, args, *, model):
            converted.append(item["id"])
            return file(item["id"], [page(1, HARD)], item["bpk_id"])

        def run(*extra):
            pool = unittest.mock.MagicMock()
            with patch.multiple(pipeline, select_mappings=lambda paths: groups,
                                capture=lambda *a, **k: "indra-ocr 1.3.1", IndraPool=pool), \
                    patch.object(converter, "convert_file", convert), \
                    patch.object(pipeline.shutil, "which", return_value="/usr/bin/tool"), \
                    contextlib.redirect_stderr(io.StringIO()):
                code = pipeline.main(["local", "x.yaml", "--out", str(self.out), "--workers", "1", *extra])
            return code, pool.call_count

        self.assertEqual(run(), (0, 1))
        self.assertEqual(run("--resume"), (0, 0))
        self.assertEqual(converted, ["perda-kab-a_1_1990"])
        (self.out / "regulations" / "1.json").unlink()
        self.assertEqual(run("--resume"), (0, 1))
        self.assertEqual(converted, ["perda-kab-a_1_1990"] * 2)
        self.assertEqual([item["page_key"] for item in json.loads((self.out / "tier3_queue.json").read_text())],
                         ["perda-kab-a_1_1990:p1"])

    def test_a_record_with_a_failed_file_is_never_reused(self):
        bad = self.save(record(9, file("perda-kab-z_9_1990", [], 9, status="failed")))
        store = self.store()
        path = self.out / "regulations" / "9.json"
        self.assertIsNone(pipeline.reuse(store, {**HEADER, "bpk_id": 9}, entries_of(bad), path))

    def test_merge_opens_only_the_regulations_that_hold_the_pages(self):
        self.corpus()
        self.store().close()
        opened = []
        read_text = Path.read_text

        def spy(path, *args, **kwargs):
            opened.append(path.name)
            return read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", spy):
            merged = pipeline.merge_vlm(self.out, {"perbup-kab-c_4_1980:p7": "Pasal 7\nteks", "perda-kab-a_1_1990:p1": "x"},
                                        set())
        self.assertEqual(merged, 2)
        self.assertEqual(sorted(opened), ["1.json", "4.json"])
        store = self.store()
        keys = {item["page_key"] for item in store.queued_entries()}
        self.assertNotIn("perbup-kab-c_4_1980:p7", keys)
        self.assertIn("perbup-kab-c_4_1980:p8", keys)
        self.assertEqual(json.loads((self.out / "tier3_queue.json").read_text(encoding="utf-8")), store.queued_entries())

    def test_a_merged_page_can_be_merged_again(self):
        self.corpus()
        key = "perda-istimewa-prov-diy_3_1999:p1"
        self.assertEqual(pipeline.merge_vlm(self.out, {key: "Pasal 1\npertama"}, set()), 1)
        self.assertEqual(pipeline.merge_vlm(self.out, {key: "Pasal 1\nkedua"}, {key}), 1)
        saved = json.loads((self.out / "regulations" / "3.json").read_text(encoding="utf-8"))
        vlm = saved["files"][0]["pages"][0]["candidates"][VLM]
        self.assertEqual(vlm, {"text": "Pasal 1\nkedua", "token_cap_reached": True, "loop_stopped": False})

    def test_merge_finds_a_record_added_after_the_ledger_was_built(self):
        self.corpus()
        self.store().close()
        self.save(record(5, file("pp_5_1990", [page(1, HARD)], 5)))
        self.assertEqual(pipeline.merge_vlm(self.out, {"pp_5_1990:p1": "Pasal 1\nbaru", "pp_5_1990:p9": "x"}, set()), 1)
        self.assertEqual(pipeline.merge_vlm(self.out, {"missing_1_1990:p1": "x"}, set()), 0)

    def test_status_reports_counts_from_the_ledger(self):
        self.corpus()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(pipeline.main(["status", str(self.out), "--json"]), 0)
        report = json.loads(printed.getvalue())
        self.assertEqual(report["regulations"], 4)
        self.assertEqual(report["pages"], {"total": 9, "tier1": 0, "tier2": 1, "tier3_merged": 1, "tier3_queued": 7, "failed": 0})
        self.assertEqual(report["queue"]["total"], 7)
        self.assertEqual(report["queue"]["by_route"], {HARD: 4, RETRY: 2, "retry_zoom": 1})
        self.assertEqual(report["queue"]["by_base_jenis"], {"perbup": 2, "perda": 4, "perda-istimewa": 1})
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            pipeline.main(["status", str(self.out)])
        self.assertIn("4 regulations", printed.getvalue())
        self.assertIn("by jenis: perbup 2, perda 4, perda-istimewa 1", printed.getvalue())

    def test_status_refuses_a_directory_with_no_corpus(self):
        with tempfile.TemporaryDirectory() as empty, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                pipeline.main(["status", empty])
            self.assertFalse((Path(empty) / "state.sqlite").exists())

    def test_jenis_filter_takes_a_regional_base_but_not_a_longer_name(self):
        self.corpus()
        store = self.store()
        names = lambda **kw: sorted({item["file_id"].split("_")[0] for item in store.queued_entries(**kw)})  # noqa: E731
        self.assertEqual(names(jenis=["perda"]), ["perda-kab-a", "perda-prov-b"])
        self.assertEqual(names(jenis=["perda-istimewa"]), ["perda-istimewa-prov-diy"])
        self.assertEqual(names(jenis=["perda-kab-a", "perbup"]), ["perbup-kab-c", "perda-kab-a"])
        self.assertEqual(names(jenis=["perda"], max_year=1999), ["perda-kab-a"])
        self.assertEqual(names(max_year=1985), ["perbup-kab-c"])
        self.assertEqual(store.queued_entries(jenis=["perda"], max_year=1999),
                         [item for item in queue_entries(self.corpus()) if item["file_id"].startswith("perda-kab-a")])

    def test_bundle_filters_need_a_bundle_and_a_positive_year(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for extra in (["--jenis", "perda"], ["--max-year", "2000"]):
                with self.assertRaises(SystemExit):
                    pipeline.main(["local", "--out", str(self.out), *extra])
            with self.assertRaises(SystemExit):
                pipeline.main(["local", "--out", str(self.out), "--export-tier3-bundle", "b.zip", "--max-year", "0"])

    def reroute(self, **kwargs):
        with patch.object(pipeline, "load_packaged_router", return_value=ACCEPT):
            return pipeline.reroute(self.out, **kwargs)

    def snapshot(self):
        return {path.relative_to(self.out): path.read_bytes() for path in sorted(self.out.rglob("*")) if path.is_file()}

    def test_reroute_empties_the_queue_in_both_the_ledger_and_the_file_and_is_idempotent(self):
        self.corpus()
        queued = len(write_queue(self.out))
        self.assertEqual(queued, 7)
        summary = self.reroute()
        self.assertEqual((summary["regulations"], summary["updated_regulations"], summary["dequeued_pages"],
                          summary["preserved_vlm_pages"]), (4, 4, queued, 1))
        self.assertEqual(json.loads((self.out / "tier3_queue.json").read_text()), [])
        store = self.store()
        self.assertEqual(store.summary()["queue"]["total"], 0)
        self.assertEqual(store.summary()["pages"]["tier3_queued"], summary["after"]["tier3_queued"])
        self.assertEqual(set(store.summary()["by_status"]), {"auto_accepted"})
        again = self.reroute()
        self.assertEqual((again["updated_regulations"], again["dequeued_pages"]), (0, 0))

    def test_dry_run_reports_the_same_changes_and_writes_nothing(self):
        self.corpus()
        before = self.snapshot()
        dry = self.reroute(dry_run=True)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.out / "state.sqlite").exists())
        self.assertEqual(self.reroute(), dry)

    def test_reroute_command_prints_json_and_refuses_a_directory_without_records(self):
        self.corpus()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with patch.object(pipeline, "load_packaged_router", return_value=ACCEPT):
                self.assertEqual(pipeline.main(["reroute", str(self.out), "--dry-run", "--json"]), 0)
        self.assertEqual(json.loads(output.getvalue())["updated_regulations"], 4)
        empty = tempfile.TemporaryDirectory()
        self.addCleanup(empty.cleanup)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            pipeline.main(["reroute", empty.name])
        self.assertEqual(raised.exception.code, 2)

    def test_reroute_rebuilds_the_saved_queue_idempotently(self):
        pending = page(1)
        pending["candidates"]["indra_tiny"]["blocks"].append(
            {"label": "Page-Header", "text": "Pasal 1", "bbox": [0, 0, 20, 10]})
        merged = page(2, merged=True)
        value = self.save(record(1, file("perda-kab-a_1_1990", [pending, merged], 1),
                                 file("perda-kab-a_1_1990_2", [page(1)], 1)))
        lm, _ = pipeline.load_packaged_router()
        model = LinearRouter(["furniture_line_frac"], [0], [1], [4], -1, 0.6)
        args = ["reroute", str(self.out), "--json"]

        def run():
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(pipeline.main(args), 0)
            return json.loads(output.getvalue())

        with patch.object(pipeline, "load_packaged_router", return_value=(lm, model)) as load, \
                patch.object(converter, "run_indra", side_effect=AssertionError("Indra called")):
            self.assertEqual(run()["newly_queued_pages"], 1)
            load.assert_called_once_with()
            path = self.out / "regulations" / "1.json"
            saved = path.read_bytes()
            self.assertEqual(run()["updated_regulations"], 0)
            self.assertEqual(load.call_count, 2)
            self.assertEqual(path.read_bytes(), saved)
        first, second = json.loads(saved)["files"]
        self.assertEqual(first["pages"][0]["quality"], {
            "router": "ml", "route": HARD, "score": 0.73106, "threshold": 0.6, "reasons": ["ml_router_flagged"],
        })
        self.assertEqual(first["pages"][1], value["files"][0]["pages"][1])
        self.assertEqual(second["pages"][0]["quality"]["score"], 0.26894)
        self.assertEqual([item["page_key"] for item in json.loads((self.out / "tier3_queue.json").read_text())],
                         ["perda-kab-a_1_1990:p1"])
        self.assertEqual(self.store().summary()["queue"]["total"], 1)


if __name__ == "__main__":
    unittest.main()
