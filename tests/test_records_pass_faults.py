"""Break records-pass on purpose, against the real driver code, a fake Colab and local files.

A kill is ``os._exit`` in a forked copy of the run: the process stops where it stands, as under SIGKILL, with no
cleanup, no ``finally``, no flushed buffer and no ``colab stop``. The parent then looks at what is on disk and
starts the pass again. Every case ends in the same checks (``restart``):

* each record equals its old or its complete new version, and every old reading is still there;
* no page and no regulation is lost;
* the ledger, ``tier3_queue.json`` and the GPU bundles equal those of a run that was never disturbed;
* no Colab session is left open and no scratch directory is left;
* work that was finished is not fetched again.
"""
import contextlib
import errno
import hashlib
import http.client
import io
import itertools
import json
import os
import sqlite3
import threading
import traceback
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr import convert as conversion
from idn_dharmasastra_archive.ocr.convert import pass_jobs as pagejobs
from idn_dharmasastra_archive.ocr.run import archive_run as archive
from idn_dharmasastra_archive.ocr.read import page_facts
from idn_dharmasastra_archive.ocr.run import records_pass as rp
from idn_dharmasastra_archive.ocr import sources

import test_records_pass as base

KILLED = 77
PDF = b"%PDF-1.4 fault test"
SHA = hashlib.sha256(PDF).hexdigest()
DIRECTORIES = ("pp", "uu-perppu")


def die(*_, **__):
    os._exit(KILLED)


def before(target, name, when=lambda *a, **k: True, nth=1):
    """Kill the process on the ``nth`` call of ``target.name`` for which ``when`` holds, before it runs."""
    original, count = getattr(target, name), itertools.count(1)

    def wrapper(*args, **kwargs):
        if when(*args, **kwargs) and next(count) == nth:
            die()
        return original(*args, **kwargs)
    return patch.object(target, name, wrapper)


def after(target, name, when=lambda *a, **k: True, nth=1):
    """The same, once the call has finished."""
    original, count = getattr(target, name), itertools.count(1)

    def wrapper(*args, **kwargs):
        result = original(*args, **kwargs)
        if when(*args, **kwargs) and next(count) == nth:
            die()
        return result
    return patch.object(target, name, wrapper)


def into_a_record(path, target):
    return target.parent.name == "regulations"


class DurableSessions(set):
    """The sessions Colab holds, kept in a file because they outlive the driver that opened them."""
    lock = threading.Lock()

    def __init__(self, path: Path):
        self.path = path
        super().__init__(json.loads(path.read_text()) if path.is_file() else [])

    def save(self):
        with self.lock:
            self.path.write_text(json.dumps(sorted(self)))

    def add(self, name):
        super().add(name)
        self.save()

    def discard(self, name):
        super().discard(name)
        self.save()


class DurableColab(base.LaneTests.FakePassColab):
    def __init__(self, directory: Path):
        super().__init__(directory)
        self.sessions = DurableSessions(directory / "sessions.json")


class Faults(base.Setup):
    def setUp(self):
        super().setUp()
        patcher = patch.object(os, "cpu_count", return_value=2)   # a smaller planning pool, the tests start many
        patcher.start()
        self.addCleanup(patcher.stop)
        self.pdf.write_bytes(PDF)
        records = [base.make_record(1, [base.native(1), base.stale(2), base.scanned(3, base.TABLE, "Table"),
                                        base.scanned(4, queued=True)]),
                   base.make_record(2, [base.native(1), base.scanned(2)]),
                   base.make_record(3, [base.stale(1), base.scanned(2, queued=True)])]
        done = records[1]["files"][0]["pages"][1]   # read by the second reader already: it is left alone
        done["second_reading"] = base.second(done["candidates"]["indra_tiny"]["lines"])
        other = base.make_record(4, [base.stale(1), base.scanned(2, base.TABLE, "Table")], file_id="uu_4_2001")
        for record in (*records, other):
            record["files"][0]["sha256"] = SHA
        self.write("pp", *records)
        self.write("uu-perppu", other)
        self.gpu = self.base / "gpu.json"
        self.gpu.write_text(json.dumps(["pp_1_2001:p4", "pp_3_2001:p2"]))
        self.old = self.records(self.scan)
        self.copy(self.scan, self.base / "pristine")
        self.copy(self.scan, self.base / "clean")
        self.assertEqual(self.main(scan=self.base / "clean", work=self.base / "clean-work"), 0)
        self.expected = self.state(self.base / "clean")
        self.fetches.clear()

    # --- helpers

    def copy(self, source: Path, target: Path):
        import shutil
        shutil.copytree(source, target)

    def colab(self):
        return DurableColab(self.base)

    def main(self, *arguments, scan=None, work=None, colab=None):
        with patch.object(Path, "cwd", return_value=self.repo), patch.object(rp.signal, "signal"):
            return rp.main(["--second-model", str(self.model), "--gpu-pages", str(self.gpu), "--scan", str(scan or self.scan),
                            "--work", str(work or self.work), *map(str, arguments)], colab=colab or self.colab())

    def records(self, scan: Path) -> dict:
        return {(name, int(path.stem)): json.loads(path.read_text())
                for name in DIRECTORIES for path in (scan / name / "regulations").glob("*.json")}

    def state(self, scan: Path) -> dict:
        """Everything a restart is judged on: the records, the ledgers, the queues and the pages in GPU bundles."""
        out = {"records": self.records(scan), "ledger": {}, "queue": {}, "bundles": set()}
        for name in DIRECTORIES:
            with contextlib.closing(sqlite3.connect(scan / name / "state.sqlite")) as db:
                out["ledger"][name] = (
                    db.execute("SELECT bpk_id, status, pages_total, tier1, tier2, tier3_merged, tier3_queued, failed,"
                               " tier_summary_json FROM regulations ORDER BY bpk_id").fetchall(),
                    db.execute("SELECT page_key, bpk_id, status FROM tier3_queue ORDER BY page_key").fetchall())
            queue = scan / name / "tier3_queue.json"
            out["queue"][name] = queue.read_text() if queue.is_file() else None
        bundles = scan / "records-pass/gpu-bundles"
        self.assertEqual(list(bundles.glob("*.tmp")), [])
        for path in bundles.glob("*.zip"):
            with zipfile.ZipFile(path) as archive_:
                for entry in json.loads(archive_.read("tier3_queue.json")):
                    self.assertTrue(archive_.read(entry["image"]).startswith(pagejobs.PNG))
                    out["bundles"].add(entry["page_key"])
        return out

    def unsynced(self) -> list:
        with contextlib.closing(sqlite3.connect(self.scan / "records-pass/runner.sqlite")) as db:
            return db.execute("SELECT directory, bpk_id FROM unsynced").fetchall()

    def failures(self) -> dict:
        with contextlib.closing(sqlite3.connect(self.scan / "records-pass/runner.sqlite")) as db:
            return dict(db.execute("SELECT bpk_id, attempts FROM failures"))

    def spawn(self, body) -> int:
        """Run ``body`` in a forked copy of this process and return its exit code."""
        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                status = body() or 0
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(status)
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])

    def kill(self, arm, *arguments):
        """Start the pass with ``arm`` in force and let it die there."""
        def body():
            with arm():
                return self.main(*arguments, colab=self.colab())
        self.assertEqual(self.spawn(body), KILLED, "the run finished without reaching the kill point")
        self.assertEqual(self.fetches, [], "the parent process must not have fetched anything")

    def intact(self, records: dict | None = None):
        """Every record is its old or its complete new version, and every old reading is in it."""
        records = records or self.records(self.scan)
        self.assertEqual(set(records), set(self.old))
        for key, record in records.items():
            self.assertIn(record, (self.old[key], self.expected["records"][key]), f"{key} is neither version")
            old_files, new_files = self.old[key]["files"], record["files"]
            self.assertEqual([file["id"] for file in old_files], [file["id"] for file in new_files])
            for old_file, new_file in zip(old_files, new_files):
                self.assertEqual([page["page"] for page in old_file["pages"]],
                                 [page["page"] for page in new_file["pages"]])
                for old_page, new_page in zip(old_file["pages"], new_file["pages"]):
                    for engine, reading in old_page["candidates"].items():
                        self.assertEqual(new_page["candidates"][engine], reading)

    def pending(self) -> list[str]:
        """The PDFs a restart has to fetch: those of the records that are still as they were."""
        now = self.records(self.scan)
        return sorted(old["files"][0]["id"] for key, old in self.old.items()
                      if self.expected["records"][key] != old and now[key] == old)

    def restart(self, *arguments):
        """Start again and judge the outcome: only the PDFs of records still as they were are fetched."""
        self.intact()
        wanted = self.pending()
        self.fetches.clear()
        self.assertEqual(self.main(*arguments, colab=self.colab()), 0)
        self.assertEqual(sorted(set(self.fetches)), wanted)
        self.assertEqual(self.state(self.scan), self.expected)
        self.assertEqual(self.unsynced(), [])
        self.assertEqual(self.leftovers(), [])
        self.assertEqual(self.colab().sessions, set())
        self.fetches.clear()
        self.assertEqual(self.main(*arguments, colab=self.colab()), 0)   # and then there is nothing left
        self.assertEqual(self.fetches, [])
        self.assertEqual(self.state(self.scan), self.expected)

    def test_the_undisturbed_run_does_what_the_checks_expect(self):
        """Without this the cases below could pass by comparing nothing with nothing."""
        self.assertNotEqual(self.expected["records"], self.old)
        self.assertEqual({key for key in self.old if self.expected["records"][key] != self.old[key]},
                         {("pp", 1), ("pp", 3), ("uu-perppu", 4)})
        self.assertEqual(self.expected["bundles"], {"pp_1_2001:p4", "pp_3_2001:p2"})
        self.assertTrue(self.expected["queue"]["pp"])
        self.intact(self.expected["records"])

    # --- the process is killed

    def test_killed_after_the_fetch_or_while_the_reader_runs(self):
        for name, arm in (("after a fetch", lambda: after(archive, "source_file")),
                          ("in the reader", lambda: before(archive.Run, "execute"))):
            with self.subTest(name):
                self.reset()
                self.kill(arm)
                self.assertTrue(self.leftovers(), "the kill left no scratch, so the case proves nothing")
                self.assertEqual(self.records(self.scan), self.old)
                self.restart()

    def test_killed_before_or_after_the_gpu_bundle_is_written(self):
        for name, arm in (("before the bundle", lambda: before(rp.LocalPass, "bundle")),
                          ("after the bundle", lambda: after(rp.LocalPass, "bundle")),
                          ("after the renders are noted", lambda: after(rp.LocalPass, "mark"))):
            with self.subTest(name):
                self.reset()
                self.kill(arm)
                self.assertEqual(self.records(self.scan), self.old)
                self.restart()

    def test_killed_while_a_record_is_written(self):
        for name, arm, written in (
                ("inside the replace of the first", lambda: before(Path, "replace", into_a_record), 0),
                ("after the first, before the second", lambda: before(Path, "replace", into_a_record, nth=2), 1)):
            with self.subTest(name):
                self.reset()
                self.kill(arm)
                now = self.records(self.scan)
                self.assertEqual(sum(now[key] != self.old[key] for key in now), written)
                self.restart()

    def test_killed_between_the_records_and_the_ledger(self):
        for name, arm in (("before the first ledger update", lambda: before(rp.LocalPass, "sync")),
                          ("after the first", lambda: after(rp.LocalPass, "sync")),
                          ("before the queue file", lambda: before(rp, "write_queue")),
                          ("after the queue file", lambda: after(rp, "write_queue")),
                          ("after the first directory is finished", lambda: after(rp.LocalPass, "finalize"))):
            with self.subTest(name):
                self.reset()
                self.kill(arm)
                self.assertTrue(any(self.records(self.scan)[key] != self.old[key] for key in self.old))
                self.assertTrue(self.unsynced() or name == "after the first directory is finished")
                self.restart()

    def test_a_ledger_left_behind_is_repaired_before_anything_else(self):
        self.kill(lambda: before(rp.LocalPass, "sync"))
        stale = self.state(self.scan)
        self.assertNotEqual(stale["ledger"], self.expected["ledger"])
        self.assertEqual(self.unsynced(), [("pp", 1), ("pp", 3)])
        self.assertEqual(self.main("--plan"), 0)   # a plan only reads: the repair waits for a real run
        self.assertEqual(self.state(self.scan), stale)
        self.restart()

    # --- the second reading

    def dying_second_reader(self, nth):
        """A reader that is killed at its ``nth`` second reading, after it has made some and before any outcome is written."""
        count = itertools.count(1)

        def during(number):
            if next(count) == nth:
                die()
        return lambda: patch.object(self, "reader", lambda spec: base.fake_reader(spec, during_second=during))

    def test_killed_during_the_second_reading(self):
        self.assertGreaterEqual(sum(len(page.get("second_reading", {}).get("lines", {}))
                                    for record in self.expected["records"].values()
                                    for page in record["files"][0]["pages"]), 3, "the cases below need second readings")
        for lanes in ((), ("--lanes", 1)):
            for nth in (1, 2, 3):
                with self.subTest(lanes=lanes, nth=nth):
                    self.reset()
                    self.kill(self.dying_second_reader(nth), *lanes)
                    self.assertEqual(self.records(self.scan), self.old)   # an outcome is applied whole or not at all
                    self.assertTrue(self.leftovers() or lanes, "the kill left no scratch, so the case proves nothing")
                    self.restart(*lanes)

    def test_the_second_readings_of_the_undisturbed_run_are_beside_the_readings_and_are_not_repeated(self):
        for key, record in self.expected["records"].items():
            for old, new in zip(self.old[key]["files"][0]["pages"], record["files"][0]["pages"]):
                if new["status"] == "auto_accepted" and new["selected_engine"] == "indra_tiny":
                    self.assertIn("second_reading", new, f"{key} page {new['page']}")
                if "second_reading" in old:
                    self.assertEqual(new["second_reading"], old["second_reading"])
        self.assertEqual(self.main(), 0)
        self.assertEqual(self.state(self.scan), self.expected)
        self.fetches.clear()
        self.assertEqual(self.main(), 0)
        self.assertEqual(self.fetches, [])

    def test_a_missing_or_wrong_model_file_stops_the_run_before_it_fetches_or_changes_anything(self):
        wrong = self.base / "wrong.onnx"
        wrong.write_bytes(b"not the model")
        for name, path in (("missing", self.base / "nothing.onnx"), ("wrong", wrong)):
            for lanes in ((), ("--lanes", 1)):
                with self.subTest(name, lanes=lanes):
                    with self.assertRaises(SystemExit) as stop:
                        self.main("--second-model", path, *lanes)
                    self.assertEqual(stop.exception.code, rp.EXIT_MODEL)
                    self.assertEqual(self.records(self.scan), self.old)
                    self.assertEqual(self.fetches, [])
                    self.assertEqual(self.leftovers(), [])
                    self.assertEqual(self.colab().sessions, set())
        self.restart()   # and with the model it does the whole job

    def test_a_model_that_is_damaged_after_the_start_leaves_the_records_alone_and_the_next_run_finishes(self):
        """The model is checked again where it is read, so a file that changes under the run is not used."""
        real = rp.second_reader.verify_model

        def damaged(model, sha256=None):
            if "remote" in str(model):
                raise ValueError(f"{model} is not the pinned model: sha256 0")
            return real(model, sha256)
        with patch.object(rp.second_reader, "verify_model", damaged):
            self.main("--lanes", 1)
        self.assertEqual(self.records(self.scan), self.old)
        self.assertTrue(self.failures(), "the lane's refusal must be on the ledger of failures")
        self.assertEqual(self.colab().sessions, set())
        self.assertEqual(self.leftovers(), [])
        self.main("--retry", "--lanes", 1)
        self.assertEqual(self.state(self.scan), self.expected)

    # --- the Colab driver is killed

    def test_killed_during_delivery_from_a_lane(self):
        for name, arm in (("while the unit runs", lambda: before(rp, "remote")),
                          ("before the result is downloaded", lambda: before(DurableColab, "download")),
                          ("before the result is applied", lambda: before(rp.LocalPass, "apply")),
                          ("inside a record write", lambda: before(Path, "replace", into_a_record)),
                          ("after the first record write", lambda: before(Path, "replace", into_a_record, nth=2)),
                          ("after the result is applied", lambda: after(rp.LocalPass, "apply")),
                          ("between the records and the ledger", lambda: before(rp.LocalPass, "sync"))):
            with self.subTest(name):
                self.reset()
                self.kill(arm, "--lanes", 1)
                self.assertEqual(self.colab().sessions, {"ocr-archive-1"}, "Colab keeps the session of a dead driver")
                self.restart("--lanes", 1)

    def test_killed_while_a_session_is_being_stopped(self):
        """Everything is written; the driver dies stopping its session. The next start stops it."""
        self.kill(lambda: before(DurableColab, "stop", lambda colab, name: name in colab.sessions), "--lanes", 1)
        self.assertEqual(self.colab().sessions, {"ocr-archive-1"})
        self.assertEqual(self.state(self.scan)["records"], self.expected["records"])
        self.restart("--lanes", 1)

    def test_a_restart_with_nothing_to_do_opens_no_session_and_stops_the_one_left_behind(self):
        self.assertEqual(self.main(), 0)
        fake = self.colab()
        fake.sessions.add("ocr-archive-1")
        self.assertEqual(self.main("--lanes", 1, colab=fake), 0)
        self.assertEqual(fake.sessions, set())
        self.assertEqual([call for call in fake.history if call[0] == "new"], [])

    # --- the machine runs out of something

    def test_full_scratch_quota_waits_and_fetches_nothing_until_there_is_room(self):
        calls = []

        def reserve(descriptor, offset, length):
            calls.append(list(self.fetches))
            if len(calls) < 3:
                raise OSError(errno.EDQUOT, "Disk quota exceeded")
        waits = threading.Event.wait
        with patch.object(os, "posix_fallocate", reserve), \
                patch.object(threading.Event, "wait", lambda e, timeout=None: False if timeout == 60 else waits(e, timeout)):
            self.assertEqual(self.main(), 0)
        self.assertGreaterEqual(len(calls), 3)
        self.assertEqual(calls[:2], [[], []])
        self.assertEqual(self.state(self.scan), self.expected)

    def test_scratch_that_fills_during_the_fetch_leaves_the_records_and_the_next_run_finishes(self):
        def full(entry, local, cache, fetch):
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        with patch.object(archive, "source_file", full):
            self.assertEqual(self.main(), 0)
        self.assertEqual(self.records(self.scan), self.old)
        self.assertEqual(self.failures(), {1: archive.MAX_ATTEMPTS, 3: archive.MAX_ATTEMPTS, 4: archive.MAX_ATTEMPTS})
        self.assertEqual(self.leftovers(), [])
        self.restart("--retry")

    def test_full_output_disk_leaves_a_record_as_it_was_and_the_others_complete(self):
        write = rp.write_record

        def full(path, record):
            if path.name == "1.json":
                raise OSError(errno.ENOSPC, "No space left on device")
            write(path, record)
        with patch.object(rp, "write_record", full):
            self.assertEqual(self.main(), 0)
        now = self.records(self.scan)
        self.assertEqual(now[("pp", 1)], self.old[("pp", 1)])
        self.assertEqual(now[("pp", 3)], self.expected["records"][("pp", 3)])
        self.assertEqual(now[("uu-perppu", 4)], self.expected["records"][("uu-perppu", 4)])
        self.assertEqual(self.failures(), {1: archive.MAX_ATTEMPTS})
        self.assertEqual(self.unsynced(), [])
        self.restart("--retry")

    def test_the_disk_filling_between_two_directories_stops_the_run_cleanly(self):
        usage = archive.shutil.disk_usage

        def filling(path):
            free = usage(path)
            return free._replace(free=10 if len(self.fetches) >= 2 else free.free)   # once the pp PDFs are in
        with patch.object(archive, "MIN_FREE_BYTES", 1000), patch.object(archive.shutil, "disk_usage", filling):
            self.assertEqual(self.main(), 0)
        now = self.records(self.scan)
        self.assertEqual(now[("pp", 1)], self.expected["records"][("pp", 1)])
        self.assertEqual(now[("uu-perppu", 4)], self.old[("uu-perppu", 4)])
        self.assertEqual(self.leftovers(), [])
        self.restart()

    def test_a_disk_below_the_floor_at_the_start_changes_and_fetches_nothing(self):
        with patch.object(archive, "MIN_FREE_BYTES", 10**18):
            self.assertEqual(self.main(), 0)
        self.assertEqual(self.records(self.scan), self.old)
        self.assertEqual(self.fetches, [])
        self.restart()

    def test_a_bundle_that_cannot_be_written_leaves_no_partial_file_and_no_record_changed(self):
        def full(*arguments, **options):
            raise OSError(errno.ENOSPC, "No space left on device")
        with patch.object(rp.zipfile, "ZipFile", full):
            self.assertEqual(self.main(), 0)
        now = self.records(self.scan)
        self.assertEqual(now[("pp", 1)], self.old[("pp", 1)])
        self.assertEqual(now[("pp", 3)], self.old[("pp", 3)])
        self.assertEqual(list((self.scan / "records-pass").glob("gpu-bundles/*")), [])
        self.assertEqual(self.unsynced(), [])
        self.restart("--retry")

    # --- the network and the files

    def test_a_download_cut_in_the_middle_leaves_nothing_in_the_cache_and_the_record_alone(self):
        class Cut(io.BytesIO):
            def read(self, size=-1):
                if self.tell():
                    raise http.client.IncompleteRead(b"%PDF", 100)
                return super().read(4)

        cache = self.base / "sources"
        with patch.object(archive, "source_file", sources.source_file), \
                patch.object(sources, "urlopen", lambda *a, **k: Cut(PDF)):
            self.assertEqual(self.main("--source-cache", cache), 0)
        self.assertEqual(self.records(self.scan), self.old)
        self.assertEqual(list(cache.rglob("*.pdf")), [])
        self.assertEqual(list(cache.rglob("*")), [path for path in cache.rglob("*") if path.is_dir()])
        self.assertEqual(set(self.failures()), {1, 3, 4})
        self.assertEqual(self.leftovers(), [])
        with patch.object(archive, "source_file", sources.source_file), \
                patch.object(sources, "urlopen", lambda *a, **k: io.BytesIO(PDF)):
            self.assertEqual(self.main("--retry", "--source-cache", cache), 0)
        self.assertEqual(self.state(self.scan), self.expected)

    def test_an_unreachable_archive_changes_nothing_and_asks_for_a_rerun(self):
        def gone(*arguments, **options):
            raise http.client.IncompleteRead(b"", 1)
        with patch.object(archive, "source_file", gone), patch.object(archive.Run, "reachable", return_value=False):
            self.assertEqual(self.main(), archive.EXIT_NETWORK)
        self.assertEqual(self.records(self.scan), self.old)
        self.assertEqual(self.failures(), {})
        self.assertEqual(self.leftovers(), [])
        self.restart()

    def test_a_pdf_that_does_not_match_its_hash_is_never_read_or_kept(self):
        cache = self.base / "sources"
        read = []
        self.reader = lambda spec: read.append(spec)
        with patch.object(archive, "source_file", sources.source_file), \
                patch.object(sources, "urlopen", lambda *a, **k: io.BytesIO(PDF + b" tampered")):
            self.assertEqual(self.main("--source-cache", cache), 0)
        self.assertEqual(read, [])
        self.assertEqual(self.records(self.scan), self.old)
        self.assertEqual(list(cache.rglob("*.pdf")), [])
        self.assertIn("SHA-256 mismatch", self.error(1))

    def test_a_corrupt_file_in_the_source_cache_is_replaced_by_a_checked_download(self):
        cache = self.base / "sources"
        target = cache / SHA / "pp_1_2001.pdf"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"half a pdf")
        with patch.object(archive, "source_file", sources.source_file), \
                patch.object(sources, "urlopen", lambda *a, **k: io.BytesIO(PDF)):
            self.assertEqual(self.main("--source-cache", cache), 0)
        self.assertEqual(target.read_bytes(), PDF)
        self.assertEqual(self.state(self.scan), self.expected)

    def test_a_reader_that_exits_with_an_error_or_writes_garbage_changes_no_record(self):
        with patch.object(archive.Run, "execute", lambda run, command, env: 1):
            self.assertEqual(self.main(), 0)
        self.assertEqual(self.records(self.scan), self.old)
        self.assertEqual(self.leftovers(), [])

        def garbage(spec):
            base.fake_reader(spec)
            (Path(json.loads(Path(spec).read_text())["out"]) / "1.json").write_text('{"pp_1_2001": [')
        self.reader = garbage
        self.assertEqual(self.main("--retry"), 0)
        now = self.records(self.scan)
        self.assertEqual(now[("pp", 1)], self.old[("pp", 1)])
        self.assertEqual(now[("pp", 3)], self.expected["records"][("pp", 3)])
        self.assertIn("no readable outcome", self.error(1))
        self.reader = base.fake_reader
        self.assertEqual(self.main("--retry"), 0)
        self.assertEqual(self.state(self.scan), self.expected)

    def error(self, bpk_id: int) -> str:
        with contextlib.closing(sqlite3.connect(self.scan / "records-pass/runner.sqlite")) as db:
            return db.execute("SELECT error FROM failures WHERE bpk_id = ?", (bpk_id,)).fetchone()[0]

    # --- two writers

    def test_a_second_writer_started_while_one_is_working_is_refused_and_changes_nothing(self):
        started, go = os.pipe(), os.pipe()
        execute = self.execute

        calls = itertools.count()

        def held(run, command, env):
            if not next(calls):   # the first shard waits until the other writer has been refused
                os.write(started[1], b"x")
                os.read(go[0], 1)
            return execute(command, env)

        def body():
            with patch.object(archive.Run, "execute", held):
                return self.main()
        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                status = body()
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(status)
        try:
            os.read(started[0], 1)
            for arguments in ((), ("--lanes", 1), ("--plan",)):
                with self.assertRaises(SystemExit):
                    self.main(*arguments)
            self.assertEqual(self.records(self.scan), self.old)
            self.assertEqual(self.fetches, [])
        finally:
            os.write(go[1], b"x")
            self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 0)
        self.assertEqual(self.state(self.scan), self.expected)
        self.assertEqual(self.unsynced(), [])

    def test_two_lanes_working_at_once_give_the_records_of_one_machine(self):
        fake = self.colab()
        self.assertEqual(self.main("--lanes", 2, colab=fake), 0)
        self.assertEqual(self.state(self.scan), self.expected)
        self.assertEqual(fake.sessions, set())
        self.assertEqual(self.unsynced(), [])
        self.assertEqual(self.leftovers(), [])

    # --- big records

    def test_a_regulation_above_the_shard_size_goes_alone_locally_and_in_a_lane(self):
        mapping = self.repo / "data/mapping/pp/2001"
        mapping.mkdir(parents=True)
        for number in (1, 3):
            size = 300 * 2**20 if number == 1 else 1000
            (mapping / f"pp_{number}_2001.yaml").write_text(
                f"id: pp_{number}_2001\nbpk_id: {number}\narchive_url: https://archive.org/download/item/pp_{number}_2001.pdf\n"
                f"sha256: {SHA}\nbytes: {size}\n")
        for lanes in ((), ("--lanes", 1)):
            with self.subTest(lanes=lanes):
                self.reset()
                seen = []
                execute = self.execute

                def spy(run, command, env):
                    seen.append(command)
                    return execute(command, env)
                with patch.object(archive.Run, "execute", spy):
                    self.assertEqual(self.main(*lanes), 0)
                self.assertEqual(self.state(self.scan), self.expected)
                if not lanes:
                    self.assertEqual(len(seen), 3, "the 300 MiB regulation, the small one and the other directory")

    def test_a_record_file_of_more_than_256_megabytes_is_read_and_written_whole(self):
        pad = "x" * (257 * 2**20)
        record = base.make_record(5, [base.stale(1), base.scanned(2, base.TABLE, "Table")], file_id="pp_5_2001")
        record["files"][0]["sha256"] = SHA
        record["pad"] = pad
        self.write("pp", record)
        path = self.scan / "pp/regulations/5.json"
        self.assertGreater(path.stat().st_size, 256 * 2**20)
        del record
        self.assertEqual(self.main(), 0)
        self.assertGreater(path.stat().st_size, 256 * 2**20)
        written = json.loads(path.read_text())
        self.assertEqual(written["pad"], pad)
        self.assertIn("indra_tiny", written["files"][0]["pages"][0]["candidates"])
        self.assertIn(conversion.RULED, written["files"][0]["pages"][1]["candidates"])
        self.assertIn(page_facts.KEY, written["files"][0]["pages"][1])
        self.assertEqual(self.unsynced(), [])
        self.assertEqual(self.leftovers(), [])

    def reset(self):
        """Back to the records as they were before the pass, nothing else left over."""
        import shutil
        for name in (self.scan, self.work, self.base / "remote", self.base / "sessions.json"):
            if name.is_dir():
                shutil.rmtree(name)
            elif name.exists():
                name.unlink()
        shutil.copytree(self.base / "pristine", self.scan)
        self.fetches.clear()


if __name__ == "__main__":
    unittest.main()
