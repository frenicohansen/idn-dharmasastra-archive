import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from idn_dharmasastra_archive.ocr.convert import summarize
from idn_dharmasastra_archive.ocr.run import archive_run as archive
from idn_dharmasastra_archive.ocr.run import colab_run as colab
from idn_dharmasastra_archive.ocr.record import INDRA_VERSION, conversion_header
from idn_dharmasastra_archive.ocr.sources import select_mappings

from test_archive_run import Tree, write_mapping


def make_record(entries: list[dict]) -> dict:
    record = {**conversion_header(entries[0]["bpk_id"], f"indra-ocr {INDRA_VERSION}"),
              "files": [{**entry, "page_count": 2, "status": "processed", "outline": [], "table_links": [],
                         "pages": [{"page": number, "tier": 1, "status": "auto_accepted", "selected_engine": "poppler",
                                    "blocks": [], "candidates": {}, "quality": {}}
                                   for number in (1, 2)]} for entry in entries]}
    summarize(record)
    return record


def archive_of(members: dict[str, bytes], **special: tarfile.TarInfo) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = special.get(name) or tarfile.TarInfo(name)
            info.size = len(data) if info.isfile() else 0
            tar.addfile(info, io.BytesIO(data) if info.isfile() else None)
    return buffer.getvalue()


class FakeColab:
    """The colab CLI with the session side run in this process: ``remote`` on a scratch directory."""

    def __init__(self, base: Path, units: float = 193.0):
        self.base, self.units = base, units
        self.sessions: set[str] = set()
        self.history: list[tuple[str, str]] = []
        self.uploads: dict[str, Path] = {}
        self.die_during_unit = 0
        self.refuse_new = 0
        self.unreachable = 0
        self.garble = None

    def terminate(self):
        pass

    def balance(self):
        return self.units

    def new(self, name):
        self.history.append(("new", name))
        if self.refuse_new:
            self.refuse_new -= 1
            raise colab.ColabError("no capacity")
        self.sessions.add(name)

    def stop(self, name):
        self.history.append(("stop", name))
        if name not in self.sessions:
            raise colab.ColabError("Session not found.")
        self.sessions.discard(name)

    def upload(self, local, remote, name):
        if name not in self.sessions:
            raise colab.ColabError("session is gone")
        target = self.base / "remote" / name / Path(remote).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(local).read_bytes())

    def download(self, remote, local, name):
        Path(local).write_bytes((self.base / "remote" / name / Path(remote).name).read_bytes())

    def run(self, name, command):
        if name not in self.sessions:
            raise colab.ColabError("session is gone")
        if command == colab.SETUP:
            return "COLAB-EXIT 0\n"
        if self.die_during_unit:
            self.die_during_unit -= 1
            self.sessions.discard(name)
            raise colab.ColabError("kernel died")
        if self.unreachable:
            self.unreachable -= 1
            return f"COLAB-EXIT {archive.EXIT_NETWORK}\n"
        remote = self.base / "remote" / name
        repo = remote / "r"
        with tarfile.open(remote / "unit.tgz") as tar:
            tar.extractall(repo, filter="data")
        code = colab.remote(repo / "unit.json", remote / "result.tgz", remote / "scratch")
        if self.garble:
            (remote / "result.tgz").write_bytes(self.garble)
        return f"COLAB-EXIT {code}\n"


class UploadTests(unittest.TestCase):
    def test_a_large_file_goes_in_parts_and_a_failed_part_is_sent_again(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(colab, "PART_BYTES", 10):
            local, remote = Path(directory) / "code.tgz", Path(directory) / "session" / "code.tgz"
            remote.parent.mkdir()
            local.write_bytes(bytes(range(35)))
            sent, failures = [], [1]

            def call(command, source, target, *_, timeout):
                sent.append((Path(target).name, Path(source).stat().st_size))
                if len(sent) in failures:
                    raise colab.ColabError("the write operation timed out")
                Path(target).write_bytes(Path(source).read_bytes())

            def run(name, command):
                return f"COLAB-EXIT {subprocess.run(['bash', '-c', command]).returncode}\n"

            client = colab.Colab()
            with patch.object(client, "call", call), patch.object(client, "run", run):
                client.upload(local, str(remote), "lane")
                self.assertEqual([10, 10, 10, 10, 5], [size for _, size in sent])
                self.assertEqual(local.read_bytes(), remote.read_bytes())
                self.assertEqual([remote], list(remote.parent.iterdir()))
                sent.clear()
                failures[:] = [1, 2, 3]
                with self.assertRaises(colab.ColabError):
                    client.upload(local, str(remote), "lane")


class DriverTests(Tree):
    def setUp(self):
        super().setUp()
        for number in (1, 2, 3):
            write_mapping(self.mapping, "perda", 2005, number, number)
        write_mapping(self.mapping, "uu", 2005, 4, 4)
        self.index, _ = archive.build_index(self.mapping, set())
        self.runner = archive.Run(self.repo, self.out, self.base / "work", self.base, batch_size=10,
                                  owned=colab.owns)
        self.addCleanup(self.runner.db.close)
        self.fake = FakeColab(self.base)
        self.bundle = self.base / "code.tgz"
        self.bundle.write_bytes(b"code")
        self.driver = colab.Driver(self.runner, self.fake, self.bundle, 1)
        self.driver.start(self.index, set())
        self.fetch = lambda entry, local, cache, fetch: self.original
        self.original = self.base / "original.pdf"
        self.original.write_bytes(b"%PDF")
        self.finalized = []
        for patcher in (patch.object(archive, "MIN_FREE_BYTES", 0),
                        patch.object(archive, "SCRATCH_BYTES", 1), patch.object(colab, "BACKOFF", (0,)),
                        patch.object(archive, "source_file", lambda *args: self.fetch(*args)),
                        patch.object(archive.Run, "reachable", return_value=True),
                        patch.object(archive.Run, "execute", self.convert),
                        patch.object(archive.Run, "finalize", lambda _, batch, members: self.finalized.append(batch))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.batch = self.out / "perda/batch-001"

    def convert(self, command, env):
        """Stand in for tiered-laws: a record per listed mapping, then a fresh queue."""
        out = Path(command[command.index("--out") + 1])
        (out / "regulations").mkdir(parents=True, exist_ok=True)
        for line in Path(command[command.index("--mapping-list") + 1]).read_text().split():
            for bpk_id, entries in select_mappings([Path(line)]).items():
                (out / "regulations" / f"{bpk_id}.json").write_text(json.dumps(make_record(entries)))
        (out / "tier3_queue.json").write_text("[]")
        return 0

    def go(self):
        try:
            return self.driver.go()
        finally:
            self.driver.release()

    def test_each_jenis_has_one_owner(self):
        for jenis in ("perda", "qanun", "pergub", "perbup", "uu", "pp", "peraturan-menteri-keuangan"):
            self.assertNotEqual(colab.owns(jenis), archive.owner(False)(jenis), jenis)
            self.assertTrue(archive.owner(True)(jenis))
        local = archive.Run(self.repo, self.base / "local", self.base / "work", self.base, owned=archive.owner(False))
        self.addCleanup(local.db.close)
        self.assertEqual([jenis for jenis, _, _ in local.plan(self.index, set())], ["uu"])
        self.assertEqual([(jenis, [reg.bpk_id for reg in members]) for jenis, _, members in
                          self.runner.plan(self.index, set())], [("perda", [1, 2, 3])])

    def test_a_batch_is_converted_installed_and_finalized(self):
        self.assertTrue(self.go())
        self.assertEqual(set(archive.read_directory(self.batch)), {1, 2, 3})
        self.assertEqual(self.finalized, [self.batch])
        self.assertEqual(self.driver.pages, 6)
        self.assertEqual(self.fake.sessions, set())
        self.assertEqual(sum(1 for item in self.fake.history if item[0] == "new"), 1)

    def test_a_lost_session_is_replaced_and_the_unit_retried(self):
        self.fake.die_during_unit, self.fake.refuse_new = 1, 1
        self.assertTrue(self.go())
        self.assertEqual(set(archive.read_directory(self.batch)), {1, 2, 3})
        self.assertEqual(sum(1 for item in self.fake.history if item[0] == "new"), 3)   # refused, ok, replacement
        self.assertEqual(self.fake.sessions, set())
        self.assertEqual(self.runner.attempts(), {})

    def test_a_session_that_colab_ended_is_replaced(self):
        def stop(name, plain=self.fake.stop):
            try:
                plain(name)
            except colab.ColabError:
                raise colab.ColabError("https://colab.research.google.com/tun/m/unassign/x: Not | Found") from None

        self.fake.die_during_unit = 1
        with patch.object(self.fake, "stop", stop):
            self.assertTrue(self.go())
        self.assertEqual(sum(1 for item in self.fake.history if item[0] == "new"), 2)
        self.assertEqual(set(archive.read_directory(self.batch)), {1, 2, 3})

    def test_a_unit_that_kills_every_session_is_halved_and_then_charged(self):
        self.fake.die_during_unit = 99
        with patch.object(colab, "MAX_STRIKES", 99), patch.object(archive, "MAX_ATTEMPTS", 2), \
                patch.object(colab, "UNIT_REGULATIONS", 3):
            self.driver.run.stop.clear()
            lane = colab.Lane(self.driver, 1)
            members = [self.index[number] for number in (1, 2, 3)]
            while pending := self.driver.unfinished(self.batch, members):
                lane.unit(self.batch, pending[:lane.cap])
        self.assertEqual(lane.cap, 1)
        self.assertEqual(self.runner.attempts(), {1: 2, 2: 2, 3: 2})
        self.assertEqual(archive.read_directory(self.batch), {})

    def test_a_failed_download_is_charged_and_never_recorded(self):
        def fetch(entry, local, cache, fetch_flag):
            if entry["bpk_id"] == 2:
                raise URLError("reset")
            return self.original

        self.fetch = fetch
        self.assertTrue(self.go())
        self.assertEqual(set(archive.read_directory(self.batch)), {1, 3})
        self.assertFalse((self.batch / "regulations/2.json").exists())
        self.assertEqual(self.runner.attempts(), {2: archive.MAX_ATTEMPTS})
        self.assertEqual(self.finalized, [self.batch])

    def test_a_lane_waiting_for_a_session_leaves_when_no_batch_is_left(self):
        self.fake.refuse_new = 99
        self.driver.done = True
        self.assertTrue(self.go())
        self.assertEqual(self.fake.history, [])
        self.assertEqual(archive.read_directory(self.batch), {})

    def test_archive_unreachable_from_the_session_retries_without_charging(self):
        self.fake.unreachable = 2
        self.assertTrue(self.go())
        self.assertEqual(set(archive.read_directory(self.batch)), {1, 2, 3})
        self.assertEqual(self.runner.attempts(), {})
        self.assertEqual(self.fake.sessions, set())

    def test_one_bad_regulation_does_not_stop_the_run(self):
        run = self.fake.run

        def poisoned(name, command):
            if command == colab.UNIT:
                with tarfile.open(self.base / "remote" / name / "unit.tgz") as tar:
                    if any(reg["bpk_id"] == 1 for reg in json.load(tar.extractfile("unit.json"))):
                        self.fake.sessions.discard(name)
                        raise colab.ColabError("kernel died")
            return run(name, command)

        for number in range(5, 50):
            write_mapping(self.mapping, "perda", 2005, number, number)
        index, _ = archive.build_index(self.mapping, set())
        self.runner.batch_size = 100
        self.driver.start(index, set())
        with patch.object(self.fake, "run", poisoned):
            self.assertTrue(self.go())
        self.assertEqual(self.runner.attempts(), {1: archive.MAX_ATTEMPTS})
        self.assertEqual(archive.complete_records(self.batch), set(index) - {1, 4})

    def test_a_failed_setup_is_retried(self):
        run, failures = self.fake.run, [1]
        with patch.object(self.fake, "run", lambda name, command:
                          "COLAB-EXIT 1\n" if command == colab.SETUP and failures and failures.pop() else run(name, command)):
            self.assertTrue(self.go())
        self.assertEqual(archive.complete_records(self.batch), {1, 2, 3})

    def test_a_session_whose_stop_fails_is_stopped_later(self):
        stop, errors = self.fake.stop, [1, 1, 1]

        def flaky(name):
            if errors and name in self.fake.sessions:
                errors.pop()
                raise colab.ColabError("timed out")
            stop(name)

        with patch.object(self.fake, "stop", flaky):
            self.assertTrue(self.go())
        self.assertEqual(self.fake.sessions, set())

    def test_a_balance_that_stays_unreadable_stops_new_work(self):
        self.driver.afford()
        self.driver.checked -= colab.BALANCE_STALE + 1
        with patch.object(self.fake, "balance", side_effect=colab.ColabError("503")), self.assertRaises(colab.Broke):
            self.driver.afford()

    def test_low_balance_starts_nothing(self):
        self.fake.units = 169.9
        self.assertTrue(self.go())
        self.assertEqual(self.fake.history, [])
        self.assertTrue(self.driver.broke)

    def test_sessions_are_stopped_when_a_lane_crashes(self):
        with patch.object(colab.Lane, "install", side_effect=RuntimeError("boom")):
            self.assertFalse(self.go())
        self.assertEqual(self.fake.sessions, set())
        self.assertEqual(archive.read_directory(self.batch), {})


class ResultTests(Tree):
    def setUp(self):
        super().setUp()
        write_mapping(self.mapping, "perda", 2005, 1, 1)
        write_mapping(self.mapping, "perda", 2005, 2, 2)
        self.wanted = {bpk_id: entries for bpk_id in (1, 2)
                       for entries in select_mappings([self.mapping / f"perda/2005/perda_{bpk_id}_2005.yaml"]).values()
                       if entries[0]["bpk_id"] == bpk_id}
        self.records = {f"regulations/{bpk_id}.json": json.dumps(make_record(self.wanted[bpk_id])).encode()
                        for bpk_id in (1, 2)}
        self.path = self.base / "result.tgz"

    def read(self, data: bytes):
        self.path.write_bytes(data)
        return colab.read_result(self.path, self.wanted)

    def test_a_good_result(self):
        records, failures = self.read(archive_of({**self.records, "failures.json": b"[]"}))
        self.assertEqual(set(records), {1, 2})
        self.assertEqual(failures, [])

    def test_a_pageless_office_reading_is_a_complete_result(self):
        entry = self.wanted[1][0]
        entry.update(format="docx", archive_url=entry["archive_url"].removesuffix(".pdf") + ".docx")
        record = make_record([entry])
        record["files"][0]["page_count"] = None
        record["files"][0]["pages"] = record["files"][0]["pages"][:1]
        record["files"][0]["pages"][0]["source_page"] = None
        summarize(record)
        members = {**self.records, "regulations/1.json": json.dumps(record).encode(), "failures.json": b"[]"}
        records, _ = self.read(archive_of(members))
        self.assertEqual(set(records), {1, 2})

    def test_unsafe_archives_are_rejected(self):
        link = tarfile.TarInfo("regulations/1.json")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        folder = tarfile.TarInfo("regulations")
        folder.type = tarfile.DIRTYPE
        good = self.records["regulations/1.json"]
        for name, members, special in (
                ("traversal", {"../evil.json": b"{}"}, {}),
                ("nested traversal", {"regulations/../../evil.json": good}, {}),
                ("absolute", {"/tmp/evil.json": good}, {}),
                ("symlink", {"regulations/1.json": b""}, {"regulations/1.json": link}),
                ("directory", {"regulations": b""}, {"regulations": folder}),
                ("not a record name", {"regulations/x.json": good}, {}),
                ("unrequested id", {"regulations/9.json": good}, {}),
                ("record of another regulation", {"regulations/1.json": self.records["regulations/2.json"]}, {}),
                ("not json", {"regulations/1.json": b"nope"}, {}),
                ("bad failures", {"failures.json": b'[{"bpk_id": 7, "attempts": 1, "error": "x"}]'}, {}),
        ):
            with self.subTest(name), self.assertRaises(colab.ResultError):
                self.read(archive_of(members, **special))
        self.assertFalse((self.base.parent / "evil.json").exists())

    def test_missing_pages_and_missing_outcomes_are_rejected(self):
        short = json.loads(self.records["regulations/1.json"])
        short["files"][0]["pages"].pop()
        for name, members in (("page", {**self.records, "regulations/1.json": json.dumps(short).encode()}),
                              ("outcome", {"regulations/1.json": self.records["regulations/1.json"]})):
            with self.subTest(name), self.assertRaises(colab.ResultError):
                self.read(archive_of({**members, "failures.json": b"[]"}))

    def test_a_repaired_record_replaces_an_incomplete_one(self):
        runner = archive.Run(self.repo, self.out, self.base / "work", self.base, owned=colab.owns)
        self.addCleanup(runner.db.close)
        lane = colab.Lane(colab.Driver(runner, FakeColab(self.base), self.base / "code.tgz", 1), 1)
        unit = [archive.Regulation(1, "perda/2005/perda_1_2005.yaml", "perda", 2005, 1000)]
        batch, wanted = self.out / "perda/batch-001", {1: self.wanted[1]}
        broken = json.loads(self.records["regulations/1.json"])
        broken["files"][0]["pages"][0]["status"] = "failed"
        summarize(broken)
        for record, pending in ((broken, [1]), (make_record(self.wanted[1]), [])):
            self.path.write_bytes(archive_of({"regulations/1.json": json.dumps(record).encode(), "failures.json": b"[]"}))
            lane.install(batch, unit, wanted, self.path)
            self.assertEqual([reg.bpk_id for reg in runner.unfinished(batch, unit)], pending)

    def test_oversize_member_is_rejected(self):
        with patch.object(colab, "MAX_MEMBER_BYTES", 10), self.assertRaises(colab.ResultError):
            self.read(archive_of(self.records))

    def test_an_interrupted_transfer_installs_nothing(self):
        whole = archive_of({**self.records, "failures.json": b"[]"})
        for cut in (len(whole) // 3, len(whole) - 20):
            with self.subTest(cut=cut), self.assertRaises(colab.ResultError):
                self.read(whole[:cut])
        self.assertEqual(archive.read_directory(self.base / "batch"), {})

    def test_install_rejects_the_whole_result_before_writing_anything(self):
        runner = archive.Run(self.repo, self.out, self.base / "work", self.base, owned=colab.owns)
        self.addCleanup(runner.db.close)
        driver = colab.Driver(runner, FakeColab(self.base), self.base / "code.tgz", 1)
        lane = colab.Lane(driver, 1)
        unit = [archive.Regulation(1, "perda/2005/perda_1_2005.yaml", "perda", 2005, 1000),
                archive.Regulation(2, "perda/2005/perda_2_2005.yaml", "perda", 2005, 1000)]
        batch = self.out / "perda/batch-001"
        # the second record is swapped for another regulation's: nothing may be installed
        self.path.write_bytes(archive_of({"regulations/1.json": self.records["regulations/1.json"],
                                          "regulations/2.json": self.records["regulations/1.json"]}))
        with self.assertRaises(colab.Lost):
            lane.install(batch, unit, self.wanted, self.path)
        self.assertEqual(archive.read_directory(batch), {})
        self.assertEqual(list(batch.glob("**/*.json*")), [])
        self.path.write_bytes(archive_of({**self.records, "failures.json": b"[]"}))
        self.assertEqual(lane.install(batch, unit, self.wanted, self.path), 4)
        self.assertEqual(set(archive.read_directory(batch)), {1, 2})
        self.assertEqual(list((batch / "regulations").glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
