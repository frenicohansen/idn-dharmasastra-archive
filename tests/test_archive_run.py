import contextlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from idn_dharmasastra_archive.ocr.record import INDRA_VERSION, OFFICE_FORMATS, conversion_header
from idn_dharmasastra_archive.ocr.run import archive_run as run
from idn_dharmasastra_archive.ocr.sources import select_mappings

SHA = "a" * 64


def write_mapping(mapping: Path, jenis: str, year: int, number: int, bpk_id: int, size: int = 1000) -> str:
    file_id = f"{jenis.replace('-', '_')}_{number}_{year}"
    path = mapping / jenis / str(year) / f"{file_id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"id: {file_id}\nbpk_id: {bpk_id}\narchive_url: https://archive.org/download/item/{file_id}.pdf\n"
                    f"sha256: {SHA}\nbytes: {size}\n")
    return path.relative_to(mapping).as_posix()


def write_ledger(directory: Path, *bpk_ids: int, status: str = "auto_accepted") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(directory / "state.sqlite") as db:
        db.execute("CREATE TABLE regulations(bpk_id, status, pages_total, tier1, tier2, tier3_merged,"
                   " tier3_queued, failed, updated_at)")
        db.executemany("INSERT INTO regulations VALUES(?, ?, 3, 3, 0, 0, 0, 0, '2026-01-01T00:00:00+00:00')",
                       [(bpk_id, status) for bpk_id in bpk_ids])
    db.close()


class Tree(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "repo"
        self.mapping = self.repo / "data/mapping"
        self.out = self.base / "out"


class SelectionTests(Tree):
    def test_order_and_exclusions(self):
        write_mapping(self.mapping, "perda", 1999, 1, 1)
        write_mapping(self.mapping, "perda", 2000, 2, 2)
        write_mapping(self.mapping, "perda", 2001, 3, 3)
        write_mapping(self.mapping, "peraturan-menteri-x", 2022, 4, 4)
        write_mapping(self.mapping, "uu", 2019, 5, 5)
        write_mapping(self.mapping, "perpres", 2020, 6, 6)
        write_mapping(self.mapping, "perpres", 2021, 7, 7)
        write_mapping(self.mapping, "pp", 2018, 8, 8)           # recorded elsewhere
        write_mapping(self.mapping, "pp", 2017, 9, 9)           # recorded as incomplete
        write_mapping(self.mapping, "pp", 2016, 10, 10)         # only a hidden backup records it
        write_mapping(self.mapping, "pp", 2015, 11, 11)         # held out by file id
        write_mapping(self.mapping, "pp", 2014, 12, 12)         # held out by BPK id
        write_ledger(self.base / "dharmasastra-out/pp", 8)
        write_ledger(self.base / "dharmasastra-out/uu-perppu", 9, status="incomplete")
        write_ledger(self.base / "dharmasastra-out/.backup/pp", 10)
        index, held = run.build_index(self.mapping, {"pp_11_2015"})
        held.add(12)
        recorded = set(run.scan_records(self.base / "dharmasastra-out"))
        self.assertEqual(recorded, {8, 9})
        chosen = run.candidates(index, recorded, held)
        self.assertEqual(list(chosen), ["perpres", "uu", "pp", "peraturan-menteri-x", "perda"])
        self.assertEqual([reg.bpk_id for reg in chosen["perpres"]], [7, 6])  # newest year first
        self.assertEqual([reg.bpk_id for reg in chosen["pp"]], [10])
        self.assertEqual([reg.bpk_id for reg in chosen["perda"]], [3, 2, 1])  # newest year first

    def test_perda_converted_by_the_old_backlog_is_not_planned_again(self):
        for number, year in enumerate((1999, 2000, 2001), 1):
            write_mapping(self.mapping, "perda", year, number, number)
        write_ledger(self.base / "dharmasastra-out/perda-historical/batch-001", 1)
        index, held = run.build_index(self.mapping, set())
        recorded = set(run.scan_records(self.base / "dharmasastra-out"))
        self.assertEqual(recorded, {1})
        chosen = run.candidates(index, recorded, held)
        self.assertEqual([reg.bpk_id for reg in chosen["perda"]], [3, 2])

    def test_multi_file_regulation_is_one_entry_with_summed_size(self):
        first = write_mapping(self.mapping, "pp", 2010, 1, 5, size=100)
        write_mapping(self.mapping, "pp", 2010, 2, 5, size=250)
        index, _ = run.build_index(self.mapping, set())
        self.assertEqual(len(index), 1)
        self.assertEqual((index[5].path, index[5].size), (first, 350))


class BatchTests(Tree):
    def test_saved_batches_survive_a_restart(self):
        for number in range(1, 6):
            write_mapping(self.mapping, "pp", 2000 + number, number, number)
        index, _ = run.build_index(self.mapping, set())
        first = list(run.batches(self.out, "pp", run.candidates(index, set(), set())["pp"], 2))
        self.assertEqual([len(paths) for _, paths in first], [2, 2, 1])
        # Restart after bpk 5 was recorded and newer regulations appeared: nothing saved moves.
        write_mapping(self.mapping, "pp", 2030, 6, 6)
        index, _ = run.build_index(self.mapping, set())
        again = list(run.batches(self.out, "pp", run.candidates(index, {5}, set())["pp"], 2))
        self.assertEqual(again[:3], first)
        self.assertEqual(again[3], (4, [index[6].path]))
        self.assertEqual((self.out / "pp/batch-004/mappings.txt").read_text(), f"{index[6].path}\n")

    def test_shards_stop_at_the_byte_cap_and_the_count_cap(self):
        big = [run.Regulation(number, f"{number}", "pp", 2000, run.SHARD_BYTES // 2 + 1) for number in range(3)]
        self.assertEqual(len(run.take_shard(big, 10)), 1)
        small = [run.Regulation(number, f"{number}", "pp", 2000, None) for number in range(40)]
        self.assertEqual(len(run.take_shard(small, 40)), run.SHARD_REGULATIONS)
        self.assertEqual(len(run.take_shard(small, 3)), 3)


class NetworkTests(Tree):
    def setUp(self):
        super().setUp()
        for number in (1, 2):
            write_mapping(self.mapping, "pp", 2000, number, number)
        self.index, _ = run.build_index(self.mapping, set())
        self.shard = [self.index[1], self.index[2]]
        self.runner = run.Run(self.repo, self.out, self.base / "work", self.base, batch_size=10)
        self.addCleanup(self.runner.db.close)
        self.batch = self.out / "pp/batch-001"
        self.batch.mkdir(parents=True)
        scratch = patch.object(run, "SCRATCH_BYTES", 1)
        scratch.start()
        self.addCleanup(scratch.stop)

    def convert(self, command, env):
        """Stand in for tiered-laws: one record per listed mapping, then a fresh queue."""
        listing = Path(command[command.index("--mapping-list") + 1]).read_text().split()
        (self.batch / "regulations").mkdir(exist_ok=True)
        for path in listing:  # fixtures name file pp_<n>_2000 after BPK id <n>
            (self.batch / "regulations" / f"{Path(path).stem.split('_')[1]}.json").write_text('{"status": "auto_accepted"}')
        (self.batch / "tier3_queue.json").write_text("[]")
        return 0

    def test_unreachable_archive_records_nothing_and_charges_nothing(self):
        with patch.object(run, "source_file", side_effect=URLError("down")), \
                patch.object(run.Run, "reachable", return_value=False), \
                patch.object(run.Run, "execute") as execute, patch.object(run, "OUTAGE_WAITS", ()):
            with self.assertRaises(run.NetworkDown):
                self.runner.process(self.batch, self.shard)
        execute.assert_not_called()
        self.assertEqual(run.read_directory(self.batch), {})
        self.assertEqual(self.runner.attempts(), {})

    def test_stage_uses_office_suffixes_and_reuses_the_finished_pdf(self):
        reg = self.shard[0]
        mapping = self.mapping / reg.path
        pdf_id = mapping.stem
        for part, fmt in enumerate(sorted(OFFICE_FORMATS | {"zip"}), 2):
            file_id = f"{pdf_id}_{part}"
            mapping.with_name(f"{file_id}.yaml").write_text(
                mapping.read_text().replace(pdf_id, file_id).replace(".pdf", f".{fmt}"))
        entries = select_mappings([mapping])[reg.bpk_id]
        saved = self.batch / "regulations"
        saved.mkdir()
        header = conversion_header(reg.bpk_id, f"indra-ocr {INDRA_VERSION}")
        (saved / f"{reg.bpk_id}.json").write_text(json.dumps({
            **header, "files": [{**entries[0], "status": "processed"}],
        }))
        local = self.base / "originals"
        local.mkdir()
        original = self.base / "original"
        original.touch()
        with patch.object(run, "source_file", return_value=original) as source:
            groups = self.runner.stage(self.batch, [reg], local, self.base / "cache", {})
        self.assertEqual(groups, {reg.bpk_id: entries})
        self.assertEqual({path.suffix[1:] for path in local.iterdir()}, OFFICE_FORMATS)
        self.assertTrue(all(path.resolve() == original for path in local.iterdir()))
        self.assertEqual(source.call_count, len(OFFICE_FORMATS))

    def test_stage_defers_office_on_an_unequipped_worker(self):
        reg = self.shard[0]
        mapping = self.mapping / reg.path
        mapping.write_text(mapping.read_text().replace(".pdf", ".doc"))
        self.runner.office_unavailable = "Office deferred to local conversion because Colab lacks libreoffice, bwrap"
        failures = {}
        with patch.object(run, "source_file") as source:
            self.runner.stage(self.batch, [reg], self.base / "originals", self.base / "cache", failures)
        source.assert_not_called()
        self.assertEqual(failures, {reg.bpk_id: self.runner.office_unavailable})

    def test_one_unfetchable_source_is_counted_and_the_rest_converted(self):
        def fetch(entry, local, cache, fetch_flag):
            if entry["bpk_id"] == 2:
                raise URLError("reset")
            path = self.base / "original.pdf"
            path.write_bytes(b"%PDF")
            return path

        with patch.object(run, "source_file", side_effect=fetch), \
                patch.object(run.Run, "reachable", return_value=True), \
                patch.object(run.Run, "execute", side_effect=self.convert):
            self.runner.process(self.batch, self.shard)
        self.assertEqual(set(run.read_directory(self.batch)), {1})
        self.assertEqual(self.runner.attempts(), {2: 1})
        self.assertEqual([reg.bpk_id for reg in self.runner.unfinished(self.batch, self.shard)], [2])
        for _ in range(run.MAX_ATTEMPTS - 1):
            with patch.object(run, "source_file", side_effect=fetch), \
                    patch.object(run.Run, "reachable", return_value=True), \
                    patch.object(run.Run, "execute", side_effect=self.convert):
                self.runner.process(self.batch, [self.index[2]])
        self.assertEqual(self.runner.unfinished(self.batch, self.shard), [])  # abandoned, still unrecorded
        self.assertEqual(set(run.read_directory(self.batch)), {1})

    def test_incomplete_records_are_retried_until_attempts_run_out(self):
        write_ledger(self.batch, 1, 2)
        (self.batch / "regulations").mkdir()
        for bpk_id in (1, 2):
            (self.batch / "regulations" / f"{bpk_id}.json").write_text("{}")
        with contextlib.closing(sqlite3.connect(self.batch / "state.sqlite")) as db, db:
            db.execute("UPDATE regulations SET status = 'incomplete' WHERE bpk_id = 1")
        self.assertEqual([reg.bpk_id for reg in self.runner.unfinished(self.batch, self.shard)], [1])
        for _ in range(run.MAX_ATTEMPTS):
            self.runner.fail(self.index[1], "render failed")
        self.assertEqual(self.runner.unfinished(self.batch, self.shard), [])

    def test_a_full_scratch_waits_and_charges_nothing(self):
        full = [OSError(run.errno.EDQUOT, "quota"), None]
        with patch.object(run.os, "posix_fallocate", side_effect=full) as reserve, \
                patch.object(self.runner.stop, "wait", return_value=False) as wait:
            self.runner.await_scratch()
        self.assertEqual((reserve.call_count, wait.call_count), (2, 1))
        self.assertEqual(self.runner.attempts(), {})

    def test_a_finished_batch_names_what_is_missing_and_holds_only_records(self):
        (self.batch / "regulations").mkdir()
        (self.batch / "regulations/1.json").write_text('{"status": "auto_accepted"}')
        for _ in range(run.MAX_ATTEMPTS):
            self.runner.fail(self.index[2], "not found")
        with patch.object(run.Run, "execute", side_effect=AssertionError("nothing is left to run")):
            self.assertTrue(self.runner.run_batch("pp", 1, [self.index[1], self.index[2]]))
        summary = json.loads((self.batch / "complete").read_text())
        self.assertEqual((summary["regulations"], summary["abandoned"], summary["incomplete"]), (1, [2], []))
        self.assertEqual(sorted(path.name for path in self.batch.iterdir()), ["complete", "regulations"])


if __name__ == "__main__":
    unittest.main()
