"""Convert every mapped regulation that no earlier run recorded, unattended and resumable.

``uv run python -m idn_dharmasastra_archive.ocr.run.archive_run`` walks the jenis in a fixed order, cuts each
into batches of regulations (saved to disk when planned, so a restart never re-plans them) and each batch
into shards whose originals fit scratch. A shard downloads its originals, runs ``tiered-laws local --resume``
and drops the originals. A finished batch is exported and indexed.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import http.client
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen

import yaml

from ...build_release import Loader
from ..record import INDRA_VERSION, conversion_header, reusable
from ..sources import select_mappings, source_file

BATCH_REGULATIONS = 250
SHARD_REGULATIONS = 16
SHARD_BYTES = 256 * 2**20
MAX_ATTEMPTS = 3
SCRATCH_BYTES = 2**30
MIN_FREE_BYTES = 5 * 10**9
OUTAGE_WAITS = (60, 300, 900)
ESTIMATED_PAGES = 2_000_000
EXIT_NETWORK = 75
NATIONAL = ("perpres", "keputusan-presiden-keppres", "instruksi-presiden-inpres", "undang-undang-darurat",
            "uu", "pp", "perppu")
REGIONAL = ("perda", "qanun", "pergub", "perbup")
RECORD_STEM = re.compile(r"(\d+)\.json")


class Stop(Exception):
    """SIGTERM or SIGINT arrived. State on disk is consistent, a rerun resumes."""


class LowDisk(Exception):
    pass


class NetworkDown(Exception):
    pass


@dataclass(frozen=True)
class Regulation:
    bpk_id: int
    path: str  # relative to data/mapping
    jenis: str
    year: int
    size: int | None  # bytes of all its originals, None when any is unknown


class Row(NamedTuple):
    status: str
    pages: int
    tier1: int
    tier2: int
    tier3_merged: int
    tier3_queued: int
    failed: int
    updated_at: str


def log(message: str) -> None:
    print(message, flush=True)


def jenis_order(jenis: str) -> tuple[int, int, str]:
    if jenis in NATIONAL:
        return 0, NATIONAL.index(jenis), jenis
    if jenis in REGIONAL:
        return 2, REGIONAL.index(jenis), jenis
    return 1, 0, jenis


# --- mapping and what is already recorded ---------------------------------------------------------------------

def build_index(mapping: Path, held_files: set[str]) -> tuple[dict[int, Regulation], set[int]]:
    """Every regulation under ``mapping/<jenis>/<year>/``, and the BPK ids a held-out file belongs to."""
    index: dict[int, Regulation] = {}
    held: set[int] = set()
    for path in sorted(mapping.glob("*/*/*.yaml")):
        try:
            entry = yaml.load(path.read_text(encoding="utf-8"), Loader)
            bpk_id = entry["bpk_id"]
            if type(bpk_id) is not int:
                raise TypeError("bpk_id")
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            log(f"Unreadable mapping {path}: {exc!r}")
            continue
        if path.stem in held_files:
            held.add(bpk_id)
        size = entry.get("bytes")
        size = size if type(size) is int else None
        known = index.get(bpk_id)
        if known:
            index[bpk_id] = replace(known, size=None if None in (known.size, size) else known.size + size)
        else:
            year = path.parent.name
            index[bpk_id] = Regulation(bpk_id, path.relative_to(mapping).as_posix(), path.parent.parent.name,
                                       int(year) if year.isdigit() else 0, size)
    return index, held


def load_index(repo: Path) -> tuple[dict[int, Regulation], set[int]]:
    """``build_index`` of the repository's mapping, with the held-out evaluation pages marked."""
    evaluation = json.loads((repo / "docs/examples/unseen-full-page-eval.json").read_text())["cases"]
    index, held = build_index(repo / "data/mapping", {case["file_id"] for case in evaluation})
    return index, held | {case["bpk_id"] for case in evaluation}


def read_directory(directory: Path) -> dict[int, Row]:
    """Regulations one output directory records: its ledger rows plus records the ledger lacks."""
    rows: dict[int, Row] = {}
    for item in os.scandir(directory / "regulations") if (directory / "regulations").is_dir() else ():
        match = RECORD_STEM.fullmatch(item.name)
        if match:
            rows[int(match[1])] = Row("unknown", 0, 0, 0, 0, 0, 0, "")
    state = directory / "state.sqlite"
    if state.is_file():
        try:
            with contextlib.closing(sqlite3.connect(f"{state.as_uri()}?mode=ro", uri=True, timeout=30)) as db:
                for row in db.execute("SELECT bpk_id, status, pages_total, tier1, tier2, tier3_merged,"
                                      " tier3_queued, failed, updated_at FROM regulations"):
                    rows[row[0]] = Row(*row[1:])
        except sqlite3.Error as exc:
            log(f"Ledger {state} unreadable, using its record files only: {exc}")
    return rows


def complete_records(batch: Path) -> set[int]:
    """Regulations of ``batch`` whose record file is there and whole. A failed page leaves a record ``incomplete``."""
    done = set()
    for bpk_id, row in read_directory(batch).items():
        path = batch / "regulations" / f"{bpk_id}.json"
        status = row.status
        if status == "unknown":  # written, but the ledger has not seen it
            try:
                status = json.loads(path.read_text(encoding="utf-8"))["status"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if status != "incomplete" and path.is_file():
            done.add(bpk_id)
    return done


def record_directories(*roots: Path) -> list[Path]:
    """Output directories with a state.sqlite below ``roots``, hidden directories skipped."""
    found: dict[Path, None] = {}
    for root in roots:
        for here, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if not name.startswith(".") and name != "regulations"]
            if "state.sqlite" in files:
                found.setdefault(Path(here).resolve())
    return list(found)


def scan_records(*roots: Path) -> dict[int, Row]:
    """Everything recorded under any state.sqlite below ``roots``, hidden directories skipped."""
    rows: dict[int, Row] = {}
    for directory in record_directories(*roots):
        rows.update(read_directory(directory))
    return rows


# --- selection and batches ---------------------------------------------------------------------------------------

def candidates(index: dict[int, Regulation], recorded: set[int], held: set[int]) -> dict[str, list[Regulation]]:
    """Unrecorded regulations by jenis in processing order, newest year first."""
    chosen: dict[str, list[Regulation]] = defaultdict(list)
    for reg in index.values():
        if reg.bpk_id in recorded or reg.bpk_id in held:
            continue
        chosen[reg.jenis].append(reg)
    return {jenis: sorted(chosen[jenis], key=lambda reg: (-reg.year, reg.path))
            for jenis in sorted(chosen, key=jenis_order)}


def saved_batches(root: Path, jenis: str) -> list[tuple[int, list[str]]]:
    found = []
    for listing in (root / jenis).glob("batch-*/mappings.txt"):
        number = listing.parent.name.removeprefix("batch-")
        if number.isdigit():
            found.append((int(number), listing.read_text(encoding="utf-8").split()))
    return sorted(found)


def batches(root: Path, jenis: str, pending: list[Regulation], size: int) -> Iterator[tuple[int, list[str]]]:
    """Saved batches of ``jenis`` first, then new ones cut from ``pending`` and saved before they are used."""
    saved = saved_batches(root, jenis)
    taken = {path for _, paths in saved for path in paths}
    yield from saved
    fresh = [reg.path for reg in pending if reg.path not in taken]
    number = saved[-1][0] if saved else 0
    for start in range(0, len(fresh), size):
        number += 1
        directory = root / jenis / f"batch-{number:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        listing = directory / "mappings.txt"
        paths = fresh[start:start + size]
        write_atomic(listing, "".join(f"{path}\n" for path in paths))
        yield number, paths


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def owner(regional: bool) -> Callable[[str], bool]:
    """The jenis this runner converts: all of them with ``--regional``, else all but the Colab driver's."""
    return lambda jenis: regional or jenis not in REGIONAL


def take_shard(pending: list[Regulation], limit: int, cap: int = SHARD_REGULATIONS) -> list[Regulation]:
    """Leading regulations of ``pending`` within the count cap and, where sizes are known, the byte cap."""
    shard, total = [], 0
    for reg in pending[:min(limit, cap)]:
        if shard and reg.size is not None and total + reg.size > SHARD_BYTES:
            break
        shard.append(reg)
        total += reg.size or 0
    return shard


# --- the run ------------------------------------------------------------------------------------------------------------

class Run:
    def __init__(self, repo: Path, root: Path, work: Path, scan: Path, *, limit: int | None = None,
                 batch_size: int = BATCH_REGULATIONS, owned: Callable[[str], bool] = lambda jenis: True,
                 workers: int = 4, shard: int = SHARD_REGULATIONS):
        """``owned`` picks the jenis this run converts, so that two runs never share a regulation. ``workers`` and
        ``shard`` size one ``tiered-laws`` call."""
        self.repo, self.root, self.work, self.scan = repo, root, work, scan
        self.mapping = repo / "data/mapping"
        self.limit, self.batch_size = limit, batch_size
        self.owned, self.workers, self.shard = owned, workers, shard
        self.attempted = 0
        self.stop = threading.Event()
        self.child: subprocess.Popen | None = None
        root.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "runner.sqlite", isolation_level=None, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS failures(bpk_id INTEGER PRIMARY KEY, jenis TEXT NOT NULL,"
                        " attempts INTEGER NOT NULL, error TEXT NOT NULL, at TEXT NOT NULL)")

    def request_stop(self) -> None:
        self.stop.set()
        if self.child:
            with contextlib.suppress(OSError):
                self.child.terminate()

    def room(self) -> int:
        return sys.maxsize if self.limit is None else self.limit - self.attempted

    def attempts(self) -> dict[int, int]:
        return dict(self.db.execute("SELECT bpk_id, attempts FROM failures"))

    def fail(self, reg: Regulation, error: str) -> None:
        log(f"Failed {reg.jenis} {reg.bpk_id}: {error}")
        self.db.execute(
            "INSERT INTO failures VALUES(?, ?, 1, ?, ?) ON CONFLICT(bpk_id) DO UPDATE SET"
            " attempts = attempts + 1, error = excluded.error, at = excluded.at",
            (reg.bpk_id, reg.jenis, error[-500:], datetime.now(timezone.utc).isoformat()))

    def check(self) -> None:
        if self.stop.is_set():
            raise Stop
        probe = self.root
        while not probe.exists():
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        if free < MIN_FREE_BYTES:
            raise LowDisk(f"Only {free / 1e9:.1f} GB free on the output filesystem, below the "
                          f"{MIN_FREE_BYTES / 1e9:.0f} GB floor. Free some space, then rerun to resume.")

    def plan(self, index: dict[int, Regulation], held: set[int]) -> Iterator[tuple[str, int, list[Regulation]]]:
        """Batches of the owned jenis in processing order. New ones are saved to disk as they are cut."""
        wanted = candidates(index, set(scan_records(self.scan, self.root)), held)
        by_path = {reg.path: reg for reg in index.values()}
        names = {path.parent.parent.name for path in self.root.glob("*/batch-*/mappings.txt")}
        for jenis in sorted(names | set(wanted), key=jenis_order):
            if self.owned(jenis):
                for number, paths in batches(self.root, jenis, wanted.get(jenis, []), self.batch_size):
                    yield jenis, number, [by_path[path] for path in paths if path in by_path]

    def go(self, index: dict[int, Regulation], held: set[int]) -> None:
        for jenis, number, members in self.plan(index, held):
            if self.room() <= 0 or not self.run_batch(jenis, number, members):
                return

    def batch_dir(self, jenis: str, number: int) -> Path:
        return self.root / jenis / f"batch-{number:03d}"

    def complete(self, batch: Path) -> bool:
        return (batch / "complete").is_file()

    def recorded(self, batch: Path) -> set[int]:
        """Regulations of ``batch`` whose work is done."""
        return complete_records(batch)

    def run_batch(self, jenis: str, number: int, members: list[Regulation]) -> bool:
        """False when ``--limit`` stopped the batch before it was finished."""
        batch = self.batch_dir(jenis, number)
        if self.complete(batch):
            return True
        log(f"{jenis} batch-{number:03d}: {len(members)} regulations")
        if not self.convert_batch(batch, members):
            return False
        self.finalize(batch, members)
        return True

    def convert_batch(self, batch: Path, members: list[Regulation]) -> bool:
        """Convert the members that have no record and attempts left. False when ``--limit`` stopped it early."""
        while pending := self.unfinished(batch, members):
            if self.room() <= 0:
                return False
            while pending and self.room() > 0:
                self.check()
                shard = take_shard(pending, self.room(), self.shard)
                pending = pending[len(shard):]
                self.attempted += len(shard)
                self.process(batch, shard)
                log(f"{batch.parent.name} {batch.name}: {len(read_directory(batch))}/{len(members)} recorded")
        return True

    def await_scratch(self) -> None:
        """Wait until scratch can take a shard. Reserving the space also sees a tmpfs user quota, free space does not."""
        while True:
            try:
                with tempfile.TemporaryFile(dir=self.work) as probe:
                    os.posix_fallocate(probe.fileno(), 0, SCRATCH_BYTES)
                return
            except OSError as exc:
                if exc.errno not in {errno.ENOSPC, errno.EDQUOT}:
                    raise
                log(f"Scratch has less than {SCRATCH_BYTES / 2**30:.0f} GiB left, waiting: {exc}")
            if self.stop.wait(60):
                raise Stop

    def unfinished(self, batch: Path, members: list[Regulation]) -> list[Regulation]:
        """Members without a complete record and with attempts left."""
        done, tries = self.recorded(batch), self.attempts()
        return [reg for reg in members if reg.bpk_id not in done and tries.get(reg.bpk_id, 0) < MAX_ATTEMPTS]

    def process(self, batch: Path, shard: list[Regulation]) -> None:
        failed: dict[int, str] = {}
        self.await_scratch()
        for wait in (*OUTAGE_WAITS, None):
            try:
                self.convert_with_retry(batch, shard, failed)
                break
            except NetworkDown:
                if wait is None:
                    raise
                log(f"archive.org unreachable, waiting {wait} s")
                if self.stop.wait(wait):
                    raise Stop from None
        recorded = self.recorded(batch)
        for reg in shard:
            if reg.bpk_id not in recorded:
                self.fail(reg, failed.get(reg.bpk_id, "no complete record was written"))

    def convert_with_retry(self, batch: Path, shard: list[Regulation], failed: dict[int, str]) -> None:
        try:
            return self.convert_shard(batch, shard, failed)
        except OSError as exc:
            if len(shard) == 1:
                log(f"Retrying {shard[0].bpk_id} after {exc}")
                try:
                    return self.convert_shard(batch, shard, failed)
                except OSError as again:
                    failed[shard[0].bpk_id] = str(again)
                    return
            log(f"Splitting {len(shard)} regulations after {exc}")
        middle = len(shard) // 2
        self.convert_with_retry(batch, shard[:middle], failed)
        self.convert_with_retry(batch, shard[middle:], failed)

    def convert_shard(self, batch: Path, shard: list[Regulation], failed: dict[int, str]) -> None:
        queue = batch / "tier3_queue.json"
        previous_queue = queue.stat().st_ino if queue.is_file() else None
        with tempfile.TemporaryDirectory(dir=self.work, prefix="archive-shard-") as directory:
            scratch = Path(directory)
            local = scratch / "originals"
            local.mkdir()
            groups = self.stage(batch, shard, local, scratch / "downloads", failed)
            if not groups:
                return
            manifest = scratch / "mappings.txt"
            manifest.write_text("".join(f"{self.mapping / reg.path}\n" for reg in shard if reg.bpk_id in groups))
            env = dict(os.environ, TMPDIR=str(scratch), PYTHONUNBUFFERED="1")
            code = self.execute(["tiered-laws", "local", "--mapping-list", str(manifest), "--resume",
                                 "--local-dir", str(local), "--workers", str(self.workers),
                                 "--cores", "2", "--out", str(batch)], env)
            fresh_queue = queue.is_file() and queue.stat().st_ino != previous_queue
            if code not in (0, 1) or not fresh_queue:
                raise OSError(f"tiered-laws exited {code} without writing a fresh queue")
        if code == 1:
            for bpk_id in groups:
                record = json.loads((batch / "regulations" / f"{bpk_id}.json").read_text())
                errors = [str(file.get(key, "")).lower() for file in record["files"] for key in ("error", "errors")]
                if any("disk quota exceeded" in text or "no space left on device" in text for text in errors):
                    raise OSError(f"Scratch storage exhausted while processing {bpk_id}")

    def stage(self, batch: Path, shard: list[Regulation], local: Path, cache: Path,
              failed: dict[int, str]) -> dict[int, list[dict]]:
        """Download the originals of ``shard``. Returns the regulations whose originals are all in place.

        A source that cannot be fetched keeps its regulation out of the conversion, so no record exists for
        it. If archive.org cannot be reached at all the failure is not charged to the regulation."""
        groups: dict[int, list[dict]] = {}
        for reg in shard:
            failed.pop(reg.bpk_id, None)
            try:
                groups.update(select_mappings([self.mapping / reg.path]))
            except (OSError, ValueError, yaml.YAMLError) as exc:
                failed[reg.bpk_id] = f"invalid mapping: {exc}"
        header = {bpk_id: conversion_header(bpk_id, f"indra-ocr {INDRA_VERSION}") for bpk_id in groups}
        wanted = [(bpk_id, entry) for bpk_id, entries in groups.items()
                  if reusable(batch / "regulations" / f"{bpk_id}.json", header[bpk_id], entries) is None
                  for entry in entries if entry["format"] == "pdf"]
        return self.download(wanted, groups, local, cache, failed)

    def download(self, wanted: list[tuple[int, dict]], groups: dict[int, list[dict]], local: Path, cache: Path,
                 failed: dict[int, str]) -> dict[int, list[dict]]:
        """Fetch and hash-check the sources in ``wanted``, ``(bpk_id, entry)`` pairs, into ``local`` as symlinks.

        Returns ``groups`` without the regulations that lost a source, each named in ``failed``."""

        def fetch(item: tuple[int, dict]) -> tuple[int, str | None]:
            bpk_id, entry = item
            error = None
            for _ in range(2):
                if self.stop.is_set():
                    raise Stop
                try:
                    path = source_file(entry, local, cache, True)
                    (local / f"{entry['id']}.pdf").symlink_to(path)
                    return bpk_id, None
                except OSError as exc:
                    if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                        raise
                    error = f"{entry['id']}: {exc!r}"
                except (ValueError, http.client.HTTPException) as exc:
                    error = f"{entry['id']}: {exc!r}"
            return bpk_id, error

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(fetch, wanted))
        broken = defaultdict(list)
        for bpk_id, error in results:
            if error:
                broken[bpk_id].append(error)
        if broken and not self.reachable():
            raise NetworkDown
        for bpk_id, errors in broken.items():
            failed[bpk_id] = "; ".join(errors)
            del groups[bpk_id]
        return groups

    def reachable(self) -> bool:
        try:
            with urlopen("https://archive.org", timeout=20):
                return True
        except (OSError, http.client.HTTPException):
            return False

    def execute(self, command: list[str], env: dict[str, str]) -> int:
        with subprocess.Popen(["uv", "run", *command], env=env, cwd=self.repo) as child:
            self.child = child
            try:
                code = child.wait()
            finally:
                self.child = None
        if self.stop.is_set():
            raise Stop
        return code

    def finalize(self, batch: Path, members: list[Regulation]) -> None:
        """Export and index a finished batch. Without ``complete`` the next start repeats this, not the OCR."""
        self.check()
        dataset, export, index = batch / "dataset", batch / "export", batch / "export/corpus.sqlite"
        have = read_directory(batch)
        chunks = 0
        if have:
            for command in (["build-dataset", str(dataset), str(batch)],
                            ["export-laws", str(dataset), "--out", str(export)],
                            ["search-laws", "build", str(export / "records.jsonl.gz"), "--out", str(index)]):
                code = self.execute(command, dict(os.environ))
                if code and not (command[0] == "build-dataset" and code == 1):   # 1: some regulation was left out
                    log(f"{command[0]} failed for {batch}. Its records are kept, the next start tries again.")
                    return
            with contextlib.closing(sqlite3.connect(f"{index.as_uri()}?mode=ro", uri=True)) as db:
                if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    log(f"Index integrity check failed for {batch}. The next start tries again.")
                    return
                chunks = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        pages = sum(row.pages for row in have.values())
        failed = sum(row.failed for row in have.values())
        abandoned = sorted(reg.bpk_id for reg in members if reg.bpk_id not in have)
        incomplete = sorted(set(have) - complete_records(batch))
        write_atomic(batch / "complete", json.dumps({"regulations": len(have), "pages": pages, "failed_pages": failed,
                                                      "chunks": chunks, "abandoned": abandoned,
                                                      "incomplete": incomplete}) + "\n")
        log(f"{batch.parent.name} {batch.name} indexed: {len(have)} regulations, {pages} pages, {chunks} chunks,"
            f" {failed} failed pages, {len(abandoned)} abandoned, {len(incomplete)} incomplete")


# --- status ---------------------------------------------------------------------------------------------------------------

def group_of(jenis: str) -> str:
    return jenis if jenis in NATIONAL or jenis in REGIONAL else "ministry and agency types"


def format_status(index: dict[int, Regulation], rows: dict[int, Row], failures: list[tuple[int, int]],
                  free: int, now: datetime) -> str:
    total_pages = ESTIMATED_PAGES
    mapped, done, pages = Counter(), Counter(), Counter()
    for reg in index.values():
        mapped[group_of(reg.jenis)] += 1
    for bpk_id, row in rows.items():
        group = group_of(index[bpk_id].jenis) if bpk_id in index else "not in mapping"
        done[group] += 1
        pages[group] += row.pages
    page_total = sum(row.pages for row in rows.values())
    since = (now - timedelta(hours=1)).isoformat()
    recent = [row for row in rows.values() if row.updated_at >= since]
    rate = sum(row.pages for row in recent)
    order = sorted(set(mapped) | set(done), key=lambda group: jenis_order(group) if group in NATIONAL + REGIONAL
                   else (1, 0, group))
    lines = [f"Archive status {now:%Y-%m-%d %H:%M} UTC (all of dharmasastra-out counted)",
             f"Regulations {len(rows):,} of {len(index):,} ({len(rows) / len(index):.1%}); "
             f"pages {page_total:,} of ~{total_pages:,} estimated ({page_total / total_pages:.1%})",
             "By jenis, regulations done/mapped, pages done:"]
    lines += [f"  {group:28} {done[group]:>7,}/{mapped[group]:<7,} {pages[group]:>10,}" for group in order]
    sums = [sum(getattr(row, key) for row in rows.values()) for key in
            ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")]
    lines.append("Pages by tier: tier1 {:,}, tier2 {:,}, tier3 merged {:,}, tier3 queued {:,}, failed {:,}".format(*sums))
    statuses = Counter(row.status for row in rows.values())
    lines.append("Regulation status: " + ", ".join(f"{name} {count:,}" for name, count in sorted(statuses.items())))
    abandoned = sum(1 for bpk_id, tries in failures if tries >= MAX_ATTEMPTS and bpk_id not in rows)
    retrying = sum(1 for bpk_id, tries in failures if tries < MAX_ATTEMPTS and bpk_id not in rows)
    lines.append(f"Runner failures: {abandoned} abandoned after {MAX_ATTEMPTS} attempts, {retrying} awaiting retry")
    if rate:
        remaining = max(total_pages - page_total, 0)
        hours = remaining / rate
        lines.append(f"Last hour: {rate:,} pages in {len(recent):,} regulations. "
                     f"ETA at that rate: {hours / 24:.1f} days for ~{remaining:,} estimated remaining pages")
    else:
        lines.append("Last hour: no pages finished. ETA: unknown")
    lines.append(f"Free on the output filesystem: {free / 1e9:.1f} GB (the runner stops below {MIN_FREE_BYTES / 1e9:.0f} GB)")
    return "\n".join(lines)


def show_status(repo: Path, root: Path, scan: Path) -> None:
    index, _ = build_index(repo / "data/mapping", set())
    failures: list[tuple[int, int]] = []
    if (root / "runner.sqlite").is_file():
        with contextlib.closing(sqlite3.connect(f"{(root / 'runner.sqlite').as_uri()}?mode=ro", uri=True)) as db:
            failures = db.execute("SELECT bpk_id, attempts FROM failures").fetchall()
    probe = root
    while not probe.exists():
        probe = probe.parent
    print(format_status(index, scan_records(scan, root), failures, shutil.disk_usage(probe).free,
                        datetime.now(timezone.utc)))


# --- entry point ------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None, *, root: Path | None = None, work: Path | None = None,
         scan: Path | None = None, batch_size: int = BATCH_REGULATIONS) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--status", action="store_true", help="print progress and exit")
    parser.add_argument("--limit", type=int, help="stop after this many regulations")
    parser.add_argument("--regional", action="store_true",
                        help="also convert perda, qanun, pergub and perbup, which the Colab driver owns by default")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    repo = Path.cwd()
    if not (repo / "data/mapping").is_dir():
        parser.error("run this from the repository root")
    scan = scan or repo.parent / "dharmasastra-out"
    root = root or scan / "archive"
    work = work or Path("/tmp/dharmasastra-triage/archive-runner")
    if args.status:
        show_status(repo, root, scan)
        return 0
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another archive runner holds the writer lock") from None
        if args.regional:
            regional = (root / ".colab.lock").open("a")
            try:
                fcntl.flock(regional, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("The Colab driver holds the regional lock") from None
        index, held = load_index(repo)
        run = Run(repo, root, work, scan, limit=args.limit, batch_size=batch_size,
                  owned=owner(args.regional))
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: run.request_stop())
        log(f"{len(index)} regulations mapped, {len(held)} held out")
        try:
            run.go(index, held)
        except Stop:
            log("Stopped by signal. State is saved, rerun to resume.")
            return 0
        except LowDisk as exc:
            log(f"Stopping: {exc}")
            return 0
        except NetworkDown:
            log("Stopping: archive.org stayed unreachable. Nothing was recorded for the affected regulations, rerun to resume.")
            return EXIT_NETWORK
        log(f"Run finished after {run.attempted} regulations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
