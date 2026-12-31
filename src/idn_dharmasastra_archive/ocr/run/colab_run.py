"""Convert the regional regulations on Colab high-RAM CPU sessions, next to the local ``archive_run``.

``uv run python -m idn_dharmasastra_archive.ocr.run.colab_run --lanes N`` keeps N named sessions
(``ocr-archive-<n>``) busy. A lane takes a batch planned by ``archive_run``, sends units of regulations with
their mapping files to its session, which downloads the originals from archive.org, converts them with
``archive_run``'s own code and returns the records. The driver checks the records, installs them in
``<out>/<jenis>/batch-NNN`` and lets ``archive_run`` export and index the finished batch.

The driver owns ``REGIONAL``. ``archive_run`` leaves those jenis alone unless started with ``--regional``,
which refuses while this driver holds ``.colab.lock``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .archive_run import (
    BATCH_REGULATIONS, EXIT_NETWORK, MAX_ATTEMPTS, REGIONAL, LowDisk, NetworkDown, Regulation, Run, Stop,
    complete_records, load_index, log, read_directory, take_shard, write_atomic,
)
from ..record import INDRA_VERSION, OFFICE_FORMATS, conversion_header
from ..sources import select_mappings
from .state import StateStore, write_queue

LANE_PREFIX = "ocr-archive-"
MIN_UNITS = 170.0
UNIT_REGULATIONS = 48
REMOTE_WORKERS = 5
BALANCE_TTL = 60
BALANCE_STALE = 1800
BACKOFF = (30, 120, 300, 900)
MAX_STRIKES = 12   # halving a unit down to one bad regulation and charging it three times takes 8
IDLE_TIMEOUT = 120   # the session prints a heartbeat every 20 s, so silence means it is gone
CALL_TIMEOUT = 7200
PART_BYTES = 40 * 2**20   # the colab command sends a file in one request, and 115 MB often timed out
PART_TRIES = 3
MAX_MEMBER_BYTES = 2**30   # one PP 28/2025 record is 802 MB
MAX_RESULT_BYTES = 2 * 2**30
TIER_KEYS = ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")
MEMBER = re.compile(r"regulations/(\d+)\.json|failures\.json")
BALANCE = re.compile(r"Current balance:\s*([\d,]+(?:\.\d+)?)")
REMOTE_REPO = "/content/r"

RUNNER = '''
import subprocess, threading, time
code = subprocess.Popen(["bash", "-c", {command!r}], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def beat():
    while code.poll() is None:
        print("COLAB-ALIVE", flush=True)
        time.sleep(20)


threading.Thread(target=beat, daemon=True).start()
for line in code.stdout:
    print(line, end="", flush=True)
print("COLAB-EXIT", code.wait(), flush=True)
'''
SETUP = f"""
set -e
apt-get -qq update && apt-get -qq install -y poppler-utils tesseract-ocr
pip -q install uv
rm -rf {REMOTE_REPO} && mkdir -p {REMOTE_REPO} && tar xzf /content/code.tgz -C {REMOTE_REPO}
cd {REMOTE_REPO} && uv sync -q
uv run --no-project --with indra-ocr=={INDRA_VERSION} python -c "import indra_ocr; indra_ocr.load(variant='tiny', threads=2, math=False)"
pdftoppm -v 2>&1 | head -1
"""
UNIT = f"""
set -e
rm -f /content/result.tgz
cd {REMOTE_REPO} && tar xzf /content/unit.tgz
uv run python -u -m {__spec__.name} --remote {REMOTE_REPO}/unit.json --result /content/result.tgz
"""


def owns(jenis: str) -> bool:
    return jenis in REGIONAL


class Lost(Exception):
    """The unit was not delivered. ``blame`` says whether the unit itself may be the cause."""

    def __init__(self, message: str, blame: bool = False):
        super().__init__(message)
        self.blame = blame


class Broke(Exception):
    """The compute-unit balance is below ``MIN_UNITS``."""


class ColabError(Exception):
    pass


class ResultError(Exception):
    pass


# --- the colab command line ----------------------------------------------------------------------------------------

class Colab:
    """Thin wrapper over the ``colab`` CLI. Every failure is a ``ColabError``."""

    def __init__(self) -> None:
        self.live: set[subprocess.Popen] = set()
        self.lock = threading.Lock()

    def call(self, *args: str, timeout: float = 600) -> str:
        env = {**os.environ, "COLAB_CLI_REQUEST_TIMEOUT": "160"}
        try:
            with subprocess.Popen(["colab", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  errors="replace", env=env) as child:
                with self.lock:
                    self.live.add(child)
                try:
                    output, _ = child.communicate(timeout=timeout)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.communicate()
                    raise ColabError(f"colab {args[0]} timed out after {timeout:.0f} s") from None
                finally:
                    with self.lock:
                        self.live.discard(child)
        except OSError as exc:
            raise ColabError(f"colab {args[0]}: {exc}") from None
        if child.returncode:
            raise ColabError(f"colab {args[0]} exited {child.returncode}: {last_lines(output)}")
        return output

    def terminate(self) -> None:
        with self.lock:
            for child in self.live:
                with contextlib.suppress(OSError):
                    child.terminate()

    def new(self, name: str) -> None:
        self.call("new", "--high-mem", "-s", name, timeout=300)

    def stop(self, name: str) -> None:
        self.call("stop", "-s", name, timeout=120)

    def upload(self, local: Path, remote: str, name: str) -> None:
        """Send a file, a large one in parts, so that a request that fails costs one part."""
        if local.stat().st_size <= PART_BYTES:
            self.call("upload", str(local), remote, "-s", name, timeout=900)
            return
        parts = []
        with local.open("rb") as source, tempfile.TemporaryDirectory(dir=local.parent) as directory:
            while data := source.read(PART_BYTES):
                parts.append(f"{remote}.part{len(parts):03d}")
                part = Path(directory) / "part"
                part.write_bytes(data)
                for attempt in range(1, PART_TRIES + 1):
                    try:
                        self.call("upload", str(part), parts[-1], "-s", name, timeout=900)
                        break
                    except ColabError:
                        if attempt == PART_TRIES:
                            raise
        names = " ".join(map(shlex.quote, parts))
        joined = f"set -e; cat {names} > {shlex.quote(remote)}; rm {names}; test $(stat -c %s {shlex.quote(remote)}) = {local.stat().st_size}"
        if exit_code(self.run(name, joined)) != 0:
            raise ColabError(f"the parts of {local.name} did not make the file again")

    def download(self, remote: str, local: Path, name: str) -> None:
        self.call("download", remote, str(local), "-s", name, timeout=900)

    def run(self, name: str, command: str) -> str:
        """Run a shell command on the session. Returns its output, which ends with ``COLAB-EXIT <code>``."""
        with tempfile.NamedTemporaryFile("w", suffix=".py") as script:
            script.write(RUNNER.format(command=command))
            script.flush()
            return self.call("exec", "-s", name, "--timeout", str(IDLE_TIMEOUT), "-f", script.name,
                             timeout=CALL_TIMEOUT)

    def balance(self) -> float:
        match = BALANCE.search(self.call("usage", timeout=60))
        if not match:
            raise ColabError("colab usage printed no balance")
        return float(match[1].replace(",", ""))


def last_lines(output: str, count: int = 2) -> str:
    """The end of a command's output without the box drawing of its tracebacks."""
    lines = [line.strip() for line in output.splitlines() if line.strip() and line.strip()[0] not in "│╭╰─"]
    return " | ".join(lines[-count:])[-300:]


def exit_code(output: str) -> int | None:
    for line in reversed(output.splitlines()):
        if line.startswith("COLAB-EXIT "):
            with contextlib.suppress(ValueError):
                return int(line.split()[1])
    return None


# --- what travels ----------------------------------------------------------------------------------------------------

def build_code_bundle(repo: Path, target: Path, extra: dict[str, Path] | None = None) -> None:
    """The code of ``repo`` and, under their names, the ``extra`` files that are not in it (a model, for one)."""
    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if "__pycache__" in info.name or info.name.endswith(".pyc") else info

    with tarfile.open(target, "w:gz") as tar:
        for name in ("pyproject.toml", "uv.lock", "README.md", "LICENSE", "src", "data/regions.yaml"):
            if (repo / name).exists():
                tar.add(repo / name, name, filter=keep)
        for name, path in (extra or {}).items():
            tar.add(path, name)


def build_unit(mapping: Path, groups: dict[int, list[dict]], unit: list[Regulation], target: Path) -> None:
    """Mapping files of ``unit`` under ``data/mapping`` and ``unit.json`` with its regulations."""
    with tarfile.open(target, "w:gz") as tar:
        for reg in unit:
            directory = (mapping / reg.path).parent
            names = {Path(reg.path).name, *(f"{entry['id']}.yaml" for entry in groups[reg.bpk_id])}
            for name in sorted(names):
                tar.add(directory / name, f"data/mapping/{directory.relative_to(mapping).as_posix()}/{name}")
        data = json.dumps([asdict(reg) for reg in unit]).encode()
        info = tarfile.TarInfo("unit.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))


def whole(record: dict) -> bool:
    """Every file has its expected readings, including one sequence slot for an Office original."""
    total = 0
    for file in record["files"]:
        if file["status"] != "processed":
            return False
        pages, count = file["pages"], file["page_count"]
        if count is None and file["format"] in OFFICE_FORMATS:
            count = 1
        if [page["page"] for page in pages] != list(range(1, count + 1)):
            return False
        if any(page["status"] == "failed" or not isinstance(page["candidates"], dict) for page in pages):
            return False
        total += len(pages)
    return record["tier_summary"]["pages"] == total


def belongs(record: object, header: dict, entries: list[dict]) -> bool:
    """A record for exactly these inputs, shaped so that the ledger can read it."""
    try:
        return (all(record[key] == value for key, value in header.items())
                and len(record["files"]) == len(entries)
                and all(file[key] == value for file, entry in zip(record["files"], entries)
                        for key, value in entry.items())
                and all(isinstance(file["pages"], list) for file in record["files"])
                and (record["status"] == "incomplete" or whole(record))
                and isinstance(record["status"], str)
                and all(type(record["tier_summary"][key]) is int for key in ("pages", *TIER_KEYS)))
    except (KeyError, TypeError, IndexError):
        return False


def read_result(path: Path, wanted: dict[int, list[dict]]) -> tuple[dict[int, bytes], list[dict]]:
    """Records and failures in a result archive from the session, none of it extracted to disk.

    Anything unexpected rejects the whole archive: members that are not plain files named
    ``regulations/<id>.json`` or ``failures.json``, ids that were not requested, oversize or truncated data,
    records that do not belong to the requested regulation."""
    records: dict[int, bytes] = {}
    failures: list[dict] = []
    total = 0
    try:
        with tarfile.open(path, "r:gz") as tar:
            for member in tar:
                match = MEMBER.fullmatch(member.name)
                if not match or not member.isfile():
                    raise ResultError(f"unexpected archive member {member.name!r}")
                if member.size > MAX_MEMBER_BYTES:
                    raise ResultError(f"{member.name} is too large: {member.size} bytes")
                total += member.size
                if total > MAX_RESULT_BYTES:
                    raise ResultError("result archive too large")
                data = tar.extractfile(member).read()
                if len(data) != member.size:
                    raise ResultError(f"{member.name} is truncated")
                if match[1] is None:
                    if failures:
                        raise ResultError("duplicate failures.json")
                    failures = parse_failures(data, wanted)
                    continue
                bpk_id = int(match[1])
                if bpk_id not in wanted or bpk_id in records:
                    raise ResultError(f"record {bpk_id} was not requested or repeats")
                if not belongs(json.loads(data), conversion_header(bpk_id, f"indra-ocr {INDRA_VERSION}"),
                               wanted[bpk_id]):
                    raise ResultError(f"record {bpk_id} does not match its mapping")
                records[bpk_id] = data
            while tar.fileobj.read(1 << 20):   # the gzip trailer proves nothing was cut off
                pass
    except (tarfile.TarError, EOFError, OSError, ValueError) as exc:
        raise ResultError(f"unreadable result archive: {exc!r}") from None
    if missing := set(wanted) - set(records) - {item["bpk_id"] for item in failures}:
        raise ResultError(f"no outcome for {sorted(missing)[:5]}")
    return records, failures


def parse_failures(data: bytes, wanted: dict[int, list[dict]]) -> list[dict]:
    items = json.loads(data)
    if not isinstance(items, list):
        raise ResultError("failures.json is not a list")
    for item in items:
        if (not isinstance(item, dict) or item.get("bpk_id") not in wanted or type(item.get("attempts")) is not int
                or not 1 <= item["attempts"] <= MAX_ATTEMPTS or not isinstance(item.get("error"), str)):
            raise ResultError(f"invalid failure entry {str(item)[:100]}")
    return items


# --- the session side --------------------------------------------------------------------------------------------------

def remote(unit_file: Path, result: Path, scratch: Path) -> int:
    """Convert the unit described by ``unit_file`` with ``Run`` and pack records and failures into ``result``."""
    members = [Regulation(**item) for item in json.loads(unit_file.read_text())]
    shutil.rmtree(scratch, ignore_errors=True)
    missing = [tool for tool in ("libreoffice", "bwrap", "prlimit") if not shutil.which(tool)]
    office_unavailable = (f"Office deferred to local conversion because Colab lacks {', '.join(missing)}"
                          if missing else None)
    runner = Run(unit_file.parent, scratch / "out", scratch / "work", scratch / "out", workers=REMOTE_WORKERS,
                 shard=UNIT_REGULATIONS, office_unavailable=office_unavailable)
    batch = scratch / "out/unit"
    try:
        runner.convert_batch(batch, members)
    except NetworkDown:
        log("archive.org is unreachable from this session")
        return EXIT_NETWORK
    recorded, complete = read_directory(batch), complete_records(batch)
    failures = [{"bpk_id": bpk_id, "attempts": attempts, "error": error}
                for bpk_id, attempts, error in runner.db.execute("SELECT bpk_id, attempts, error FROM failures")
                if bpk_id not in complete]
    temporary = result.with_name(result.name + ".tmp")
    with tarfile.open(temporary, "w:gz") as tar:
        for reg in members:
            if reg.bpk_id in recorded:
                tar.add(batch / "regulations" / f"{reg.bpk_id}.json", f"regulations/{reg.bpk_id}.json")
        data = json.dumps(failures).encode()
        info = tarfile.TarInfo("failures.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    temporary.replace(result)
    log(f"{len(recorded)} records, {sum(row.pages for row in recorded.values())} pages, {len(failures)} failures")
    return 0


# --- the driver --------------------------------------------------------------------------------------------------------

class Driver:
    def __init__(self, run: Run, colab: Colab, bundle: Path, lanes: int, *, batches: int | None = None,
                 lane: type[Lane] | None = None):
        """``lane`` is the kind of work a lane sends to its session, ``Lane`` unless another job subclasses it."""
        self.run, self.colab, self.bundle, self.lanes = run, colab, bundle, lanes
        self.lane = lane or Lane
        self.lock = threading.Lock()          # Run's ledger of failures, and the batch plan
        self.opening = threading.Lock()       # one ``colab new`` at a time, bursts were refused
        self.opened: set[str] = set()
        self.remaining = batches
        self.plan = None
        self.balance, self.checked = 0.0, float("-inf")
        self.pages, self.started = 0, time.monotonic()
        self.broke = False
        self.done = False     # the plan has no batch left to hand out

    def start(self, index, held) -> None:
        self.plan = self.run.plan(index, held)

    def claim(self) -> tuple[str, int, list[Regulation]] | None:
        with self.lock:
            if self.run.stop.is_set() or self.remaining == 0:
                self.done = True
                return None
            if self.remaining:
                self.remaining -= 1
            item = next(self.plan, None)
            self.done = item is None
            return item

    def afford(self) -> None:
        with self.lock:
            if time.monotonic() - self.checked > BALANCE_TTL:
                try:
                    self.balance = self.colab.balance()
                except ColabError as exc:
                    if self.checked == float("-inf"):
                        raise Broke(f"cannot read the compute-unit balance: {exc}") from None
                    if time.monotonic() - self.checked > BALANCE_STALE:
                        self.broke = True
                        raise Broke(f"balance unreadable for {BALANCE_STALE / 60:.0f} minutes: {exc}") from None
                    log(f"Balance unreadable, keeping {self.balance:.1f}: {exc}")
                else:
                    self.checked = time.monotonic()
            if self.balance < MIN_UNITS:
                self.broke = True
                raise Broke(f"balance {self.balance:.1f} compute units is below {MIN_UNITS:.0f}")

    def unfinished(self, batch: Path, members: list[Regulation]) -> list[Regulation]:
        with self.lock:
            return self.run.unfinished(batch, members)

    def fail(self, reg: Regulation, error: str, times: int = 1) -> None:
        with self.lock:
            for _ in range(times):
                self.run.fail(reg, error)

    def sync(self, batch: Path, replaced: dict[int, bytes] | None = None) -> None:
        """Bring the ledger and ``tier3_queue.json`` of ``batch`` up to date with its records."""
        try:
            store = StateStore(batch)
            try:
                store.ensure_bootstrapped()
                store.sync_untracked()
                for data in (replaced or {}).values():
                    store.upsert_regulation(json.loads(data))
                write_queue(batch, store)
            finally:
                store.close()
        except (OSError, sqlite3.Error) as exc:
            log(f"{batch.parent.name} {batch.name}: ledger not updated, the next unit repeats it: {exc}")

    def finalize(self, batch: Path, members: list[Regulation]) -> None:
        self.sync(batch)
        self.run.finalize(batch, members)

    def request_stop(self) -> None:
        self.run.request_stop()
        self.colab.terminate()

    def close(self, name: str) -> None:
        with self.lock:
            if name not in self.opened:
                return
        for attempt in range(3):
            try:
                self.colab.stop(name)
            except ColabError as exc:
                # The command wraps its lines, so "Not Found" can arrive cut in two. Colab ends a session after
                # some 16 hours, and one held for alive would take every later unit.
                if "not found" not in " ".join(str(exc).lower().replace("|", " ").split()):
                    log(f"{name}: stop failed, attempt {attempt + 1} of 3: {exc}")
                    continue
            with self.lock:
                self.opened.discard(name)
            return
        # Still owned: ``release`` tries again, and ``session`` stops the name before it opens a new one.

    def release(self) -> None:
        """Stop every session this driver named."""
        with ThreadPoolExecutor(max(1, self.lanes)) as pool:
            list(pool.map(self.close, [f"{LANE_PREFIX}{number}" for number in range(1, self.lanes + 1)]))

    def go(self) -> bool:
        """Run every lane to the end. True when no lane gave up."""
        lanes = [self.lane(self, number) for number in range(1, self.lanes + 1)]
        with ThreadPoolExecutor(self.lanes) as pool:
            results = list(pool.map(Lane.loop, lanes))
        return all(results)


class Lane:
    """Sends units of regulations to one session. A subclass for another job changes ``command`` and the
    three steps ``prepare``, ``pack`` and ``install``."""

    command = UNIT

    def __init__(self, driver: Driver, number: int):
        self.driver, self.name = driver, f"{LANE_PREFIX}{number}"
        self.cap, self.strikes = UNIT_REGULATIONS, 0
        self.local = driver.run.work / self.name
        self.local.mkdir(parents=True, exist_ok=True)

    def loop(self) -> bool:
        """False when the lane gave up."""
        driver = self.driver
        try:
            while True:
                try:
                    self.session(idle=True)    # before a batch is claimed, so a lane that Colab refuses holds no work
                except Lost as exc:
                    self.lost(exc)
                    continue
                if (item := driver.claim()) is None:
                    return True
                self.batch(*item)
        except Stop:
            return True
        except Broke as exc:
            log(f"{self.name}: stopping, {exc}")
            return True
        except LowDisk as exc:
            log(f"{self.name}: stopping, {exc}")
            driver.run.request_stop()
            return True
        except Exception:
            log(f"{self.name}: lane failed\n{traceback.format_exc()}")
            driver.run.request_stop()
            return False
        finally:
            driver.close(self.name)

    def batch(self, jenis: str, number: int, members: list[Regulation]) -> None:
        driver = self.driver
        batch = driver.run.batch_dir(jenis, number)
        if driver.run.complete(batch):
            return
        log(f"{self.name}: {jenis} batch-{number:03d}, {len(members)} regulations")
        while pending := driver.unfinished(batch, members):
            driver.run.check()
            driver.afford()
            self.unit(batch, take_shard(pending, driver.run.room(), self.cap))
        driver.finalize(batch, members)

    def unit(self, batch: Path, unit: list[Regulation]) -> None:
        driver = self.driver
        try:
            self.deliver(batch, unit)
        except Lost as exc:
            if driver.run.stop.is_set():
                raise Stop from None
            if exc.blame:
                if len(unit) == 1:
                    driver.fail(unit[0], f"session lost: {exc}")
                else:
                    self.cap = max(1, len(unit) // 2)
            self.lost(exc, len(unit))
        else:
            self.strikes, self.cap = 0, min(UNIT_REGULATIONS, self.cap * 2)

    def lost(self, exc: Lost, size: int = 0) -> None:
        """Drop the session and back off. Many losses in a row mean the trouble is not one regulation."""
        log(f"{self.name}: unit of {size} lost: {exc}")
        self.driver.close(self.name)
        self.strikes += 1
        if self.strikes >= MAX_STRIKES:
            raise RuntimeError(f"{MAX_STRIKES} units in a row lost, last: {exc}") from None
        if self.driver.run.stop.wait(BACKOFF[min(self.strikes, len(BACKOFF)) - 1]):
            raise Stop from None

    def session(self, idle: bool = False) -> None:
        """Make sure this lane has a ready session. A refusal, usually the limit on concurrent sessions, waits.
        An ``idle`` lane, one that holds no batch, gives up waiting once no batch is left."""
        driver = self.driver
        if self.name in driver.opened:
            return
        refusals = 0
        while True:
            driver.run.check()
            driver.afford()
            if idle and driver.done:
                raise Stop
            with driver.lock:
                driver.opened.add(self.name)   # from here ``release`` stops it, even if ``new`` fails half way
            try:
                with driver.opening:
                    with contextlib.suppress(ColabError):
                        driver.colab.stop(self.name)   # a session left behind by a driver that was killed
                    driver.colab.new(self.name)
            except ColabError as exc:
                driver.close(self.name)   # the allocation may have succeeded although the command failed
                log(f"{self.name}: no session, trying again in {BACKOFF[min(refusals, len(BACKOFF) - 1)]} s: {exc}")
                if driver.run.stop.wait(BACKOFF[min(refusals, len(BACKOFF) - 1)]):
                    raise Stop from None
                refusals += 1
                continue
            break
        try:
            driver.colab.upload(driver.bundle, "/content/code.tgz", self.name)
            if exit_code(driver.colab.run(self.name, SETUP)) != 0:
                raise ColabError("setup failed")
        except ColabError as exc:
            raise Lost(f"session did not start: {exc}") from None
        log(f"{self.name}: session ready")

    def prepare(self, unit: list[Regulation]) -> dict[int, list[dict]]:
        """What each regulation of ``unit`` needs from its session. One that cannot be prepared is failed
        and removed from ``unit``."""
        driver, run = self.driver, self.driver.run
        groups: dict[int, list[dict]] = {}
        for reg in list(unit):
            try:
                found = select_mappings([run.mapping / reg.path])
                if reg.bpk_id not in found:
                    raise ValueError("no mapping for its BPK id")
                groups[reg.bpk_id] = found[reg.bpk_id]
            except (OSError, ValueError) as exc:
                driver.fail(reg, f"invalid mapping: {exc}")
                unit.remove(reg)
        return groups

    def pack(self, groups: dict[int, list[dict]], unit: list[Regulation], target: Path) -> None:
        build_unit(self.driver.run.mapping, groups, unit, target)

    def deliver(self, batch: Path, unit: list[Regulation]) -> None:
        driver, colab = self.driver, self.driver.colab
        groups = self.prepare(unit)
        if not unit:
            return
        packed, result = self.local / "unit.tgz", self.local / "result.tgz"
        result.unlink(missing_ok=True)
        self.pack(groups, unit, packed)
        self.session()
        begun = time.monotonic()
        try:
            colab.upload(packed, "/content/unit.tgz", self.name)
            sent = time.monotonic()
            try:
                output = colab.run(self.name, self.command)
            except ColabError as exc:
                raise Lost(str(exc), blame=True) from None
            converted = time.monotonic()
            code = exit_code(output)
            if code == EXIT_NETWORK:
                raise Lost("archive.org is unreachable from the session")
            if code != 0:
                raise Lost(f"conversion exited {code}: {last_lines(output)}", blame=True)
            colab.download("/content/result.tgz", result, self.name)
        except ColabError as exc:
            raise Lost(str(exc)) from None
        received = time.monotonic()
        pages = self.install(batch, unit, groups, result)
        done = time.monotonic()
        with driver.lock:
            driver.pages += pages
        log(f"{self.name}: {batch.parent.name} {batch.name} unit of {len(unit)} regulations, {pages} pages in "
            f"{done - begun:.0f} s (upload {sent - begun:.0f}, convert {converted - sent:.0f}, download "
            f"{received - converted:.0f}, install {done - received:.0f})")

    def install(self, batch: Path, unit: list[Regulation], groups: dict[int, list[dict]], result: Path) -> int:
        """Verify ``result`` completely, then add its records one by one with an atomic rename each."""
        driver = self.driver
        try:
            records, failures = read_result(result, {reg.bpk_id: groups[reg.bpk_id] for reg in unit})
        except ResultError as exc:
            raise Lost(str(exc), blame=True) from None
        directory = batch / "regulations"
        directory.mkdir(parents=True, exist_ok=True)
        for bpk_id, data in records.items():
            write_atomic(directory / f"{bpk_id}.json", data.decode("utf-8"))
        driver.sync(batch, records)
        by_id = {reg.bpk_id: reg for reg in unit}
        for item in failures:
            driver.fail(by_id[item["bpk_id"]], item["error"], item["attempts"])
        return sum(json.loads(data)["tier_summary"]["pages"] for data in records.values())


# --- entry point -------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None, *, colab: Colab | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lanes", type=int, default=2,
                        help="Colab sessions to keep busy, 1 to 5. Colab allowed 2 CPU sessions at once on 28 December, "
                             "and a lane it refuses waits")
    parser.add_argument("--out", type=Path, help="archive root, default ../dharmasastra-out/archive")
    parser.add_argument("--batch-size", type=int, default=BATCH_REGULATIONS, help="regulations per new batch")
    parser.add_argument("--batches", type=int, help="stop after this many batches")
    parser.add_argument("--remote", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.remote:
        return remote(args.remote, args.result, Path("/content/scratch"))
    if not 1 <= args.lanes <= 5:
        parser.error("--lanes must be 1 to 5")
    repo = Path.cwd()
    if not (repo / "data/mapping").is_dir():
        parser.error("run this from the repository root")
    scan = repo.parent / "dharmasastra-out"
    root = args.out or scan / "archive"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".colab.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another Colab driver, or archive_run --regional, holds the lock") from None
        work = Path("/tmp/dharmasastra-triage/colab-runner")
        run = Run(repo, root, work, scan, batch_size=args.batch_size, owned=owns)
        bundle = work / "code.tgz"
        build_code_bundle(repo, bundle)
        driver = Driver(run, colab or Colab(), bundle, args.lanes, batches=args.batches)
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: driver.request_stop())
        try:
            index, held = load_index(repo)
            driver.start(index, held)
            log(f"{len(index)} regulations mapped, {len(held)} held out, {args.lanes} lanes")
            finished = driver.go()
        finally:
            driver.release()
        hours = (time.monotonic() - driver.started) / 3600
        log(f"{driver.pages} pages in {hours:.2f} h ({driver.pages / hours / args.lanes:.0f} pages per hour per lane)")
        return 0 if finished else 1


if __name__ == "__main__":
    sys.exit(main())
