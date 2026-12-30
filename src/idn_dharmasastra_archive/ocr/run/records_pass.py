"""One pass over finished records that rereads each original PDF once.

A finished record lacks things that only its PDF holds. Every page lacks its PDF facts (``page_facts``: ink map,
ruling lines, word positions, page size). Some pages lack an Indra reading because the learned native check
rejects their text layer (``reroute`` counts these as ``needs_ocr_pages``) or because the ink map shows that the
text layer holds only a header or footer. Pages whose saved Indra reading has a Table block lack ruled-table
candidates, and pages named in a GPU page list lack a render for the vLLM runner.

``uv run records-pass`` plans the work from the records alone. It fetches and hash-checks the PDFs of one shard,
does every job of every page from one render, deletes the PDFs and writes the records back. A PDF whose pages all
have their facts and need nothing else is not fetched. Readings are kept under ``candidates`` and a page
is routed again after a new Indra reading or script gate decision.

Every page whose reading is Indra's also gets a second reading of its lines that hold numbers
(``second_reader``, PP-OCRv5 on the same 300 DPI render), stored as ``page["second_reading"]`` and never in place of
a text. The model file is read by path and checked against its pinned SHA-256 (``--second-model``, or
``--no-second-reading`` to leave the job out). A page that already has a second reading by that model is skipped.

With ``--mixed`` (and the language model of the guided reading, and the second reader) a page of a law before
``judge.mixed.YEAR_BEFORE`` whose Indra reading is Indonesian is read again with the mixed recognizer
(``read/mixed_reader.py``) and gets an ``indra_mixed`` candidate: the words that differ from the raw reading, and the
lines where the mixed reader read other digits. Nothing else about the page changes. Pages that Indra reads in the same
pass get their mixed reading in the next one.

With ``--lm-model`` a stored page that shows its Indonesian Indra reading and has no ``indra_tiny_lm`` by that model is
read with stock again (the ``guided`` job) and gets the guided edits as that candidate, unless the mixed reader covers
the page. A page that Indra does not read as it is stored (the lines differ) keeps its reading, gets no candidate and
is noted, for the mixed job too; a page read without an edit is noted as well, so the next plan skips both.

It reuses ``archive_run.Run`` for shards, scratch, retries and the failure ledger, and ``colab_run``'s driver
and lanes with ``--lanes N``. A lane's session gets the plan, not the records, and returns facts, readings and page
renders that the driver checks and applies exactly as the local run does.

GPU renders go to ``<out>/records-pass/gpu-bundles/*.zip``, one per shard, in the layout
``scripts/colab_tier3_runner.py`` reads. Rerun the export and the index of each output directory afterwards.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..convert import apply_outcome, cpu_text, guided_step, page_jobs, plan_record, read_spec
from ..judge.mixed import YEAR_BEFORE
from ..judge.ocr_router import load_packaged_router
from ..read import mixed_reader, script_reader, second_reader, table_cells
from ..read.indra_worker import verify_lm_file
from ..convert.pass_jobs import (JOBS, PNG, check_outcome, line_boxes, merge_outcome, outcome_from_json, outcome_to_json,
                             remaining)
from ..record import FADED, INDRA, INDRA_VERSION, POPPLER, jenis_of, write_record, year_of
from . import colab_run
from .archive_run import (EXIT_NETWORK, LowDisk, NetworkDown, Regulation, Run, Stop, load_index, log, record_directories,
                          write_atomic)
from .state import StateStore, queue_entry, write_queue

GPU_PAGE_BYTES = 600_000   # one 300 DPI PNG, to size shards and to keep a lane's result under its limit
EXIT_MODEL = 3            # the second-reading or the language model is not what is pinned
LM_NAME = "indra_id_law_lm.npz"   # the language model of the guided reading, under models/ beside the code of a lane
LANE_RESULT_BYTES = 2**30
RESULT_MEMBER = re.compile(r"results/(\d+)\.json|pages/([^/]+)_p(\d+)\.png|failures\.json")
UNIT = f"""
set -e
rm -f /content/result.tgz
cd {colab_run.REMOTE_REPO} && tar xzf /content/unit.tgz
uv run python -u -m {__spec__.name} --remote {colab_run.REMOTE_REPO}/unit.json --result /content/result.tgz
"""


_planning: dict = {}


def start_planning(gpu: set[str], examined: set[tuple[str, str, int]], second: str | None = None,
                   mixed_with: str | None = None, script: bool = False, guided_with: str | None = None,
                   cells: bool = False) -> None:
    lm = load_packaged_router()[0] if script else None
    _planning.update(gpu=gpu, examined=examined, second=second, mixed_with=mixed_with, script=script, lm=lm,
                     guided_with=guided_with, cells=cells)


def plan_path(path: str) -> tuple[int, str, dict | None]:
    """``plan_record`` of one record file, with what the regulation needs besides its work."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    work = plan_record(record, _planning["gpu"], _planning["examined"], _planning["second"], _planning["mixed_with"],
                       script=_planning.get("script", False), lm=_planning.get("lm"),
                       guided_with=_planning.get("guided_with"), cells=_planning.get("cells", False))
    return record["bpk_id"], record["files"][0]["id"] if record["files"] else "", work


def read_main(spec_file: Path) -> int:
    spec = json.loads(spec_file.read_text())
    for bpk_id, outcome in read_spec(spec).items():
        write_atomic(Path(spec["out"]) / f"{bpk_id}.json", json.dumps(outcome_to_json(outcome)))
    return 0


# --- the run ------------------------------------------------------------------------------------------------------

class Pass(Run):
    """``Run`` over the regulations that have work. Subclasses decide what happens to an outcome."""

    def __init__(self, repo: Path, root: Path, work: Path, scan: Path, *, gpu: set[str] = frozenset(),
                 source_cache: Path | None = None, second_model: Path | None = None, lm_model: Path | None = None,
                 lm_sha256: str | None = None, mixed: bool = False, script_models: Path | None = None,
                 table_models: Path | None = None, **options):
        super().__init__(repo, root, work, scan, **options)
        self.gpu, self.source_cache, self.second_model = gpu, source_cache, second_model
        self.lm_model, self.lm_sha256, self.mixed = lm_model, lm_sha256, mixed
        self.script_models, self.table_models = script_models, table_models
        self.mixed_waiting = 0   # pages Indra read in this pass that the mixed reader takes in the next one
        self.stored = Counter()  # the guided reading of stored pages: with edits, without, and not the stored reading
        self.works: dict[int, dict] = {}
        self.finished: set[int] = set()
        self.directories: dict[str, Path] = {}
        self.fetched = 0
        self.db.execute("CREATE TABLE IF NOT EXISTS examined(step TEXT NOT NULL, sha256 TEXT NOT NULL,"
                        " page INTEGER NOT NULL, PRIMARY KEY(step, sha256, page))")

    def examined(self) -> set[tuple[str, str, int]]:
        return set(self.db.execute("SELECT step, sha256, page FROM examined"))

    def regulation(self, bpk_id: int, first_file: str, path: Path, size: int | None, work: dict) -> Regulation:
        gpu = sum(len(item["gpu"]) for item in work.values())
        return Regulation(bpk_id, path.relative_to(self.scan).as_posix(), jenis_of(first_file), year_of(first_file),
                          None if size is None else size + gpu * GPU_PAGE_BYTES)

    def plan(self, index: dict[int, Regulation], held: set[int], eligible=lambda reg: True):
        """One batch per output directory: its regulations with work. ``index`` gives each its original size."""
        context = multiprocessing.get_context("spawn")
        second = second_reader.verify_model(self.second_model) if self.second_model else None
        with concurrent.futures.ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2), mp_context=context,
                                                    initializer=start_planning,
                                                    initargs=(self.gpu, self.examined(), second,
                                                              self.lm_sha256 if self.mixed else None,
                                                              bool(self.script_models), self.lm_sha256,
                                                              bool(self.table_models))) as pool:
            for directory in sorted(record_directories(self.scan)):
                paths = sorted((directory / "regulations").glob("*.json"), key=lambda p: int(p.stem))
                members = []
                for path, (bpk_id, first, work) in zip(paths, pool.map(plan_path, map(str, paths), chunksize=8)):
                    if bpk_id in self.works or bpk_id in self.finished:
                        continue
                    if work is None:
                        self.finished.add(bpk_id)
                        continue
                    known = index.get(bpk_id)
                    reg = self.regulation(bpk_id, first, path, known.size if known else None, work)
                    if eligible(reg):
                        self.works[bpk_id] = work
                        members.append(reg)
                if members:
                    label = directory.relative_to(self.scan).as_posix()
                    self.directories[label] = directory
                    yield label, 0, members

    def batch_dir(self, jenis: str, number: int) -> Path:
        return self.directories[jenis]

    def complete(self, batch: Path) -> bool:
        return False

    def recorded(self, batch: Path) -> set[int]:
        return self.finished

    def finalize(self, batch: Path, members: list[Regulation]) -> None:
        pass

    def page_info(self, reg: Regulation, work: dict) -> dict[str, dict[str, dict]]:
        """What the record knows about the pages of ``work``, by file and page, for ``page_jobs``: the Indra line
        boxes, lines and orientation and the saved reading of a page that has one, and ``flag`` for a Tier 1 page that
        has none."""
        record = json.loads((self.scan / reg.path).read_text(encoding="utf-8"))
        info = {}
        for file in record["files"]:
            item = work.get(file["id"])
            if item is None:
                continue
            tables, second, gpu, mixed = set(item["tables"]), set(item["second"]), set(item["gpu"]), set(item["mixed"])
            scripts, guided, cells = set(item["script"]), set(item["guided"]), set(item["cells"])
            wanted = set(item["facts"]) | tables | second | gpu | mixed | scripts | guided | cells
            wanted.update(n for key in item.keys() - {"entry"} - set(JOBS) for n in item[key])
            rendered = tables | second | gpu | cells   # these pages are rendered at 300 DPI, so their turn can be derived
            pages = info[file["id"]] = {}
            for page in file["pages"]:
                if page["page"] not in wanted:
                    continue
                reading = page["candidates"].get(INDRA)
                if reading is not None:
                    pages[str(page["page"])] = {"boxes": line_boxes(reading)}
                    if "orientation" in page:
                        pages[str(page["page"])]["orientation"] = page["orientation"]
                    if page["page"] in scripts:
                        confs = [line["conf"] for line in reading.get("lines", ()) if line.get("conf") is not None]
                        pages[str(page["page"])]["indra_text"] = cpu_text(reading)
                        pages[str(page["page"])]["indra_mc"] = round(sum(confs) / len(confs), 4) if confs else 0.0
                    if page["page"] in rendered or page["page"] in mixed | guided:
                        pages[str(page["page"])]["lines"] = [
                            {"text": line["text"], "conf": line.get("conf", 0.0), "box": line["box"]}
                            for line in reading["lines"]]
                        if "orientation" not in page and page["page"] in rendered:
                            pages[str(page["page"])]["orient"] = True
                        if (FADED not in page["candidates"] and page["selected_engine"] == INDRA
                                and page["page"] in (tables | second | mixed | guided)):
                            pages[str(page["page"])]["faded"] = True
                    if page["page"] in tables:
                        pages[str(page["page"])]["saved"] = {"markdown": reading["markdown"],
                                                             "lines": reading.get("lines", [])}
                elif page["selected_engine"] == POPPLER and page["status"] != "failed":
                    pages[str(page["page"])] = {"flag": True}
        return info

    def stage(self, batch: Path, shard: list[Regulation], local: Path, cache: Path,
              failed: dict[int, str]) -> dict[int, dict]:
        """Fetch the PDFs of ``shard`` that have work. A regulation that loses one is left alone and named in ``failed``."""
        groups, wanted = {}, []
        for reg in shard:
            failed.pop(reg.bpk_id, None)
            groups[reg.bpk_id] = self.works[reg.bpk_id]
            wanted += [(reg.bpk_id, item["entry"]) for item in self.works[reg.bpk_id].values()]
        return self.download(wanted, groups, local, self.source_cache or cache, failed)

    def convert_shard(self, batch: Path, shard: list[Regulation], failed: dict[int, str]) -> None:
        with tempfile.TemporaryDirectory(dir=self.work, prefix="pass-shard-") as directory:
            scratch = Path(directory)
            local, out = scratch / "originals", scratch / "out"
            local.mkdir()
            begun = time.monotonic()
            groups = self.stage(batch, shard, local, scratch / "downloads", failed)
            staged = time.monotonic() - begun
            if not groups:
                return
            members = [reg for reg in shard if reg.bpk_id in groups]
            fetched = sum((local / f"{item['entry']['id']}.pdf").stat().st_size
                          for reg in members for item in groups[reg.bpk_id].values())
            self.fetched += fetched
            spec = {"workers": self.workers, "out": str(out), "regulations": {},
                    "second_model": None if self.second_model is None else str(self.second_model),
                    "lm_model": None if self.lm_model is None else str(self.lm_model), "lm_sha256": self.lm_sha256,
                    "script_models": None if self.script_models is None else str(self.script_models),
                    "table_models": None if self.table_models is None else str(self.table_models)}
            for reg in members:
                info = self.page_info(reg, groups[reg.bpk_id])
                spec["regulations"][reg.bpk_id] = {
                    file_id: {"pdf": str(local / f"{file_id}.pdf"), "pages": page_jobs(item, info.get(file_id, {}))}
                    for file_id, item in groups[reg.bpk_id].items()}
            (scratch / "spec.json").write_text(json.dumps(spec))
            env = dict(os.environ, TMPDIR=str(scratch), PYTHONUNBUFFERED="1")
            code = self.execute(["--with", f"indra-ocr=={INDRA_VERSION}", "python", "-m", f"{__package__}.records_pass",
                                 "--read", str(scratch / "spec.json")], env)
            if code:
                raise OSError(f"the reader exited {code}")
            outcomes = {}
            for reg in members:
                try:
                    outcomes[reg.bpk_id] = outcome_from_json(json.loads((out / f"{reg.bpk_id}.json").read_text()))
                except (OSError, ValueError) as exc:
                    failed[reg.bpk_id] = f"no readable outcome: {exc}"
            elapsed = time.monotonic() - begun
            self.keep(members, outcomes, out / "pages", failed)
            jobs = sum(len(item["pages"]) for files in spec["regulations"].values() for item in files.values())
            log(f"shard of {len(members)} regulations: {jobs} page jobs, fetched {fetched / 1e6:.1f} MB in "
                f"{staged:.1f} s, read {elapsed - staged:.1f} s, applied {time.monotonic() - begun - elapsed:.1f} s")

    def keep(self, members: list[Regulation], outcomes: dict[int, dict], pages: Path, failed: dict[int, str]) -> None:
        raise NotImplementedError

    def settle(self, reg: Regulation, outcome: dict, failed: dict[int, str]) -> None:
        """Take what ``outcome`` delivered off the regulation's work. Page errors count as a failed attempt."""
        left = remaining(self.works[reg.bpk_id], outcome)
        errors = [error for got in outcome.values() for error in got["errors"]]
        if left is None:
            self.finished.add(reg.bpk_id)
            del self.works[reg.bpk_id]
        else:
            self.works[reg.bpk_id] = left
        if errors:
            log(f"{reg.bpk_id}: {len(errors)} page errors, first: {errors[0]}")
        if left is not None:
            failed[reg.bpk_id] = "; ".join(errors[:3]) or "pages without a result"
        elif reg.bpk_id in failed:
            del failed[reg.bpk_id]


class LocalPass(Pass):
    """Writes the records of the machine it runs on.

    A record is written before the ledger of its directory and the directory's ``tier3_queue.json`` follow, so a
    kill in between leaves the ledger behind its record. ``unsynced`` names the records whose ledger and queue are not
    known to be current; ``repair`` brings them up to date on the next start."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.writing = threading.Lock()
        self.model = None
        self.db.execute("CREATE TABLE IF NOT EXISTS unsynced(directory TEXT NOT NULL, bpk_id INTEGER NOT NULL,"
                        " PRIMARY KEY(directory, bpk_id))")
        for stale in self.work.glob("pass-shard-*"):   # a killed run leaves its PDFs behind, and we hold the lock
            log(f"Removing scratch left by an earlier run: {stale}")
            shutil.rmtree(stale, ignore_errors=True)

    def repair(self) -> None:
        """Bring the ledger and queue of every directory with an unsynced record up to date."""
        by_directory: dict[str, list[int]] = {}
        for directory, bpk_id in self.db.execute("SELECT directory, bpk_id FROM unsynced ORDER BY directory, bpk_id"):
            by_directory.setdefault(directory, []).append(bpk_id)
        for directory, ids in by_directory.items():
            records = []
            for bpk_id in ids:
                with contextlib.suppress(OSError, ValueError):
                    records.append(json.loads((self.scan / directory / "regulations" / f"{bpk_id}.json").read_text()))
            log(f"Repairing the ledger of {directory}: {len(records)} records")
            self.sync(self.scan / directory, records, queue=True)
            self.db.execute("DELETE FROM unsynced WHERE directory = ?", (directory,))

    def finalize(self, batch: Path, members: list[Regulation]) -> None:
        """Write ``tier3_queue.json`` of ``batch`` from its ledger."""
        self.sync(batch, [], queue=True)
        self.db.execute("DELETE FROM unsynced WHERE directory = ?", (batch.relative_to(self.scan).as_posix(),))

    def sync(self, batch: Path, records: list[dict], queue: bool = False) -> None:
        store = StateStore(batch)
        try:
            store.ensure_bootstrapped()
            for record in records:
                store.upsert_regulation(record)
            if queue:
                write_queue(batch, store)
        finally:
            store.close()

    def keep(self, members: list[Regulation], outcomes: dict[int, dict], pages: Path, failed: dict[int, str]) -> None:
        self.apply(members, outcomes, pages, failed)

    def apply(self, members: list[Regulation], outcomes: dict[int, dict], pages: Path,
              failed: dict[int, str]) -> Counter:
        """Add the outcomes to their records.

        Order: check every outcome and build the new records in memory, write the GPU bundle, note the renders as
        done, note the records as unsynced, write each record, update the ledger. A regulation whose outcome is
        refused, whose record cannot be read or whose record cannot be written stays as it was."""
        stats = Counter()
        with self.writing:
            self.model = self.model or load_packaged_router()
            changed: dict[int, tuple[Path, dict]] = {}
            bundled = []
            for reg in members:
                outcome = outcomes.get(reg.bpk_id)
                if outcome is None:
                    continue
                try:
                    check_outcome(self.works[reg.bpk_id], outcome)
                    record = json.loads((self.scan / reg.path).read_text(encoding="utf-8"))
                    counts, queued = apply_outcome(record, outcome, self.model, self.lm_sha256, self.mixed)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    failed[reg.bpk_id] = f"outcome not applied: {exc}"
                    outcomes.pop(reg.bpk_id)
                    continue
                stats.update(counts)
                self.mixed_waiting += counts["mixed_waiting"]
                self.stored.update({key: counts[key] for key in ("guided_stored_pages", "guided_unedited_pages",
                                                                 "unlike_pages")})
                changed[reg.bpk_id] = (self.scan / reg.path, record)
                bundled += [(record["bpk_id"], file, page, turn) for file, page, turn in queued]
            self.bundle(bundled, pages)
            for bpk_id in changed:
                self.mark(self.works[bpk_id], outcomes[bpk_id])
            self.db.executemany("INSERT OR IGNORE INTO unsynced VALUES(?, ?)",
                                [(path.parent.parent.relative_to(self.scan).as_posix(), bpk_id)
                                 for bpk_id, (path, _) in changed.items()])
            by_directory: dict[Path, list[dict]] = {}
            for bpk_id, (path, record) in list(changed.items()):
                try:
                    write_record(path, record)
                except OSError as exc:
                    failed[bpk_id] = f"record not written: {exc}"
                    outcomes.pop(bpk_id)
                    del changed[bpk_id]
                    continue
                by_directory.setdefault(path.parent.parent, []).append(record)
            for directory, records in by_directory.items():
                self.sync(directory, records)
            for reg in members:
                if reg.bpk_id in outcomes:
                    self.settle(reg, outcomes[reg.bpk_id], failed)
        return stats

    def mark(self, work: dict, outcome: dict) -> None:
        for file_id, got in outcome.items():
            sha = work[file_id]["entry"]["sha256"]
            unedited = [n for n, edits in got.get("again", {}).items() if not edits]   # a page with edits has its candidate
            self.db.executemany("INSERT OR IGNORE INTO examined VALUES(?, ?, ?)", [
                *(("gpu", sha, n) for n in got["png"]), *(("unlike", sha, n) for n in got.get("unlike", ())),
                *((guided_step(self.lm_sha256), sha, n) for n in unedited)])

    def bundle(self, bundled: list[tuple[int, dict, dict, int]], pages: Path) -> None:
        """One zip in the layout the vLLM runner reads: ``pages/*.png`` and ``tier3_queue.json`` with an ``image``.

        An image that was turned upright says so in its entry (``turn``, degrees clockwise); the source link stays."""
        if not bundled:
            return
        entries = [{**queue_entry(bpk_id, file, page), "image": f"pages/{file['id']}_p{page['page']}.png",
                    **({"turn": turn} if turn else {})} for bpk_id, file, page, turn in bundled]
        name = hashlib.sha256("\n".join(entry["page_key"] for entry in entries).encode()).hexdigest()[:16]
        target = self.root / "gpu-bundles" / f"bundle-{name}.zip"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        try:
            with zipfile.ZipFile(temporary, "w") as archive:
                for entry in entries:
                    archive.write(pages / Path(entry["image"]).name, entry["image"])
                archive.writestr("tier3_queue.json", json.dumps(entries, ensure_ascii=False, indent=2))
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


class UnitPass(Pass):
    """The session side of a lane: keeps outcomes and renders in its scratch directory, writes no record."""

    def __init__(self, *args, units: dict[int, dict], **options):
        super().__init__(*args, **options)
        self.units = units

    def page_info(self, reg: Regulation, work: dict) -> dict:
        return self.units[reg.bpk_id]["info"]

    def keep(self, members: list[Regulation], outcomes: dict[int, dict], pages: Path, failed: dict[int, str]) -> None:
        results = self.root / "results"
        (results / "pages").mkdir(parents=True, exist_ok=True)
        for source in pages.glob("*.png"):
            shutil.move(source, results / "pages" / source.name)
        for reg in members:
            outcome = outcomes.get(reg.bpk_id)
            if outcome is None:
                continue
            kept = results / f"{reg.bpk_id}.json"
            total = outcome_from_json(json.loads(kept.read_text())) if kept.is_file() else {}
            write_atomic(kept, json.dumps(outcome_to_json(merge_outcome(total, outcome))))
            self.settle(reg, outcome, failed)


# --- the lanes -------------------------------------------------------------------------------------------------

def read_pass_result(path: Path, wanted: dict[int, dict], pages: Path) -> tuple[dict[int, dict], list[dict]]:
    """Outcomes and failures in a lane's result archive. Renders go to ``pages``, everything else stays in memory.

    Anything unexpected rejects the whole archive, as ``colab_run.read_result`` does for records."""
    outcomes: dict[int, dict] = {}
    failures: list[dict] = []
    total = 0
    renders = {(file_id, n) for work in wanted.values() for file_id, item in work.items() for n in item["gpu"]}
    pages.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(path, "r:gz") as tar:
            for member in tar:
                match = RESULT_MEMBER.fullmatch(member.name)
                if not match or not member.isfile() or member.size > colab_run.MAX_MEMBER_BYTES:
                    raise colab_run.ResultError(f"unexpected archive member {member.name!r}")
                total += member.size
                if total > colab_run.MAX_RESULT_BYTES:
                    raise colab_run.ResultError("result archive too large")
                stream = tar.extractfile(member)
                if match[2] is not None:
                    if (match[2], int(match[3])) not in renders:
                        raise colab_run.ResultError(f"{member.name} was not requested")
                    target = pages / f"{match[2]}_p{int(match[3])}.png"
                    with target.open("wb") as handle:
                        shutil.copyfileobj(stream, handle)
                    if target.stat().st_size != member.size:
                        raise colab_run.ResultError(f"{member.name} is truncated")
                    continue
                data = stream.read()
                if len(data) != member.size:
                    raise colab_run.ResultError(f"{member.name} is truncated")
                if match[1] is None:
                    if failures:
                        raise colab_run.ResultError("duplicate failures.json")
                    failures = colab_run.parse_failures(data, wanted)
                    continue
                bpk_id = int(match[1])
                if bpk_id not in wanted or bpk_id in outcomes:
                    raise colab_run.ResultError(f"outcome {bpk_id} was not requested or repeats")
                outcomes[bpk_id] = outcome_from_json(json.loads(data))
                check_outcome(wanted[bpk_id], outcomes[bpk_id])
            while tar.fileobj.read(1 << 20):   # the gzip trailer proves nothing was cut off
                pass
    except (tarfile.TarError, EOFError, OSError, ValueError) as exc:
        raise colab_run.ResultError(f"unreadable result archive: {exc!r}") from None
    for png in pages.glob("*.png"):
        with png.open("rb") as stream:
            if stream.read(8) != PNG:
                raise colab_run.ResultError(f"{png.name} is not a PNG")
    if missing := set(wanted) - set(outcomes) - {item["bpk_id"] for item in failures}:
        raise colab_run.ResultError(f"no outcome for {sorted(missing)[:5]}")
    return outcomes, failures


class PassLane(colab_run.Lane):
    """A lane that sends the plan for a unit instead of mapping files and takes readings back."""

    @property
    def command(self) -> str:
        sha = self.driver.run.lm_sha256
        return UNIT.rstrip("\n") + f" --lm-sha256 {sha}\n" if sha else UNIT

    def prepare(self, unit: list[Regulation]) -> dict[int, dict]:
        return {reg.bpk_id: self.driver.run.works[reg.bpk_id] for reg in unit}

    def pack(self, groups: dict[int, dict], unit: list[Regulation], target: Path) -> None:
        run = self.driver.run
        items = [{"reg": asdict(reg), "work": groups[reg.bpk_id], "info": run.page_info(reg, groups[reg.bpk_id])}
                 for reg in unit]
        with tarfile.open(target, "w:gz") as tar:
            data = json.dumps(items).encode()
            info = tarfile.TarInfo("unit.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    def install(self, batch: Path, unit: list[Regulation], groups: dict[int, dict], result: Path) -> int:
        driver, run = self.driver, self.driver.run
        pages = self.local / "pages"
        shutil.rmtree(pages, ignore_errors=True)
        try:
            outcomes, failures = read_pass_result(result, groups, pages)
        except colab_run.ResultError as exc:
            raise colab_run.Lost(str(exc), blame=True) from None
        failed: dict[int, str] = {}
        counts = run.apply(unit, outcomes, pages, failed)
        shutil.rmtree(pages, ignore_errors=True)
        by_id = {reg.bpk_id: reg for reg in unit}
        for item in failures:
            driver.fail(by_id[item["bpk_id"]], item["error"], item["attempts"])
        for bpk_id, error in failed.items():
            if bpk_id not in {item["bpk_id"] for item in failures}:
                driver.fail(by_id[bpk_id], error)
        return (counts["facts_pages"] + counts["indra_pages"] + counts["ruled_candidates"]
                + counts["second_pages"] + counts["mixed_pages"] + counts["faded_pages"] + counts["script_pages"]
                + counts["cells_pages"] + counts["guided_stored_pages"] + counts["guided_unedited_pages"] + counts["unlike_pages"])


def remote(unit_file: Path, result: Path, scratch: Path, lm_sha256: str | None = None) -> int:
    """The session side of a unit: read it with ``UnitPass`` and pack outcomes, renders and failures into ``result``."""
    items = json.loads(unit_file.read_text())
    members = [Regulation(**item["reg"]) for item in items]
    second_model = unit_file.parent / "models" / second_reader.MODEL_NAME   # sent with the code, see main
    tables_planned = any(work.get("cells") for item in items for work in item["work"].values())
    planned = tables_planned or any(work["second"] or work["mixed"] for item in items for work in item["work"].values())
    if planned or second_model.exists():
        try:
            second_reader.verify_model(second_model)
        except (OSError, ValueError) as exc:
            log(f"the second-reading model is missing or wrong in this session: {exc}")
            return EXIT_MODEL
    else:
        second_model = None
    lm_model = unit_file.parent / "models" / LM_NAME if lm_sha256 else None   # sent with the code, see main
    if lm_model:
        try:
            verify_lm_file(lm_model, lm_sha256)
        except (OSError, ValueError) as exc:
            log(f"the language model is missing or wrong in this session: {exc}")
            return EXIT_MODEL
    if any(work["mixed"] for item in items for work in item["work"].values()):
        try:
            mixed_reader.verify()   # the recognizer travels in the code bundle
        except (OSError, ValueError) as exc:
            log(f"the mixed recognizer is missing or wrong in this session: {exc}")
            return EXIT_MODEL
    script_models = unit_file.parent / "models" / "script"   # sent with the code, see main
    script_planned = any(work.get("script") for item in items for work in item["work"].values())
    if script_planned or script_models.exists():
        try:
            script_reader.verify_models(script_models)
        except (OSError, ValueError, RuntimeError) as exc:
            log(f"the script-reading models or tesseract are missing or wrong in this session: {exc}")
            return EXIT_MODEL
    else:
        script_models = None
    table_models = unit_file.parent / "models" / "tables"   # sent with the code, see main
    if tables_planned or table_models.exists():
        try:
            table_cells.verify_models(table_models)
        except (OSError, ValueError) as exc:
            log(f"the table models are missing or wrong in this session: {exc}")
            return EXIT_MODEL
    else:
        table_models = None
    shutil.rmtree(scratch, ignore_errors=True)
    runner = UnitPass(unit_file.parent, scratch / "out", scratch / "work", scratch / "out",
                      units={item["reg"]["bpk_id"]: item for item in items}, workers=colab_run.REMOTE_WORKERS,
                      shard=colab_run.UNIT_REGULATIONS, second_model=second_model, lm_model=lm_model,
                      lm_sha256=lm_sha256, script_models=script_models, table_models=table_models)
    runner.works = {item["reg"]["bpk_id"]: item["work"] for item in items}
    try:
        runner.convert_batch(scratch / "out", members)
    except NetworkDown:
        log("archive.org is unreachable from this session")
        return EXIT_NETWORK
    failures = [{"bpk_id": bpk_id, "attempts": attempts, "error": error}
                for bpk_id, attempts, error in runner.db.execute("SELECT bpk_id, attempts, error FROM failures")
                if bpk_id not in runner.finished]
    results = runner.root / "results"
    temporary = result.with_name(result.name + ".tmp")
    with tarfile.open(temporary, "w:gz") as tar:
        for reg in members:
            if (results / f"{reg.bpk_id}.json").is_file():
                tar.add(results / f"{reg.bpk_id}.json", f"results/{reg.bpk_id}.json")
        for png in sorted((results / "pages").glob("*.png")):
            tar.add(png, f"pages/{png.name}")
        data = json.dumps(failures).encode()
        info = tarfile.TarInfo("failures.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    temporary.replace(result)
    log(f"{len(runner.finished)} of {len(members)} regulations done, {len(failures)} failures")
    return 0


# --- entry point ------------------------------------------------------------------------------------------------

def load_gpu_pages(path: Path | None) -> set[str]:
    """Page keys of a JSON list of ``file_id:pN`` strings or queue entries, such as ``tier3_queue.json``."""
    if path is None:
        return set()
    items = json.loads(path.read_text(encoding="utf-8"))
    keys = {item if isinstance(item, str) else item["page_key"] for item in items}
    if not all(isinstance(key, str) and re.fullmatch(r".+:p\d+", key) for key in keys):
        raise ValueError(f"{path}: expected page keys like file_id:p3")
    return keys


def describe(run: Pass, members: list[Regulation]) -> str:
    counts = Counter()
    for reg in members:
        for item in run.works[reg.bpk_id].values():
            counts["files"] += 1
            counts.update({key: len(item.get(key, ())) for key in JOBS})
    base = (f"{len(members)} regulations, {counts['files']} PDFs, {counts['facts']} pages for facts, "
            f"{counts['indra']} Indra pages, {counts['tables']} table pages, {counts['second']} second readings, "
            f"{counts['mixed']} mixed readings, {counts['guided']} guided readings, {counts['gpu']} GPU renders")
    base = f"{base}, {counts['script']} script pages" if counts["script"] else base
    return f"{base}, {counts['cells']} automatic-table pages" if counts["cells"] else base


def lock(path: Path, message: str):
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(message) from None
    return handle


def main(argv: list[str] | None = None, *, colab: colab_run.Colab | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu-pages", type=Path, help="JSON list of page keys or Tier 3 queue entries to render")
    parser.add_argument("--lanes", type=int, default=0, help="Colab sessions to use, 0 to run on this machine")
    parser.add_argument("--plan", action="store_true", help="print what is left to do, fetch nothing, write nothing")
    parser.add_argument("--retry", action="store_true", help="forget earlier failures before starting")
    parser.add_argument("--limit", type=int, help="stop after this many regulations")
    parser.add_argument("--source-cache", type=Path, help="keep downloads here, reuse what it holds")
    parser.add_argument("--scan", type=Path, help="directory holding the output directories, default ../dharmasastra-out")
    parser.add_argument("--work", type=Path, help="scratch directory, default /tmp/dharmasastra-triage/records-pass")
    parser.add_argument("--second-model", type=Path,
                        help=f"the second reader's ONNX model, default <scan>/models/{second_reader.MODEL_NAME}")
    parser.add_argument("--lm-model", type=Path, help="the language model of the guided reading (.npz): read pages get an "
                                                      "indra_tiny_lm candidate; so are stored Indonesian pages that show their Indra reading. Needs --lm-sha256")
    parser.add_argument("--lm-sha256", help="the pinned SHA-256 of --lm-model, also sent to the Colab sessions")
    parser.add_argument("--no-second-reading", action="store_true", help="leave the second reading of numbers out")
    parser.add_argument("--mixed", action="store_true",
                        help=f"read the Indonesian pages of laws before {YEAR_BEFORE} again with the mixed recognizer: they get an "
                             "indra_mixed candidate. Needs --lm-model and the second reader")
    parser.add_argument("--script-models", type=Path,
                        help="directory holding pinned non-Latin ONNX and tessdata_best files, default <scan>/models/script if present")
    parser.add_argument("--no-script-reading", action="store_true", help="leave non-Latin script reading out")
    parser.add_argument("--table-models", type=Path,
                        help="directory holding the three pinned table ONNX files (see docs/tiered-pipeline.md): scanned pages whose "
                             "Indra reading has a Table block get the automatic table candidate. Needs the second reader")
    parser.add_argument("--workers", type=int, default=4, help="reader worker processes (default 4)")
    parser.add_argument("--read", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--remote", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.read:
        return read_main(args.read)
    if args.remote:
        return remote(args.remote, args.result, Path("/content/scratch"), args.lm_sha256)
    if not 0 <= args.lanes <= 5:
        parser.error("--lanes must be 0 to 5")
    repo = Path.cwd()
    if not (repo / "data/mapping").is_dir():
        parser.error("run this from the repository root")
    scan = (args.scan or repo.parent / "dharmasastra-out").resolve()
    second_model = None
    if not args.no_second_reading:
        second_model = (args.second_model or scan / "models" / second_reader.MODEL_NAME).resolve()
        try:
            second_reader.verify_model(second_model)
        except (OSError, ValueError) as exc:
            parser.exit(EXIT_MODEL, f"second-reading model: {exc}\nPass --second-model PATH to the pinned file, or "
                                    f"--no-second-reading.\n")
    table_models = None
    if args.table_models:
        if second_model is None:
            parser.error("--table-models needs the second reader")
        try:
            table_cells.verify_models(args.table_models)
        except (OSError, ValueError) as exc:
            parser.exit(EXIT_MODEL, f"table models: {exc}\n")
        table_models = args.table_models.resolve()
    if bool(args.lm_model) != bool(args.lm_sha256):
        parser.error("--lm-model and --lm-sha256 go together")
    if args.mixed and not (args.lm_model and second_model):
        parser.error("--mixed needs --lm-model and --lm-sha256, and the second reader")
    if args.mixed:
        try:
            mixed_reader.verify()
        except (OSError, ValueError) as exc:
            parser.exit(EXIT_MODEL, f"mixed recognizer: {exc}\n")
    if args.lm_model:
        try:
            verify_lm_file(args.lm_model, args.lm_sha256)
        except (OSError, ValueError) as exc:
            parser.exit(EXIT_MODEL, f"language model: {exc}\n")
    script_models = None
    if not args.no_script_reading:
        candidate_dir = args.script_models.resolve() if args.script_models else (scan / "models" / "script").resolve()
        if args.script_models or candidate_dir.exists():
            try:
                script_reader.verify_models(candidate_dir)
            except (OSError, ValueError, RuntimeError) as exc:
                parser.exit(EXIT_MODEL, f"script-reading models: {exc}\nPass --script-models DIR with the pinned files, "
                                        f"or --no-script-reading.\n")
            script_models = candidate_dir
    root = scan / "records-pass"
    work = args.work or Path("/tmp/dharmasastra-triage/records-pass")
    root.mkdir(parents=True, exist_ok=True)
    gpu = load_gpu_pages(args.gpu_pages)
    index, held = load_index(repo)
    with contextlib.ExitStack() as stack:
        stack.enter_context(lock(root / ".writer.lock", "Another records pass holds the writer lock"))
        if not args.plan:
            archive = scan / "archive"
            archive.mkdir(parents=True, exist_ok=True)
            stack.enter_context(lock(archive / ".writer.lock", "archive_run holds the writer lock"))
            stack.enter_context(lock(archive / ".colab.lock", "The Colab driver holds the lock"))
        run = LocalPass(repo, root, work, scan, gpu=gpu, limit=args.limit, source_cache=args.source_cache,
                        workers=args.workers, second_model=second_model,
                        lm_model=args.lm_model and args.lm_model.resolve(),
                        lm_sha256=args.lm_sha256, mixed=args.mixed, script_models=script_models,
                        table_models=table_models)
        stack.callback(run.db.close)
        if args.retry:
            run.db.execute("DELETE FROM failures")
        if not args.plan:
            run.repair()
        eligible = (lambda reg: reg.size is None or reg.size <= LANE_RESULT_BYTES) if args.lanes else (lambda reg: True)
        batches = list(run.plan(index, held, eligible))
        log(f"{describe(run, [reg for _, _, members in batches for reg in members])} in {len(batches)} directories")
        if args.plan:
            for label, _, members in batches:
                log(f"  {label}: {describe(run, members)}")
            return 0
        plan = iter(batches)
        run.plan = lambda index, held: plan
        if args.lanes and not batches:   # nothing to send: open no session, but stop one a killed driver left
            for number in range(1, args.lanes + 1):
                with contextlib.suppress(colab_run.ColabError):
                    (colab or colab_run.Colab()).stop(f"{colab_run.LANE_PREFIX}{number}")
            return 0
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: run.request_stop())
        try:
            if args.lanes:
                work.mkdir(parents=True, exist_ok=True)
                bundle = work / "code.tgz"
                extra = {f"models/{second_reader.MODEL_NAME}": second_model} if second_model else {}
                if args.lm_model:
                    extra[f"models/{LM_NAME}"] = args.lm_model
                if script_models:
                    for name in script_reader.MODELS:
                        extra[f"models/script/{name}"] = script_models / name
                if table_models:
                    for model in table_cells.MODELS.values():
                        extra[f"models/tables/{model['file']}"] = table_models / model["file"]
                colab_run.build_code_bundle(repo, bundle, extra or None)
                driver = colab_run.Driver(run, colab or colab_run.Colab(), bundle, args.lanes, lane=PassLane)
                signal.signal(signal.SIGTERM, lambda *_: driver.request_stop())
                signal.signal(signal.SIGINT, lambda *_: driver.request_stop())
                driver.start(index, held)
                try:
                    return 0 if driver.go() else 1
                finally:
                    driver.release()
            run.go(index, held)
        except Stop:
            log("Stopped by signal. State is saved, rerun to resume.")
        except LowDisk as exc:
            log(f"Stopping: {exc}")
        except NetworkDown:
            log("Stopping: archive.org stayed unreachable. Nothing was changed for the affected regulations, rerun to resume.")
            return EXIT_NETWORK
        log(f"Fetched {run.fetched / 1e6:.0f} MB. {len(run.works)} regulations still have work.")
        if run.stored["guided_stored_pages"] or run.stored["guided_unedited_pages"] or run.stored["unlike_pages"]:
            log(f"Guided reading of stored pages: {run.stored['guided_stored_pages']} got edits, "
                f"{run.stored['guided_unedited_pages']} had none; {run.stored['unlike_pages']} (mixed pages too) were not "
                f"the stored reading when read again and keep it.")
        if args.mixed and run.mixed_waiting:
            log(f"{run.mixed_waiting} pages that Indra read in this pass wait for their mixed reading: run the pass again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
