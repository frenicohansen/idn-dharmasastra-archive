"""One pass over finished records that rereads each original PDF once.

A finished record can still lack three things that need its PDF again: an Indra reading for a page the
learned native check rejects (``reroute`` counts these as ``needs_ocr_pages``), ruled-table candidates for
pages whose saved Indra reading has a Table block, and a render of each page named in a GPU page list.
``uv run records-pass`` plans the work from the records alone, so a regulation with nothing to do fetches
nothing. For the others it fetches and hash-checks the PDFs of one shard, does all three jobs per page,
deletes the PDFs and writes the records back. Readings are only added: nothing already under ``candidates``
changes, and a page's tier is chosen again only where Indra has just read it.

It reuses ``archive_run.Run`` for shards, scratch, retries and the failure ledger, and ``colab_run``'s driver
and lanes with ``--lanes N``. A lane's session gets the plan, not the records, and returns readings and page
renders that the driver checks and applies exactly as the local run does.

GPU renders go to ``<out>/gpu-bundles/*.zip``, one per shard, in the layout ``scripts/colab_tier3_runner.py``
reads. Rerun the export and the index of each output directory afterwards.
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

from . import colab_run
from .archive_run import (EXIT_NETWORK, LowDisk, NetworkDown, Regulation, Run, Stop, load_index, log, record_directories,
                          write_atomic)
from .indra_worker import gray_like_png, read_page
from .router_ml import load_packaged_router
from .ruled_tables import ENGINE as RULED, add_candidate, read_tables, review_candidate
from .sources import INDRA_VERSION, invalid_page, write_record, year_of
from .state import StateStore, jenis_of
from .structure import attach_legal_structure
from .tables import attach_tables
from .tiered import VLM, needs_indra, ocr_furniture, queue_entry, render_page, route_ocr, set_view, summarize, write_queue

INDRA = "indra_tiny"
GPU_PAGE_BYTES = 600_000   # one 300 DPI PNG, to size shards and to keep a lane's result under its limit
LANE_RESULT_BYTES = 2**30
PNG = b"\x89PNG\r\n\x1a\n"
RESULT_MEMBER = re.compile(r"results/(\d+)\.json|pages/([^/]+)_p(\d+)\.png|failures\.json")
UNIT = f"""
set -e
rm -f /content/result.tgz
cd {colab_run.REMOTE_REPO} && tar xzf /content/unit.tgz
uv run python -u -m idn_dharmasastra_archive.ocr.records_pass --remote {colab_run.REMOTE_REPO}/unit.json --result /content/result.tgz
"""


# --- the plan: what each record still needs, from the record alone ----------------------------------------------

def has_table(reading: dict) -> bool:
    return any(block.get("label") == "Table" for block in reading.get("blocks", ()))


def plan_record(record: dict, gpu: set[str], examined: set[tuple[str, str, int]]) -> dict | None:
    """Work by file id for the PDFs of ``record`` that need rereading, or None when nothing does.

    ``indra`` lists pages with no engine to take them, ``tables`` pages with a saved Table block and no ruled
    candidate that were not already examined, and ``gpu`` pages of the GPU list that are queued, or will be
    once Indra has read them, and have no render yet. ``examined`` holds ``(step, sha256, page)``."""
    work = {}
    for file in record["files"]:
        if file.get("format") != "pdf" or file.get("status") != "processed":
            continue
        year, sha = year_of(file["id"]), file["sha256"]
        indra, tables, gpu_pages = [], [], []
        for page in file["pages"]:
            number, candidates = page["page"], page["candidates"]
            wants_indra = needs_indra(page, year)
            if wants_indra:
                indra.append(number)
            elif (INDRA in candidates and has_table(candidates[INDRA]) and RULED not in candidates
                  and ("ruled", sha, number) not in examined):
                tables.append(number)
            if (f"{file['id']}:p{number}" in gpu and ("gpu", sha, number) not in examined and VLM not in candidates
                    and page["status"] != "failed" and (wants_indra or page["status"] == "tier3_queued")):
                gpu_pages.append(number)
        if indra or tables or gpu_pages:
            entry = {key: file[key] for key in ("id", "format", "sha256", "archive_url")}
            work[file["id"]] = {"entry": entry, "indra": indra, "tables": tables, "gpu": gpu_pages}
    return work or None


_planning: dict = {}


def start_planning(gpu: set[str], examined: set[tuple[str, str, int]]) -> None:
    _planning.update(gpu=gpu, examined=examined)


def plan_path(path: str) -> tuple[int, str, dict | None]:
    """``plan_record`` of one record file, with what the regulation needs besides its work."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    work = plan_record(record, _planning["gpu"], _planning["examined"])
    return record["bpk_id"], record["files"][0]["id"] if record["files"] else "", work


def remaining(work: dict, outcome: dict) -> dict | None:
    """``work`` less what ``outcome`` delivered, or None when nothing is left."""
    left = {}
    for file_id, item in work.items():
        got = outcome.get(file_id, {"indra": {}, "ruled": {}, "png": set()})
        rest = {"entry": item["entry"], "indra": [n for n in item["indra"] if n not in got["indra"]],
                "tables": [n for n in item["tables"] if n not in got["ruled"]],
                "gpu": [n for n in item["gpu"] if n not in got["png"]]}
        if rest["indra"] or rest["tables"] or rest["gpu"]:
            left[file_id] = rest
    return left or None


def merge_outcome(total: dict, new: dict) -> dict:
    for file_id, got in new.items():
        have = total.setdefault(file_id, {"indra": {}, "ruled": {}, "png": set(), "errors": []})
        have["indra"].update(got["indra"])
        have["ruled"].update(got["ruled"])
        have["png"] |= got["png"]
        have["errors"].extend(got["errors"])
    return total


def check_outcome(work: dict, outcome: dict) -> None:
    """Reject an outcome with anything the plan did not ask for or a reading that is not usable."""
    for file_id, got in outcome.items():
        item = work.get(file_id)
        if item is None:
            raise ValueError(f"unplanned file {file_id}")
        planned_tables = set(item["tables"]) | set(item["indra"])
        if not set(got["indra"]) <= set(item["indra"]) or not set(got["ruled"]) <= planned_tables:
            raise ValueError(f"{file_id}: readings for pages that were not planned")
        if not got["png"] <= set(item["gpu"]):
            raise ValueError(f"{file_id}: renders of pages that were not planned")
        for number, reading in got["indra"].items():
            if not isinstance(reading, dict) or (problem := invalid_page(reading)):
                raise ValueError(f"{file_id} page {number}: Indra reading {problem or 'is not an object'}")
        for number, reading in got["ruled"].items():
            if reading is not None and not (isinstance(reading, dict) and isinstance(reading.get("tables"), list)):
                raise ValueError(f"{file_id} page {number}: invalid ruled-table reading")


def outcome_to_json(outcome: dict) -> dict:
    return {file_id: {"indra": {str(n): v for n, v in got["indra"].items()},
                      "ruled": {str(n): v for n, v in got["ruled"].items()},
                      "png": sorted(got["png"]), "errors": got["errors"]} for file_id, got in outcome.items()}


def outcome_from_json(data: object) -> dict:
    try:
        return {file_id: {"indra": {int(n): v for n, v in got["indra"].items()},
                          "ruled": {int(n): v for n, v in got["ruled"].items()},
                          "png": {int(n) for n in got["png"]}, "errors": [str(e) for e in got["errors"]]}
                for file_id, got in data.items()}
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unreadable outcome: {exc!r}") from None


def apply_outcome(record: dict, outcome: dict, model) -> tuple[Counter, list[tuple[dict, dict]]]:
    """Add what ``outcome`` delivered to ``record`` in place.

    Indra readings go to pages that had none and those pages are routed again with the furniture of the whole
    file. Ruled candidates are added by ``ruled_tables.add_candidate``. Returns the counts and the
    ``(file, page)`` of every rendered page that is queued for Tier 3."""
    stats, queued = Counter(), []
    for file in record["files"]:
        got = outcome.get(file["id"])
        if got is None:
            continue
        pages = {page["page"]: page for page in file["pages"]}
        added = []
        for number, reading in got["indra"].items():
            page = pages[number]
            if INDRA not in page["candidates"]:
                page["candidates"][INDRA] = reading
                added.append(page)
        if added:
            year, furniture = year_of(file["id"]), ocr_furniture(file["pages"], model)
            for page in added:
                route_ocr(page, year, None, model, furniture)
                set_view(file["id"], page)
            file["outline"] = attach_legal_structure(file["pages"])
            file["table_links"] = attach_tables(file["pages"])
            stats["indra_pages"] += len(added)
        for number, reading in got["ruled"].items():
            stats["ruled_candidates"] += add_candidate(pages[number], reading)
        queued += [(file, pages[number]) for number in sorted(got["png"])
                   if pages[number]["status"] == "tier3_queued" and VLM not in pages[number]["candidates"]]
    if stats["indra_pages"]:
        summarize(record)
    return stats, queued


# --- reading: the part that runs under ``uv run --with indra-ocr`` ----------------------------------------------

_engines: dict = {}


def engines() -> dict:
    if not _engines:
        import cv2
        import indra_ocr

        if indra_ocr.__version__ != INDRA_VERSION:
            raise ValueError(f"records-pass requires indra-ocr {INDRA_VERSION}")
        cv2.setNumThreads(1)
        _engines["read"] = indra_ocr.load(variant="tiny", threads=2, math=False, furniture=True)
        _engines["ruled"] = indra_ocr.load(variant="tiny", threads=1, math=False, furniture=True).ocr
    return _engines


def cpu() -> float:
    """CPU seconds of this process and the children it waited for, so a loaded machine does not inflate a cost."""
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


def read_task(job: dict) -> dict:
    """Do the jobs of one page: Indra reading, ruled tables, GPU render. Each failure is an entry in ``errors``."""
    result = {"file_id": job["file_id"], "page": job["page"], "errors": [], "seconds": Counter()}
    pdf, number, seconds = Path(job["pdf"]), job["page"], result["seconds"]
    with tempfile.TemporaryDirectory() as temp:
        reading = job["saved"]
        if job["indra"] or reading is not None:
            try:
                begun = cpu()
                image = render_page(pdf, number, Path(temp), png=False)
                seconds["render"] += cpu() - begun
                if job["indra"]:
                    begun = cpu()
                    reading = read_page(engines()["read"], str(image))
                    seconds["indra"] += cpu() - begun
                    if problem := invalid_page(reading):
                        raise ValueError(f"Indra reading {problem}")
                    result["indra"] = reading
                if reading is not None and (not job["indra"] or has_table(reading)):
                    begun = cpu()
                    result["ruled"] = review_candidate(read_tables(gray_like_png(str(image)), engines()["ruled"]),
                                                       reading["markdown"], reading.get("lines", ()))
                    seconds["ruled"] += cpu() - begun
            except Exception as exc:  # one bad page must not end the shard
                result["errors"].append(f"{job['file_id']} page {number}: {type(exc).__name__}: {exc}")
        if job["gpu"]:
            try:
                begun = cpu()
                png = render_page(pdf, number, Path(temp), png=True)
                if png.read_bytes()[:8] != PNG:
                    raise ValueError("not a PNG")
                shutil.move(png, Path(job["pages"]) / f"{job['file_id']}_p{number}.png")
                seconds["png"] += cpu() - begun
                result["png"] = True
            except Exception as exc:
                result["errors"].append(f"{job['file_id']} page {number}: render failed: {type(exc).__name__}: {exc}")
    return result


def read_spec(spec: dict) -> dict[int, dict]:
    """The outcome by regulation of a shard's spec: pages spread over ``spec['workers']`` processes."""
    pages = Path(spec["out"]) / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    jobs = []
    for bpk_id, files in spec["regulations"].items():
        for file_id, item in files.items():
            numbers = sorted({*item["indra"], *map(int, item["saved"]), *item["gpu"]})
            for number in numbers:
                jobs.append({"bpk_id": bpk_id, "file_id": file_id, "page": number, "pdf": item["pdf"],
                             "indra": number in item["indra"], "saved": item["saved"].get(str(number)),
                             "gpu": number in item["gpu"], "pages": str(pages)})
    outcomes: dict[int, dict] = {}
    seconds, begun = Counter(), time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(spec["workers"], mp_context=context) as pool:
        for job, result in zip(jobs, pool.map(read_task, jobs, chunksize=4)):
            seconds.update(result["seconds"])
            got = outcomes.setdefault(job["bpk_id"], {}).setdefault(
                job["file_id"], {"indra": {}, "ruled": {}, "png": set(), "errors": []})
            got["errors"] += result["errors"]
            if "indra" in result:
                got["indra"][job["page"]] = result["indra"]
            if "ruled" in result:
                got["ruled"][job["page"]] = result["ruled"]
            if result.get("png"):
                got["png"].add(job["page"])
    print("reader: " + ", ".join(f"{key} {value:.1f} cpu-s" for key, value in sorted(seconds.items()))
          + f"; {len(jobs)} pages in {time.perf_counter() - begun:.1f} s on {spec['workers']} processes", flush=True)
    return outcomes


def read_main(spec_file: Path) -> int:
    spec = json.loads(spec_file.read_text())
    for bpk_id, outcome in read_spec(spec).items():
        write_atomic(Path(spec["out"]) / f"{bpk_id}.json", json.dumps(outcome_to_json(outcome)))
    return 0


# --- the run ------------------------------------------------------------------------------------------------------

class Pass(Run):
    """``Run`` over the regulations that have work. Subclasses decide what happens to an outcome."""

    def __init__(self, repo: Path, root: Path, work: Path, scan: Path, *, gpu: set[str] = frozenset(),
                 source_cache: Path | None = None, **options):
        super().__init__(repo, root, work, scan, **options)
        self.gpu, self.source_cache = gpu, source_cache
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
        with concurrent.futures.ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2), mp_context=context,
                                                    initializer=start_planning,
                                                    initargs=(self.gpu, self.examined())) as pool:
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

    def saved(self, reg: Regulation, work: dict) -> dict[str, dict[str, dict]]:
        """The saved Indra readings, by file and page, of the pages that get ruled-table candidates."""
        record = json.loads((self.scan / reg.path).read_text(encoding="utf-8"))
        wanted = {file_id: set(item["tables"]) for file_id, item in work.items()}
        return {file["id"]: {str(page["page"]): {"markdown": page["candidates"][INDRA]["markdown"],
                                                  "lines": page["candidates"][INDRA].get("lines", [])}
                             for page in file["pages"] if page["page"] in wanted.get(file["id"], ())}
                for file in record["files"] if file["id"] in wanted}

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
            spec = {"workers": self.workers, "out": str(out), "regulations": {}}
            for reg in members:
                saved = self.saved(reg, groups[reg.bpk_id])
                spec["regulations"][reg.bpk_id] = {
                    file_id: {"pdf": str(local / f"{file_id}.pdf"), "indra": item["indra"],
                              "saved": saved.get(file_id, {}), "gpu": item["gpu"]}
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
            jobs = sum(len(item[key]) for reg in members for item in groups[reg.bpk_id].values()
                       for key in ("indra", "tables", "gpu"))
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
    """Writes the records of the machine it runs on."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.writing = threading.Lock()
        self.model = None

    def finalize(self, batch: Path, members: list[Regulation]) -> None:
        """Write ``tier3_queue.json`` of ``batch`` from its ledger."""
        self.sync(batch, [], queue=True)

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
        """Add the outcomes to their records, bundle the renders, then record what was examined.

        A regulation whose outcome is refused or whose record cannot be read stays as it was."""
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
                    counts, queued = apply_outcome(record, outcome, self.model)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    failed[reg.bpk_id] = f"outcome not applied: {exc}"
                    outcomes.pop(reg.bpk_id)
                    continue
                stats.update(counts)
                changed[reg.bpk_id] = (self.scan / reg.path, record)
                bundled += [(record["bpk_id"], file, page) for file, page in queued]
            self.bundle(bundled, pages)
            by_directory: dict[Path, list[dict]] = {}
            for path, record in changed.values():
                write_record(path, record)
                by_directory.setdefault(path.parent.parent, []).append(record)
            for directory, records in by_directory.items():
                self.sync(directory, records)
            for reg in members:
                if reg.bpk_id in outcomes:
                    self.mark(self.works[reg.bpk_id], outcomes[reg.bpk_id])
                    self.settle(reg, outcomes[reg.bpk_id], failed)
        return stats

    def mark(self, work: dict, outcome: dict) -> None:
        for file_id, got in outcome.items():
            sha = work[file_id]["entry"]["sha256"]
            self.db.executemany("INSERT OR IGNORE INTO examined VALUES(?, ?, ?)",
                                [("ruled", sha, n) for n in got["ruled"]] + [("gpu", sha, n) for n in got["png"]])

    def bundle(self, bundled: list[tuple[int, dict, dict]], pages: Path) -> None:
        """One zip in the layout the vLLM runner reads: ``pages/*.png`` and ``tier3_queue.json`` with an ``image``."""
        if not bundled:
            return
        entries = [{**queue_entry(bpk_id, file, page), "image": f"pages/{file['id']}_p{page['page']}.png"}
                   for bpk_id, file, page in bundled]
        name = hashlib.sha256("\n".join(entry["page_key"] for entry in entries).encode()).hexdigest()[:16]
        target = self.root / "gpu-bundles" / f"bundle-{name}.zip"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        with zipfile.ZipFile(temporary, "w") as archive:
            for entry in entries:
                archive.write(pages / Path(entry["image"]).name, entry["image"])
            archive.writestr("tier3_queue.json", json.dumps(entries, ensure_ascii=False, indent=2))
        temporary.replace(target)


class UnitPass(Pass):
    """The session side of a lane: keeps outcomes and renders in its scratch directory, writes no record."""

    def __init__(self, *args, units: dict[int, dict], **options):
        super().__init__(*args, **options)
        self.units = units

    def saved(self, reg: Regulation, work: dict) -> dict:
        return self.units[reg.bpk_id]["saved"]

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

    command = UNIT

    def prepare(self, unit: list[Regulation]) -> dict[int, dict]:
        return {reg.bpk_id: self.driver.run.works[reg.bpk_id] for reg in unit}

    def pack(self, groups: dict[int, dict], unit: list[Regulation], target: Path) -> None:
        run = self.driver.run
        items = [{"reg": asdict(reg), "work": groups[reg.bpk_id], "saved": run.saved(reg, groups[reg.bpk_id])}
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
        return counts["indra_pages"] + counts["ruled_candidates"]


def remote(unit_file: Path, result: Path, scratch: Path) -> int:
    """The session side of a unit: read it with ``UnitPass`` and pack outcomes, renders and failures into ``result``."""
    items = json.loads(unit_file.read_text())
    members = [Regulation(**item["reg"]) for item in items]
    shutil.rmtree(scratch, ignore_errors=True)
    runner = UnitPass(unit_file.parent, scratch / "out", scratch / "work", scratch / "out",
                      units={item["reg"]["bpk_id"]: item for item in items}, workers=colab_run.REMOTE_WORKERS,
                      shard=colab_run.UNIT_REGULATIONS)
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
            counts.update({key: len(item[key]) for key in ("indra", "tables", "gpu")})
    return (f"{len(members)} regulations, {counts['files']} PDFs, {counts['indra']} Indra pages, "
            f"{counts['tables']} table pages, {counts['gpu']} GPU renders")


def lock(path: Path, message: str):
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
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
    parser.add_argument("--read", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--remote", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.read:
        return read_main(args.read)
    if args.remote:
        return remote(args.remote, args.result, Path("/content/scratch"))
    if not 0 <= args.lanes <= 5:
        parser.error("--lanes must be 0 to 5")
    repo = Path.cwd()
    if not (repo / "data/mapping").is_dir():
        parser.error("run this from the repository root")
    scan = (args.scan or repo.parent / "dharmasastra-out").resolve()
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
        run = LocalPass(repo, root, work, scan, gpu=gpu, limit=args.limit, source_cache=args.source_cache, workers=4)
        stack.callback(run.db.close)
        if args.retry:
            run.db.execute("DELETE FROM failures")
        eligible = (lambda reg: reg.size is None or reg.size <= LANE_RESULT_BYTES) if args.lanes else (lambda reg: True)
        batches = list(run.plan(index, held, eligible))
        log(f"{describe(run, [reg for _, _, members in batches for reg in members])} in {len(batches)} directories")
        if args.plan:
            for label, _, members in batches:
                log(f"  {label}: {describe(run, members)}")
            return 0
        plan = iter(batches)
        run.plan = lambda index, held: plan
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: run.request_stop())
        try:
            if args.lanes:
                work.mkdir(parents=True, exist_ok=True)
                bundle = work / "code.tgz"
                colab_run.build_code_bundle(repo, bundle)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
