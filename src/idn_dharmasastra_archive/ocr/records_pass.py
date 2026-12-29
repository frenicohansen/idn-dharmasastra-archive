"""One pass over finished records that rereads each original PDF once.

A finished record lacks things that only its PDF holds. Every page lacks its PDF facts (``page_facts``: ink map,
ruling lines, word positions, page size). Some pages lack an Indra reading because the learned native check
rejects their text layer (``reroute`` counts these as ``needs_ocr_pages``) or because the ink map shows that the
text layer holds only a header or footer. Pages whose saved Indra reading has a Table block lack ruled-table
candidates, and pages named in a GPU page list lack a render for the vLLM runner.

``uv run records-pass`` plans the work from the records alone. It fetches and hash-checks the PDFs of one shard,
does every job of every page from one render, deletes the PDFs and writes the records back. A PDF whose pages all
have their facts and need nothing else is not fetched. Readings are only added: nothing already under
``candidates`` changes, and a page is routed again only where Indra has just read it.

Every page whose reading is Indra's also gets a second reading of its lines that hold numbers
(``second_reader``, PP-OCRv5 on the same 300 DPI render), stored as ``page["second_reading"]`` and never in place of
a text. The model file is read by path and checked against its pinned SHA-256 (``--second-model``, or
``--no-second-reading`` to leave the job out). A page that already has a second reading by that model is skipped.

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

from . import colab_run
from .archive_run import (EXIT_NETWORK, LowDisk, NetworkDown, Regulation, Run, Stop, load_index, log, record_directories,
                          write_atomic)
from .convert import summarize
from .judge.ocr_router import load_packaged_router, ocr_furniture, route_ocr
from .judge.page import image_body, image_body_remaining, needs_indra
from .read import guided_reading, orientation, page_facts, second_reader
from .read.indra import invalid_page
from .read.indra_worker import GuidedLM, gray_like_png, read_page, verify_lm_file
from .read.poppler import capture, pdf_page_count, render_page
from .read.ruled_tables import ENGINE as RULED, add_candidate, read_tables, review_candidate
from .record import INDRA_VERSION, VLM, jenis_of, write_record, year_of
from .state import StateStore, queue_entry, write_queue
from .structure.outline import attach_legal_structure
from .structure.tables import attach_tables
from .structure.view import set_view

INDRA = "indra_tiny"
KEY = page_facts.KEY
GPU_PAGE_BYTES = 600_000   # one 300 DPI PNG, to size shards and to keep a lane's result under its limit
EXIT_MODEL = 3            # the second-reading or the language model is not what is pinned
LM_NAME = "indra_id_law_lm.npz"   # the language model of the guided reading, under models/ beside the code of a lane
LANE_RESULT_BYTES = 2**30
CHUNK_PAGES = 20           # pages one reader task handles with one Poppler call each for text and render
PNG = b"\x89PNG\r\n\x1a\n"
RESULT_MEMBER = re.compile(r"results/(\d+)\.json|pages/([^/]+)_p(\d+)\.png|failures\.json")
JOBS = ("facts", "indra", "tables", "gpu", "second")
UNIT = f"""
set -e
rm -f /content/result.tgz
cd {colab_run.REMOTE_REPO} && tar xzf /content/unit.tgz
uv run python -u -m {__spec__.name} --remote {colab_run.REMOTE_REPO}/unit.json --result /content/result.tgz
"""


# --- the plan: what each record still needs, from the record alone ----------------------------------------------

def has_table(reading: dict) -> bool:
    return any(block.get("label") == "Table" for block in reading.get("blocks", ()))


def wants_second(page: dict, model_sha256: str) -> bool:
    """The page's text is an Indra reading (not one queued for Tier 3) with no second reading by the model with
    ``model_sha256``."""
    reading = page["candidates"].get(INDRA)
    return (reading is not None and page["selected_engine"] == INDRA and page["status"] in ("auto_accepted", "needs_review")
            and (page.get("second_reading") or {}).get("model_sha256") != model_sha256
            and bool(line_boxes(reading)))


def plan_record(record: dict, gpu: set[str], examined: set[tuple[str, str, int]],
                second: str | None = None) -> dict | None:
    """Work by file id for the PDFs of ``record`` that need rereading, or None when nothing does.

    ``facts`` lists pages without ``pdf_facts``, ``indra`` pages with no engine to take them, ``tables`` pages with
    a saved Table block, no ruled candidate and no note that the ruled reader looked, and ``gpu`` pages of the GPU
    list that are queued, or will be once Indra has read them, and have no render yet. ``second``, the SHA-256 of the second
    reader's model, lists pages whose Indra reading is their text and that lack a second reading by that model. ``examined`` holds
    ``("gpu", sha256, page)`` for renders already bundled."""
    work = {}
    for file in record["files"]:
        if file.get("format") != "pdf" or file.get("status") != "processed":
            continue
        year, sha = year_of(file["id"]), file["sha256"]
        lists = {job: [] for job in JOBS}
        for page in file["pages"]:
            number, candidates = page["page"], page["candidates"]
            wants_indra = needs_indra(page, year)
            if KEY not in page or (wants_indra and image_body(page)):
                lists["facts"].append(number)  # refresh ink outside both readings when Indra reads an image body
            if wants_indra:
                lists["indra"].append(number)
            elif (INDRA in candidates and has_table(candidates[INDRA]) and RULED not in candidates
                  and "ruled_tables" not in page):
                lists["tables"].append(number)
            if second and wants_second(page, second):
                lists["second"].append(number)
            if (f"{file['id']}:p{number}" in gpu and ("gpu", sha, number) not in examined and VLM not in candidates
                    and page["status"] != "failed" and (wants_indra or page["status"] == "tier3_queued")):
                lists["gpu"].append(number)
        if any(lists.values()):
            entry = {key: file[key] for key in ("id", "format", "sha256", "archive_url")}
            work[file["id"]] = {"entry": entry, **lists}
    return work or None


_planning: dict = {}


def start_planning(gpu: set[str], examined: set[tuple[str, str, int]], second: str | None = None) -> None:
    _planning.update(gpu=gpu, examined=examined, second=second)


def plan_path(path: str) -> tuple[int, str, dict | None]:
    """``plan_record`` of one record file, with what the regulation needs besides its work."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    work = plan_record(record, _planning["gpu"], _planning["examined"], _planning["second"])
    return record["bpk_id"], record["files"][0]["id"] if record["files"] else "", work


def empty_outcome() -> dict:
    return {"indra": {}, "guided": {}, "ruled": {}, "png": set(), "facts": {}, "second": {}, "orientation": {}, "turn": {},
            "poppler": None, "errors": []}


def remaining(work: dict, outcome: dict) -> dict | None:
    """``work`` less what ``outcome`` delivered, or None when nothing is left."""
    left = {}
    for file_id, item in work.items():
        got = outcome.get(file_id) or empty_outcome()
        rest = {"entry": item["entry"], "facts": [n for n in item["facts"] if n not in got["facts"]],
                "indra": [n for n in item["indra"] if n not in got["indra"]],
                "tables": [n for n in item["tables"] if n not in got["ruled"]],
                "gpu": [n for n in item["gpu"] if n not in got["png"]],
                "second": [n for n in item["second"] if n not in got["second"]]}
        if any(rest[job] for job in JOBS):
            left[file_id] = rest
    return left or None


def merge_outcome(total: dict, new: dict) -> dict:
    for file_id, got in new.items():
        have = total.setdefault(file_id, empty_outcome())
        have["indra"].update(got["indra"])
        have["guided"].update(got["guided"])
        have["ruled"].update(got["ruled"])
        have["facts"].update(got["facts"])
        have["second"].update(got["second"])
        have["orientation"].update(got["orientation"])
        have["turn"].update(got["turn"])
        have["png"] |= got["png"]
        have["poppler"] = got["poppler"] or have["poppler"]
        have["errors"].extend(got["errors"])
    return total


def check_outcome(work: dict, outcome: dict) -> None:
    """Reject an outcome with anything the plan did not ask for or a reading or fact that is not usable.

    A page the plan only wanted facts for may also come back with an Indra reading, because its ink map showed
    that the text layer leaves the body unread, and with a ruled candidate and a second reading for that reading."""
    for file_id, got in outcome.items():
        item = work.get(file_id)
        if item is None:
            raise ValueError(f"unplanned file {file_id}")
        asked = set(item["facts"]) | set(item["indra"])
        if (not set(got["facts"]) <= set(item["facts"]) or not set(got["indra"]) <= asked
                or not set(got["ruled"]) <= asked | set(item["tables"])):
            raise ValueError(f"{file_id}: results for pages that were not planned")
        if not set(got["guided"]) <= set(got["indra"]) or not all(isinstance(e, list) for e in got["guided"].values()):
            raise ValueError(f"{file_id}: guided edits for pages without a new Indra reading")
        if not set(got["second"]) <= set(item["second"]) | asked:
            raise ValueError(f"{file_id}: second readings for pages that were not planned")
        if not set(got["orientation"]) <= set().union(*(item[job] for job in JOBS)) | asked:
            raise ValueError(f"{file_id}: orientations for pages that were not planned")
        for number, value in got["orientation"].items():
            if problem := orientation.invalid(value):
                raise ValueError(f"{file_id} page {number}: orientation {problem}")
        if not set(got["turn"]) <= got["png"] or not set(got["turn"].values()) <= {90, 180, 270}:
            raise ValueError(f"{file_id}: turns of pages that were not rendered, or not quarter turns")
        if not got["png"] <= set(item["gpu"]):
            raise ValueError(f"{file_id}: renders of pages that were not planned")
        for number, reading in got["indra"].items():
            if not isinstance(reading, dict) or (problem := invalid_page(reading)):
                raise ValueError(f"{file_id} page {number}: Indra reading {problem or 'is not an object'}")
        for number, reading in got["ruled"].items():
            if reading is not None and not (isinstance(reading, dict) and isinstance(reading.get("tables"), list)):
                raise ValueError(f"{file_id} page {number}: invalid ruled-table reading")
        for number, facts in got["facts"].items():
            if problem := page_facts.invalid_facts(facts):
                raise ValueError(f"{file_id} page {number}: facts {problem}")
        for number, reading in got["second"].items():
            if problem := second_reader.invalid_second_reading(reading):
                raise ValueError(f"{file_id} page {number}: second reading {problem}")


def outcome_to_json(outcome: dict) -> dict:
    return {file_id: {"indra": {str(n): v for n, v in got["indra"].items()},
                      "guided": {str(n): v for n, v in got["guided"].items()},
                      "ruled": {str(n): v for n, v in got["ruled"].items()},
                      "facts": {str(n): v for n, v in got["facts"].items()},
                      "second": {str(n): v for n, v in got["second"].items()},
                      "orientation": {str(n): v for n, v in got["orientation"].items()},
                      "turn": {str(n): v for n, v in got["turn"].items()}, "poppler": got["poppler"],
                      "png": sorted(got["png"]), "errors": got["errors"]} for file_id, got in outcome.items()}


def outcome_from_json(data: object) -> dict:
    try:
        result = {file_id: {"indra": {int(n): v for n, v in got["indra"].items()},
                            "guided": {int(n): v for n, v in got.get("guided", {}).items()},
                            "ruled": {int(n): v for n, v in got["ruled"].items()},
                            "facts": {int(n): v for n, v in got["facts"].items()},
                            "second": {int(n): v for n, v in got.get("second", {}).items()},
                            "orientation": {int(n): v for n, v in got.get("orientation", {}).items()},
                            "turn": {int(n): v for n, v in got.get("turn", {}).items()}, "poppler": got["poppler"],
                            "png": {int(n) for n in got["png"]}, "errors": [str(e) for e in got["errors"]]}
                  for file_id, got in data.items()}
        if not all(got["poppler"] is None or isinstance(got["poppler"], str) for got in result.values()):
            raise TypeError("poppler")
        return result
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unreadable outcome: {exc!r}") from None


def apply_outcome(record: dict, outcome: dict, model, lm_sha256: str | None = None) -> tuple[Counter, list[tuple[dict, dict]]]:
    """Add what ``outcome`` delivered to ``record`` in place.

    Facts go under their own key on the page. Indra readings go to pages that had none and those pages are routed
    again with the furniture of the whole file. Ruled candidates are added by ``ruled_tables.add_candidate`` and
    every page the ruled reader looked at is noted in ``ruled_tables``, so that "none found" differs from "not
    run". An orientation goes beside the Indra reading it describes and is kept once. Returns the counts and the
    ``(file, page, turn)`` of every rendered page that is queued for Tier 3, ``turn`` being the degrees its image was
    turned upright (0 when it was not). With ``lm_sha256`` the guided edits of the new Indra readings become their
    ``indra_tiny_lm`` candidates."""
    stats, queued = Counter(), []
    for file in record["files"]:
        got = outcome.get(file["id"])
        if got is None:
            continue
        pages = {page["page"]: page for page in file["pages"]}
        for number, facts in got["facts"].items():
            pages[number][KEY] = facts
        if got["facts"]:
            file[KEY] = {"poppler": got["poppler"], "dpi": page_facts.DPI}
            stats["facts_pages"] += len(got["facts"])
        added = []
        for number, reading in got["indra"].items():
            page = pages[number]
            if INDRA not in page["candidates"]:
                page["candidates"][INDRA] = reading
                added.append(page)
        if added:
            year, furniture = year_of(file["id"]), ocr_furniture(file["pages"], model)
            for page in added:
                route_ocr(page, year, model, furniture)
                set_view(file["id"], page)
            edits = {page["page"]: got["guided"][page["page"]] for page in added if page["page"] in got["guided"]}
            if lm_sha256 and edits:
                if problems := guided_reading.attach(file["pages"], edits, lm_sha256, file["id"], file.get("bpk_detail_url")):
                    raise ValueError(f"{file['id']}: {problems[0]}")
                stats["guided_pages"] += len(edits)
            file["outline"] = attach_legal_structure(file["pages"])
            file["table_links"] = attach_tables(file["pages"])
            stats["indra_pages"] += len(added)
        for number, value in got["orientation"].items():   # what is true of the Indra reading, kept once
            if INDRA in pages[number]["candidates"] and "orientation" not in pages[number]:
                pages[number]["orientation"] = value
                stats["orientation_pages"] += 1
        for number, reading in got["second"].items():
            if INDRA in pages[number]["candidates"]:   # beside the reading it is about, never in its place
                pages[number]["second_reading"] = reading
                stats["second_pages"] += 1
        for number, reading in got["ruled"].items():
            stats["ruled_candidates"] += add_candidate(pages[number], reading)
            pages[number]["ruled_tables"] = {RULED: len(reading["tables"]) if reading else 0}
        queued += [(file, pages[number], got["turn"].get(number, 0)) for number in sorted(got["png"])
                   if pages[number]["status"] == "tier3_queued" and VLM not in pages[number]["candidates"]]
    if stats["indra_pages"]:
        summarize(record)
    return stats, queued


def page_jobs(item: dict, info: dict) -> dict[str, dict]:
    """The jobs of every page of one file's work, as the reader takes them.

    ``info`` is what the record knows of the pages: ``boxes`` (Indra line boxes) and ``saved`` (the reading, for a
    page that gets ruled tables) of a page with an Indra reading, ``lines`` (its lines, for a second reading and
    the turn), ``orient`` when the page has no ``orientation`` yet and ``orientation`` when it has, ``flag`` for a
    Tier 1 page without a reading."""
    lists = {job: set(item[job]) for job in JOBS}
    jobs = {}
    for number in sorted(set().union(*lists.values())):
        extra = info.get(str(number), {})
        jobs[str(number)] = {"facts": number in lists["facts"], "indra": number in lists["indra"],
                             "saved": extra.get("saved") if number in lists["tables"] else None,
                             "gpu": number in lists["gpu"], "flag": bool(extra.get("flag")),
                             "boxes": extra.get("boxes"), "second": number in lists["second"],
                             "lines": extra.get("lines"), "orient": bool(extra.get("orient")),
                             "orientation": extra.get("orientation")}
    return jobs


# --- reading: the part that runs under ``uv run --with indra-ocr`` ----------------------------------------------

_engines: dict = {}


def engines() -> dict:
    if "read" not in _engines:
        import cv2
        import indra_ocr

        if indra_ocr.__version__ != INDRA_VERSION:
            raise ValueError(f"records-pass requires indra-ocr {INDRA_VERSION}")
        cv2.setNumThreads(1)
        _engines["read"] = indra_ocr.load(variant="tiny", threads=2, math=False, furniture=True)
        _engines["ruled"] = indra_ocr.load(variant="tiny", threads=1, math=False, furniture=True).ocr
    return _engines


def second_engine(model: str) -> second_reader.SecondReader:
    if "second" not in _engines:
        _engines["second"] = second_reader.SecondReader(Path(model), threads=2)
    return _engines["second"]


def lm_engine(task: dict) -> GuidedLM | None:
    """The language model of the guided reading, loaded once per process, or None when the run has none."""
    if not task["lm_model"]:
        return None
    if "lm" not in _engines:
        _engines["lm"] = GuidedLM(Path(task["lm_model"]), engines()["read"].ocr.vocab, expected_sha256=task["lm_sha256"])
    return _engines["lm"]


def cpu() -> float:
    """CPU seconds of this process and the children it waited for, so a loaded machine does not inflate a cost."""
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


def render_gray(pdf: Path, numbers: list[int], temp: Path) -> dict[int, object]:
    """The pages ``numbers`` at the facts' DPI as gray arrays, from one Poppler call."""
    import cv2

    capture(["pdftoppm", "-f", str(min(numbers)), "-l", str(max(numbers)), "-r", str(page_facts.DPI), "-gray",
             str(pdf.resolve()), str(temp / "g")], timeout=300)
    grays = {}
    for path in temp.glob("g-*.pgm"):
        number = int(path.stem.split("-")[1])
        if number in numbers:
            grays[number] = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        path.unlink()
    return grays


def line_boxes(reading: dict | None) -> list[list[int]]:
    return [line["box"] for line in (reading or {}).get("lines", ()) if len(line.get("box") or ()) == 4]


def pdf_frame_boxes(boxes: list[list[int]], turn: int, shape: tuple[int, int]) -> list[list[int]]:
    """Map upright Indra rectangles back to the original page raster."""
    h, w = shape
    if turn == 90:
        return [[y0, h - x1, y1, h - x0] for x0, y0, x1, y1 in boxes]
    if turn == 180:
        return [[w - x1, h - y1, w - x0, h - y0] for x0, y0, x1, y1 in boxes]
    if turn == 270:
        return [[w - y1, x0, w - y0, x1] for x0, y0, x1, y1 in boxes]
    return boxes


def ruled_strip(facts: dict, shape: tuple[int, int]) -> bool:
    """Several long vertical rules confined to a narrow strip suggest a landscape table on a portrait page."""
    h, w = shape
    rules = [tuple(map(int, box.split())) for box in facts["rules"]["v"]]
    long = [x for x, _, _, length in rules if length >= h / 12]  # 100 DPI length vs 300 DPI height
    return h > w and len(long) >= 2 and max(long) - min(long) <= w / 12


def reading_strength(reading: dict) -> float:
    return sum(sum(char.isalpha() for char in line["text"]) * line.get("conf", 0.0) for line in reading["lines"])


def turn_upright(png: Path, result: dict, job: dict) -> int:
    """Turn the GPU render of a page upright, in place, when its turn is clear; returns the degrees (clockwise), 0 for none.

    The orientation is what Indra reported in this visit or what the record keeps. A page that is upright, or whose
    orientation is not known, is not read or written again: its file stays as ``pdftoppm`` made it."""
    import cv2
    import numpy

    lines = result["indra"]["lines"] if "indra" in result else job["lines"]
    known = result.get("orientation") or job["orientation"]
    if not known or not known["rotation"] or not lines:
        return 0
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    degrees = orientation.gpu_turn(known, gray, lines)
    if degrees:
        image = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        if not cv2.imwrite(str(png), numpy.ascontiguousarray(numpy.rot90(image, -degrees // 90))):
            raise ValueError("cannot write the turned render")
    return degrees


def read_chunk(task: dict) -> dict:
    """Do the jobs of up to ``CHUNK_PAGES`` pages of one PDF, rendering each page once.

    A page that needs the 300 DPI render for Indra or ruled tables gets its facts from that render shrunk to the
    facts' DPI; the others are rendered at that DPI by one Poppler call. Returns ``{"pages": {n: result}}``. A
    page that fails has its errors and none of its results."""
    import cv2
    import numpy as np

    pdf, seconds, results = Path(task["pdf"]), Counter(), {}
    jobs, cause = task["pages"], None
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        words, small = {}, {}
        asked = [job["page"] for job in jobs if job["facts"]]
        if asked:
            try:
                begun = cpu()
                words = page_facts.read_words(pdf, min(asked), max(asked))
                seconds["words"] += cpu() - begun
                direct = [job["page"] for job in jobs if job["facts"] and not (job["indra"] or job["saved"])]
                if direct:
                    begun = cpu()
                    small = render_gray(pdf, direct, temp)
                    seconds["facts_render"] += cpu() - begun
            except Exception as exc:  # the pages of this chunk fail one by one below
                cause = f"{type(exc).__name__}: {exc}"
        for job in jobs:
            number = job["page"]
            result = results[number] = {"errors": []}
            try:
                reading, gray300 = job["saved"], None

                def render300():
                    begun = cpu()
                    image = render_page(pdf, number, temp, png=False)
                    gray = gray_like_png(str(image))
                    seconds["render"] += cpu() - begun
                    return gray

                def read_indra(gray, rotation=None):
                    begun = cpu()
                    turn = {}
                    lm, edits = lm_engine(task), []
                    found = read_page(engines()["read"], gray, turn, rotation=rotation, lm_model=lm,
                                      edits_out=edits if lm else None)
                    seconds["indra"] += cpu() - begun
                    if problem := invalid_page(found):
                        raise ValueError(f"Indra reading {problem}")
                    return found, {**turn, "by": "indra"}, edits if lm else None

                def read_second(gray, lines):
                    """The second reading of the lines of an Indra reading, kept apart: its failure costs nothing else."""
                    if not task["second_model"]:
                        return
                    try:
                        begun = cpu()
                        result["second"] = second_reader.second_reading(second_engine(task["second_model"]), gray, lines)
                        seconds["second"] += cpu() - begun
                    except Exception as exc:
                        result["errors"].append(f"{task['file_id']} page {number}: second reading failed: "
                                                f"{type(exc).__name__}: {exc}")

                def facts_of(boxes):
                    begun = cpu()
                    gray = small.get(number)
                    if gray is None:
                        if gray300 is None:
                            raise ValueError(cause or "no render")
                        shrink = page_facts.DPI / 300
                        gray = cv2.resize(gray300, (round(gray300.shape[1] * shrink), round(gray300.shape[0] * shrink)),
                                          interpolation=cv2.INTER_AREA)
                    found = page_facts.page_facts(gray, task["sizes"].get(str(number), "0.0 0.0 0"),
                                                  words.get(number), boxes)
                    seconds["facts"] += cpu() - begun
                    return found

                if job["indra"] or job["second"] or job["orient"] or reading is not None:
                    gray300 = render300()
                if job["indra"]:
                    reading, turn, edits = read_indra(gray300)
                    result.update(indra=reading, orientation=turn)
                    if edits is not None:
                        result["guided"] = edits
                elif job["second"]:
                    read_second(gray300, job["lines"])
                if job["orient"] and not job["indra"] and job["lines"]:   # a reading made before orientations were kept
                    result["orientation"] = orientation.derive(gray300, job["lines"])
                    if result["orientation"]["rotation"]:   # the boxes point at a turn: only Indra's own report counts
                        turn = {}
                        read_page(engines()["read"], gray300, turn)
                        result["orientation"] = {**turn, "by": "indra"}
                if job["facts"]:
                    boxes = job["boxes"] if job["boxes"] is not None else line_boxes(reading)
                    known = result.get("orientation") or job["orientation"]
                    if known and known["rotation"] and boxes:
                        if gray300 is None:
                            gray300 = render300()
                        boxes = pdf_frame_boxes(boxes, known["rotation"], gray300.shape)
                    facts = facts_of(boxes)
                    if job["flag"] and reading is None and image_body({KEY: facts}):
                        seconds["flagged_pages"] += 1
                        gray300 = render300()
                        reading, turn, edits = read_indra(gray300)
                        result.update(indra=reading, orientation=turn)
                        if edits is not None:
                            result["guided"] = edits
                        facts = facts_of(pdf_frame_boxes(line_boxes(reading), turn["rotation"], gray300.shape))
                    if ("indra" in result and not turn["rotation"] and image_body_remaining({KEY: facts})
                            and ruled_strip(facts, gray300.shape)):
                        for degrees in (90, 270):
                            try:
                                alternative, direction, alternative_edits = read_indra(gray300, rotation=degrees)
                            except ValueError:
                                continue
                            if not has_table(alternative) or reading_strength(alternative) <= reading_strength(reading):
                                continue
                            revised = facts_of(pdf_frame_boxes(line_boxes(alternative), direction["rotation"], gray300.shape))
                            if revised["ink_out"] < facts["ink_out"]:
                                reading, turn, facts = alternative, direction, revised
                                result.update(indra=reading, orientation=turn)
                                if alternative_edits is not None:
                                    result["guided"] = alternative_edits
                    result["facts"] = facts
                if "indra" in result:
                    frame = np.ascontiguousarray(np.rot90(gray300, -turn["rotation"] // 90))
                    read_second(frame, reading["lines"])
                if reading is not None and (job["saved"] is not None or has_table(reading)):
                    begun = cpu()
                    degrees = (result.get("orientation") or job["orientation"] or {}).get("rotation", 0)
                    frame = np.ascontiguousarray(np.rot90(gray300, -degrees // 90))
                    result["ruled"] = review_candidate(read_tables(frame, engines()["ruled"]),
                                                       reading["markdown"], reading.get("lines", ()))
                    seconds["ruled"] += cpu() - begun
            except Exception as exc:  # one bad page must not end the shard
                for key in ("indra", "guided", "facts", "ruled", "second", "orientation"):
                    result.pop(key, None)
                result["errors"].append(f"{task['file_id']} page {number}: {type(exc).__name__}: {exc}")
            if job["gpu"]:
                try:
                    begun = cpu()
                    png = render_page(pdf, number, temp, png=True)
                    if png.read_bytes()[:8] != PNG:
                        raise ValueError("not a PNG")
                    turned = turn_upright(png, result, job)
                    if turned:
                        result["turn"] = turned
                    if not (job["indra"] or job["facts"] or job["second"] or job["saved"] is not None):
                        # The render is all this visit does for the page, and a retry after a failed record write would
                        # not repeat it (the render is already bundled): the record must not hold more than that retry
                        # would give it, so the orientation only decided the turn.
                        result.pop("orientation", None)
                    shutil.move(png, Path(task["pages_dir"]) / f"{task['file_id']}_p{number}.png")
                    seconds["png"] += cpu() - begun
                    result["png"] = True
                except Exception as exc:
                    result["errors"].append(f"{task['file_id']} page {number}: render failed: {type(exc).__name__}: {exc}")
    return {"pages": results, "seconds": seconds}


def read_spec(spec: dict) -> dict[int, dict]:
    """The outcome by regulation of a shard's spec: chunks of pages spread over ``spec['workers']`` processes."""
    pages = Path(spec["out"]) / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    version = page_facts.poppler_version()
    tasks, owners = [], []
    for bpk_id, files in spec["regulations"].items():
        for file_id, item in files.items():
            sizes, pdf = {}, Path(item["pdf"]).resolve()
            if any(job["facts"] for job in item["pages"].values()):
                sizes = page_facts.page_sizes(capture(["pdfinfo", "-f", "1", "-l", str(pdf_page_count(pdf)), "-box",
                                                      str(pdf)], timeout=120))
            numbers = sorted(int(number) for number in item["pages"])
            for start in range(0, len(numbers), CHUNK_PAGES):
                chunk = numbers[start:start + CHUNK_PAGES]
                tasks.append({"pdf": str(pdf), "file_id": file_id, "pages_dir": str(pages),
                              "second_model": spec.get("second_model"), "lm_model": spec.get("lm_model"),
                              "lm_sha256": spec.get("lm_sha256"),
                              "pages": [{**item["pages"][str(n)], "page": n} for n in chunk],
                              "sizes": {str(n): sizes[n] for n in chunk if n in sizes}})
                owners.append((bpk_id, file_id))
    outcomes: dict[str, dict] = {}
    seconds, begun = Counter(), time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(spec["workers"], mp_context=context) as pool:
        for (bpk_id, file_id), result in zip(owners, pool.map(read_chunk, tasks, chunksize=1)):
            seconds.update(result["seconds"])
            got = outcomes.setdefault(bpk_id, {}).setdefault(file_id, empty_outcome())
            got["poppler"] = version
            for number, one in result["pages"].items():
                got["errors"] += one["errors"]
                for key in ("indra", "guided", "ruled", "facts", "second", "orientation"):
                    if key in one:
                        got[key][number] = one[key]
                if one.get("png"):
                    got["png"].add(number)
                    if one.get("turn"):
                        got["turn"][number] = one["turn"]
    flagged = seconds.pop("flagged_pages", 0)
    print("reader: " + ", ".join(f"{key} {value:.1f} cpu-s" for key, value in sorted(seconds.items()))
          + f"; {sum(len(task['pages']) for task in tasks)} pages, {flagged} flagged by the ink map, in "
          f"{time.perf_counter() - begun:.1f} s on "
            f"{spec['workers']} processes", flush=True)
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
                 source_cache: Path | None = None, second_model: Path | None = None, lm_model: Path | None = None,
                 lm_sha256: str | None = None, **options):
        super().__init__(repo, root, work, scan, **options)
        self.gpu, self.source_cache, self.second_model = gpu, source_cache, second_model
        self.lm_model, self.lm_sha256 = lm_model, lm_sha256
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
                                                    initargs=(self.gpu, self.examined(), second)) as pool:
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
            tables, second, gpu = set(item["tables"]), set(item["second"]), set(item["gpu"])
            wanted = set(item["facts"]) | tables | second | gpu
            rendered = tables | second | gpu   # these pages are rendered at 300 DPI, so their turn can be derived
            pages = info[file["id"]] = {}
            for page in file["pages"]:
                if page["page"] not in wanted:
                    continue
                reading = page["candidates"].get(INDRA)
                if reading is not None:
                    pages[str(page["page"])] = {"boxes": line_boxes(reading)}
                    if "orientation" in page:
                        pages[str(page["page"])]["orientation"] = page["orientation"]
                    if page["page"] in rendered:
                        pages[str(page["page"])]["lines"] = [
                            {"text": line["text"], "conf": line.get("conf", 0.0), "box": line["box"]}
                            for line in reading["lines"]]
                        if "orientation" not in page:
                            pages[str(page["page"])]["orient"] = True
                    if page["page"] in tables:
                        pages[str(page["page"])]["saved"] = {"markdown": reading["markdown"],
                                                             "lines": reading.get("lines", [])}
                elif page["selected_engine"] == "poppler" and page["status"] != "failed":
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
                    "lm_model": None if self.lm_model is None else str(self.lm_model), "lm_sha256": self.lm_sha256}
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
                    counts, queued = apply_outcome(record, outcome, self.model, self.lm_sha256)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    failed[reg.bpk_id] = f"outcome not applied: {exc}"
                    outcomes.pop(reg.bpk_id)
                    continue
                stats.update(counts)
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
            self.db.executemany("INSERT OR IGNORE INTO examined VALUES(?, ?, ?)", [("gpu", sha, n) for n in got["png"]])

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
                + counts["second_pages"])


def remote(unit_file: Path, result: Path, scratch: Path, lm_sha256: str | None = None) -> int:
    """The session side of a unit: read it with ``UnitPass`` and pack outcomes, renders and failures into ``result``."""
    items = json.loads(unit_file.read_text())
    members = [Regulation(**item["reg"]) for item in items]
    second_model = unit_file.parent / "models" / second_reader.MODEL_NAME   # sent with the code, see main
    planned = any(work["second"] for item in items for work in item["work"].values())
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
    shutil.rmtree(scratch, ignore_errors=True)
    runner = UnitPass(unit_file.parent, scratch / "out", scratch / "work", scratch / "out",
                      units={item["reg"]["bpk_id"]: item for item in items}, workers=colab_run.REMOTE_WORKERS,
                      shard=colab_run.UNIT_REGULATIONS, second_model=second_model, lm_model=lm_model, lm_sha256=lm_sha256)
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
            counts.update({key: len(item[key]) for key in JOBS})
    return (f"{len(members)} regulations, {counts['files']} PDFs, {counts['facts']} pages for facts, "
            f"{counts['indra']} Indra pages, {counts['tables']} table pages, {counts['second']} second readings, "
            f"{counts['gpu']} GPU renders")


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
                                                      "indra_tiny_lm candidate. Needs --lm-sha256")
    parser.add_argument("--lm-sha256", help="the pinned SHA-256 of --lm-model, also sent to the Colab sessions")
    parser.add_argument("--no-second-reading", action="store_true", help="leave the second reading of numbers out")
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
    if bool(args.lm_model) != bool(args.lm_sha256):
        parser.error("--lm-model and --lm-sha256 go together")
    if args.lm_model:
        try:
            verify_lm_file(args.lm_model, args.lm_sha256)
        except (OSError, ValueError) as exc:
            parser.exit(EXIT_MODEL, f"language model: {exc}\n")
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
        run = LocalPass(repo, root, work, scan, gpu=gpu, limit=args.limit, source_cache=args.source_cache, workers=4,
                        second_model=second_model, lm_model=args.lm_model and args.lm_model.resolve(),
                        lm_sha256=args.lm_sha256)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
