"""The one place that connects the stages for a page: read, judge, read again, judge again, then build the view."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import multiprocessing
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from ..judge import mixed
from ..judge.digital_text import (apply_script_verdict, cross_source_quality, wants_script_gate,
                                 wants_script_gate_from_reading)
from ..judge.native import RASTER_THRESHOLD, native_quality
from ..judge.ocr_router import DualCharLM, Router, load_packaged_router, ocr_furniture, route_ocr
from ..judge.page import image_body, image_body_remaining, needs_indra, reroute_file, reroute_page
from ..judge.vlm_guard import check_page, selection
from ..read import colour_ink, guided_reading, office, orientation, page_facts, second_reader, table_cells
from ..read.indra import invalid_page, run_indra
from ..read.indra_worker import GUIDED_ENGINE, gray_like_png, read_page
from ..read.mixed_reader import RECOGNIZER_SHA256
from ..convert.pass_jobs import (JOBS, KEY, PNG, cpu, empty_outcome, engines, line_boxes, lm_engine, mixed_engine,
                             pdf_frame_boxes, reading_strength, render_gray, ruled_strip, save_png, script_engine,
                             second_engine, table_engine, turn_upright)
from ..read.poppler import capture, pdf_page_count, poppler_pages, raster_coverage, render_page
from ..read.ruled_tables import ENGINE as RULED, add_candidate, read_tables, review_candidate
from ..record import (FADED, INDRA, MIXED, OFFICE_FORMATS, POPPLER, SCRIPT_READER, VLM, matching_record, reusable_file,
                     write_record, year_of)
from ..sources import source_file
from ..structure.tables import attach_tables
from ..structure.tables import markdown_rows
from ..structure.view import annotate, set_view


def cpu_text(reading: dict) -> str:
    return "\n".join(line["text"] for line in reading["lines"])


def summarize(record: dict) -> None:
    pages = [page for file in record["files"] for page in file["pages"]]
    tiers = Counter()
    for page in pages:
        if page["status"] == "failed":
            tiers["failed"] += 1
        elif page["tier"] == 3:
            tiers["tier3_merged" if VLM in page["candidates"] else "tier3_queued"] += 1
        else:
            tiers[f"tier{page['tier']}"] += 1
    record["tier_summary"] = {
        "pages": len(pages),
        **{key: tiers[key] for key in ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")},
        "engines": dict(Counter(page["selected_engine"] for page in pages if page["selected_engine"])),
        "statuses": dict(Counter(page["status"] for page in pages)),
        "vlm_guard": dict(Counter(page["vlm_guard"]["status"] for page in pages if "vlm_guard" in page)),
    }
    statuses = {page["status"] for page in pages}
    if any(file["status"] != "processed" for file in record["files"]) or "failed" in statuses:
        record["status"] = "incomplete"
    else:
        record["status"] = next((status for status in ("tier3_queued", "needs_review")
                                 if status in statuses), "auto_accepted")


def route_file(file: dict, path: Path, year: int, args: argparse.Namespace,
               model: tuple[DualCharLM, Router]) -> None:
    count = pdf_page_count(path)
    native = poppler_pages(path, count)
    rasters = raster_coverage(path, count)
    pages, ocr = [], []
    for number, text in enumerate(native, 1):
        page = {
            "page": number, "source_url": f"{file['archive_url']}#page={number}",
            "raster_axis_coverage": round(rasters[number], 3),
            "candidates": {POPPLER: {"text": text}},
        }
        quality = native_quality(text, year, page["raster_axis_coverage"])
        if rasters[number] < RASTER_THRESHOLD and quality["route"] == "accept_native":
            page.update(tier=1, selected_engine=POPPLER, status="auto_accepted", quality=quality)
        else:
            ocr.append(number)
        pages.append(page)
    lm_sha256 = getattr(args, "lm_sha256", None) if getattr(args, "lm_model", None) is not None else None
    edits: dict[int, list] = {}
    readings, errors = run_indra(path, ocr, args, edits if lm_sha256 else None) if ocr else ({}, [])
    for number, reading in readings.items():
        pages[number - 1]["candidates"][INDRA] = reading
    if lm_sha256:
        errors += guided_reading.attach(pages, edits, lm_sha256, file.get("id"), file.get("bpk_detail_url"))
    furniture = ocr_furniture(pages, model)
    for page in pages:
        if page["page"] in ocr:
            if INDRA not in page["candidates"]:
                page.update(tier=2, selected_engine=None, status="failed", quality=None)
                continue
            if (proved := cross_source_quality(page, image_body=image_body(page))) is not None:
                page.update(tier=1, selected_engine=POPPLER, status="auto_accepted", quality=proved)
            else:
                route_ocr(page, year, model, furniture)
    file.update(page_count=count, pages=pages, status="processed")
    if errors:
        file["errors"] = errors


def convert_file(entry: dict, year: int, args: argparse.Namespace, *,
                 model: tuple[DualCharLM, Router]) -> dict:
    file = {**entry, "page_count": None, "pages": []}
    if entry["format"] != "pdf" and entry["format"] not in OFFICE_FORMATS:
        return {**file, "status": "unsupported"}
    try:
        path = source_file(entry, args.local_dir, args.out / ".source-cache", args.fetch)
        if entry["format"] == "pdf":
            route_file(file, path, year, args, model)
        else:
            file.update(pages=[office.read_document(path, entry)], status="processed")
    except FileNotFoundError as exc:
        return {**file, "status": "missing", "error": str(exc)}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**file, "status": "failed", "error": str(exc)}
    annotate(file)
    return file


def convert_group(header: dict, entries: list[dict], args: argparse.Namespace,
                  model: tuple[DualCharLM, Router]) -> tuple[Path, dict]:
    """Convert one regulation and write its record. Returns the path and the record."""
    path = args.out / "regulations" / f"{header['bpk_id']}.json"
    earlier = matching_record(path, header) if getattr(args, "resume", False) else None
    saved = {file["id"]: file for file in earlier["files"]
             if isinstance(file, dict) and isinstance(file.get("id"), str)} if earlier else {}
    files = []
    for entry in entries:
        file = saved.get(entry["id"])
        if not reusable_file(file, entry):
            file = convert_file(entry, year_of(entry["id"]), args, model=model)
        files.append(file)
    record = {**header, "files": files}
    summarize(record)
    write_record(path, record)
    return path, record


def merge_page(page: dict, text: str, token_cap_reached: bool, loop_stopped: bool = False) -> None:
    guard = check_page(text, cpu_text(page["candidates"][INDRA]), token_cap_reached=token_cap_reached,
                       loop_stopped=loop_stopped)
    page["candidates"][VLM] = {"text": text, "token_cap_reached": token_cap_reached, "loop_stopped": loop_stopped}
    page["vlm_guard"] = guard
    page["selected_engine"], page["status"] = selection(guard)


def merge_record(record: dict, predictions: dict[str, str], capped: set[str], looped: frozenset[str]) -> int:
    """Merge the Tier 3 readings that wait for this record's pages, and summarize it. Returns the pages merged."""
    merged = 0
    for file in record["files"]:
        hits = 0
        for page in file["pages"]:
            key = f"{file['id']}:p{page['page']}"
            if page["tier"] == 3 and key in predictions:
                merge_page(page, predictions[key], key in capped, key in looped)
                hits += 1
        if hits:
            annotate(file)
            merged += hits
    summarize(record)
    return merged


def reroute_record(record: dict, model: tuple[DualCharLM, Router]) -> Counter:
    """Re-route every processed file of a stored record in place, and summarize it when a page changed."""
    stats = Counter()
    for file in record["files"]:
        if file["status"] == "processed":
            file_stats = reroute_file(file, model)
            if file_stats["engine_changes"]:
                preserved = {i: copy.deepcopy(page) for i, page in enumerate(file["pages"])
                             if page["status"] == "failed" or VLM in page["candidates"]}
                annotate(file)
                for i, page in preserved.items():
                    file["pages"][i] = page
            stats.update(file_stats)
    if stats["changed_pages"]:
        summarize(record)
    return stats


CHUNK_PAGES = 20           # pages one reader task handles with one Poppler call each for text and render


def has_table(reading: dict) -> bool:
    return any(block.get("label") == "Table" for block in reading.get("blocks", ()))


def wants_second(page: dict, model_sha256: str) -> bool:
    """The page's text is an Indra reading, one queued for Tier 3 too (it stays doubtful whatever the second reader
    says), with no second reading by the model with ``model_sha256``."""
    reading = page["candidates"].get(INDRA)
    return (reading is not None and page["selected_engine"] == INDRA
            and page["status"] in ("auto_accepted", "needs_review", "tier3_queued")
            and (page.get("second_reading") or {}).get("model_sha256") != model_sha256
            and bool(line_boxes(reading)))


def guided_step(lm_sha256: str) -> str:
    """The ``examined`` step of the guided reading of stored pages by the language model ``lm_sha256``."""
    return f"guided-{lm_sha256}"


def wants_guided(page: dict, year: int, lm_sha256: str, mixed_takes: bool) -> bool:
    """The page shows its Indra reading, which has lines and is Indonesian, and has no guided reading by the language
    model ``lm_sha256``. A page the mixed reader covers is the mixed job's: one stock reading a page, never two."""
    reading = page["candidates"].get(INDRA)
    return (page["selected_engine"] == INDRA and bool(reading and reading.get("lines"))
            and (page["candidates"].get(GUIDED_ENGINE) or {}).get("model_sha256") != lm_sha256
            and not (mixed_takes and mixed.covered(page, year))
            and mixed.page_label(reading) == mixed.LANGUAGE)


def plan_record(record: dict, gpu: set[str], examined: set[tuple[str, str, int]],
                second: str | None = None, mixed_with: str | None = None, *, script: bool = False,
                lm: DualCharLM | None = None, guided_with: str | None = None, cells: bool = False) -> dict | None:
    """Work by file id for the PDFs of ``record`` that need rereading, or None when nothing does.

    ``facts`` lists pages without ``pdf_facts``, ``indra`` pages with no engine to take them, ``tables`` pages with
    a saved Table block, no ruled candidate and no note that the ruled reader looked, ``second`` pages whose Indra
    reading lacks a second reading by the pinned model, ``script`` pages that pass the non-Latin script gate, and
    ``gpu`` pages of the GPU list that are queued, or will be once Indra has read them, and have no render yet.
    ``mixed_with``, the SHA-256 of the language model of the guided reading, lists the pages the mixed reader takes
    (``judge.mixed.wants``) and that lack its reading, except a page that goes to the script reader in the same pass:
    that page may stop being an Indra page, so it waits for the next pass. ``guided_with``, the same SHA-256, lists the
    other pages that show an Indonesian Indra reading and have no guided reading by that model (``wants_guided``).
    ``cells``, true when the table models are given, lists the pages ``table_cells.wants`` (a saved Table block, no
    automatic table and no note that the pass looked). ``examined`` holds ``("gpu", sha256, page)`` for renders already bundled, ``("unlike", sha256, page)`` for a page that
    Indra does not read as it is stored (neither the mixed nor the guided job takes it again) and
    ``(guided_step(lm), sha256, page)`` for a page the guided reading found no edit for."""
    if script and lm is None:
        lm = load_packaged_router()[0]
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
            if cells and table_cells.wants(page):
                lists["cells"].append(number)
            if script and VLM not in candidates and wants_script_gate(page, lm, needs_indra=wants_indra)[0]:
                lists["script"].append(number)
            elif ("unlike", sha, number) in examined:
                pass
            elif mixed_with and mixed.wants(page, year, mixed_with):
                lists["mixed"].append(number)
            elif (guided_with and (guided_step(guided_with), sha, number) not in examined
                  and wants_guided(page, year, guided_with, bool(mixed_with))):
                lists["guided"].append(number)
            if (f"{file['id']}:p{number}" in gpu and ("gpu", sha, number) not in examined and VLM not in candidates
                    and page["status"] != "failed" and (wants_indra or page["status"] == "tier3_queued")):
                lists["gpu"].append(number)
        if any(lists.values()):
            entry = {key: file[key] for key in ("id", "format", "sha256", "archive_url")}
            work[file["id"]] = {"entry": entry, **lists}
    return work or None


def page_jobs(item: dict, info: dict) -> dict[str, dict]:
    """The jobs of every page of one file's work, as the reader takes them.

    ``info`` is what the record knows of the pages: ``boxes`` (Indra line boxes) and ``saved`` (the reading, for a
    page that gets ruled tables) of a page with an Indra reading, ``lines`` (its lines, for a second reading and
    the turn), ``orient`` when the page has no ``orientation`` yet and ``orientation`` when it has, ``flag`` for a
    Tier 1 page without a reading, ``indra_mc`` for the visual script classifier."""
    lists = {job: set(item.get(job, ())) for job in JOBS}
    jobs = {}
    for number in sorted(set().union(*lists.values())):
        extra = info.get(str(number), {})
        jobs[str(number)] = {"facts": number in lists["facts"], "indra": number in lists["indra"],
                             "saved": extra.get("saved") if number in lists["tables"] else None,
                             "gpu": number in lists["gpu"], "flag": bool(extra.get("flag")),
                             "boxes": extra.get("boxes"), "second": number in lists["second"],
                             "lines": extra.get("lines"), "orient": bool(extra.get("orient")),
                             "orientation": extra.get("orientation"), "mixed": number in lists["mixed"],
                             "script": number in lists["script"], "guided": number in lists["guided"],
                             "cells": number in lists["cells"],
                             "faded": bool(extra.get("faded")),
                             "indra_mc": float(extra.get("indra_mc", 0.0))}
        if number in lists["script"]:
            jobs[str(number)]["indra_text"] = extra.get("indra_text", "")
    return jobs


def mixed_candidate(raw: dict, found: dict, lm_sha256: str, protected: set[str]) -> dict:
    """The ``indra_mixed`` candidate of a page, from its raw Indra reading and what the mixed job read.

    Both readings take the guided edits that are not about a protected word; the mixed reading takes them in its line
    texts alone, as its own markup (a table cell) may not hold its lines. ``judge.mixed`` then chooses the line
    texts, and the candidate is the raw reading with the words that differ written in: a reading like any other, with
    ``edits`` (the changed words, as in ``indra_tiny_lm``) and ``disputed``, the lines where the mixed reader read other
    digits, with the second reader's text and whether the line took the mixed digits."""
    stock = guided_reading.apply_edits(raw, found["stock_edits"], lm_sha256, protected)
    other = guided_reading.edited_lines(found["reading"], found["edits"], protected)
    texts, disputed = mixed.combine(stock["lines"], other, {int(n): text for n, text in found["second"].items()})
    candidate = guided_reading.rewrite(raw, mixed.by_line(raw["lines"], texts), lm_sha256)
    unfit = [number for number, text in enumerate(texts) if candidate["lines"][number]["text"].split() != text.split()]
    if unfit:   # a line the raw reading cannot take (not found in its markdown, or a changed hyphen at its end) keeps stock's
        for number in unfit:
            texts[number] = stock["lines"][number]["text"]
        candidate = guided_reading.rewrite(raw, mixed.by_line(raw["lines"], texts), lm_sha256)
    for line in disputed:
        line["taken"] = line["taken"] and candidate["lines"][line["line"]]["text"].split() == line["mixed"].split()
    return {**candidate, "recognizer_sha256": RECOGNIZER_SHA256, "disputed": disputed}


def apply_outcome(record: dict, outcome: dict, model, lm_sha256: str | None = None,
                  mixed_wanted: bool = False) -> tuple[Counter, list[tuple[dict, dict]]]:
    """Add what ``outcome`` delivered to ``record`` in place.

    Facts go under their own key on the page. Indra readings go to pages that had none and those pages are routed
    again with the furniture of the whole file. Ruled candidates are added by ``ruled_tables.add_candidate`` and
    every page the ruled reader looked at is noted in ``ruled_tables``, so that "none found" differs from "not
    run". An orientation goes beside the Indra reading it describes and is kept once. Returns the counts and the
    ``(file, page, turn)`` of every rendered page that is queued for Tier 3, ``turn`` being the degrees its image was
    turned upright (0 when it was not). With ``lm_sha256`` the guided edits of the new Indra readings become their
    ``indra_tiny_lm`` candidates. With ``mixed_wanted`` the new Indra pages that the mixed reader will take in the
    next pass are counted as ``mixed_waiting``. A stored page that was read once more (``again``) takes its guided
    edits as its ``indra_tiny_lm`` candidate, and one whose lines are not the stored ones (``unlike``) changes nothing:
    both are counted."""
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
        added, furniture = [], None
        year = year_of(file["id"])
        for number, reading in got["indra"].items():
            page = pages[number]
            if INDRA not in page["candidates"]:
                page["candidates"][INDRA] = reading
                added.append(page)
        if added:
            furniture = ocr_furniture(file["pages"], model)
            for page in added:
                if apply_script_verdict(page, image_body=image_body(page)):
                    set_view(file["id"], page)
                    continue
                if (proved := cross_source_quality(page, image_body=image_body(page))) is not None:
                    page.update(tier=1, selected_engine=POPPLER, status="auto_accepted", quality=proved)
                else:
                    route_ocr(page, year, model, furniture)
                set_view(file["id"], page)
            edits = {page["page"]: got["guided"][page["page"]] for page in added if page["page"] in got["guided"]}
            if lm_sha256 and edits:
                if problems := guided_reading.attach(file["pages"], edits, lm_sha256, file["id"], file.get("bpk_detail_url")):
                    raise ValueError(f"{file['id']}: {problems[0]}")
                stats["guided_pages"] += len(edits)
            attach_tables(file["pages"])
            stats["indra_pages"] += len(added)
        for number, value in got["orientation"].items():   # what is true of the Indra reading, kept once
            if INDRA in pages[number]["candidates"] and "orientation" not in pages[number]:
                pages[number]["orientation"] = value
                stats["orientation_pages"] += 1
        for number, reading in got["second"].items():
            if INDRA in pages[number]["candidates"]:   # beside the reading it is about, never in its place
                pages[number]["second_reading"] = reading
                stats["second_pages"] += 1
        for number, reading in got.get("faded", {}).items():
            if INDRA in pages[number]["candidates"] and FADED not in pages[number]["candidates"]:
                pages[number]["candidates"][FADED] = reading
                stats["faded_pages"] += 1
        if got["mixed"]:
            if not lm_sha256:
                raise ValueError(f"{file['id']}: mixed readings need the language model of the guided reading")
            protected = (guided_reading.bpk_protected_tokens(file["id"], file.get("bpk_detail_url"))
                         | guided_reading.law_words(file["pages"]))
            for number, found in got["mixed"].items():
                if mixed.covered(pages[number], year_of(file["id"])):
                    pages[number]["candidates"][MIXED] = mixed_candidate(pages[number]["candidates"][INDRA], found,
                                                                         lm_sha256, protected)
                    stats["mixed_pages"] += 1
        if got.get("again"):   # a stored page, read once more: edits add a candidate, no edit adds nothing
            if not lm_sha256:
                raise ValueError(f"{file['id']}: guided readings need the language model of the guided reading")
            edits = {number: found for number, found in got["again"].items() if found}
            if edits and (problems := guided_reading.attach(file["pages"], edits, lm_sha256, file["id"],
                                                            file.get("bpk_detail_url"))):
                raise ValueError(f"{file['id']}: {problems[0]}")
            stats["guided_stored_pages"] += len(edits)
            stats["guided_unedited_pages"] += len(got["again"]) - len(edits)
        if got.get("unlike"):
            stats["unlike_pages"] += len(got["unlike"])
        for number, reading in got["ruled"].items():
            stats["ruled_candidates"] += add_candidate(pages[number], reading)
            pages[number]["ruled_tables"] = {RULED: len(reading["tables"]) if reading else 0}
        for number, reading in got.get("cells", {}).items():   # beside the page's reading, never in its place
            page = pages[number]
            if reading is not None and table_cells.ENGINE not in page["candidates"]:
                page["candidates"][table_cells.ENGINE] = reading
            page[table_cells.NOTE] = {**page.get(table_cells.NOTE, {}), table_cells.ENGINE: len(reading["tables"]) if reading else 0}
            stats["cells_pages"] += 1
        gates, scripts = got.get("script_gate", {}), got.get("script", {})
        script_updated = []
        for number in sorted(gates.keys() | scripts.keys()):
            page = pages[number]
            candidates = page["candidates"]
            previous = candidates.get(SCRIPT_READER)
            gate, candidate = gates.get(number), scripts.get(number)
            if (page.get("script_gate") or {}).get("revision") and not (gate or {}).get("revision"):
                continue
            if gate is not None:
                page["script_gate"] = gate
                stats["script_gate_pages"] += 1
            if candidate is not None and (previous is None or (gate or {}).get("revision")):
                if previous and previous.get("reader"):
                    previous_reading = {key: value for key, value in previous.items() if key != "previous"}
                    saved = previous_reading if previous_reading != candidate else previous.get("previous")
                    if saved:
                        candidate = {**candidate, "previous": saved}
                candidates[SCRIPT_READER] = candidate
            elif previous is None or gate is None:
                continue
            if not apply_script_verdict(page, image_body=image_body(page)) and previous is not None:
                if furniture is None:
                    furniture = ocr_furniture(file["pages"], model)
                reroute_page(page, year, model, furniture)
            set_view(file["id"], page)
            script_updated.append(page)
        if script_updated:
            attach_tables(file["pages"])
            stats["script_pages"] += len(script_updated)
        if mixed_wanted and lm_sha256 and added:   # after the script verdicts: a page they took does not wait
            year = year_of(file["id"])
            stats["mixed_waiting"] += sum(mixed.wants(page, year, lm_sha256) for page in added)
        queued += [(file, pages[number], got["turn"].get(number, 0)) for number in sorted(got["png"])
                   if pages[number]["status"] == "tier3_queued" and VLM not in pages[number]["candidates"]]
    if stats["indra_pages"] or stats["script_pages"]:
        summarize(record)
    return stats, queued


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
            ppm = None   # the 300 DPI render of this visit, which the GPU image is made from too
            try:
                reading, gray300, bgr300 = job["saved"], None, None

                def render300():
                    nonlocal ppm, bgr300
                    begun = cpu()
                    ppm = render_page(pdf, number, temp, png=False)
                    bgr300 = cv2.imread(str(ppm), cv2.IMREAD_COLOR)
                    gray = gray_like_png(bgr300)
                    if bgr300 is not None and bgr300.shape[0] * bgr300.shape[1] > colour_ink.MAX_PIXELS:
                        # a map or poster: no colour step, and no colour copy kept
                        bgr300 = None
                    seconds["render"] += cpu() - begun
                    seconds["renders"] += 1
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

                def read_stock(gray, stored, job):
                    """Indra's reading of a stored page now: its turn, the guided edits and the lines, or None when
                    the lines are not the stored ones (the PDF was read somewhere else, with other pixels). The page
                    then keeps its stored reading and no job adds anything to it."""
                    begun = cpu()
                    turn, edits = {}, []
                    again = read_page(engines()["read"], gray, turn, lm_model=lm_engine(task), edits_out=edits)
                    seconds[job] += cpu() - begun
                    if [(line["text"], line["box"]) for line in again["lines"]] != [(l["text"], l["box"]) for l in stored]:
                        result["unlike"] = True
                        return None
                    return again, turn, edits

                def read_guided(gray, stored):
                    """The guided edits of a stored page: kept apart like the mixed reading, so a failure costs nothing
                    else. A page read without an edit is told so with an empty list."""
                    if not task["lm_model"]:
                        raise ValueError("the guided reading needs the language model")
                    if found := read_stock(gray, stored, "guided"):
                        result["again"] = found[2]

                def read_mixed(gray, stored):
                    """The reading of a page with the mixed recognizer, and what the guided reading and the second
                    reader add to it. The page is read with stock again, because its guided edits and its turn are
                    needed, and that reading must be the one the record keeps."""
                    if not (task["lm_model"] and task["second_model"]):
                        raise ValueError("the mixed reader needs the language model and the second reader")
                    if not (stock := read_stock(gray, stored, "mixed")):
                        return
                    again, turn, stock_edits = stock
                    begun, edits = cpu(), []
                    found = read_page(mixed_engine(), gray, rotation=turn["rotation"], lm_model=lm_engine(task),
                                      edits_out=edits)
                    if problem := invalid_page(found):
                        raise ValueError(f"mixed reading {problem}")
                    second = {}
                    if wanted := mixed.disputed_lines(again["lines"], found["lines"]):
                        frame = np.ascontiguousarray(np.rot90(gray, -turn["rotation"] // 90))
                        second = {str(number): reading["text"] for number, reading in second_reader.read_page(
                            second_engine(task["second_model"]), frame, again["lines"], only=wanted).items()}
                    seconds["mixed"] += cpu() - begun
                    result["mixed"] = {"rotation": turn["rotation"], "stock_edits": stock_edits, "reading": found,
                                       "edits": edits, "second": second}

                def read_faded(bgr, gray, indra_lines, degrees):
                    """Read the page once more with coloured ink faded when genuine coloured ink touches black print."""
                    try:
                        begun = cpu()
                        if not colour_ink.has_colour_fast(bgr):
                            seconds["colour_check"] += cpu() - begun
                            return
                        col_clean, black, tiles = colour_ink.colour_masks(bgr)
                        touched = colour_ink.touched_lines(col_clean, black, indra_lines, gray.shape[:2], rotation=degrees)
                        seconds["colour_check"] += cpu() - begun
                        if not touched:
                            return
                        begun = cpu()
                        faded_gray = colour_ink.fade_image(bgr, gray, col_clean, tiles)
                        found = read_page(engines()["read"], faded_gray, rotation=degrees)
                        seconds["faded"] += cpu() - begun
                        if problem := invalid_page(found):
                            raise ValueError(f"faded reading {problem}")
                        result["faded"] = {**found, "touched": touched, "version": colour_ink.VERSION}
                    except Exception as exc:
                        result["errors"].append(f"{task['file_id']} page {number}: faded reading failed: "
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

                if (job["indra"] or job["second"] or job["mixed"] or job["orient"] or job.get("script")
                        or job.get("guided") or job.get("cells") or reading is not None):
                    gray300 = render300()
                if job["indra"]:
                    reading, turn, edits = read_indra(gray300)
                    result.update(indra=reading, orientation=turn)
                    if edits is not None:
                        result["guided"] = edits
                elif job["second"]:
                    read_second(gray300, job["lines"])
                for name, read_again in (("mixed", read_mixed), ("guided", read_guided)):
                    if job.get(name):   # kept apart like the second reading: its failure costs nothing else
                        try:
                            read_again(gray300, job["lines"])
                        except Exception as exc:
                            result["errors"].append(f"{task['file_id']} page {number}: {name} reading failed: "
                                                    f"{type(exc).__name__}: {exc}")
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
                if job.get("script") or ("indra" in result and task.get("script_models")):
                    run_script, mc = bool(job.get("script")), float(job.get("indra_mc", 0.0))
                    if "indra" in result and not run_script:
                        run_script, mc = wants_script_gate_from_reading(result["indra"], load_packaged_router()[0])
                    if run_script and task.get("script_models"):
                        try:
                            begun = cpu()
                            indra_text = cpu_text(result["indra"]) if "indra" in result else job.get("indra_text", "")
                            cand, gate = script_engine(task["script_models"]).read_page(
                                gray300, indra_mean_conf=mc, indra_text=indra_text)
                            result["script_gate"] = gate
                            if cand is not None:
                                result["script"] = cand
                            seconds["script"] += cpu() - begun
                        except Exception as exc:
                            result["errors"].append(f"{task['file_id']} page {number}: script reading failed: "
                                                    f"{type(exc).__name__}: {exc}")
                if "indra" in result and not (result.get("script_gate") or {}).get("routed"):
                    frame = np.ascontiguousarray(np.rot90(gray300, -turn["rotation"] // 90))
                    read_second(frame, reading["lines"])
                if bgr300 is not None and not (result.get("script_gate") or {}).get("routed"):
                    if "indra" in result and reading.get("lines"):
                        read_faded(bgr300, gray300, reading["lines"], turn["rotation"])
                    elif job.get("faded") and job["lines"]:
                        known = result.get("orientation") or job["orientation"]
                        degrees = (known["rotation"] if known else orientation.quarter_turns(gray300, job["lines"])[0] * 90)
                        read_faded(bgr300, gray300, job["lines"], degrees)
                if job.get("cells"):   # kept apart like the second reading: its failure costs nothing else
                    try:
                        begun = cpu()
                        degrees = (result.get("orientation") or job["orientation"] or {}).get("rotation", 0)
                        frame = np.ascontiguousarray(np.rot90(gray300, -degrees // 90))
                        result["cells"] = table_cells.read_page(table_engine(task["table_models"], task["second_model"]),
                                                                frame, job["lines"])
                        seconds["cells"] += cpu() - begun
                    except Exception as exc:
                        result["errors"].append(f"{task['file_id']} page {number}: table cells failed: "
                                                f"{type(exc).__name__}: {exc}")
                if reading is not None and (job["saved"] is not None or has_table(reading)):
                    begun = cpu()
                    degrees = (result.get("orientation") or job["orientation"] or {}).get("rotation", 0)
                    frame = np.ascontiguousarray(np.rot90(gray300, -degrees // 90))
                    result["ruled"] = review_candidate(read_tables(frame, engines()["ruled"]),
                                                       markdown_rows(reading["markdown"]), reading.get("lines", ()))
                    seconds["ruled"] += cpu() - begun
            except Exception as exc:  # one bad page must not end the shard
                for key in ("indra", "guided", "facts", "ruled", "second", "mixed", "faded", "orientation", "script",
                            "script_gate", "again", "unlike", "cells"):
                    result.pop(key, None)
                result["errors"].append(f"{task['file_id']} page {number}: {type(exc).__name__}: {exc}")
            if job["gpu"]:
                try:
                    begun = cpu()
                    png = save_png(ppm, temp / f"p{number:05}.png") if ppm else render_page(pdf, number, temp, png=True)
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
            if ppm:
                ppm.unlink(missing_ok=True)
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
                              "lm_sha256": spec.get("lm_sha256"), "script_models": spec.get("script_models"),
                              "table_models": spec.get("table_models"),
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
                for key in ("indra", "guided", "ruled", "facts", "second", "mixed", "faded", "orientation", "script",
                            "script_gate", "again", "cells"):
                    if key in one:
                        got[key][number] = one[key]
                if one.get("unlike"):
                    got["unlike"].add(number)
                if one.get("png"):
                    got["png"].add(number)
                    if one.get("turn"):
                        got["turn"][number] = one["turn"]
    flagged, renders = seconds.pop("flagged_pages", 0), seconds.pop("renders", 0)
    print("reader: " + ", ".join(f"{key} {value:.1f} cpu-s" for key, value in sorted(seconds.items()))
          + f"; {sum(len(task['pages']) for task in tasks)} pages, {renders} 300 DPI renders, {flagged} flagged by the ink map, in "
          f"{time.perf_counter() - begun:.1f} s on "
            f"{spec['workers']} processes", flush=True)
    return outcomes
