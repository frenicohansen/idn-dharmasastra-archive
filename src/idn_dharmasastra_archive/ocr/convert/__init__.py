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
    from .readings import read_chunk as read

    return read(task)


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
