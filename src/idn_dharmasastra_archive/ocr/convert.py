"""The one place that connects the stages for a page: read, judge, read again, judge again, then build the view."""

from __future__ import annotations

import argparse
import copy
import subprocess
from collections import Counter
from pathlib import Path

from .judge.native import RASTER_THRESHOLD, native_quality
from .judge.ocr_router import DualCharLM, Router, ocr_furniture, route_ocr
from .judge.page import reroute_file
from .judge.vlm_guard import check_page, selection
from .read import guided_reading, office
from .read.indra import run_indra
from .read.poppler import pdf_page_count, poppler_pages, raster_coverage
from .record import OFFICE_FORMATS, VLM, matching_record, reusable_file, write_record, year_of
from .sources import source_file
from .structure.outline import possible_unmapped_annex
from .structure.view import annotate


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
    record["review_flags"] = possible_unmapped_annex(record["files"])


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
            "candidates": {"poppler": {"text": text}},
        }
        quality = native_quality(text, year, page["raster_axis_coverage"])
        if rasters[number] < RASTER_THRESHOLD and quality["route"] == "accept_native":
            page.update(tier=1, selected_engine="poppler", status="auto_accepted", quality=quality)
        else:
            ocr.append(number)
        pages.append(page)
    lm_sha256 = getattr(args, "lm_sha256", None) if getattr(args, "lm_model", None) is not None else None
    edits: dict[int, list] = {}
    readings, errors = run_indra(path, ocr, args, edits if lm_sha256 else None) if ocr else ({}, [])
    for number, reading in readings.items():
        pages[number - 1]["candidates"]["indra_tiny"] = reading
    if lm_sha256:
        errors += guided_reading.attach(pages, edits, lm_sha256, file.get("id"), file.get("bpk_detail_url"))
    furniture = ocr_furniture(pages, model)
    for page in pages:
        if page["page"] in ocr:
            if "indra_tiny" not in page["candidates"]:
                page.update(tier=2, selected_engine=None, status="failed", quality=None)
                continue
            route_ocr(page, year, model, furniture)
    file.update(page_count=count, pages=pages, status="processed")
    if errors:
        file["errors"] = errors


def convert_file(entry: dict, year: int, args: argparse.Namespace, *,
                 model: tuple[DualCharLM, Router]) -> dict:
    file = {**entry, "page_count": None, "pages": [], "outline": [], "table_links": []}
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
    guard = check_page(text, cpu_text(page["candidates"]["indra_tiny"]), token_cap_reached=token_cap_reached,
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
