"""Indra: reading pages with the warm workers or the command line, and checks on the page records it returns."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .indra_worker import IndraPool, WorkerError
from .poppler import capture, render_page


def invalid_page(page: dict) -> str | None:
    """Why an Indra page record is unusable, or None."""
    if not isinstance(page.get("blocks"), list) or not isinstance(page.get("lines"), list):
        return "has invalid blocks or lines"
    if not all(
        isinstance(block, dict)
        and isinstance(block.get("label"), str)
        and isinstance(block.get("text"), str)
        and isinstance(block.get("bbox"), list)
        and len(block["bbox"]) == 4
        and all(type(value) in (int, float) for value in block["bbox"])
        for block in page["blocks"]
    ):
        return "has an invalid block"
    if not isinstance(page.get("markdown"), str):
        return "has invalid Markdown"
    return None


def read_pages(path: Path, count: int) -> tuple[dict[int, dict], list[str]]:
    pages = {}
    seen = set()
    errors = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                page = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"Indra output line {line_number} is not valid JSON")
                continue
            if not isinstance(page, dict):
                errors.append(f"Indra output line {line_number} is not a page object")
                continue
            index = page.get("page")
            if type(index) is not int or not 0 <= index < count:
                errors.append(f"Indra output line {line_number} has an invalid page index")
                continue
            if index in seen:
                pages.pop(index, None)
                errors.append(f"Indra returned duplicate records for page {index + 1}")
                continue
            seen.add(index)
            problem = invalid_page(page)
            if problem:
                errors.append(f"Indra page {index + 1} {problem}")
                continue
            pages[index] = page
    return pages, errors


def read_warm(pool: IndraPool, path: Path, number: int,
              edits_out: dict[int, list] | None = None) -> tuple[dict[int, dict], list[str]]:
    """Render one page and have a warm worker read it. Disk use stays at one page per thread."""
    with tempfile.TemporaryDirectory() as temp:
        return pool.read({number: render_page(path, number, Path(temp), png=False)}, edits_out=edits_out)


def run_indra(path: Path, numbers: list[int], args: argparse.Namespace,
              edits_out: dict[int, list] | None = None) -> tuple[dict[int, dict], list[str]]:
    """OCR only the given pages, so Tier 1 pages never reach Indra.

    Pages go to the warm workers concurrently, so one page renders while others are read.
    Pages the workers cannot take go to one cold ``indra-ocr`` process.
    """
    readings, errors, cold = {}, [], list(numbers)
    pool = args.indra_pool
    if pool is not None and pool.usable:
        per_page = {number: {} for number in numbers}
        with ThreadPoolExecutor(pool.size) as executor:
            futures = {number: executor.submit(read_warm, pool, path, number, per_page[number] if edits_out is not None else None)
                       for number in numbers}
        cold = []
        for number, future in futures.items():
            try:
                raw, problems = future.result()
            except WorkerError as exc:
                if not cold:
                    print(f"{path.name}: warm Indra worker failed ({exc}); using the Indra CLI", file=sys.stderr)
                cold.append(number)
                continue
            errors.extend(problems)
            for reading_number, reading in raw.items():
                problem = invalid_page(reading)
                if problem:
                    errors.append(f"Indra page {reading_number} {problem}")
                else:
                    readings[reading_number] = reading
            if edits_out is not None:
                edits_out.update(per_page[number])
    if cold:
        readings_cold, problems = run_indra_cli(path, cold, args)
        readings.update(readings_cold)
        errors.extend(problems)
    return readings, errors


def run_indra_cli(path: Path, numbers: list[int], args: argparse.Namespace) -> tuple[dict[int, dict], list[str]]:
    """Cold path: render PNGs with pdftoppm and read them with one ``indra-ocr`` process."""
    readings, errors = {}, []
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        images = [str(render_page(path, number, temp, png=True)) for number in numbers]
        try:
            capture([*args.indra_command, "--format", "json", "--keep-furniture", "--variant", "tiny",
                     "--cores", str(args.cores), "--out", str(temp / "out"), *images], timeout=args.timeout)
        except (ValueError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
        for number in numbers:
            try:
                pages, diagnostics = read_pages(temp / "out" / f"p{number:05}.jsonl", 1)
            except OSError as exc:
                errors.append(f"page {number}: {exc}")
                continue
            errors.extend(diagnostics)
            if 0 in pages and pages[0].get("source") != "error":
                readings[number] = {key: pages[0][key] for key in ("markdown", "lines", "blocks")}
    return readings, errors
