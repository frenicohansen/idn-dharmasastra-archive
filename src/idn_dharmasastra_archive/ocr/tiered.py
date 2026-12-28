"""Three-tier conversion of mapped regulations into canonical page records.

Tier 1 takes born-digital pages from Poppler. Tier 2 reads scanned or suspect
pages with Indra tiny. Pages the quality router rejects are queued for Tier 3,
a vision-language model run elsewhere, and merged back after a cross-check.

Every engine's raw reading stays under ``candidates``; ``selected_engine`` only
says which one the reading view was built from. ``auto_accepted`` means no
automatic check objected, not that a person verified the text.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from . import guided_reading, indra_worker, office
from .indra_worker import GUIDED_ENGINE, IndraPool, WorkerError
from .native_ml import assess_native_page, load_packaged_native
from .page_facts import image_body
from .reading_order import restore_order
from .router_ml import DualCharLM, Router, assess_ocr_page, furniture_line_indices, load_packaged_router
from .sources import (DPI, INDRA_VERSION, POPPLER_TOOLS, capture, invalid_page, iter_records, pdf_page_count,
                      poppler_pages, raster_coverage, read_pages, select_mappings, source_file, write_record,
                      reusable_file, year_of)
from .state import StateStore
from .structure import (ANNEX, ARTICLE, CHAPTER, EXPLANATION, PARAGRAPH, PART,
                        attach_legal_structure, mark_possible_missed_headings, possible_unmapped_annex)
from .tables import attach_tables, parse_table
from .vlm_guard import check_page

PIPELINE_VERSION = 1
RASTER_THRESHOLD = 0.72
VLM = "lightonocr_2_1b"
HEADINGS = (ARTICLE, CHAPTER, PART, PARAGRAPH, EXPLANATION)
VLM_TABLE = re.compile(r"(?is)<table\b.*?</table>")


def is_heading(line: str) -> bool:
    return bool(any(pattern.fullmatch(line) for pattern in HEADINGS)
                or ANNEX.match(line) and (len(line) <= 40 or line.startswith("LAMPIRAN")))


def text_blocks(text: str) -> list[dict]:
    """Split plain page text into paragraphs, with legal headings as their own blocks."""
    blocks, lines = [], []

    def flush(label="Text"):
        if lines:
            blocks.append({"label": label, "text": "\n".join(lines)})
            lines.clear()

    for line in text.splitlines():
        if not line.strip():
            flush()
        elif is_heading(line.strip()):
            flush()
            lines.append(line)
            flush("Section-Header")
        else:
            lines.append(line)
    flush()
    return blocks


def vlm_blocks(raw: str) -> list[dict]:
    """Turn VLM Markdown/HTML into blocks. Markup is dropped, printed words are not."""
    def prose(text):
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = re.sub(r"</?(?:strong|b|em|i|u|small|sub|sup)\b[^>]*>", "", text)
        text = re.sub(r"\$\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}\$", r"\1", text)
        text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"</?(?:div|span|p|br|center)\b[^>]*>", "\n", text)
        text = re.sub(r"(?m)^[ \t]*(?:#{1,6}|>)[ \t]+|^[ \t]*-{3,}[ \t]*$|\*\*", "", text)
        return text_blocks(text)

    blocks, end = [], 0
    for match in VLM_TABLE.finditer(raw):
        blocks += prose(raw[end:match.start()])
        try:
            table = parse_table(match[0])
            text = "\n".join(" | ".join(cell["text"] for cell in row) for row in table["rows"])
            blocks.append({"label": "Table", "text": text, "table": table})
        except ValueError:
            blocks.append({"label": "Table", "text": match[0], "table_warning": "unparsed_vlm_table"})
        end = match.end()
    return blocks + prose(raw[end:])


def cpu_text(reading: dict) -> str:
    return "\n".join(line["text"] for line in reading["lines"])


def set_view(file_id: str, page: dict) -> None:
    """Build markdown, lines and blocks from the selected candidate, without touching it.

    Indra's order of split printed lines is repaired here, so the raw reading keeps what the engine said.
    """
    candidate = page["candidates"].get(page["selected_engine"])
    if candidate is None:
        page.update(markdown="", lines=[], blocks=[])
        return
    if page["selected_engine"] in ("indra_tiny", GUIDED_ENGINE):
        reading = restore_order(candidate)
        page.update(markdown=reading["markdown"], lines=copy.deepcopy(reading["lines"]),
                    blocks=copy.deepcopy(reading["blocks"]))
    elif page["selected_engine"] in office.ENGINES:
        page.update(markdown=candidate["text"], lines=[], blocks=copy.deepcopy(candidate["blocks"]))
        for block in page["blocks"]:
            if block["label"] == "Text" and is_heading(block["text"].strip()):
                block["label"] = "Section-Header"
    else:
        build = vlm_blocks if page["selected_engine"] == VLM else text_blocks
        page.update(markdown=candidate["text"], lines=[], blocks=build(candidate["text"]))
    page["blocks"] = [{**block, "id": f"{file_id}:p{page['page']}:b{number}"}
                      for number, block in enumerate(page["blocks"], 1)]


def annotate(file: dict, *, model=None, amends: bool | None = None, in_outline: bool = True) -> None:
    """Rebuild reading views, outline and table links from the candidates.

    A ``model`` lists the lines it proposes on their pages; with ``in_outline`` they are also outline nodes.
    """
    for page in file["pages"]:
        set_view(file["id"], page)
        page.pop("possible_missed_headings", None)   # a view of the last run, never part of a stored record
    if model is not None:
        mark_possible_missed_headings(file["pages"], model, amends)
    file["outline"] = attach_legal_structure(file["pages"], model=model if in_outline else None, amends=amends)
    file["table_links"] = attach_tables(file["pages"])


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


def render_page(path: Path, number: int, temp: Path, png: bool) -> Path:
    """Render one page at 300 DPI. Raw PPM skips PNG compression, which costs 5 s a page."""
    stem = temp / f"p{number:05}"
    capture(["pdftoppm", "-f", str(number), "-l", str(number), "-r", str(DPI), "-singlefile",
             *(["-png"] if png else []), str(path.resolve()), str(stem)], timeout=120)
    return stem.with_suffix(".png" if png else ".ppm")


def read_warm(pool: IndraPool, path: Path, number: int, *,
              protected_words: set[str] | None = None,
              guided_out: dict[int, dict] | None = None) -> tuple[dict[int, dict], list[str]]:
    """Render one page and have a warm worker read it. Disk use stays at one page per thread."""
    with tempfile.TemporaryDirectory() as temp:
        rendered = render_page(path, number, Path(temp), png=False)
        if protected_words is None and guided_out is None:
            return pool.read({number: rendered})
        return pool.read({number: rendered}, protected_words=protected_words, guided_out=guided_out)


def run_indra(path: Path, numbers: list[int], args: argparse.Namespace, *,
              protected_words: set[str] | None = None,
              guided_out: dict[int, dict] | None = None) -> tuple[dict[int, dict], list[str]]:
    """OCR only the given pages, so Tier 1 pages never reach Indra.

    Pages go to the warm workers concurrently, so one page renders while others are read.
    Pages the workers cannot take go to one cold ``indra-ocr`` process.
    """
    readings, errors, cold = {}, [], list(numbers)
    pool = args.indra_pool
    if pool is not None and pool.usable:
        use_guided = guided_out is not None and getattr(args, "lm_model", None) is not None
        per_page_guided = {number: {} for number in numbers} if use_guided else {}
        with ThreadPoolExecutor(pool.size) as executor:
            futures = {
                number: (executor.submit(read_warm, pool, path, number, protected_words=protected_words,
                                         guided_out=per_page_guided[number])
                         if use_guided else executor.submit(read_warm, pool, path, number))
                for number in numbers
            }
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
                    if use_guided and reading_number in per_page_guided[number]:
                        g_reading = per_page_guided[number][reading_number]
                        g_problem = guided_reading.invalid_guided_reading(g_reading)
                        if g_problem:
                            errors.append(f"Guided page {reading_number} {g_problem}")
                        else:
                            guided_out[reading_number] = g_reading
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


def ocr_furniture(pages: list[dict], model: tuple[DualCharLM, Router]) -> dict[int, set[int]]:
    scanned = [page for page in pages if "indra_tiny" in page["candidates"]]
    return {page["page"]: lines for page, lines in zip(scanned, furniture_line_indices(scanned), strict=True)}


def native_quality(text: str, year: int, raster: float) -> dict:
    lm, router = load_packaged_native()
    return assess_native_page(text, lm=lm, router=router, year=year, raster=raster)


def route_ocr(page: dict, year: int, model: tuple[DualCharLM, Router], furniture: dict[int, set[int]]) -> None:
    lm, router = model
    quality = assess_ocr_page(page, lm=lm, router=router, furniture_lines=furniture[page["page"]], year=year)
    queued = quality["route"] != "accept_local_ocr"
    page.update(tier=3 if queued else 2, selected_engine="indra_tiny", quality=quality,
                status="tier3_queued" if queued else "auto_accepted")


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
    bpk_tokens = guided_reading.bpk_protected_tokens(
        file_id=file.get("id"), bpk_detail_url=file.get("bpk_detail_url"),
    )
    guided_readings: dict[int, dict] = {}
    if ocr:
        if getattr(args, "lm_model", None) is not None:
            readings, errors = run_indra(path, ocr, args, protected_words=bpk_tokens, guided_out=guided_readings)
        else:
            readings, errors = run_indra(path, ocr, args)
    else:
        readings, errors = {}, []
    for number, reading in readings.items():
        pages[number - 1]["candidates"]["indra_tiny"] = reading
    if guided_readings:
        law_protected = bpk_tokens | guided_reading.law_confident_words(pages)
        for number, g_reading in guided_readings.items():
            greedy = pages[number - 1]["candidates"].get("indra_tiny")
            if greedy is not None:
                pages[number - 1]["candidates"][GUIDED_ENGINE] = guided_reading.filter_law_edits(
                    greedy, g_reading, law_protected
                )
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
    if entry["format"] != "pdf" and entry["format"] not in office.FORMATS:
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


def matching_record(path: Path, header: dict) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if any(record[key] != value for key, value in header.items()) or not isinstance(record["files"], list):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return record


def reusable(path: Path, header: dict, entries: list[dict]) -> dict | None:
    """A complete earlier record with identical inputs, including any merged VLM pages."""
    record = matching_record(path, header)
    if record and len(record["files"]) == len(entries) and all(
        reusable_file(file, entry) for file, entry in zip(record["files"], entries)
    ):
        return record
    return None


def queue_entry(bpk_id: int, file: dict, page: dict) -> dict:
    """The Tier 3 queue entry of one queued page."""
    return {
        "page_key": f"{file['id']}:p{page['page']}", "bpk_id": bpk_id,
        "file_id": file["id"], "sha256": file["sha256"], "archive_url": file["archive_url"],
        "page": page["page"], "year": year_of(file["id"]), "route": page["quality"]["route"],
        "reasons": page["quality"]["reasons"],
    }


def queue_entries(records: Iterable[dict]) -> list[dict]:
    """Queued pages, hard pages first, taking regulations in turn so a cap stays diverse."""
    entries = []
    for record in records:
        turn = Counter()
        for file in record["files"]:
            for page in file["pages"]:
                if page["status"] != "tier3_queued":
                    continue
                entry = queue_entry(record["bpk_id"], file, page)
                route = entry["route"]
                entries.append(((route != "escalate_hard_page", turn[route], record["bpk_id"]), entry))
                turn[route] += 1
    return [entry for _, entry in sorted(entries, key=lambda item: item[0])]


def export_bundle(target: Path, queue: list[dict], args: argparse.Namespace) -> int:
    chosen = queue[:args.max_tier3_bundle_pages]
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(target, "w") as bundle:
        def render(entry: dict) -> Path:
            path = source_file({"id": entry["file_id"], "format": "pdf", "sha256": entry["sha256"],
                                "archive_url": entry["archive_url"]},
                               args.local_dir, args.out / ".source-cache", args.fetch)
            stem = Path(temp) / f"{entry['file_id']}_p{entry['page']}"
            capture(["pdftoppm", "-f", str(entry["page"]), "-l", str(entry["page"]), "-r", str(DPI),
                     "-singlefile", "-png", str(path.resolve()), str(stem)], timeout=120)
            return stem.with_suffix(".png")

        listing = []
        with ThreadPoolExecutor(args.workers) as pool:
            for entry, image in zip(chosen, pool.map(render, chosen)):
                name = f"pages/{image.stem}.png"
                bundle.write(image, name)
                image.unlink()
                listing.append({**entry, "image": name})
        bundle.writestr("tier3_queue.json", json.dumps(listing, ensure_ascii=False, indent=2))
    return len(chosen)


def write_queue(out: Path, store: StateStore | None = None) -> list[dict]:
    """Write ``tier3_queue.json`` from the ledger, which is built from the records on first use."""
    own = store is None
    store = store or StateStore(out)
    try:
        store.ensure_bootstrapped()
        queue = store.queued_entries()
    finally:
        if own:
            store.close()
    target = out / "tier3_queue.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out, prefix=".tier3_queue.", delete=False) as temp:
        temp.write(json.dumps(queue, ensure_ascii=False, indent=2) + "\n")
    Path(temp.name).replace(target)
    return queue


def conversion_header(bpk_id: int, version: str) -> dict:
    return {"schema_version": 2, "pipeline_version": PIPELINE_VERSION, "bpk_id": bpk_id,
            "engine": {"indra": version, "variant": "tiny", "dpi": DPI}}


def reuse(store: StateStore, header: dict, entries: list[dict], path: Path) -> tuple[str, dict] | None:
    """Status and summary of an earlier complete record. The ledger answers without opening the file."""
    hit, status, summary = store.check_reusable(header["bpk_id"], header, entries, path)
    if hit:
        return status, summary
    record = reusable(path, header, entries) if path.is_file() else None
    if record is None:
        return None
    store.upsert_regulation(record)
    return record["status"], record["tier_summary"]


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


def local(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    for tool in POPPLER_TOOLS:
        if not shutil.which(tool):
            parser.error(f"Poppler's {tool} is required")
    indra = args.indra or shutil.which("indra-ocr")
    args.indra_command = [indra] if indra else ["uvx", "--from", f"indra-ocr=={INDRA_VERSION}", "indra-ocr"]
    paths = list(args.mappings)
    try:
        if args.mapping_list:
            paths.extend(Path(line.strip()) for line in
                         args.mapping_list.read_text(encoding="utf-8").splitlines() if line.strip())
        if not paths:
            parser.error("supply mapping YAMLs or --mapping-list")
        groups = select_mappings(paths)
        version = capture([*args.indra_command, "--version"], timeout=120).strip()
        model = load_packaged_router()
    except (OSError, ValueError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if version != f"indra-ocr {INDRA_VERSION}":
        parser.error(f"Indra {INDRA_VERSION} is required, found {version!r}")
    (args.out / "regulations").mkdir(parents=True, exist_ok=True)

    store = StateStore(args.out)
    try:
        store.ensure_bootstrapped()
        incomplete, todo = False, []
        for bpk_id, entries in sorted(groups.items()):
            header = conversion_header(bpk_id, version)
            path = args.out / "regulations" / f"{bpk_id}.json"
            hit = reuse(store, header, entries, path) if args.resume else None
            if hit is None:
                todo.append((header, entries))
                continue
            print(f"{path}  {hit[0]}  {hit[1]}", file=sys.stderr)
            incomplete |= hit[0] == "incomplete"

        # Warm workers need uv to supply Indra. A custom --indra executable or a missing uv keeps the CLI.
        lm_model = getattr(args, "lm_model", None)
        lm_sha256 = getattr(args, "lm_sha256", None)
        if lm_model is not None:
            try:
                guided_reading.verify_lm_file(lm_model, lm_sha256)
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
        args.indra_pool = None
        if todo and not args.indra and shutil.which("uv"):
            worker_cmd = [
                "uv", "run", "--no-project", "--with", f"indra-ocr=={INDRA_VERSION}", "python",
                str(Path(indra_worker.__file__)), "--threads", str(args.cores),
            ]
            if lm_model is not None:
                worker_cmd.extend(["--lm-model", str(lm_model.resolve())])
                if lm_sha256:
                    worker_cmd.extend(["--lm-sha256", lm_sha256])
            args.indra_pool = IndraPool(worker_cmd, args.workers, args.timeout)
        try:
            with ThreadPoolExecutor(args.workers) as pool:
                futures = [pool.submit(convert_group, header, entries, args, model) for header, entries in todo]
                for future in as_completed(futures):
                    path, record = future.result()
                    store.upsert_regulation(record)
                    print(f"{path}  {record['status']}  {record['tier_summary']}", file=sys.stderr)
                    incomplete |= record["status"] == "incomplete"
        finally:
            if args.indra_pool:
                args.indra_pool.close()

        queue = write_queue(args.out, store)
        print(f"Tier 3 queue: {len(queue)} pages", file=sys.stderr)
        if args.export_tier3_bundle:
            chosen = queue
            if args.jenis or args.max_year is not None:
                chosen = store.queued_entries(jenis=args.jenis, max_year=args.max_year)
            count = export_bundle(args.export_tier3_bundle, chosen, args)
            print(f"{args.export_tier3_bundle}  {count} pages", file=sys.stderr)
    finally:
        store.close()
    return int(incomplete)


def merge_page(page: dict, text: str, token_cap_reached: bool, loop_stopped: bool = False) -> None:
    guard = check_page(text, cpu_text(page["candidates"]["indra_tiny"]), token_cap_reached=token_cap_reached,
                       loop_stopped=loop_stopped)
    page["candidates"][VLM] = {"text": text, "token_cap_reached": token_cap_reached, "loop_stopped": loop_stopped}
    page["vlm_guard"] = guard
    page["selected_engine"] = "indra_tiny" if guard["status"] == "reject_fallback_to_ocr" else VLM
    page["status"] = "auto_accepted" if guard["status"] == "agree" else "needs_review"


def merge_records(out: Path, store: StateStore, predictions: dict[str, str], capped: set[str],
                  done: set[int], looped: frozenset[str] = frozenset()) -> int:
    """Merge into the regulations the ledger names, skipping ones already handled."""
    merged = 0
    for bpk_id in sorted(store.bpk_ids_for_page_keys(predictions) - done):
        path = out / "regulations" / f"{bpk_id}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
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
        write_record(path, record)
        store.upsert_regulation(record)
        done.add(bpk_id)
    return merged


def merge_vlm(out: Path, predictions: dict[str, str], capped: set[str],
              looped: frozenset[str] = frozenset()) -> int:
    store = StateStore(out)
    try:
        store.ensure_bootstrapped()
        done: set[int] = set()
        merged = merge_records(out, store, predictions, capped, done, looped)
        if merged < len(predictions) and store.sync_untracked():
            merged += merge_records(out, store, predictions, capped, done, looped)
        write_queue(out, store)
    finally:
        store.close()
    return merged


def native_page(page: dict, year: int) -> dict | None:
    """The quality of a page that Tier 1 accepts from its Poppler reading, or None.

    A page whose PDF facts say the text layer leaves much of the ink unread is not accepted."""
    candidates = page["candidates"]
    if "poppler" in candidates and page["raster_axis_coverage"] < RASTER_THRESHOLD and not image_body(page):
        quality = native_quality(candidates["poppler"]["text"], year, page["raster_axis_coverage"])
        if quality["route"] == "accept_native":
            return quality
    return None


def needs_indra(page: dict, year: int) -> bool:
    """A page ``reroute`` counts as ``needs_ocr_pages``: no engine can take it until Indra has read it."""
    candidates = page["candidates"]
    return (page["status"] != "failed" and "indra_tiny" not in candidates and VLM not in candidates
            and not any(engine in candidates for engine in office.ENGINES) and native_page(page, year) is None)


def reroute_page(page: dict, year: int, model: tuple[DualCharLM, Router], furniture: dict[int, set[int]]) -> bool:
    """Choose a stored page's tier again from its saved readings. False means no engine can take it."""
    quality = native_page(page, year)
    if quality is not None:
        page.update(tier=1, selected_engine="poppler", status="auto_accepted", quality=quality)
        return True
    if "indra_tiny" not in page["candidates"]:
        return False
    route_ocr(page, year, model, furniture)
    return True


def reroute_file(file: dict, model: tuple[DualCharLM, Router]) -> Counter:
    """Re-route every page of one file in place. Merged VLM readings and failed pages stay as saved."""
    year, stats = year_of(file["id"]), Counter()
    furniture = ocr_furniture(file["pages"], model)
    for page in file["pages"]:
        if any(engine in page["candidates"] for engine in office.ENGINES):
            continue
        if page["status"] == "failed":
            continue
        if VLM in page["candidates"]:
            stats["preserved_vlm_pages"] += 1
        else:
            keys = ("tier", "selected_engine", "status", "quality")
            before = {key: page[key] for key in keys}
            if not reroute_page(page, year, model, furniture):
                stats["needs_ocr_pages"] += 1
            was_queued, is_queued = before["status"] == "tier3_queued", page["status"] == "tier3_queued"
            stats["engine_changes"] += before["selected_engine"] != page["selected_engine"]
            stats["changed_pages"] += before != {key: page[key] for key in keys}
            stats["dequeued_pages"] += was_queued and not is_queued
            stats["newly_queued_pages"] += is_queued and not was_queued
    return stats


def reroute(out: Path, dry_run: bool = False) -> dict:
    """Re-assess every saved page without Poppler or Indra, so a router change shows in seconds.

    Pages with a merged VLM reading and failed pages stay as saved. A dry run writes nothing.
    """
    model = load_packaged_router()
    store = None if dry_run else StateStore(out)
    tiers = ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")
    counted = ("dequeued_pages", "newly_queued_pages", "preserved_vlm_pages", "needs_ocr_pages")
    totals, before, after = Counter(), Counter(), Counter()
    try:
        if store:
            store.ensure_bootstrapped()
        for record in iter_records(out):
            totals["regulations"] += 1
            before.update({key: record["tier_summary"][key] for key in tiers})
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
                totals["updated_regulations"] += 1
                if store:
                    write_record(out / "regulations" / f"{record['bpk_id']}.json", record)
                    store.upsert_regulation(record)
            after.update({key: record["tier_summary"][key] for key in tiers})
            totals.update({key: stats[key] for key in counted})
        if store:
            write_queue(out, store)
    finally:
        if store:
            store.close()
    return {"regulations": totals["regulations"], "updated_regulations": totals["updated_regulations"],
            "before": {key: before[key] for key in tiers}, "after": {key: after[key] for key in tiers},
            **{key: totals[key] for key in counted}}


def status(out: Path, as_json: bool, parser: argparse.ArgumentParser) -> int:
    if not (out / "state.sqlite").exists() and not any((out / "regulations").glob("*.json")):
        parser.error(f"{out} has no state.sqlite and no regulations/*.json")
    store = StateStore(out)
    try:
        store.ensure_bootstrapped()
        summary = store.summary()
    finally:
        store.close()
    if as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    pages, queue = summary["pages"], summary["queue"]
    print(f"{summary['regulations']} regulations: " + ", ".join(f"{n} {k}" for k, n in summary["by_status"].items()))
    print(f"{pages['total']} pages: " + ", ".join(f"{pages[k]} {k}" for k in
                                                    ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")))
    print("engines: " + ", ".join(f"{k} {n}" for k, n in summary["engines"].items()))
    print("vlm guard: " + (", ".join(f"{k} {n}" for k, n in summary["vlm_guard"].items()) or "none"))
    print(f"tier 3 queue: {queue['total']} pages")
    print("  by route: " + ", ".join(f"{k} {n}" for k, n in queue["by_route"].items()))
    print("  by jenis: " + ", ".join(f"{k} {n}" for k, n in queue["by_base_jenis"].items()))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("local", help="Tier 1 and 2 conversion, Tier 3 queue")
    run.add_argument("mappings", nargs="*", type=Path)
    run.add_argument("--mapping-list", type=Path)
    run.add_argument("--local-dir", type=Path, default=Path.cwd())
    run.add_argument("--fetch", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cores", type=int, default=2, help="threads per Indra worker")
    run.add_argument("--workers", type=int, default=2 if (os.cpu_count() or 1) >= 4 else 1,
                     help="regulations converted at once, each with its own warm Indra worker")
    run.add_argument("--timeout", type=int, default=1800, help="Indra time limit per PDF in seconds")
    run.add_argument("--indra", help="Indra executable, defaults to indra-ocr or pinned uvx")
    run.add_argument("--lm-model", type=Path, help="optional no-pickle .npz LM for guarded indra_tiny_lm candidate")
    run.add_argument("--lm-sha256", help="optional pinned SHA-256 for --lm-model")
    run.add_argument("--export-tier3-bundle", type=Path)
    run.add_argument("--max-tier3-bundle-pages", type=int)
    run.add_argument("--jenis", action="append", help="bundle only this jenis or regional base, repeatable")
    run.add_argument("--max-year", type=int, help="bundle only pages of laws up to this year")
    merge = commands.add_parser("merge-vlm", help="cross-check and merge Tier 3 readings")
    merge.add_argument("out", type=Path, help="directory passed to 'local --out'")
    merge.add_argument("--predictions", type=Path, required=True, help="vlm_predictions.json")
    merge.add_argument("--timing", type=Path, help="vlm_timing.json")
    again = commands.add_parser("reroute", help="re-assess saved pages without Poppler or Indra")
    again.add_argument("out", type=Path, help="directory passed to 'local --out'")
    again.add_argument("--dry-run", action="store_true", help="report the changes and write nothing")
    again.add_argument("--json", action="store_true")
    report = commands.add_parser("status", help="corpus counts and Tier 3 queue from state.sqlite")
    report.add_argument("out", type=Path, help="directory passed to 'local --out'")
    report.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "local":
        if min(args.cores, args.workers, args.timeout) < 1:
            parser.error("--cores, --workers and --timeout must be positive")
        if args.max_tier3_bundle_pages is not None and args.max_tier3_bundle_pages < 1:
            parser.error("--max-tier3-bundle-pages must be positive")
        if (args.jenis or args.max_year is not None) and not args.export_tier3_bundle:
            parser.error("--jenis and --max-year need --export-tier3-bundle")
        if args.max_year is not None and args.max_year < 1:
            parser.error("--max-year must be positive")
        return local(args, parser)
    if args.command == "status":
        return status(args.out, args.json, parser)
    if args.command == "reroute":
        if not any((args.out / "regulations").glob("*.json")):
            parser.error(f"{args.out / 'regulations'} has no .json files")
        summary = reroute(args.out, args.dry_run)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            verb = "would update" if args.dry_run else "updated"
            print(f"{summary['regulations']} regulations, {verb} {summary['updated_regulations']}")
            for key in ("before", "after"):
                print(f"{key}: " + ", ".join(f"{n} {k}" for k, n in summary[key].items()))
            print(", ".join(f"{summary[k]} {k.replace('_', ' ')}" for k in
                            ("dequeued_pages", "newly_queued_pages", "preserved_vlm_pages", "needs_ocr_pages")))
        return 0
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    if not isinstance(predictions, dict) or not all(isinstance(v, str) for v in predictions.values()):
        parser.error("predictions must map page keys to text")
    capped, looped = set(), frozenset()
    if args.timing:
        report = json.loads(args.timing.read_text(encoding="utf-8"))
        capped = {item["case_id"] for item in report["measurements"] if item.get("token_cap_reached")}
        looped = frozenset(item["case_id"] for item in report["measurements"] if item.get("loop_stopped"))
    merged = merge_vlm(args.out, predictions, capped, looped)
    print(f"Merged {merged} of {len(predictions)} predictions", file=sys.stderr)
    return int(merged != len(predictions))


if __name__ == "__main__":
    raise SystemExit(main())
