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
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import yaml

from .convert_laws import (DPI, INDRA_VERSION, capture, pdf_page_count, raster_coverage, read_pages,
                           select_mappings, source_file, write_record)
from .legal_structure import (ANNEX, ARTICLE, CHAPTER, EXPLANATION, PARAGRAPH, PART,
                              attach_legal_structure, possible_unmapped_annex)
from .page_quality import CLAUSE, assess_page
from .semantic_tables import attach_tables, parse_table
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
    """Build markdown, lines and blocks from the selected candidate, without touching it."""
    candidate = page["candidates"].get(page["selected_engine"])
    if candidate is None:
        page.update(markdown="", lines=[], blocks=[])
        return
    if page["selected_engine"] == "indra_tiny":
        page.update(markdown=candidate["markdown"], lines=copy.deepcopy(candidate["lines"]),
                    blocks=copy.deepcopy(candidate["blocks"]))
    else:
        build = vlm_blocks if page["selected_engine"] == VLM else text_blocks
        page.update(markdown=candidate["text"], lines=[], blocks=build(candidate["text"]))
    page["blocks"] = [{**block, "id": f"{file_id}:p{page['page']}:b{number}"}
                      for number, block in enumerate(page["blocks"], 1)]


def annotate(file: dict) -> None:
    """Rebuild reading views, outline and table links from the candidates."""
    for page in file["pages"]:
        set_view(file["id"], page)
    file["outline"] = attach_legal_structure(file["pages"])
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


def poppler_pages(path: Path, count: int) -> list[str]:
    pages = capture(["pdftotext", "-layout", str(path.resolve()), "-"], timeout=120).split("\f")
    if pages and pages[-1] == "":
        pages.pop()
    if len(pages) != count:
        raise ValueError(f"Poppler returned {len(pages)} of {count} pages")
    return pages


def run_indra(path: Path, numbers: list[int], args: argparse.Namespace) -> tuple[dict[int, dict], list[str]]:
    """OCR only the given pages, as rendered images, so Tier 1 pages never reach Indra."""
    readings, errors = {}, []
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        images = []
        for number in numbers:
            stem = temp / f"p{number:05}"
            capture(["pdftoppm", "-f", str(number), "-l", str(number), "-r", str(DPI), "-singlefile",
                     "-png", str(path.resolve()), str(stem)], timeout=120)
            images.append(str(stem.with_suffix(".png")))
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


def route_file(file: dict, path: Path, year: int, args: argparse.Namespace) -> None:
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
        quality = assess_page(text, source="native", year=year)
        if rasters[number] < RASTER_THRESHOLD and quality["route"] == "accept_native":
            page.update(tier=1, selected_engine="poppler", status="auto_accepted", quality=quality)
        else:
            ocr.append(number)
        pages.append(page)
    readings, errors = run_indra(path, ocr, args) if ocr else ({}, [])
    previous_article = None
    for page in pages:
        if page["page"] in ocr:
            reading = readings.get(page["page"])
            if reading is None:
                page.update(tier=2, selected_engine=None, status="failed", quality=None)
                previous_article = None
                continue
            page["candidates"]["indra_tiny"] = reading
            quality = assess_page(
                cpu_text(reading), source="ocr", year=year,
                line_confidences=[line.get("conf") for line in reading["lines"]],
                blocks=reading["blocks"], layout=reading["markdown"], previous_article=previous_article)
            queued = quality["route"] != "accept_local_ocr"
            page.update(tier=3 if queued else 2, selected_engine="indra_tiny", quality=quality,
                        status="tier3_queued" if queued else "auto_accepted")
        selected = page["candidates"][page["selected_engine"]]
        articles = CLAUSE.findall(selected.get("text") or cpu_text(selected))
        previous_article = int(articles[-1]) if articles else previous_article
    file.update(page_count=count, pages=pages, status="processed")
    if errors:
        file["errors"] = errors


def convert_file(entry: dict, year: int, args: argparse.Namespace) -> dict:
    file = {**entry, "page_count": None, "pages": [], "outline": [], "table_links": []}
    if entry["format"] != "pdf":
        return {**file, "status": "unsupported"}
    try:
        path = source_file(entry, args.local_dir, args.out / ".source-cache", args.fetch)
        route_file(file, path, year, args)
    except FileNotFoundError as exc:
        return {**file, "status": "missing", "error": str(exc)}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**file, "status": "failed", "error": str(exc)}
    annotate(file)
    return file


def year_of(file_id: str) -> int:
    return int(re.search(r"_(\d{4})(?:_\d+){0,2}$", file_id)[1])


def reusable(path: Path, header: dict, entries: list[dict]) -> dict | None:
    """A complete earlier record with identical inputs, including any merged VLM pages."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if any(record[key] != value for key, value in header.items()) or len(record["files"]) != len(entries):
            return None
        for file, entry in zip(record["files"], entries):
            if any(file[key] != value for key, value in entry.items()):
                return None
            if file["status"] not in {"processed", "unsupported"} or file.get("errors"):
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return record


def queue_entries(records: list[dict]) -> list[dict]:
    """Queued pages, hard pages first, taking regulations in turn so a cap stays diverse."""
    entries = []
    for record in records:
        turn = Counter()
        for file in record["files"]:
            for page in file["pages"]:
                if page["status"] != "tier3_queued":
                    continue
                route = page["quality"]["route"]
                entry = {
                    "page_key": f"{file['id']}:p{page['page']}", "bpk_id": record["bpk_id"],
                    "file_id": file["id"], "sha256": file["sha256"], "archive_url": file["archive_url"],
                    "page": page["page"], "year": year_of(file["id"]), "route": route,
                    "reasons": page["quality"]["reasons"],
                }
                entries.append(((route != "escalate_hard_page", turn[route], record["bpk_id"]), entry))
                turn[route] += 1
    return [entry for _, entry in sorted(entries, key=lambda item: item[0])]


def export_bundle(target: Path, queue: list[dict], args: argparse.Namespace) -> int:
    chosen = queue[:args.max_tier3_bundle_pages]
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(target, "w") as bundle:
        listing = []
        for entry in chosen:
            path = source_file({"id": entry["file_id"], "format": "pdf", "sha256": entry["sha256"],
                                "archive_url": entry["archive_url"]},
                               args.local_dir, args.out / ".source-cache", args.fetch)
            stem = Path(temp) / f"{entry['file_id']}_p{entry['page']}"
            capture(["pdftoppm", "-f", str(entry["page"]), "-l", str(entry["page"]), "-r", str(DPI),
                     "-singlefile", "-png", str(path.resolve()), str(stem)], timeout=120)
            image = f"pages/{stem.name}.png"
            bundle.write(stem.with_suffix(".png"), image)
            listing.append({**entry, "image": image})
        bundle.writestr("tier3_queue.json", json.dumps(listing, ensure_ascii=False, indent=2))
    return len(chosen)


def load_records(out: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((out / "regulations").glob("*.json"), key=lambda p: int(p.stem))]


def local(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    for tool in ("pdfinfo", "pdfimages", "pdftotext", "pdftoppm"):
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
    except (OSError, ValueError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if version != f"indra-ocr {INDRA_VERSION}":
        parser.error(f"Indra {INDRA_VERSION} is required, found {version!r}")
    (args.out / "regulations").mkdir(parents=True, exist_ok=True)

    records = []
    for bpk_id, entries in sorted(groups.items()):
        header = {"schema_version": 2, "pipeline_version": PIPELINE_VERSION, "bpk_id": bpk_id,
                  "engine": {"indra": version, "variant": "tiny", "dpi": DPI}}
        path = args.out / "regulations" / f"{bpk_id}.json"
        record = reusable(path, header, entries) if args.resume else None
        if record is None:
            record = {**header, "files": [convert_file(entry, year_of(entry["id"]), args)
                                          for entry in entries]}
            summarize(record)
            write_record(path, record)
        print(f"{path}  {record['status']}  {record['tier_summary']}", file=sys.stderr)
        records.append(record)

    queue = queue_entries(load_records(args.out))
    (args.out / "tier3_queue.json").write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"Tier 3 queue: {len(queue)} pages", file=sys.stderr)
    if args.export_tier3_bundle:
        count = export_bundle(args.export_tier3_bundle, queue, args)
        print(f"{args.export_tier3_bundle}  {count} pages", file=sys.stderr)
    return int(any(record["status"] == "incomplete" for record in records))


def merge_page(page: dict, text: str, token_cap_reached: bool) -> None:
    guard = check_page(text, cpu_text(page["candidates"]["indra_tiny"]), token_cap_reached=token_cap_reached)
    page["candidates"][VLM] = {"text": text, "token_cap_reached": token_cap_reached}
    page["vlm_guard"] = guard
    page["selected_engine"] = "indra_tiny" if guard["status"] == "reject_fallback_to_ocr" else VLM
    page["status"] = "auto_accepted" if guard["status"] == "agree" else "needs_review"


def merge_vlm(out: Path, predictions: dict[str, str], capped: set[str]) -> int:
    merged = 0
    for record in load_records(out):
        changed = False
        for file in record["files"]:
            hits = 0
            for page in file["pages"]:
                key = f"{file['id']}:p{page['page']}"
                if page["tier"] == 3 and key in predictions:
                    merge_page(page, predictions[key], key in capped)
                    hits += 1
            if hits:
                annotate(file)
                merged, changed = merged + hits, True
        if changed:
            summarize(record)
            write_record(out / "regulations" / f"{record['bpk_id']}.json", record)
    queue = queue_entries(load_records(out))
    (out / "tier3_queue.json").write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return merged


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
    run.add_argument("--cores", type=int, default=2)
    run.add_argument("--timeout", type=int, default=1800, help="Indra time limit per PDF in seconds")
    run.add_argument("--indra", help="Indra executable, defaults to indra-ocr or pinned uvx")
    run.add_argument("--export-tier3-bundle", type=Path)
    run.add_argument("--max-tier3-bundle-pages", type=int)
    merge = commands.add_parser("merge-vlm", help="cross-check and merge Tier 3 readings")
    merge.add_argument("out", type=Path, help="directory passed to 'local --out'")
    merge.add_argument("--predictions", type=Path, required=True, help="vlm_predictions.json")
    merge.add_argument("--timing", type=Path, help="vlm_timing.json")
    args = parser.parse_args(argv)
    if args.command == "local":
        if min(args.cores, args.timeout) < 1:
            parser.error("--cores and --timeout must be positive")
        if args.max_tier3_bundle_pages is not None and args.max_tier3_bundle_pages < 1:
            parser.error("--max-tier3-bundle-pages must be positive")
        return local(args, parser)
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    if not isinstance(predictions, dict) or not all(isinstance(v, str) for v in predictions.values()):
        parser.error("predictions must map page keys to text")
    capped = set()
    if args.timing:
        report = json.loads(args.timing.read_text(encoding="utf-8"))
        capped = {item["case_id"] for item in report["measurements"] if item.get("token_cap_reached")}
    merged = merge_vlm(args.out, predictions, capped)
    print(f"Merged {merged} of {len(predictions)} predictions", file=sys.stderr)
    return int(merged != len(predictions))


if __name__ == "__main__":
    raise SystemExit(main())
