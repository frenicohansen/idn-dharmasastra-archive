"""Convert selected archive mappings into source-linked transcript candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import yaml

from .build_release import ID, Loader
from .legal_structure import attach_legal_structure, possible_unmapped_annex
from .math_candidates import math_targets
from .scan_retry import retry_pages
from .semantic_tables import attach_tables

INDRA_VERSION = "1.3.1"
DPI = 300
# Increment when changes to extraction or semantic assembly affect stored results.
PIPELINE_VERSION = 8


def load_mapping(path: Path) -> dict:
    entry = yaml.load(path.read_text(encoding="utf-8"), Loader)
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: expected a mapping")
    file_id = entry.get("id")
    if not isinstance(file_id, str) or file_id != path.stem or not ID.fullmatch(file_id):
        raise ValueError(f"{path}: invalid file ID")
    if type(entry.get("bpk_id")) is not int or entry["bpk_id"] < 1:
        raise ValueError(f"{path}: invalid BPK ID")
    sha256 = entry.get("sha256")
    if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError(f"{path}: invalid SHA-256")
    url = entry.get("archive_url")
    if not isinstance(url, str):
        raise ValueError(f"{path}: missing Archive URL")
    source = urlsplit(url)
    if (
        source.scheme != "https"
        or source.netloc != "archive.org"
        or not source.path.startswith("/download/")
        or Path(source.path).stem != file_id
        or not re.fullmatch(r"\.[a-z0-9]+", Path(source.path).suffix)
    ):
        raise ValueError(f"{path}: expected a mapped archive.org download for {file_id}")
    match = ID.fullmatch(file_id)
    return {
        "id": file_id,
        "bpk_id": entry["bpk_id"],
        "bpk_detail_url": entry.get("bpk_detail_url"),
        "bpk_url": entry.get("bpk_url"),
        "bpk_filename": entry.get("bpk_filename"),
        "archive_url": url,
        "sha256": sha256,
        "format": Path(source.path).suffix[1:],
        "part": int(match["part"] or 1),
        "inner": int(match["inner"]) if match["inner"] else None,
        "inner_path": entry.get("inner_path"),
    }


def select_mappings(paths: list[Path]) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    seen = {}
    for path in paths:
        entry = load_mapping(path)
        # Match the archive's base ID and its numbered file and member suffixes.
        base = entry["id"][:ID.fullmatch(entry["id"]).end("tahun")]
        main_path = path.with_name(f"{base}.yaml")
        relatives = [main_path, *path.parent.glob(f"{base}_*.yaml")]
        for candidate in (entry, *(load_mapping(p) for p in relatives if p != path and p.is_file())):
            if candidate["bpk_id"] != entry["bpk_id"]:
                continue
            key = candidate["id"]
            if key in seen and seen[key] != candidate:
                raise ValueError(f"conflicting mappings for {key}")
            if key not in seen:
                seen[key] = candidate
                groups[candidate["bpk_id"]].append(candidate)
    for files in groups.values():
        files.sort(key=lambda item: (item["part"], item["inner"] or 0, item["id"]))
    return groups


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(entry: dict, local_dir: Path, cache: Path, fetch: bool) -> Path:
    name = f"{entry['id']}.{entry['format']}"
    expected = entry["sha256"]
    local = local_dir / name
    if local.is_file():
        if file_hash(local) != expected:
            raise ValueError(f"SHA-256 mismatch for {local}")
        return local
    cached = cache / expected / name
    if cached.is_file() and file_hash(cached) == expected:
        return cached
    if not fetch:
        raise FileNotFoundError(f"{local} is absent. Supply the original or use --fetch.")
    cached.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cached.parent) as temp:
        downloaded = Path(temp) / name
        with urlopen(entry["archive_url"], timeout=60) as response, downloaded.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if file_hash(downloaded) != expected:
            raise ValueError(f"SHA-256 mismatch for downloaded {name}")
        downloaded.replace(cached)
    return cached


def capture(command: list[str], timeout: int) -> str:
    result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        last_line = (result.stderr.strip() or result.stdout.strip()).splitlines()
        raise ValueError(last_line[-1] if last_line else f"{command[0]} exited {result.returncode}")
    return result.stdout


def pdf_page_count(path: Path) -> int:
    result = capture(["pdfinfo", str(path.resolve())], timeout=30)
    match = re.search(r"^Pages:\s+([1-9]\d*)$", result, re.MULTILINE)
    if not match:
        raise ValueError(f"pdfinfo did not report a positive page count for {path.name}")
    return int(match[1])


def raster_coverage(path: Path, page_count: int) -> dict[int, float]:
    """Largest share of each page axis pair covered by one raster; >= 0.72 means a page scan."""
    resolved = str(path.resolve())
    boxes = capture(["pdfinfo", "-f", "1", "-l", str(page_count), "-box", resolved], timeout=60)
    sizes = {int(number): (float(width), float(height)) for number, width, height in re.findall(
        r"(?m)^Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", boxes)}
    if len(sizes) != page_count:
        raise ValueError("missing per-page dimensions")
    rasters = Counter()
    for line in capture(["pdfimages", "-list", resolved], timeout=120).splitlines()[2:]:
        cols = line.split()
        if len(cols) < 14 or cols[2] != "image":
            continue
        page = int(cols[0])
        xppi, yppi = (int(value) for value in cols[-4:-2])
        if min(xppi, yppi) <= 0:
            continue
        width, height = sizes[page]
        w, h = 72 * int(cols[3]) / xppi, 72 * int(cols[4]) / yppi
        rasters[page] = max(rasters[page], min(w / width, h / height), min(w / height, h / width))
    return {page: rasters[page] for page in sizes}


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
            if not isinstance(page.get("blocks"), list) or not isinstance(page.get("lines"), list):
                errors.append(f"Indra page {index + 1} has invalid blocks or lines")
                continue
            if not all(
                isinstance(block, dict)
                and isinstance(block.get("label"), str)
                and isinstance(block.get("text"), str)
                and isinstance(block.get("bbox"), list)
                and len(block["bbox"]) == 4
                and all(type(value) in (int, float) for value in block["bbox"])
                for block in page["blocks"]
            ):
                errors.append(f"Indra page {index + 1} has an invalid block")
                continue
            if not isinstance(page.get("markdown"), str):
                errors.append(f"Indra page {index + 1} has invalid Markdown")
                continue
            pages[index] = page
    return pages, errors


def transcript_pages(entry: dict, count: int, candidates: dict[int, dict], error: str | None) -> list[dict]:
    pages = []
    for index in range(count):
        number = index + 1
        raw = candidates.get(index)
        reference = f"{entry['archive_url']}#page={number}"
        page_id = f"{entry['id']}:p{number}"
        if raw is None:
            pages.append({
                "page": number, "source_url": reference, "status": "failed",
                "error": error or "No page returned by Indra.",
            })
            continue
        page = {
            "page": number,
            "source_url": reference,
            "status": "failed" if raw.get("source") == "error" else "needs_review",
            "extraction_source": raw.get("source"),
            "coordinate_space": "indra_page_pixels",
            "rotation": raw.get("rotation"),
            "skew": raw.get("skew"),
            "note": raw.get("note"),
            "markdown": raw["markdown"],
            "lines": raw["lines"],
            "blocks": [
                {"id": f"{page_id}:b{block_number}", **block}
                for block_number, block in enumerate(raw["blocks"], start=1)
            ],
        }
        if raw.get("math_candidates"):
            page["math_candidates"] = raw["math_candidates"]
        if raw.get("math_probe"):
            page["math_probe"] = raw["math_probe"]
        if not (page["blocks"] or page["lines"] or page["markdown"].strip()) and page["status"] != "failed":
            page["review_reason"] = "No content detected. Check for an empty page or missed content."
        pages.append(page)
    return pages


def probe_math(path: Path, candidates: dict[int, dict], temp: Path, timeout: int, cores: int) -> None:
    targets = []
    for page in candidates.values():
        count = len(math_targets(page))
        page["math_probe"] = {"status": "pending" if count else "skipped", "selected_targets": count}
        if count:
            targets.append(page)
    if not targets:
        return
    input_path = temp / "math-input.jsonl"
    with input_path.open("w", encoding="utf-8") as stream:
        for page in targets:
            stream.write(json.dumps(page, ensure_ascii=False) + "\n")
    result = capture([
        "uv", "run", "--no-project", "--with", f"indra-ocr=={INDRA_VERSION}",
        "python", str(Path(__file__).with_name("math_candidates.py")),
        str(path.resolve()), str(input_path), "--dpi", str(DPI), "--cores", str(cores),
    ], timeout=timeout)
    results = json.loads(result)
    for page in targets:
        page["math_candidates"] = results.get(str(page["page"]), [])
        page["math_probe"]["status"] = "finished"


def retry_scans(path: Path, pages: list[dict], outline: list[dict], args: argparse.Namespace) -> None:
    targets = retry_pages(pages, outline)
    if not targets:
        return
    with tempfile.TemporaryDirectory() as temp:
        config = Path(temp) / "targets.json"
        config.write_text(json.dumps(targets), encoding="utf-8")
        result = capture([
            "uv", "run", "--no-project", "--with", f"indra-ocr=={INDRA_VERSION}",
            "python", str(Path(__file__).with_name("scan_retry.py")), str(path.resolve()),
            str(config), "--dpi", str(DPI), "--cores", str(args.cores),
        ], timeout=args.timeout)
    alternatives = json.loads(result)
    for number in targets:
        page = pages[number - 1]
        alternate = alternatives[str(number)]
        alternate.update(
            page=number, source_url=page["source_url"], coordinate_space="indra_page_pixels",
            status="failed" if alternate["source"] == "error" else "needs_review",
        )
        for index, block in enumerate(alternate["blocks"], 1):
            block["id"] = f"{path.stem}:p{number}:retry:b{index}"
        alternate["outline"] = attach_legal_structure([alternate])
        page["scan_retry"] = alternate
    failed = [number for number in targets if pages[number - 1]["scan_retry"]["status"] == "failed"]
    if failed:
        raise ValueError(f"OCR did not return alternate readings for pages {failed}")


def convert_file(entry: dict, args: argparse.Namespace, command: list[str]) -> dict:
    file = {**entry, "page_count": None, "pages": [], "table_links": [], "outline": []}
    if entry["format"] != "pdf":
        return {**file, "status": "unsupported"}

    try:
        path = source_file(entry, args.local_dir, args.out / ".source-cache", args.fetch)
        count = pdf_page_count(path)
    except FileNotFoundError as exc:
        return {**file, "status": "missing", "error": str(exc)}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**file, "status": "failed", "error": str(exc)}

    candidates = {}
    errors = []
    with tempfile.TemporaryDirectory() as temp:
        try:
            capture([
                *command, "--format", "json", "--words", "--keep-furniture",
                "--no-math", "--mode", args.mode, "--dpi", str(DPI),
                "--cores", str(args.cores), "--out", temp, str(path.resolve()),
            ], timeout=args.timeout)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
        try:
            candidates, diagnostics = read_pages(Path(temp) / f"{path.stem}.jsonl", count)
            errors.extend(diagnostics)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        if args.probe_math:
            try:
                probe_math(path, candidates, Path(temp), args.timeout, args.cores)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                for page in candidates.values():
                    if page.get("math_probe", {}).get("status") == "pending":
                        page["math_probe"]["status"] = "failed"
                errors.append(f"Math probe: {exc}")

    pages = transcript_pages(entry, count, candidates, errors[0] if errors else None)
    for page in pages:
        page.setdefault("blocks", [])
        page.setdefault("markdown", "")
    outline = attach_legal_structure(pages)
    if args.retry_ink:
        try:
            retry_scans(path, pages, outline, args)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            errors.append(f"Scan retry: {exc}")
    return {
        **file, "page_count": count, "pages": pages,
        "table_links": attach_tables(pages),
        "outline": outline,
        "status": "failed" if errors or any(page["status"] == "failed" for page in pages) else "needs_review",
        **({"errors": errors} if errors else {}),
    }


def write_record(path: Path, record: dict) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        candidate.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        candidate.replace(path)


def reusable_files(path: Path, header: dict, entries: list[dict]) -> dict[str, dict]:
    """Keep complete conversion files even when a sibling needs to be retried."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict) or record.get("status") not in {"needs_review", "incomplete"}:
        return {}
    if any(record.get(key) != value for key, value in header.items()):
        return {}
    files = record.get("files")
    if not isinstance(files, list) or len(files) != len(entries):
        return {}
    reusable = {}
    for file, entry in zip(files, entries, strict=True):
        if not isinstance(file, dict) or any(key not in file or file[key] != value for key, value in entry.items()):
            return {}
        if file.get("status") != "needs_review":
            continue
        count = file.get("page_count")
        pages = file.get("pages")
        if type(count) is not int or count < 1 or not isinstance(pages, list) or len(pages) != count:
            continue
        if not isinstance(file.get("table_links"), list) or not isinstance(file.get("outline"), list):
            continue
        if not all(
            isinstance(page, dict)
            and type(page.get("page")) is int
            and page["page"] == number
            and page.get("status") == "needs_review"
            and page.get("source_url") == f"{entry['archive_url']}#page={number}"
            and isinstance(page.get("markdown"), str)
            and isinstance(page.get("blocks"), list)
            and isinstance(page.get("lines"), list)
            for number, page in enumerate(pages, start=1)
        ):
            continue
        reusable[entry["id"]] = file
    return reusable


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mappings", nargs="*", type=Path, help="archive mapping YAMLs")
    parser.add_argument("--mapping-list", type=Path, help="file of mapping YAML paths, one per line")
    parser.add_argument("--out", type=Path, required=True, help="directory for regulation JSON files")
    parser.add_argument("--resume", action="store_true", help="reuse complete conversions with matching inputs and settings")
    parser.add_argument("--local-dir", type=Path, default=Path.cwd(), help="directory containing mapped originals")
    parser.add_argument("--fetch", action="store_true", help="download missing originals from their Archive URLs")
    parser.add_argument("--mode", choices=("auto", "ocr"), default="auto")
    parser.add_argument("--probe-math", action="store_true", help="retry table operators and units as review candidates")
    parser.add_argument("--retry-ink", action="store_true", help="re-read noisy scan pages and article gaps as review candidates")
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1800, help="Indra time limit per PDF in seconds")
    parser.add_argument("--indra", help="Indra executable, defaults to indra-ocr or pinned uvx")
    args = parser.parse_args(argv)
    if not (args.mappings or args.mapping_list):
        parser.error("supply mapping YAMLs or --mapping-list")
    if min(args.cores, args.timeout) < 1:
        parser.error("--cores and --timeout must be positive")
    if not shutil.which("pdfinfo"):
        parser.error("Poppler's pdfinfo is required to verify page coverage")
    indra = args.indra or shutil.which("indra-ocr")
    command = [indra] if indra else ["uvx", "--from", f"indra-ocr=={INDRA_VERSION}", "indra-ocr"]
    try:
        paths = list(args.mappings)
        if args.mapping_list:
            paths.extend(Path(line.strip()) for line in args.mapping_list.read_text(encoding="utf-8").splitlines() if line.strip())
        if not paths:
            parser.error("the mapping list is empty")
        groups = select_mappings(paths)
        version = capture([*command, "--version"], timeout=120).strip()
    except (OSError, ValueError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if (args.probe_math or args.retry_ink) and (version != f"indra-ocr {INDRA_VERSION}" or not shutil.which("uv")):
        parser.error(f"--probe-math and --retry-ink require uv and Indra {INDRA_VERSION}")
    args.out.mkdir(parents=True, exist_ok=True)

    incomplete = False
    for bpk_id, entries in sorted(groups.items()):
        header = {
            "schema_version": 1,
            "pipeline_version": PIPELINE_VERSION,
            "bpk_id": bpk_id,
            "engine": {
                "version": version, "mode": args.mode, "dpi": DPI,
                "math": False, "probe_math": args.probe_math,
                "retry_ink": args.retry_ink,
            },
        }
        path = args.out / f"{bpk_id}.json"
        reusable = reusable_files(path, header, entries) if args.resume else {}
        if len(reusable) == len(entries):
            print(f"{path}  reused previous conversion", file=sys.stderr)
            continue
        files = [
            reusable[entry["id"]] if entry["id"] in reusable else convert_file(entry, args, command)
            for entry in entries
        ]
        has_gaps = any(file["status"] != "needs_review" for file in files)
        incomplete |= has_gaps
        record = {
            **header,
            "status": "incomplete" if has_gaps else "needs_review",
            "files": files,
            "review_flags": possible_unmapped_annex(files),
        }
        write_record(path, record)
        print(f"{path}  {record['status']}", file=sys.stderr)
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
