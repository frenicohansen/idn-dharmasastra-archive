"""Shared source handling: mapping YAMLs, verified PDFs, Poppler, Indra page checks, record writes."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import yaml

from ..build_release import ID, Loader
from .office import FORMATS as OFFICE_FORMATS, INPUT_LIMIT as OFFICE_INPUT_LIMIT

INDRA_VERSION = "1.3.1"
DPI = 300
POPPLER_TOOLS = ("pdfinfo", "pdfimages", "pdftotext", "pdftoppm")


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


def reusable_file(file: dict | None, entry: dict) -> bool:
    if (not isinstance(file, dict) or file.get("errors")
            or any(key not in file or file[key] != value for key, value in entry.items())):
        return False
    return file.get("status") == "processed" or (
        file.get("status") == "unsupported" and file.get("format") not in OFFICE_FORMATS)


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
            if entry["format"] in OFFICE_FORMATS:
                remaining = OFFICE_INPUT_LIMIT
                while chunk := response.read(1024 * 1024):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Office source exceeds 32 MiB")
                    stream.write(chunk)
            else:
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
        xppi, yppi = (float(value) for value in cols[-4:-2])
        if not (math.isfinite(xppi) and math.isfinite(yppi) and min(xppi, yppi) > 0):
            continue
        width, height = sizes[page]
        w, h = 72 * int(cols[3]) / xppi, 72 * int(cols[4]) / yppi
        rasters[page] = max(rasters[page], min(w / width, h / height), min(w / height, h / width))
    return {page: rasters[page] for page in sizes}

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

def write_record(path: Path, record: dict) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        candidate.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        candidate.replace(path)


def iter_records(out: Path) -> Iterator[dict]:
    """Regulation records in BPK id order, one in memory at a time."""
    for path in sorted((out / "regulations").glob("*.json"), key=lambda p: int(p.stem)):
        yield json.loads(path.read_text(encoding="utf-8"))


def year_of(file_id: str) -> int:
    return int(re.search(r"_(\d{4})(?:_\d+){0,2}$", file_id)[1])


def poppler_pages(path: Path, count: int) -> list[str]:
    pages = capture(["pdftotext", "-layout", str(path.resolve()), "-"], timeout=120).split("\f")
    if pages and pages[-1] == "":
        pages.pop()
    if len(pages) != count:
        raise ValueError(f"Poppler returned {len(pages)} of {count} pages")
    return pages
