"""The stored regulation record: its shape, its constants, and reading and writing it.

``regulations/<bpk_id>.json`` is schema 2. The types below describe what is already stored and have no
behaviour. Each field has one owning stage, which is the only code that writes it; every other stage only
reads it. A stored record is never rewritten into another shape, and a reading under ``candidates`` is never
replaced or edited.

This module imports nothing else from the package, so every stage may import it.
"""

import json
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import NotRequired, TypedDict

SCHEMA_VERSION = 2
PIPELINE_VERSION = 1
INDRA_VERSION = "1.3.1"
DPI = 300
VLM = "lightonocr_2_1b"
INDRA = "indra_tiny"
FADED = "indra_tiny_faded"
MIXED = "indra_mixed"   # Indra's reading with the mixed recognizer for laws before 1986, see judge/mixed.py
POPPLER = "poppler"
SCRIPT_READER = "script_reader"
FURNITURE = {"Page-Header", "Page-Footer"}   # the labels of what is printed on every page, not of its body
OFFICE_FORMATS = frozenset({"doc", "docx", "rtf", "xls", "xlsx"})
OFFICE_INPUT_LIMIT = 32 * 1024 * 1024


class Line(TypedDict):
    text: str
    box: list[float]
    conf: float


class Block(TypedDict):
    label: str
    text: str
    id: NotRequired[str]            # structure: ``<file id>:p<page>:b<n>``
    bbox: NotRequired[list[float]]  # Indra and Office blocks; a VLM block has none
    table: NotRequired[dict]        # parsed rows, with the position of each cell
    table_warning: NotRequired[str]
    nested_table: NotRequired[bool]    # Office: printed inside a cell of the table before it
    nested: NotRequired[list[dict]]    # structure: those tables, held by the table they are printed in
    role: NotRequired[str]          # Office print header or footer


class Reading(TypedDict, total=False):
    """What one engine read. Each engine fills the parts it has.

    Poppler: ``text``. Indra and the guided reading: ``markdown``, ``lines``, ``blocks``, and the guided reading
    adds ``edits`` and ``model_sha256``. LightOnOCR: ``text``, ``token_cap_reached``, ``loop_stopped``.
    Office: ``text``, ``blocks`` and optional ``print_furniture``. Ruled tables: ``status``, ``dpi``, ``tables``.
    Automatic table cells: ``dpi``, ``models``, ``tables``.
    """

    text: str
    markdown: str
    lines: list[Line]
    blocks: list[Block]
    print_furniture: list[Block]
    token_cap_reached: bool
    loop_stopped: bool
    edits: list
    model_sha256: str
    status: str
    dpi: int
    tables: list
    script: str
    reader: str | None
    conf: float


class Quality(TypedDict):
    """The router's verdict on a page; its ``route`` also says what to read next."""

    route: str
    reasons: list[str]
    router: NotRequired[str]
    score: NotRequired[float]
    threshold: NotRequired[float]
    metrics: NotRequired[dict]
    fallback_from: NotRequired[str]
    fallback_reason: NotRequired[str]


class VlmGuard(TypedDict):
    status: str
    flags: list[str]
    diffs: list[dict]
    metrics: dict


class Page(TypedDict):
    """A page. The owner of each field is the stage named beside it."""

    page: int                                     # sources
    candidates: dict[str, Reading]                # read; append-only
    tier: int                                     # judge: the stored verdict is tier, status, selected_engine,
    status: str                                   #   quality and vlm_guard
    selected_engine: str | None
    quality: Quality | None
    markdown: str                                 # structure: the view of the selected reading, derived
    lines: list[Line]
    blocks: list[Block]
    source_url: NotRequired[str]                  # sources
    source_page: NotRequired[int]
    raster_axis_coverage: NotRequired[float]      # read
    pdf_facts_v1: NotRequired[dict]               # read: measurements kept beside the readings
    orientation: NotRequired[dict]
    second_reading: NotRequired[dict]
    ruled_tables: NotRequired[dict]
    table_cells: NotRequired[dict]                # read: the pages the automatic table reader looked at, by rule
    vlm_guard: NotRequired[VlmGuard]              # judge


class File(TypedDict):
    id: str                                       # sources: the mapping
    bpk_id: int
    bpk_detail_url: str | None
    bpk_url: str | None
    bpk_filename: str | None
    archive_url: str
    sha256: str
    format: str
    part: int
    inner: int | None
    inner_path: str | None
    status: str                                   # convert: processed, missing, failed or unsupported
    page_count: int | None                        # read
    pages: list[Page]
    error: NotRequired[str]                       # convert
    errors: NotRequired[list[str]]
    pdf_facts_v1: NotRequired[dict]               # read


class TierSummary(TypedDict):
    pages: int
    tier1: int
    tier2: int
    tier3_merged: int
    tier3_queued: int
    failed: int
    engines: dict[str, int]
    statuses: dict[str, int]
    vlm_guard: dict[str, int]


class Record(TypedDict):
    schema_version: int                           # convert: the header is the reuse key
    pipeline_version: int
    bpk_id: int
    engine: NotRequired[dict]                     # a record of an older pilot has none
    files: list[File]
    status: str                                   # judge
    tier_summary: TierSummary


def conversion_header(bpk_id: int, version: str) -> dict:
    return {"schema_version": SCHEMA_VERSION, "pipeline_version": PIPELINE_VERSION, "bpk_id": bpk_id,
            "engine": {"indra": version, "variant": "tiny", "dpi": DPI}}


def matching_record(path: Path, header: dict) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if any(record[key] != value for key, value in header.items()) or not isinstance(record["files"], list):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return record


def reusable_file(file: dict | None, entry: dict) -> bool:
    if (not isinstance(file, dict) or file.get("errors")
            or any(key not in file or file[key] != value for key, value in entry.items())):
        return False
    return file.get("status") == "processed" or (
        file.get("status") == "unsupported" and file.get("format") not in OFFICE_FORMATS)


def reusable(path: Path, header: dict, entries: list[dict]) -> dict | None:
    """A complete earlier record with identical inputs, including any merged VLM pages."""
    record = matching_record(path, header)
    if record and len(record["files"]) == len(entries) and all(
        reusable_file(file, entry) for file, entry in zip(record["files"], entries)
    ):
        return record
    return None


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


def base_jenis(jenis: str) -> str:
    """``perda-kab-majalengka`` -> ``perda``. Regional slugs all start with kab-, kota- or prov-."""
    return re.sub(r"-(?:kab|kota|prov)-.+", "", jenis)


def jenis_of(file_id: str) -> str:
    return re.match(r"^(.+?)_([^_]+)_(\d{4})", file_id)[1]


def reading_text(page: Page, engine: str) -> str:
    """The text one engine read on a page: its plain text, else the lines of its reading, else its Markdown.
    Empty when the engine did not read the page."""
    reading = page["candidates"].get(engine)
    if not reading:
        return ""
    if reading.get("text"):
        return reading["text"]
    if reading.get("lines"):
        return "\n".join(line["text"] for line in reading["lines"])
    return reading.get("markdown", "")
