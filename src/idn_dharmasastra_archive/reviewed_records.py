"""Validate explicitly reviewed source fragments against a transcript's source ledger."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

SHA256 = re.compile(r"[a-f0-9]{64}")


def _require_object(
    value: object, required: set[str], context: str, optional: set[str] | frozenset[str] = frozenset()
) -> dict:
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - (required | optional):
        raise ValueError(f"{context}: unexpected or missing fields")
    return value


def _text(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: expected nonempty text")
    return value


def _source_registry(document: dict) -> dict[str, dict]:
    files = document.get("files")
    if not isinstance(files, list):
        raise ValueError("transcript: expected a file ledger")
    registry = {}
    for file in files:
        if not isinstance(file, dict):
            raise ValueError("transcript: invalid file entry")
        file_id = _text(file.get("id"), "transcript file ID")
        if file_id in registry:
            raise ValueError(f"transcript: duplicate file ID {file_id}")
        registry[file_id] = file
    return registry


def _review_source(raw: object, sources: dict[str, dict], context: str) -> dict:
    entry = _require_object(raw, {"file_id", "sha256", "page"}, context)
    file_id = _text(entry["file_id"], f"{context} file ID")
    file = sources.get(file_id)
    if file is None:
        raise ValueError(f"{context}: unknown source file {file_id}")
    checksum = entry["sha256"]
    if not isinstance(checksum, str) or not SHA256.fullmatch(checksum) or checksum != file.get("sha256"):
        raise ValueError(f"{context}: SHA-256 mismatch for {file_id}")
    page = entry["page"]
    count = file.get("page_count")
    ledger = file.get("pages")
    if (
        type(page) is not int
        or type(count) is not int
        or not 1 <= page <= count
        or not isinstance(ledger, list)
        or sum(
            isinstance(physical_page, dict)
            and type(physical_page.get("page")) is int
            and physical_page["page"] == page
            for physical_page in ledger
        ) != 1
    ):
        raise ValueError(f"{context}: page {page!r} is absent or ambiguous in the ledger for {file_id}")
    url = _text(file.get("archive_url"), f"{context} Archive URL")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "archive.org" or not parsed.path.startswith("/download/"):
        raise ValueError(f"{context}: invalid Archive download URL for {file_id}")
    return {"file_id": file_id, "sha256": checksum, "page": page, "url": parsed._replace(fragment=f"page={page}").geturl()}


def reviewed_records(document: dict, review: dict) -> list[dict]:
    """Return a review's fragments with page links resolved from the source ledger.

    A physical page can support a manual review even if OCR failed on that page.
    This checks provenance and shape. A reviewer supplies the actual transcription.
    """
    header = _require_object(review, {"schema_version", "bpk_id", "items"}, "review")
    if (
        not isinstance(document, dict)
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or type(header["schema_version"]) is not int
        or header["schema_version"] != 1
    ):
        raise ValueError("review and transcript must use schema version 1")
    bpk_id = header["bpk_id"]
    if type(bpk_id) is not int or bpk_id < 1 or type(document.get("bpk_id")) is not int or bpk_id != document["bpk_id"]:
        raise ValueError("review BPK ID does not match the transcript")
    if not isinstance(header["items"], list):
        raise ValueError("review items must be a list")

    registry = _source_registry(document)
    records = []
    ids = set()
    for index, raw in enumerate(header["items"], start=1):
        context = f"review item {index}"
        item = _require_object(raw, {"id", "kind", "text", "sources"}, context, {"fields"})
        item_id = _text(item["id"], f"{context} ID")
        if item_id in ids:
            raise ValueError(f"{context}: duplicate ID {item_id}")
        ids.add(item_id)

        kind = item["kind"]
        if kind not in ("text", "table_row"):
            raise ValueError(f"{context}: unsupported kind")
        text = _text(item["text"], f"{context} text")

        fields = item.get("fields", [])
        if not isinstance(fields, list):
            raise ValueError(f"{context}: fields must be a list")
        for raw_field in fields:
            field = _require_object(raw_field, {"label", "value"}, f"{context} field")
            _text(field["label"], f"{context} field label")
            _text(field["value"], f"{context} field value")

        raw_sources = item["sources"]
        if not isinstance(raw_sources, list) or not raw_sources:
            raise ValueError(f"{context}: expected at least one source")
        sources = [_review_source(source, registry, context) for source in raw_sources]
        if len({(source["file_id"], source["page"]) for source in sources}) != len(sources):
            raise ValueError(f"{context}: duplicate source page")

        records.append({
            "id": item_id,
            "bpk_id": bpk_id,
            "status": "source_checked",
            "kind": kind,
            "text": text,
            "fields": fields,
            "sources": sources,
        })
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, help="convert-laws JSON")
    parser.add_argument("review", type=Path, help="source-checked fragments JSON")
    args = parser.parse_args(argv)
    try:
        document = json.loads(args.transcript.read_text(encoding="utf-8"))
        review = json.loads(args.review.read_text(encoding="utf-8"))
        records = reviewed_records(document, review)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for record in records:
        print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
