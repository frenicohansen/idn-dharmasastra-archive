"""Indra: checks on the page records the reader returns."""

from __future__ import annotations

import json
from pathlib import Path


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
