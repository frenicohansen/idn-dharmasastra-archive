"""Recover candidate tables and continuation links from Indra page output."""

from __future__ import annotations

import re
from collections import Counter
from html.parser import HTMLParser

from ..read.office_odf import COMBINED_RATE
from ..record import FURNITURE

TABLE_HTML = re.compile(r"^<table(?:\s[^>]*)?>.*?</table>", re.MULTILINE | re.DOTALL)
TOKEN = re.compile(r"[^\W_]+")
AMOUNT = re.compile(r"(?:rp\.?\s*)?\d+(?:[.,]\d+)*", re.IGNORECASE)
UNIT_LENGTH = 12


class TableParser(HTMLParser):
    """Keep row order and cell spans from a single rendered table."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict]] = []
        self.cell: dict | None = None
        self.text: list[str] = []
        self.row: list[dict] | None = None
        self.started = False
        self.closed = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            if self.started:
                raise ValueError("nested table")
            self.started = True
        elif tag == "tr":
            if self.row is not None:
                raise ValueError("unclosed row")
            self.row = []
        elif tag in {"td", "th"}:
            if self.row is None or self.cell is not None:
                raise ValueError("cell outside a row or inside another cell")
            spans = dict(attrs)
            self.cell = {"header": tag == "th"}
            for name in ("rowspan", "colspan"):
                span = int(spans.get(name) or "1")
                if not 1 <= span <= 1000:
                    raise ValueError("invalid cell span")
                self.cell[name] = span
            self.text = []
        elif tag == "br" and self.cell is not None:
            self.text.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"}:
            if self.cell is None or self.row is None or self.cell["header"] != (tag == "th"):
                raise ValueError("mismatched cell closing tag")
            self.cell["text"] = " ".join("".join(self.text).split())
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr":
            if self.row is None or self.cell is not None:
                raise ValueError("mismatched row closing tag")
            self.rows.append(self.row)
            self.row = None
        elif tag == "table":
            if self.row is not None:
                raise ValueError("table ends inside a row")
            self.closed = True

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.text.append(data)


def parse_table(fragment: str, *, check_amount_units: bool = True) -> dict:
    parser = TableParser()
    parser.feed(fragment)
    parser.close()
    if not parser.closed or not any(parser.rows):
        raise ValueError("table has no complete rows")

    occupied_until: dict[int, int] = {}
    column_count = 0
    for row_index, row in enumerate(parser.rows):
        column = 0
        for cell in row:
            while occupied_until.get(column, 0) > row_index:
                column += 1
            end = column + cell["colspan"]
            if any(occupied_until.get(index, 0) > row_index for index in range(column, end)):
                raise ValueError("cell overlaps a rowspan")
            cell["column"] = column
            for index in range(column, end):
                occupied_until[index] = row_index + cell["rowspan"]
            column = end
            column_count = max(column_count, end)
            rate = COMBINED_RATE.fullmatch(cell["text"]) if check_amount_units else None
            if rate:
                cell["review"] = {
                    "reason": "amount_and_rate_unit_in_one_cell", "status": "needs_review",
                    "amount": rate[1], "unit": rate[2],
                }

    return {"status": "needs_review", "column_count": column_count, "rows": parser.rows}


def markdown_rows(markdown: str) -> list[list[list[dict]]]:
    """The rows of every table in a Markdown reading that parses, in page order."""
    current = []
    for match in TABLE_HTML.finditer(markdown):
        try:
            current.append(parse_table(match[0], check_amount_units=False)["rows"])
        except ValueError:
            continue
    return current


def tokens(text: str) -> Counter:
    return Counter(TOKEN.findall(text.casefold()))


def pair_tables(page: dict) -> None:
    blocks = [block for block in page["blocks"] if block["label"] == "Table"]
    if not blocks:
        return
    if page.get("source_page", page["page"]) is None and all("table" in block for block in blocks):
        return
    fragments = TABLE_HTML.findall(page["markdown"])
    if len(blocks) != len(fragments):
        for block in blocks:
            block["table_warning"] = "rendered_table_count_mismatch"
        return

    block_tokens = [tokens(block["text"]) for block in blocks]
    pairs = []
    for fragment in fragments:
        try:
            table = parse_table(fragment)
        except ValueError:
            continue
        signature = tokens(" ".join(cell["text"] for row in table["rows"] for cell in row))
        matches = [index for index, candidate in enumerate(block_tokens) if signature == candidate]
        if signature and len(matches) == 1:
            pairs.append((matches[0], table))

    match_counts = Counter(index for index, _ in pairs)
    for index, table in pairs:
        if match_counts[index] == 1:
            blocks[index]["table"] = table
    for block in blocks:
        if "table" not in block:
            block["table_warning"] = "rendered_table_alignment_unconfirmed"


def unit_like(text: str) -> bool:
    """A short text with a letter or a unit sign in it that is not a number, a percentage or a dash."""
    return (0 < len(text) <= UNIT_LENGTH and any(char.isalpha() or char in "%²³" for char in text)
            and not re.fullmatch(r"[\s.,%()/+-]*\d[\d\s.,%()/+-]*", text))


def has_amount_unit_columns(table: dict) -> bool:
    """Find an amount column beside a column of repeated short texts at the right edge, even if labels shift.

    A unit column is told by its statistics, not by which units it holds: of the rows that end in an
    amount and one more cell, at least two and at least half carry the same short non-numeric text.
    """
    amounts, units = 0, Counter()
    for row in table["rows"]:
        if len(row) < 2:
            continue
        amount, unit = row[-2:]
        if (
            unit["column"] == table["column_count"] - 1
            and amount["column"] == unit["column"] - 1
            and AMOUNT.fullmatch(amount["text"])
        ):
            amounts += 1
            if unit_like(unit["text"]):
                units[unit["text"].casefold()] += 1
    common = units.most_common(1)
    return bool(common) and common[0][1] >= 2 and common[0][1] * 2 >= amounts


def compatible_columns(first: dict, second: dict) -> bool:
    if "bbox" not in first or "bbox" not in second:  # text-only VLM tables have no geometry
        return False
    a_left, _, a_right, _ = first["bbox"]
    b_left, _, b_right, _ = second["bbox"]
    width = min(a_right - a_left, b_right - b_left)
    overlap = min(a_right, b_right) - max(a_left, b_left)
    return width > 0 and overlap >= width * 0.8 and abs(a_right - b_right) <= width * 0.08


def has_numbered_column_guide(first: dict, second: dict) -> bool:
    columns = first["table"]["column_count"]
    row = second["table"]["rows"][0]
    numbers = " ".join(cell["text"] for cell in row).split()
    width = first["bbox"][2] - first["bbox"][0]
    return (
        columns >= 4
        and numbers == [str(number) for number in range(1, columns + 1)]
        and abs(first["bbox"][0] - second["bbox"][0]) <= width * 0.08
    )


def attach_tables(pages: list[dict]) -> list[dict]:
    """Attach structured candidates and suggest reviewable links between adjacent pages."""
    for page in pages:
        if page["status"] != "failed":
            pair_tables(page)

    links = []
    for previous, current in zip(pages, pages[1:]):
        if current["page"] != previous["page"] + 1 or "failed" in {previous["status"], current["status"]}:
            continue
        earlier = [block for block in previous["blocks"] if block["label"] not in FURNITURE]
        later = [block for block in current["blocks"] if block["label"] not in FURNITURE]
        if not earlier or not later:
            continue
        first, second = earlier[-1], later[0]
        if (
            "table" in first
            and "table" in second
            and not first.get("structure_warning")
            and not second.get("structure_warning")
            and compatible_columns(first, second)
        ):
            if has_amount_unit_columns(first["table"]) and has_amount_unit_columns(second["table"]):
                reason = "adjacent_boundary_tables_with_aligned_amount_and_unit_columns"
            elif has_numbered_column_guide(first, second):
                reason = "adjacent_boundary_tables_with_numbered_column_guide"
            else:
                continue
            links.append({
                "from": first["id"],
                "to": second["id"],
                "status": "needs_review",
                "reason": reason,
            })
    return links
