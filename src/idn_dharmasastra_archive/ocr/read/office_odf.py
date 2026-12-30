"""Read the document flow and structured tables in LibreOffice's flat ODF output."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from math import isfinite

NS = {name: f"urn:oasis:names:tc:opendocument:xmlns:{name}:1.0"
      for name in ("office", "style", "text", "table", "draw")}
NS.update(draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
          loext="urn:org:documentfoundation:names:experimental:office:xmlns:loext:1.0",
          svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0",
          xml="http://www.w3.org/XML/1998/namespace")
# An amount grouped in thousands, then a slash and letters: the shape of a rate, whichever unit follows,
# and whichever short run of letters (or none) stands before the amount.
COMBINED_RATE = re.compile(r"((?:[^\W\d_]{1,4}\.?\s*)?\d{1,3}(?:\.\d{3})+(?:,\d+)?)\s+(/[^\W\d_]{1,12}[²³]?)")


def q(name: str) -> str:
    prefix, local = name.split(":")
    return f"{{{NS[prefix]}}}{local}"


PARAGRAPHS = {q("text:p"), q("text:h")}
CELL = q("table:table-cell")
COVERED = q("table:covered-table-cell")
ROW = q("table:table-row")
TABLE = q("table:table")
TEXT_LIST = q("text:list")
FRAMES = {q("draw:frame"), q("draw:custom-shape"), q("draw:g")}
VISUAL = {q(f"draw:{name}") for name in ("image", "object", "object-ole", "plugin", "applet", "custom-shape")}
DRAWINGS = {q(f"draw:{name}") for name in ("custom-shape", "rect", "ellipse", "circle", "path", "polygon",
                                         "polyline", "caption", "measure")}
LENGTH_UNITS = {"mm": 1, "cm": 10, "in": 25.4, "pt": 25.4 / 72, "pc": 25.4 / 6, "px": 25.4 / 96}
NOTE_BODY = q("text:note-body")
SHAPES = q("table:shapes")
ROW_CONTAINERS = {q(f"table:{name}") for name in ("table-header-rows", "table-rows", "table-row-group")}
MAX_GRID = 500_000
MAX_TEXT = 16 * 1024 * 1024


class SafeTree(ET.TreeBuilder):
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.nodes = 0

    def start(self, tag, attrs):
        self.depth += 1
        self.nodes += 1
        if self.depth > 128:
            raise ValueError("Office XML nesting exceeds 128 elements")
        if self.nodes > 1_000_000:
            raise ValueError("Office XML exceeds 1,000,000 elements")
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)

    def doctype(self, name, pubid, system):
        raise ValueError("Office XML contains a DTD")


def length_mm(value: str) -> float | None:
    unit = LENGTH_UNITS.get(value[-2:])
    if unit is None:
        return None
    try:
        size = float(value[:-2]) * unit
    except ValueError:
        return None
    return round(size, 3) if isfinite(size) and size > 0 else None


def visual_size(node: ET.Element, kind: str) -> dict:
    return {"kind": kind, "width_mm": length_mm(node.get(q("svg:width"), "")),
            "height_mm": length_mm(node.get(q("svg:height"), ""))}


def visual_elements(node: ET.Element):
    """One observation per object placement, with its alternative renderings grouped together."""
    if node.tag == TABLE and node.get(q("table:print")) == "false" and node.find("table:table-source", NS) is not None:
        return
    if node.tag == q("draw:frame"):
        representations = [child for child in node if child.tag in VISUAL]
    else:
        representations = [node] if node.tag in VISUAL or node.tag in DRAWINGS else []
    if representations:
        if any(part.tag not in DRAWINGS and part.tag != q("draw:image") for part in representations):
            kind = "object"
        elif any(part.tag in DRAWINGS for part in representations):
            kind = "drawing"
        else:
            kind = "image"
        yield visual_size(node, kind), representations
    for child in node:
        if child not in representations:
            yield from visual_elements(child)


def parse_odf(raw: bytes) -> ET.Element:
    try:
        return ET.fromstring(raw, parser=ET.XMLParser(target=SafeTree()))
    except ET.ParseError as exc:
        raise ValueError(f"invalid LibreOffice XML: {exc}") from exc


def bounded(node: ET.Element, attr: str, limit: int, default: int = 1, *, minimum: int = 1) -> int:
    value = int(node.get(q(attr), default))
    if not minimum <= value <= limit:
        raise ValueError(f"Office XML has an out-of-range {attr}")
    return value


def inline(node: ET.Element, hidden: set[str]):
    """Keep authored whitespace and inline runs, skipping embedded objects and deleted text."""
    if node.text:
        yield node.text
    for child in node:
        tag = child.tag
        if child.get(q("text:style-name")) in hidden:
            pass
        elif tag == q("text:s"):
            yield " " * bounded(child, "text:c", 16_384)
        elif tag == q("text:tab"):
            yield "\t"
        elif tag == q("text:line-break"):
            yield "\n"
        elif tag == q("text:note"):
            citation = child.find("text:note-citation", NS)
            if citation is not None:
                yield from inline(citation, hidden)
        elif tag not in FRAMES and tag not in VISUAL and tag not in {
            q("office:annotation"), q("text:hidden-text"), q("text:hidden-paragraph"),
            q("text:tracked-changes"), q("office:binary-data"), q("text:page-number"), q("text:page-count"),
        }:
            yield from inline(child, hidden)
        if child.tail:
            yield child.tail


def format_number(value: int, kind: str, sync: bool) -> str:
    if re.fullmatch(r"0*1", kind):
        return str(value).zfill(len(kind))
    if kind in {"A", "a"} and value > 0:
        if sync:
            letters = chr(ord("A") + (value - 1) % 26) * ((value - 1) // 26 + 1)
        else:
            letters = ""
            while value:
                value, remainder = divmod(value - 1, 26)
                letters = chr(ord("A") + remainder) + letters
        return letters.lower() if kind == "a" else letters
    if kind in {"I", "i"} and 1 <= value <= 3999:
        parts = []
        for amount, symbol in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
                               (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
                               (5, "V"), (4, "IV"), (1, "I")):
            count, value = divmod(value, amount)
            parts.append(symbol * count)
        letters = "".join(parts)
        return letters.lower() if kind == "i" else letters
    raise ValueError("unsupported Office list number format")


class Reading:
    def __init__(self, root: ET.Element):
        self.reasons = set()
        self.bullet_visuals = []
        self.hidden = {
            style.attrib[q("style:name")] for style in root.iter(q("style:style"))
            if q("style:name") in style.attrib and any(
                prop.get(q("text:display")) == "none" for prop in style.findall("style:text-properties", NS))
        }
        self.styles = {
            style.get(q("style:name")): {int(level.attrib[q("text:level")]): level for level in style}
            for style in root.iter(TEXT_LIST + "-style")
        }
        outline = root.find(".//text:outline-style", NS)
        self.outline = {int(level.attrib[q("text:level")]): level for level in outline} if outline is not None else {}
        self.outline_counts: dict[int, int] = {}
        self.continued: dict[str, dict[int, int]] = {}
        self.recent: dict[str, dict[int, int]] = {}
        self.grid_remaining = MAX_GRID
        self.text_remaining = MAX_TEXT

    def use_text(self, length: int) -> None:
        self.text_remaining -= length
        if self.text_remaining < 0:
            raise ValueError("Office text exceeds 16 Mi characters")

    def marker(self, levels, counts, depth) -> str:
        spec = levels.get(depth)
        if spec is None:
            self.reasons.add("office_numbering_unresolved")
            return ""
        if spec.tag == q("text:list-level-style-bullet"):
            return spec.get(q("text:bullet-char"), "•")
        if spec.tag == q("text:list-level-style-image"):
            properties = spec.find("style:list-level-properties", NS)
            self.bullet_visuals.append(visual_size(properties if properties is not None else spec, "image"))
            return ""
        if not spec.get(q("style:num-format")):
            return ""

        def formatted(level):
            style = levels[level]
            value = counts[level] if level in counts else bounded(style, "text:start-value", 100_000, minimum=0)
            return format_number(value, style.get(q("style:num-format"), ""),
                                 style.get(q("style:num-letter-sync")) == "true")

        try:
            if (template := spec.get(q("loext:num-list-format"))) is not None:
                return re.sub(r"%([1-9]\d*)%", lambda match: formatted(int(match[1])), template)
            display = bounded(spec, "text:display-levels", 128)
            value = ".".join(formatted(level) for level in range(max(1, depth - display + 1), depth + 1))
            return spec.get(q("style:num-prefix"), "") + value + spec.get(q("style:num-suffix"), "")
        except (KeyError, ValueError):
            self.reasons.add("office_numbering_unresolved")
            return ""

    def anchored_text(self, node: ET.Element):
        for child in node:
            if child.get(q("text:style-name")) in self.hidden:
                continue
            if child.tag in FRAMES or child.tag == NOTE_BODY:
                yield from self.flow(child)
            else:
                yield from self.anchored_text(child)

    def paragraph(self, node: ET.Element, marker: str = ""):
        if node.get(q("text:style-name")) in self.hidden:
            return
        parts = []
        for part in inline(node, self.hidden):
            self.use_text(len(part))
            parts.append(part)
        self.use_text(len(marker))
        text = "".join(parts).strip()
        if text or marker:
            yield {"label": "Text", "text": " ".join(part for part in (marker, text) if part)}
        yield from self.anchored_text(node)

    def numbered_list(self, node: ET.Element, inherited=None, counts=None, depth=1):
        name = node.get(q("text:style-name"), inherited)
        levels = self.styles.get(name, {})
        reference = node.get(q("text:continue-list"))
        if reference:
            if reference not in self.continued:
                self.reasons.add("office_numbering_unresolved")
            counts = self.continued.get(reference, {}).copy()
        elif depth == 1:
            continued = node.get(q("text:continue-numbering")) == "true"
            counts = self.recent.get(name, {}).copy() if continued else {}
        for item in node:
            if item.tag == q("text:list-header"):
                yield from self.flow(item)
            elif item.tag == q("text:list-item"):
                first = next((child for child in item if child.tag in PARAGRAPHS), None)
                label = ""
                # When Writer skips a level, a nested wrapper initializes that level.
                # A continuation wrapper keeps an existing number for its parent item.
                nested_wrapper = depth > 1 and depth not in counts and item.find("text:list", NS) is not None
                if first is not None or nested_wrapper:
                    spec = levels.get(depth)
                    start = bounded(spec, "text:start-value", 100_000, minimum=0) if spec is not None else 1
                    counts[depth] = bounded(
                        item, "text:start-value", 100_000, counts.get(depth, start - 1) + 1, minimum=0)
                    if first is not None:
                        for lower_level in tuple(counts):
                            if lower_level > depth:
                                del counts[lower_level]
                        label = self.marker(levels, counts, depth)
                for child in item:
                    if child.tag == TEXT_LIST:
                        yield from self.numbered_list(child, name, counts, depth + 1)
                    elif child.tag in PARAGRAPHS:
                        yield from self.paragraph(child, label if child is first else "")
                    else:
                        yield from self.element(child)
        if identifier := node.get(q("xml:id")):
            self.continued[identifier] = counts.copy()
        if depth == 1:
            self.recent[name] = counts

    def element(self, node: ET.Element):
        if node.tag in PARAGRAPHS:
            label = ""
            if node.tag == q("text:h") and node.get(q("text:is-list-header")) != "true":
                depth = bounded(node, "text:outline-level", 128)
                if depth in self.outline:
                    spec = self.outline[depth]
                    start = bounded(spec, "text:start-value", 100_000, minimum=0)
                    self.outline_counts[depth] = bounded(
                        node, "text:start-value", 100_000, self.outline_counts.get(depth, start - 1) + 1, minimum=0)
                    for lower_level in tuple(self.outline_counts):
                        if lower_level > depth:
                            del self.outline_counts[lower_level]
                    label = self.marker(self.outline, self.outline_counts, depth)
            yield from self.paragraph(node, label)
        elif node.tag == TEXT_LIST:
            yield from self.numbered_list(node)
        elif node.tag == TABLE:
            block, nested = self.table(node, spreadsheet=False)
            if block:
                yield block
            yield from nested
        elif node.tag in FRAMES or node.tag in {
            q("text:section"), q("text:index-body"), q("text:table-of-content"),
            q("text:numbered-paragraph"), q("draw:text-box"), SHAPES,
        }:
            if node.tag == q("text:numbered-paragraph"):
                self.reasons.add("office_numbering_unresolved")
            yield from self.flow(node)

    def flow(self, node: ET.Element):
        for child in node:
            yield from self.element(child)

    def row_elements(self, table: ET.Element, header=False):
        for child in table:
            if child.tag == ROW:
                yield child, header
            elif child.tag in ROW_CONTAINERS:
                yield from self.row_elements(child, header or child.tag == q("table:table-header-rows"))

    def cells(self, row, header, spreadsheet, nested):
        column = 0
        for node in row:
            if node.tag not in {CELL, COVERED}:
                continue
            repeat = bounded(node, "table:number-columns-repeated", 16_384)
            if node.tag == CELL:
                parts = list(self.flow(node))
                text = "\n".join(block["text"] for block in parts if not block.get("nested_table"))
                for block in parts:
                    if "table" in block:
                        nested.append({**block, "nested_table": True})
                colspan = bounded(node, "table:number-columns-spanned", 16_384)
                rowspan = bounded(node, "table:number-rows-spanned", 1_048_576)
                if spreadsheet and not text and node.get(q("office:value-type")) not in (None, "string", "void"):
                    text = next((node.get(q(f"office:{attr}")) for attr in (
                        "value", "date-value", "time-value", "boolean-value") if node.get(q(f"office:{attr}"))), "")
                    self.reasons.add("office_display_value_unavailable")
                if text or colspan > 1 or rowspan > 1:
                    if column + repeat + colspan - 1 > MAX_GRID or repeat > self.grid_remaining:
                        raise ValueError("Office table exceeds extraction limits")
                    self.use_text(len(text) * (repeat - 1))
                    cell = {"text": text, "header": header, "colspan": colspan, "rowspan": rowspan}
                    if any("table" in block for block in parts):
                        cell["text_without_nested_tables"] = "\n".join(block["text"] for block in parts if "table" not in block)
                    if rate := COMBINED_RATE.fullmatch(text):
                        cell["review"] = {"reason": "amount_and_rate_unit_in_one_cell", "status": "needs_review",
                                          "amount": rate[1], "unit": rate[2]}
                    yield from ({**cell, "column": index} for index in range(column, column + repeat))
            # ODF represents each column taken by a merge as a separate covered cell.
            column += repeat

    def table(self, node: ET.Element, spreadsheet: bool) -> tuple[dict | None, list[dict]]:
        rows, nested, pending, column_count = [], [], 0, 0
        for source_row, header in self.row_elements(node):
            repeat = bounded(source_row, "table:number-rows-repeated", 1_048_576)
            cells = list(self.cells(source_row, header, spreadsheet, nested))
            if not cells:
                pending += repeat
                continue
            column_count = max(column_count, max(cell["column"] + cell["colspan"] for cell in cells))
            if (len(rows) + pending + repeat) * column_count > self.grid_remaining:
                raise ValueError("Office table exceeds 500,000 grid cells per document")
            self.use_text(sum(len(cell["text"]) for cell in cells) * (repeat - 1))
            rows.extend([] for _ in range(pending))
            rows.extend(cells for _ in range(repeat))
            pending = 0
        if not rows:
            return None, nested
        span_end = max((index + cell["rowspan"] for index, row in enumerate(rows) for cell in row), default=len(rows))
        if span_end * column_count > self.grid_remaining:
            raise ValueError("Office table exceeds 500,000 grid cells per document")
        rows.extend([] for _ in range(span_end - len(rows)))
        self.grid_remaining -= len(rows) * column_count
        text = "\n".join(" | ".join(cell["text"] for cell in row) for row in rows if row)
        return {"label": "Table", "text": text, "table": {
            "status": "needs_review", "column_count": column_count, "rows": rows,
        }}, nested


def read_flat_odf(raw: bytes, spreadsheet: bool) -> tuple[list[dict], set[str], list[dict], list[dict]]:
    root = parse_odf(raw)
    kind = "spreadsheet" if spreadsheet else "text"
    body = root.find(f"office:body/office:{kind}", NS)
    if body is None:
        raise ValueError(f"LibreOffice did not produce an ODF {kind} body")
    reading = Reading(root)
    blocks, furniture = [], []
    if spreadsheet:
        for sheet in body.findall("table:table", NS):
            # Calc exports cached external sheets as nonprinting tables alongside the workbook's own sheets.
            if sheet.get(q("table:print")) == "false" and sheet.find("table:table-source", NS) is not None:
                reading.reasons.add("office_external_content_omitted")
                continue
            block, nested = reading.table(sheet, spreadsheet=True)
            shapes = [part for node in sheet.findall("table:shapes", NS) for part in reading.flow(node)]
            if block or shapes:
                blocks.append({"label": "Text", "text": sheet.get(q("table:name"), "")})
                if block:
                    blocks.append(block)
                blocks.extend(nested)
                blocks.extend(shapes)
    else:
        blocks.extend(reading.flow(body))
        print_areas = {q(f"style:{role}{suffix}"): role for role in ("header", "footer")
                       for suffix in ("", "-left", "-first")}
        for master in root.findall("office:master-styles/style:master-page", NS):
            for area in master:
                if role := print_areas.get(area.tag):
                    for block in reading.flow(area):
                        marked = {**block, "role": role}
                        if marked not in furniture:
                            furniture.append(marked)
    return blocks, reading.reasons, furniture, [fact for fact, _ in visual_elements(root)] + reading.bullet_visuals
