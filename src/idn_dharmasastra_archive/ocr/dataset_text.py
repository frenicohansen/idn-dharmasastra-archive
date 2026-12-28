"""Turn one finished record into the published regulation and its page evidence.

``build(record, facts)`` returns one regulation (whole text, structure, tables, page list) and one
evidence row per page (every raw reading, what was taken out of the text and why, every line-end
hyphen decision). Every non-space character of the chosen reading is in the text or in ``removed``;
``build`` raises ``LostCharacters`` when one is in neither.

No word is interpreted. The only fixed words are the six headings in ``HEAD``. Everything else is
geometry (where a line starts and ends), repetition between pages, the reader's layout labels, and
the packaged character model for a hyphen the document itself cannot settle. What cannot be put
right makes the page ``doubtful``, with the reason in ``doubts``.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import groupby
from statistics import median

from . import language
from .heading_model import HeadingModel
from .native_ml import load_packaged_native, total_bits
from .page_facts import image_body, image_body_remaining, unverified_image_body
from .second_reader import disagreements
from .state import base_jenis, jenis_of
from .tiered import annotate

NUMBER = r"(\d+\s?[a-z]?|[ivxlcdm]+)"
REST = {"lampiran": rf"(?:\s+{NUMBER})?\s*[.:]?", "penjelasan": r"\s*[.:]?", "bab": rf"\s*{NUMBER}\s*\.?",
        "bagian": r"\s+(\w+(?:\s\w+)?)\s*\.?", "paragraf": rf"\s+{NUMBER}\s*\.?", "pasal": rf"\s+{NUMBER}\s*\.?"}
# also printed with a quotation mark before it in an amending law, and letter-spaced: "Pasal 11, B A B II
HEAD = {kind: re.compile(r"[\"'“”„]?" + r"\s?".join(kind) + rest, re.I) for kind, rest in REST.items()}
MISSED = 3   # headings in a row that may all be misread
LEVEL = {"lampiran": 1, "penjelasan": 1, "bab": 2, "bagian": 3, "paragraf": 4, "pasal": 5}
MARK = re.compile(r"(\(\s*(?:\d{1,3}[a-z]?|[a-z])\s*\)|[a-z]\.(?=\s)|\d{1,3}\.(?=\s)|[a-z]\)|\d{1,3}\))\s*(?=\S)")
# "7/Pd/?4", "Pasal é huruf d": a number the reader could not read
UNREADABLE = re.compile(r"\d\?\d|[/.-]\?\d|\d\?[/-]|[©®]|\b[Pp]asal (?![ivxlcdmIVXLCDM]\b)[^\W\d_](?=[\s,])")
AMOUNTS = re.compile(r"(?:(?<!\S)\d{1,3}(?:\.\d{3})+(?:,\d+)?(?:\s+|$)){2}")   # two amounts side by side: a table row
DOTTED = re.compile(r"(?:…|\s\.|\.\s?\.)\s*$")   # "Pasal 5 ...", the way a catchword ends
SMALL = re.compile(r"\W*\w{0,3}\W*")   # a list mark, a colon, a stray sign: not a column of its own
KIND = {".a": "huruf", ".1": "angka", ")a": "huruf-kurung", ")1": "angka-kurung"}
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
READER = {"poppler": "text_layer"}   # the published name; the other engines keep theirs
QUALITY = {"auto_accepted": "no_problem_found", "needs_review": "doubtful", "tier3_queued": "doubtful"}
UNSPACED = {"CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC"}   # Unicode names of scripts without word spaces
SAME_ROW = 0.5     # centres closer than this many line heights share a printed line


class LostCharacters(ValueError):
    """A character of the reading reached neither the text nor the list of removals."""


def letters(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalpha())


def squash(text: str) -> str:
    return " ".join(text.split())


def solid(text: str) -> str:
    return "".join(text.split())


@lru_cache(maxsize=100_000)   # the same few header lines are compared on every page
def alike(a: str, b: str) -> bool:
    match = SequenceMatcher(None, a, b, autojunk=False)
    return a == b or match.quick_ratio() >= 0.75 and match.ratio() >= 0.75


def script(char: str) -> str:
    return unicodedata.name(char, "").replace("-", " ").split(" ")[0] if char else ""


def scripts(counts: Counter) -> list[str]:
    """The writing systems of a page, most used first; one is listed when it holds a tenth of the letters."""
    found = Counter()
    for char, count in counts.items():
        if char.isalpha():
            found[script(char)] += count
    return [name for name, count in found.most_common() if count * 10 >= sum(found.values())]


def heading(text: str) -> tuple[str, str] | None:
    for kind, pattern in HEAD.items():
        if match := pattern.fullmatch(text.strip()):
            return kind, squash(match[1] or "") if match.groups() else ""
    return None


def misread_article(text: str, expected: int, next_article: int | None) -> tuple[str, str] | None:
    """One word and the number of the article that must come next ("Paeal 29" after article 28).

    The word is not judged. The number has to be the expected one and the next article heading that reads
    cleanly has to be the one after it (or a few later, when the following heading is misread too), so
    "Gambar 1." or "Ayat (3)" stay as they are. A line whose word is the fixed heading with stray marks
    ("Pasal 33…", "Pasal 9,") needs no second witness. The text stays as it was read."""
    match = re.fullmatch(r"([^\W\d_]+)[\s.:]{0,3}(\d{1,3})[^\w()\[\]]{0,3}", text)
    if match and int(match[2]) == expected and (
            letters(match[1]) == "pasal" or next_article is not None and expected < next_article <= expected + MISSED):
        return "pasal", match[2]
    return None


class Line:
    """One printed line, or one whole table (``table`` holds its block)."""

    __slots__ = ("block", "gap", "label", "page", "pre", "raw", "table", "text", "x0", "x1", "y0", "y1")

    def __init__(self, text, x0, y0, x1, y1, page, block=0, label="Text", table=None):
        self.raw, self.text = text, squash(text)
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.page, self.block, self.label, self.table = page, block, label, table
        self.gap, self.pre = 0, False

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def middle(self):
        return (self.y0 + self.y1) / 2


# --- printed lines of a page -----------------------------------------------------------------------------------

def printed_rows(pieces: list[Line]) -> list[list[Line]]:
    """Group the pieces a reader cut one printed line into, top to bottom, each row left to right.

    A piece joins the row of its nearest neighbour to the left, so a slightly turned scan still groups."""
    rows: list[list[Line]] = []
    for piece in sorted(pieces, key=lambda l: l.x0):
        best = None
        for row in rows:
            last = row[-1]
            unit = min(last.height, piece.height) or 1
            off = abs(last.middle - piece.middle)
            if off < SAME_ROW * unit and piece.x0 >= last.x1 - unit and (best is None or off < best[0]):
                best = off, row
        if best:
            best[1].append(piece)
        else:
            rows.append([piece])
    return sorted(rows, key=lambda row: sum(p.middle for p in row) / len(row))


def columns_seen(rows: list[list[Line]]) -> tuple[int, int, int]:
    """(rows with text left of it, right of it, both) for the blank vertical strip that best parts these rows.

    Prose has none: its gaps do not line up. A hanging indent has only marks and one label to its left."""
    pieces = [piece for row in rows for piece in row]
    unit = median([p.height for p in pieces]) or 1
    best = (0, 0, 0)
    for x in sorted({p.x1 for p in pieces}):
        crossing = sum(p.x0 < x + 0.3 * unit and p.x1 > x + 0.7 * unit for p in pieces)
        if crossing > 0.1 * len(pieces):
            continue
        left = [any(p.x1 <= x + 0.3 * unit and not SMALL.fullmatch(p.text) for p in row) for row in rows]
        right = [any(p.x0 >= x + 0.3 * unit for p in row) for row in rows]
        both = sum(a and b for a, b in zip(left, right))
        best = max(best, (sum(left), sum(right), both), key=lambda found: (found[2], min(found[:2])))
    return best


def has_columns(seen: tuple[int, int, int]) -> bool:
    left, right, both = seen   # a preamble has three labels to the left of its many lines
    return both >= 3 and both >= 0.5 * min(left, right) and left >= 0.25 * right


def is_justified(rows: list[list[Line]]) -> bool:
    """Do the lines that were cut run from margin to margin? Then the gaps are only wide word spaces."""
    unit = median([row[0].height for row in rows])
    start, end = min(row[0].x0 for row in rows), max(row[-1].x1 for row in rows)
    cut = [row for row in rows if len(row) > 1]
    flush = sum(row[0].x0 <= start + 2 * unit and row[-1].x1 >= end - 2 * unit for row in cut)
    return flush >= 0.6 * len(cut)


def grid_faults(table: dict, pieces: list[Line], rows: list[list[Line]]) -> int:
    """Printed lines that the reader's grid tears apart: cut over several cells, or put on another row
    than the text printed beside them."""
    unused = sorted(pieces, key=lambda l: (l.y0, l.x0))
    home: dict[int, tuple[int, int]] = {}
    for number, row in enumerate(table["rows"]):
        for cell in row:
            left = solid(cell["text"])
            for piece in list(unused):
                text = solid(piece.text)
                if text and text not in left and (mark := MARK.match(piece.text)):
                    text = solid(piece.text[mark.end():])   # "59. Jambi": number and name are two cells
                if text and text in left:
                    left = left.replace(text, "", 1)
                    home[id(piece)] = number, number + cell["rowspan"] - 1
                    unused.remove(piece)
    faults = sum(1 for piece in unused if len(solid(piece.text)) > 2)
    for row in rows:
        places = [home[id(piece)] for piece in row if id(piece) in home]
        if places and max(a for a, _ in places) > min(b for _, b in places):
            faults += 1
    return faults


def same_characters(table: dict, pieces: list[Line]) -> bool:
    cells = "".join(solid(cell["text"]) for row in table["rows"] for cell in row)
    return Counter(cells) == Counter("".join(solid(piece.text) for piece in pieces))


def block_pieces(page: dict) -> list[tuple[dict, list[Line]]]:
    """Each layout block with its printed pieces and their boxes."""
    boxes = defaultdict(list)
    for line in page["lines"]:
        boxes[squash(line["text"])].append(line["box"])
    out = []
    for number, block in enumerate(page["blocks"]):
        texts = [text for text in block["text"].split("\n") if text.strip()]
        area = block.get("bbox")
        pieces = []
        for k, text in enumerate(texts):
            found = boxes.get(squash(text), [])
            inside = [b for b in found if not area or area[1] - 9 <= (b[1] + b[3]) / 2 <= area[3] + 9]
            if inside:
                box = inside[0]
                found.remove(box)
            elif area:   # no box of its own: an even share of the block
                step = (area[3] - area[1]) / len(texts)
                box = [area[0], area[1] + k * step, area[2], area[1] + (k + 1) * step]
            else:        # a reader without positions: one line under the other
                box = [0, k, len(text), k + 1]
            pieces.append(Line(text, *box, page["page"], number, block["label"]))
        if pieces:
            out.append((block, pieces))
    return out


def rejoin_rows(blocks: list[tuple[dict, list[Line]]]) -> list[tuple[dict, list[Line]]]:
    """Bring the pieces of one printed line together when the reader put them in two text blocks.

    The piece that stands further from the rest of its own block moves to the other one."""
    text = [pieces for block, pieces in blocks if block["label"] != "Table" and block.get("bbox")]

    def alone(piece, pieces):
        return min((abs(o.middle - piece.middle) for o in pieces if o is not piece), default=float("inf"))

    def beside(a, b):
        return (abs(a.middle - b.middle) < SAME_ROW * min(a.height, b.height)
                and -a.height < max(a.x0 - b.x1, b.x0 - a.x1) < 2 * a.height)

    moved = False
    for here in text:
        for there in text:
            pairs = [(a, b) for a in here for b in there if beside(a, b)] if here is not there else []
            if len(pairs) != 1:   # more than one: two columns printed close together
                continue
            piece, other = pairs[0]
            if alone(piece, here) > alone(other, there):
                here.remove(piece)
                there.append(piece)
                piece.block, moved = other.block, True
    if not moved:
        return blocks
    out = []
    for block, pieces in blocks:
        if pieces and block["label"] != "Table" and block.get("bbox"):
            block = {**block, "bbox": [min(p.x0 for p in pieces), min(p.y0 for p in pieces),
                                       max(p.x1 for p in pieces), max(p.y1 for p in pieces)]}
        if pieces:
            out.append((block, pieces))
    return out


def printed_order(blocks: list[tuple[dict, list[Line]]], doubts: list[str]) -> list[tuple[dict, list[Line]]]:
    """The reader's block order, except that a block printed right above an earlier one goes before it, and
    a block printed between the lines of another one is put between them."""
    def above(a, b):
        """Is all of ``a`` printed over ``b``, in the same column?"""
        shared = min(a[2], b[2]) - max(a[0], b[0])
        return a[3] <= b[1] + 12 and shared > 0.3 * min(a[2] - a[0], b[2] - b[0])

    def between(a, b):
        """Is all of ``a`` printed between two lines of ``b``, in the same column?"""
        (one, inner), (two, outer) = a, b
        if "Table" in (one["label"], two["label"]):
            return False
        x0, y0, x1, y1 = one["bbox"]
        near = [p for p in outer if min(p.x1, x1) - max(p.x0, x0) > 0.3 * min(p.x1 - p.x0, x1 - x0)]
        return (any(p.y1 <= y0 + 12 for p in near) and any(p.y0 >= y1 - 12 for p in near)
                and not any(p.y0 < y1 - 12 and p.y1 > y0 + 12 for p in outer))

    if any(not block.get("bbox") for block, _ in blocks):
        return blocks
    hosts = {i: j for i, a in enumerate(blocks) for j, b in enumerate(blocks) if i != j and between(a, b)}
    nested = defaultdict(list)
    roots = []
    for at, (_, pieces) in enumerate(blocks):
        host = at
        visited = set()
        while host in hosts and host not in visited:
            visited.add(host)
            host = hosts[host]
        if host in visited:   # overlapping boxes can give contradictory nesting
            host = at
            if "reading_order" not in doubts:
                doubts.append("reading_order")
        if host == at:
            roots.append(at)
        else:
            nested[host].extend(pieces)
    out = []
    for at in roots:
        block, pieces = blocks[at]
        box = block["bbox"]
        late = next((i for i, (other, _) in enumerate(out) if above(box, other["bbox"])), len(out))
        out.insert(late, (block, pieces + nested[at]))
    boxes = [block["bbox"] for block, _ in out]
    if "reading_order" not in doubts and any(above(b, a) for i, a in enumerate(boxes) for b in boxes[i + 1:]):
        doubts.append("reading_order")
    return out


def merged(row: list[Line]) -> Line:
    if len(row) == 1:
        return row[0]
    first = row[0]
    return Line(" ".join(p.raw.strip() for p in row), min(p.x0 for p in row), min(p.y0 for p in row),
                max(p.x1 for p in row), max(p.y1 for p in row), first.page, first.block, first.label)


def text_layer_lines(page: dict) -> list[Line]:
    lines = []
    for y, raw in enumerate(page["candidates"]["poppler"]["text"].replace("\f", "\n").split("\n")):
        if raw.strip():
            raw = raw.expandtabs().rstrip()
            lines.append(Line(raw, len(raw) - len(raw.lstrip()), y, len(raw), y + 1, page["page"]))
    mark_layout_columns(lines)
    grow_tables(lines)
    return lines


def mark_layout_columns(lines: list[Line]) -> None:
    """Mark text-layer lines that share a blank column with their neighbours and have text on both sides of it.

    Justified prose has wide gaps too, but its lines run from margin to margin and few gaps line up."""
    span = 5
    width = max((len(line.raw) for line in lines), default=0)
    rows = [line.raw.ljust(width) for line in lines]
    gaps = [[match.span() for match in re.finditer(r"(?<=\S) {2,}(?=\S)", line.raw)] for line in lines]
    titled = [heading(line.text) is not None for line in lines]
    for i in range(len(lines) - span + 1):
        if any(titled[i:i + span]):
            continue
        window = rows[i:i + span]
        shared = "".join(" " if all(row[c] == " " for row in window) else "x" for c in range(width))
        gutters = [match.span() for match in re.finditer(r"(?<=x) {2,}(?=x)", shared)]
        wide = [gap for row in gaps[i:i + span] for gap in row]
        lined_up = sum(any(a <= c and d <= b for c, d in gutters) for a, b in wide)
        cut = [line for line, row in zip(lines[i:i + span], gaps[i:i + span]) if row]
        start, end = min(line.x0 for line in lines[i:i + span]), max(line.x1 for line in lines[i:i + span])
        flush = sum(line.x0 <= start + 6 and line.x1 >= end - 2 for line in cut)
        cells = [cell for line in cut for cell in re.split(r" {2,}", line.raw.strip())]
        words = sum(bool(letters(cell)) for cell in cells) > 0.8 * len(cells)
        if (words and 3 * lined_up < len(wide)
                or 2 * lined_up < len(wide) and flush >= 0.6 * len(cut)):
            continue
        for c, _ in gutters:
            # "Mengingat  :  Pasal 5" is a label and its text, not two columns
            left = sum(not SMALL.fullmatch(row[:c].strip()) and row[:c].rstrip()[-1:] != ":" for row in window)
            if left >= 3 and sum(row[c:].strip()[:1] not in ("", ":") for row in window) >= 3:
                for line in lines[i:i + span]:
                    line.pre = True
                break
    reach = 4   # a cell can run over a few lines
    for order in (range(len(lines)), range(len(lines) - 1, -1, -1)):
        last = None
        for i in order:   # amounts close above or under a table belong to it; a page number is shorter
            amounts = not letters(lines[i].text) and sum(map(str.isdigit, lines[i].text)) > 4
            if last is not None and abs(i - last) <= reach and amounts:
                lines[i].pre = True
            if lines[i].pre:
                last = i
    marked = [i for i, line in enumerate(lines) if line.pre]
    for a, b in zip(marked, marked[1:]):
        if b - a <= reach and not any(titled[a:b]):
            for line in lines[a:b]:
                line.pre = True


def grow_tables(lines: list[Line]) -> None:
    """Give a table the lines next to it that stand in its columns, such as a row whose label runs over four lines."""
    def cells(line):
        return [match.span() for match in re.finditer(r"\S+(?: \S+)*", line.raw)]

    at = 0
    while at < len(lines):
        end = at
        while end < len(lines) and lines[end].pre:
            end += 1
        rows = [cells(line) for line in lines[at:end]]
        if sum(len(row) > 1 for row in rows) < 3:
            at = max(end, at + 1)
            continue
        used = Counter(c for row in rows if len(row) > 1 for a, b in row for c in range(a, b))
        rare = 0.1 * sum(len(row) > 1 for row in rows)
        filled = "".join("x" if used[c] > rare else " " for c in range(max(used) + 1))
        columns = [match.span() for match in re.finditer(r"x+(?: x+)*", filled)]

        def grow(at, step):
            """The first line from ``at`` on that is not in the table."""
            waiting = []   # labels a blank line away from the table: they need a row of it behind them
            while 0 <= at < len(lines) and not lines[at].pre:
                line, near = lines[at], lines[at - step]
                gap = max(line.y0 - near.y1, near.y0 - line.y1)   # in lines
                held = [[k for k, (a, b) in enumerate(columns) if x < b and a < y] for x, y in cells(line)]
                if gap > 3 or len(columns) < 3 or heading(line.text) or any(len(each) != 1 for each in held):
                    break
                row = len({each[0] for each in held}) > 1
                if not row and (held[0][0] == 0 or not letters(line.text)):   # a sentence or a page number
                    break
                waiting.append(line)
                if row or gap < 1 and len(waiting) == 1:
                    for line in waiting:
                        line.pre = True
                    waiting = []
                at += step
            return at - step * len(waiting)

        size = end - at
        end, at = grow(end, 1), grow(at - 1, -1) + 1
        if end - at == size:   # else once more, with the columns of the larger table
            at = end


def page_lines(page: dict, doubts: list[str]) -> list[Line]:
    """The printed lines and tables of the chosen reading, in reading order."""
    if page["selected_engine"] == "poppler":
        out = text_layer_lines(page)
    else:
        out = []
        for block, pieces in printed_order(rejoin_rows(block_pieces(page)), doubts):
            placed = bool(page["lines"]) and bool(block.get("bbox"))
            rows = printed_rows(pieces) if placed else [[piece] for piece in pieces]
            seen = columns_seen(rows) if placed else (0, 0, 0)
            prose = placed and is_justified(rows)
            if block["label"] == "Table":
                table = block.get("table")
                if table and not same_characters(table, pieces):
                    table = None
                clear, some = has_columns(seen), min(seen[:2]) >= 3 and not prose
                if table and (clear or some or not placed):
                    if placed and (not clear or grid_faults(table, pieces, rows) > 0.05 * len(pieces)):
                        doubts.append("table_rows_disagree_with_page")
                    out.extend(table_lines(block, page["page"], pieces))
                    continue
                if clear or some or not placed:
                    doubts.append("table_without_reliable_cells")
            elif has_columns(seen) and not prose:   # two texts side by side: keep the reader's order
                doubts.append("text_side_by_side")
                out.extend(pieces)
                continue
            out.extend(merged(row) for row in rows)
    loose = [l for l in out if not l.table and not l.pre and not letters(l.text) and re.search(r"\d", l.text)]
    for _, run in groupby(out, key=lambda l: l.pre):
        run = [re.split(r" {2,}", l.raw.strip()) for l in run if l.pre]
        after = [cell for row in run for cell in row[1:]]
        if len(run) <= 10 and sum(cell[:1].islower() for cell in after) > 0.7 * len(after):
            doubts.append("columns_or_sentences")   # a few justified lines whose gaps happen to line up look the same
    amounts = [l for l in out if not l.table and not l.pre and AMOUNTS.search(l.text)]
    if len(loose) > 5 or amounts:   # a chart's or a broken table's figures, read as lines of text
        doubts.append("figures_without_table")
    lines = []
    for line in out:   # "Pasal" and its number read as two lines
        if lines and letters(lines[-1].text) == "pasal" and line.text[:1].isdigit() and not letters(line.text):
            lines[-1] = merged([lines[-1], line])
        else:
            lines.append(line)
    for a, b in zip(lines, lines[1:]):
        b.gap = b.y0 - a.y1
    return lines


def table_lines(block: dict, page: int, pieces: list[Line]) -> list[Line]:
    """The table, with text the reader drew into its first or last rows put back before and after it."""
    rows = block["table"]["rows"]
    wide = [i for i, row in enumerate(rows) if sum(bool(cell["text"]) for cell in row) > 1]
    box = pieces[0].x0, pieces[0].y0, max(p.x1 for p in pieces), max(p.y1 for p in pieces)
    if not wide or any(cell["rowspan"] > 1 for row in rows for cell in row):
        return [Line(block["text"], *box, page, pieces[0].block, "Table", block)]
    first, last = wide[0], wide[-1] + 1
    outside = [[Line(cell["text"], *box, page, (pieces[0].block, side, k)) for k, row in enumerate(part)
                for cell in row if cell["text"]] for side, part in enumerate((rows[:first], rows[last:]))]
    kept = {**block, "table": {**block["table"], "rows": rows[first:last]}}
    text = " ".join(cell["text"] for row in rows[first:last] for cell in row)
    return [*outside[0], Line(text, *box, page, pieces[0].block, "Table", kept), *outside[1]]


# --- page furniture ----------------------------------------------------------------------------------------------

def strip_furniture(pages: dict[int, list[Line]]) -> dict[int, list[tuple[Line, str]]]:
    """Take page furniture off the edges of each page. Returns what was taken, with the reason, by page."""
    zones = {n: (lines[:5], lines[::-1][:4]) for n, lines in pages.items()}
    unit = median([l.height for lines in pages.values() for l in lines] or [1]) or 1
    place = {}   # distance from the edge in lines, and the centre as a share of the page
    for n, lines in pages.items():
        wide = max((l.x1 for l in lines), default=1) or 1
        for side, zone in enumerate(zones[n]):
            for rank, l in enumerate(zone):
                place[id(l), side] = (l.y0 / unit if side == 0 else rank * 2.0, (l.x0 + l.x1) / 2 / wide)

    def same_place(a, b, side):
        (ya, xa), (yb, xb) = place[id(a), side], place[id(b), side]
        # Poppler can shift the columns of a whole page, so the same words may stand further left or right
        same_words = letters(a.text) == letters(b.text) and len(letters(a.text)) >= 8
        return abs(ya - yb) <= 2 and (abs(xa - xb) <= 0.12 or same_words)

    inner = Counter(letters(l.text) for lines in pages.values() for l in lines[5:-4])
    edge = Counter(letters(l.text) for zone in zones.values() for side in zone for l in side)

    def keys(zone):
        """The zone's lines, and each two neighbours as one: a letterhead can be read as one line or as two."""
        single = [(l, letters(l.text)) for l in zone]
        return single + [(a, one + two) for (a, one), (_, two) in zip(single, single[1:])]

    top_down = {n: (list(top), foot[::-1]) for n, (top, foot) in zones.items()}
    number, offsets = {}, Counter()
    for n, zone in zones.items():
        for l in (*zone[0], *zone[1]):
            if match := re.fullmatch(r"[\W_]*(?:[IVXLCDM]+\s?[-–.]\s?)?(\d{1,4})[\W_]*(?:/\s*\d+[\W_]*)?", l.text):
                number[id(l)] = int(match[1]) - n
                offsets[int(match[1]) - n] += 1
    removed = defaultdict(list)
    for n, zone in zones.items():
        for side in (0, 1):
            for l in zone[side]:
                if any(l is other for other, _ in removed[n]):
                    if side:
                        break
                    continue
                key, reason, pair = letters(l.text), None, None
                wide = len(re.findall(r"\S\s{3,}(?=\S)", l.raw))
                head = l.pre and key and any(o.pre and 0 <= o.y0 - l.y1 < 1 for o in pages[n])   # of a table under it
                in_columns = l.table or l.pre and (wide or head) or wide >= 2 and len(key) > 12
                if in_columns or heading(l.text):
                    break
                if offsets[number.get(id(l))] >= 2 or re.fullmatch(r"[-–—=]+\s*\d{1,4}\s*[-–—=]+", l.text):
                    reason = "page_number"
                elif len(key) >= 4:
                    def share_of(key):
                        seen = {m: any(abs(len(other) - len(key)) <= 6 and same_place(l, o, side) and alike(other, key)
                                       for o, other in keys(top_down[m][side]))
                                for m in zones if m != n and abs(m - n) <= 6 and zones[m][side]}
                        turned = {m: v for m, v in seen.items() if (m - n) % 2 == 0}   # left and right pages can differ
                        return max(sum(f.values()) / len(f) if sum(f.values()) >= 2 else 0 for f in (seen, turned))

                    share = share_of(key)
                    if side == 0 and share < 0.5:
                        pair = next((b for a, b in zip(zone[0], zone[0][1:]) if a is l and not b.table), None)
                        if pair and (both := share_of(key + letters(pair.text))) >= 0.5:
                            share = both
                        else:
                            pair = None
                    # a line also printed in mid-page is content ("Cukup jelas."), unless nearly every page has it here
                    if not MARK.match(l.text) and (share >= 0.8 or share >= 0.5 and inner[key] * 2 < edge[key]):
                        reason = "repeated_on_other_pages"
                        if pair:
                            removed[n].append((pair, reason))
                if not reason and l.label in ("Page-Header", "Page-Footer"):
                    reason = "reader_label"
                if reason:
                    removed[n].append((l, reason))
                elif len(l.text) > 40:   # real text: stop. A short garbled letterhead line: look one further in
                    break
        for l, _ in removed[n]:
            pages[n].remove(l)
    order = sorted(pages)
    for a, b in zip(order, [*order[1:], None]):   # a catchword repeats the next page's first words at the foot
        lines, following = pages[a], pages[b][:6] if b else []
        for l in lines[1:][::-1]:   # one PDF page can hold the end of one printed page and the start of the next
            if l.table or l.pre or len(l.text) > 45 or not DOTTED.search(l.text):
                continue
            at = next(i for i, x in enumerate(lines) if x is l)
            words = solid(l.text).rstrip(".…")
            if words and any(solid(x.text).startswith(words) for x in (lines[at + 1:] + following)[:6]):
                lines.pop(at)
                removed[a].append((l, "catchword_of_next_page"))
        if len(lines) < 2 or not following:
            continue
        l, key = lines[-1], letters(lines[-1].text)
        left, right = min(x.x0 for x in lines), max(x.x1 for x in lines)
        if not key or l.table or len(l.text) > 45 or l.x0 < (left + right) / 2:
            continue
        first = letters("".join(x.text for x in following[:2]))
        if alike(first[:len(key)], key) or DOTTED.search(l.text) and key in first[:300]:
            removed[a].append((lines.pop(), "catchword_of_next_page"))
    return removed


# --- joining lines -----------------------------------------------------------------------------------------------

class Joiner:
    """Decides what a hyphen at a line end is, and logs every decision."""

    def __init__(self, vocabulary: Counter):
        self.vocabulary, self.log = vocabulary, []

    def join(self, a: str, b: str, page: int) -> str:
        """``a`` without its hyphen or with it: 'ke-' + 'lompok' or 'undang-' + 'undang'."""
        left, right = re.search(r"([^\W\d_]+)-$", a), re.match(r"[^\W\d_]+", b)
        if not left or not right or not right[0][0].islower():
            return a
        one, two = left[1].casefold(), right[0].casefold()
        # "perundang-undangan", "se-kurang-kurangnya"
        doubled = any(one.endswith(two[:k]) for k in range(4, len(two) + 1))
        whole, hyphened = self.vocabulary[one + two], self.vocabulary[f"{one}-{two}"]
        if doubled:
            keep, evidence = True, "same_word_twice"
        elif whole != hyphened:
            keep, evidence = hyphened > whole, "document"
        else:
            model, _ = load_packaged_native()
            keep = total_bits(model, one + two) >= total_bits(model, one) + total_bits(model, two)
            evidence = "character_model"
        self.log.append({"page": page, "printed": f"{left[1]}-|{right[0]}", "kept_hyphen": keep, "evidence": evidence})
        return a if keep else a[:-1]


def is_centred(l: Line, left: float, right: float) -> bool:
    wide = right - left
    return (abs((l.x0 + l.x1) / 2 - (left + right) / 2) <= wide * 0.08
            and l.x0 - left > wide * 0.08 and right - l.x1 > wide * 0.04)


def right_margin(body: list[Line]) -> float:
    ends = sorted(l.x1 for l in body)
    return ends[int(len(ends) * 0.9)] if len(ends) > 3 else ends[-1]   # a caption in small print may run past it


CLAUSE = re.compile(r"\(\s*(\d{1,3})[a-z]?\s*\)\s*(?=\S)")


def is_reference(l: Line, p: Line, clause: int) -> bool:
    """"... pada ayat / (3) dilakukan": a number at the start of a printed line that is no clause of its own.

    The sentence before it is not finished, and it goes on in small letters or the number is one already seen."""
    mark = CLAUSE.match(l.text)
    if not mark or p.text[-1:] in ".;:":
        return False
    after = l.text[mark.end():].lstrip(" .,;)")
    return not after or after[0].islower() or int(mark[1]) <= clause


def paragraphs(pages: dict[int, list[Line]], starts: dict[int, list], joiner: Joiner) -> list[list]:
    """[kind, [(page, text)], line]: kind is "p", "centred", "table", "pre", or ("h", heading, number).

    ``starts`` holds paragraphs to put before a page (a picture hint, an unread page)."""
    out, previous, clause = [], None, 0
    bodies = [[l for l in lines if not l.table and not l.pre] for lines in pages.values()]
    margins = defaultdict(list)   # a text layer is measured in characters, a scan in pixels
    for body in bodies:
        if body:
            margins[body[0].height == 1].append(right_margin(body))
    article = 0
    strict, next_article = {}, {}   # the clean heading of each line, and the number of the next clean article heading
    ordered = [l for n in sorted(pages) for l in pages[n] if not l.table and not l.pre]
    ahead = None
    for l in reversed(ordered):
        strict[id(l)] = heading(l.text)
        next_article[id(l)] = ahead
        if strict[id(l)] and strict[id(l)][0] == "pasal" and strict[id(l)][1].isdigit():
            ahead = int(strict[id(l)][1])
    for n in sorted(pages):
        lines = pages[n]
        if starts.get(n):
            out.extend(starts[n])
            previous = None
        body = [l for l in lines if not l.table and not l.pre]
        if body:
            left = min(l.x0 for l in body)
            right = right_margin(body)
            # a page of short lines only has no margin of its own: take that of most pages
            edge = max(right, median(margins[body[0].height == 1]) * 0.9)
            usual = median([l.gap for l in body[1:] if l.gap >= 0] or [0])
        fresh = True
        for at, l in enumerate(lines):
            if l.table:
                out.append(["table", [(n, l.text)], l])
                previous = None
                continue
            if l.pre:
                if out and out[-1][0] == "pre" and out[-1][1][-1][0] == n:
                    out[-1][1].append((n, l.raw))
                else:
                    out.append(["pre", [(n, l.raw)], l])
                previous = None
                continue
            by_characters = l.height == 1
            beside = [o for o in lines[max(0, at - 1):at + 2] if o is not l and not o.table]
            centred = not MARK.match(l.text) and is_centred(l, left, right) and not any(
                abs(o.x0 - l.x0) <= (1 if by_characters else l.height * 0.6) for o in beside)
            found = strict[id(l)] or misread_article(l.text, article + 1, next_article[id(l)])
            if found and found[0] == "penjelasan":   # as a title only: the word also heads table columns
                under = [abs(o.x0 + o.x1 - l.x0 - l.x1) <= 4 * l.height for o in lines[at + 1:at + 4]]
                if not (at <= 5 and (centred or any(under[:1])) or len(under) == 3 and all(under)):
                    found = None
            if (found and previous and previous[1] and previous[0].page == n and previous[0].text[-1:] not in ".;:"
                    and l.x0 >= previous[0].x0 - (1 if by_characters else l.height * 0.6)
                    and not is_centred(l, left, right)):
                found = None   # "... dimaksud dalam / Pasal 5" is running text
            if found and found[0] == "pasal" and found[1].isdigit():
                article = int(found[1])
            elif found and found[0] in ("lampiran", "penjelasan"):
                article = 0
            joined = False
            reference = bool(previous) and is_reference(l, previous[0], clause)
            if previous and not found and (reference or not MARK.match(l.text)):
                p, full, p_centred = previous
                ended, hyphen = p.text[-1:] in ".;:", re.search(r"[^\W\d_]-$", p.text)
                if p.page == n:
                    near = l.block == p.block and l.gap <= usual + (1 if by_characters else l.height * 0.8)
                    long = p.x1 >= left + 0.6 * (edge - left)
                    title = p_centred and (centred or p.x1 - p.x0 < 0.7 * (edge - left))   # else an indented first line
                    outdented = l.x0 < p.x0 - 0.12 * (edge - left)   # a signature at the right, then the next text
                    joined = near and bool(full or hyphen or long and not ended) and not title and not outdented
                elif fresh:
                    joined = not ended and not centred and not p_centred
            if joined:
                segments = out[-1][1]
                page, text = segments[-1]
                if re.search(r"[^\W\d_]-$", text):
                    text = joiner.join(text, l.text, n)
                elif not (script(text[-1:]) in UNSPACED and script(l.text[:1]) in UNSPACED):
                    text += " "
                segments[-1] = page, text
                segments.append((n, l.text))
            else:
                out.append([("h", *found) if found else "centred" if centred else "p", [(n, l.text)], l])
                mark = CLAUSE.match(l.text)
                clause = 0 if found else int(mark[1]) if mark else clause
            letter = (l.x1 - l.x0) / max(1, len(l.raw.strip()))
            following = lines[at + 1].text.split() if at + 1 < len(lines) else []
            need = len(following[0]) + 1 if following else 8
            full = l.x1 + need * letter > edge + letter
            entry = re.search(r"\.{4,}\s*\d[\d.,]{4,}$", l.text)   # "Penerimaan ....... 1.573.069.000,00" is complete
            previous = None if found or entry else (l, full, centred)
            fresh = False
    return out


# --- structure ---------------------------------------------------------------------------------------------------

def tree(nodes: list[dict], end: int) -> list[dict]:
    """Give every node a parent, an end and an id shaped like a citation."""
    stack, used = [], Counter()
    for node in nodes:
        level, kind = node["level"], node["type"]
        if level == 6:
            if kind in [s["type"] for s in stack]:
                while stack.pop()["type"] != kind:
                    pass
        elif kind == "pasal":
            roman = not node["number"][:1].isdigit()
            kept = []   # an amended article stands inside the point of Pasal I that amends it
            for s in stack:
                if s["level"] < 5 or s["type"] == "pasal" and not roman and not s["number"][:1].isdigit():
                    kept.append(s)
                elif s["level"] == 6 and kept and kept[-1]["type"] in ("pasal", "angka"):
                    kept.append(s)
                else:
                    break
            stack = kept
        else:
            stack = [s for s in stack if s["level"] < level]
        parent = stack[-1] if stack else None
        if kind == "file":
            ident = node["label"]
        else:
            anchor = parent
            if kind == "pasal":   # articles are numbered through the whole law, so their id skips the chapter
                anchor = next((s for s in reversed(stack) if s["type"] not in ("bab", "bagian", "paragraf")), None)
            number = re.sub(r"\W+", "-", node.get("number", "")).strip("-")
            ident = f"{anchor['id'] if anchor else ''}/{kind}" + (f"-{number}" if number else "")
        used[ident] += 1
        node["id"] = ident if used[ident] == 1 else f"{ident}~{used[ident]}"
        node["parent"] = parent["id"] if parent else None
        stack.append(node)
    open_nodes: list[dict] = []
    parents = {node["id"]: node["parent"] for node in nodes}
    for node in nodes:
        while open_nodes and open_nodes[-1]["id"] != parents[node["id"]]:
            open_nodes.pop()["end"] = node["start"]
        open_nodes.append(node)
    for node in open_nodes:
        node["end"] = end
    keys = ("id", "parent", "type", "label", "number", "title", "file", "page", "start", "end")
    return [{k: node[k] for k in keys if node.get(k) not in (None, "")} for node in nodes]


def clause_gaps(nodes: list[dict], text: str) -> set[tuple[str, int]]:
    """Pages where a mark inside an article does not follow the one before it: "k." and then "m.", or (1) and then (3)."""
    found, last, article, at_k = set(), {}, set(), set()
    for node in nodes:
        parent, kind = node["parent"], node["type"]
        if kind == "pasal" and node["number"][:1].isdigit():   # Pasal I of an amending law quotes single clauses
            article.add(node["id"])
        elif kind in ("ayat", *KIND.values()) and parent in article:
            article.add(node["id"])
            core = node["number"].casefold()
            if core == "1" and kind == "angka" and parent in at_k and text[:node["start"]].rstrip()[-1:] in ";,":
                found.add((node["file"], node["page"]))   # "k. ...;" and then "1.": the letter l read as a one
            if core == "k":
                at_k.add(node["id"])
            place = ord(core) - 96 if core.isalpha() else int(re.match(r"\d+", core)[0])
            before, page = last.get((parent, kind), (0 if kind == "ayat" else place, node["page"]))
            if core in ("i", "v", "x") and place != before + 1:
                continue   # a small Roman number under a point
            repeated = place == before and core.isdigit() and (parent, kind) in last
            # a far jump is the list of an annex without a title, not a clause the reader missed
            if (repeated or place not in (before, before + 1, 1) and abs(place - before) <= 5) and node["page"] <= page + 2:
                found |= {(node["file"], n) for n in range(page, node["page"] + 1)}
            last[parent, kind] = place, node["page"]
    return found


def article_gaps(nodes: list[dict]) -> set[tuple[str, int]]:
    """Pages where an article number is skipped: a heading was missed there, or the page before.

    Only the plain run of a law is checked: numbers inside an amending article skip on purpose."""
    found, previous, amending = set(), None, False
    for node in nodes:
        if node["type"] in ("file", "lampiran", "penjelasan"):
            previous, amending = None, False
        elif node["type"] == "pasal":
            if not node["number"].isdigit():
                amending = amending or not node["number"][:1].isdigit()
                continue
            number = int(node["number"])
            if previous and not amending and previous[0] + 1 < number <= previous[0] + 30:
                found |= {(node["file"], page) for page in range(previous[1], node["page"] + 1)}
            previous = number, node["page"]
    return found


# --- pictures ----------------------------------------------------------------------------------------------------

def likely_picture(page: dict) -> bool:
    """A hint from stored boxes only: few, scattered pieces of text and no heading of the law."""
    candidate = page["candidates"].get(page["selected_engine"]) or {}
    texts = ([l["text"] for l in candidate["lines"]] if "lines" in candidate
             else (candidate.get("text") or "").split("\n"))
    if any(heading(text) for text in texts if text.strip()):
        return False
    if page["selected_engine"] == "poppler":
        return (page["raster_axis_coverage"] or 0) >= 0.4
    lines = [l["box"] for l in candidate.get("lines", ()) if l["text"].strip() and l["box"][2] > l["box"][0]]
    blocks = [b for b in candidate.get("blocks", ()) if b.get("bbox")]
    if not blocks:
        return False

    def size(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    boxes = [b["bbox"] for b in blocks]
    area = max(1, size([min(b[0] for b in boxes), min(b[1] for b in boxes),
                        max(b[2] for b in boxes), max(b[3] for b in boxes)]))
    if sum(size(b["bbox"]) for b in blocks if not b["text"].strip()) / area >= 0.08:
        return True
    if len(lines) < 3:
        return False
    unit = median([b[3] - b[1] for b in lines])

    def aligned(a):
        return any(b is not a and abs(b[1] - a[1]) <= unit * 4 and (
            abs(b[0] - a[0]) <= unit * 0.6 or abs(b[2] - a[2]) <= unit * 0.6
            or abs(b[0] + b[2] - a[0] - a[2]) <= unit * 0.8) for b in lines)

    ink = sum(map(size, lines)) / area
    loose = sum(not aligned(a) for a in lines) / len(lines)
    return ink <= 0.07 and loose >= 0.30 or ink <= 0.05 and loose >= 0.20


# --- one regulation ----------------------------------------------------------------------------------------------

class Writer:
    """Collects the text of a regulation with its nodes, tables and page spans, all by character offset."""

    def __init__(self):
        self.text, self.nodes, self.tables, self.spans = "", [], [], {}
        self.model_nodes = []
        self.blocks = []

    def add(self, file: str, page: int, text: str) -> None:
        start = len(self.text)
        self.text += text
        first, _ = self.spans.get((file, page), (start, 0))
        self.spans[file, page] = first, len(self.text)

    def node(self, kind, label, number, level, page, file):
        self.nodes.append({"type": kind, "label": label, "number": number, "level": level,
                           "start": len(self.text), "page": page, "file": file})

    def write(self, file: str, found: list[list], urls: dict[int, str], links: dict[str, str], guesses: dict) -> None:
        title_of, before = None, None
        for kind, segments, line in found:
            n = segments[0][0]
            self.text += "" if not self.text else "\n" if kind == before == "centred" else "\n\n"
            before, start = kind, len(self.text)
            if kind == "picture":
                caption = f": {segments[0][1]}" if segments[0][1] else ""
                self.add(file, n, f"[Kemungkinan gambar{caption} (halaman {n})]({urls[n]})")
            elif kind == "unread":
                self.add(file, n, f"[Halaman {n} tidak terbaca]({urls[n]})")
            elif kind == "table":
                table = line.table["table"]
                grid = [[""] * table["column_count"] for _ in table["rows"]]
                for r, row in enumerate(table["rows"]):
                    for cell in row:
                        grid[r][cell["column"]] = squash(cell["text"]).replace("|", "\\|")
                rows = ["| " + " | ".join(row) + " |" for row in grid]
                rows.insert(1, "|" + " --- |" * table["column_count"])
                self.add(file, n, "\n".join(rows))
                self.tables.append({
                    "id": line.table["id"], "file": file, "page": n, "start": start, "end": len(self.text),
                    "columns": table["column_count"], "continues": links.get(line.table["id"]),
                    "rows": [[{k: cell[k] for k in ("text", "column", "colspan", "rowspan", "header")}
                              for cell in row] for row in table["rows"]]})
            elif kind == "pre":
                cut = min(len(text) - len(text.lstrip()) for _, text in segments)
                self.add(file, n, "```\n" + "\n".join(text[cut:] for _, text in segments) + "\n```")
                self.tables.append({"id": f"{file}:p{n}:layout{len(self.tables)}", "file": file, "page": n,
                                    "start": start, "end": len(self.text), "columns": None, "continues": None,
                                    "rows": None})
            else:
                mark = MARK.match(segments[0][1]) if kind == "p" else None
                if isinstance(kind, tuple):
                    self.node(kind[1], segments[0][1], kind[2], LEVEL[kind[1]], n, file)
                    self.add(file, n, "#" * LEVEL[kind[1]] + " ")
                elif mark:
                    label = solid(mark[1])
                    core = label.strip("().")
                    shape = label[-1] + ("1" if core.isdigit() else "a")
                    self.node("ayat" if label[0] == "(" and core[0].isdigit() else KIND[shape], label, core, 6, n, file)
                for index, (page, text) in enumerate(segments):
                    if not (isinstance(kind, tuple) and index == 0) and (guess := guesses.get((page, text.strip()))):
                        self.model_nodes.append({"id": guess["id"], "type": guess["heading_kind"],
                                                 "label": guess["label"], "file": file, "page": page,
                                                 "start": len(self.text), "end": len(self.text) + len(text.rstrip()),
                                                 "status": guess["status"], "review": guess["review"],
                                                 **({"number_as_read": guess["number_as_read"]}
                                                    if guess.get("number_as_read") else {})})
                    self.add(file, page, text)
                if title_of and kind in ("centred", "p") and not mark:   # a title can run over centred lines
                    title_of["title"] = squash(title_of.get("title", "") + " " + self.text[start:])
                    if kind == "centred":
                        continue
            title_of = self.nodes[-1] if isinstance(kind, tuple) and kind[1] in ("bab", "bagian", "paragraf") else None
            if kind not in ("picture", "unread"):
                self.blocks.append({"file": file, "page": n, "start": start, "end": len(self.text)})

    def structure(self) -> list[dict]:
        nodes = tree(self.nodes, len(self.text))
        if not self.model_nodes:
            return nodes
        ordered = sorted([*nodes, *self.model_nodes], key=lambda node: node["start"])
        levels = {"file": 0, **LEVEL}
        anchors = []
        for node in ordered:
            while anchors and anchors[-1]["end"] <= node["start"]:
                anchors.pop()
            level = levels.get(node["type"], 6)
            if node.get("status") == "needs_review":
                node["parent"] = next((a["id"] for a in reversed(anchors) if levels.get(a["type"], 6) < level), None)
            else:
                anchors.append(node)
        return ordered


def read_file(file: dict, writer: Writer) -> list[dict]:
    """Write one PDF or Office file of the regulation; returns its page evidence."""
    doubts = {page["page"]: [] for page in file["pages"]}
    pages = {page["page"]: page_lines(page, doubts[page["page"]]) for page in file["pages"]}
    source = {page["page"]: reading_characters(page) for page in file["pages"]}
    joiner = Joiner(Counter(word for lines in pages.values() for l in lines
                            for word in WORD.findall(l.text.casefold())[:-1]))
    removed = strip_furniture(pages)
    urls = {page["page"]: page["source_url"] for page in file["pages"]}
    pictures = {page["page"] for page in file["pages"] if likely_picture(page)}
    captions, starts = {}, {}
    for n, lines in pages.items():
        if n in pictures:
            shown = sorted([*lines, *(l for l, why in removed[n] if why == "reader_label")], key=lambda l: l.y0)
            captions[n] = next((l.text for l in shown if not l.table and len(letters(l.text)) >= 4), None)
            starts[n] = [["picture", [(n, captions[n] or "")], None]]
        if not lines and not removed[n]:
            starts.setdefault(n, []).append(["unread", [(n, "")], None])
    kept = {n: Counter(solid("".join(l.raw for l in lines))) for n, lines in pages.items()}
    guesses = {}
    unique = {n: Counter(line.text for line in lines) for n, lines in pages.items()} if any(
        node.get("heading_kind") for node in file.get("outline", [])) else {}
    for node in file.get("outline", []):
        if node.get("heading_kind"):
            n, title = node["page"], squash(node["label"])
            if unique[n][title] == 1:
                guesses[n, title] = node
    first_node = len(writer.nodes)
    first_model_node = len(writer.model_nodes)
    writer.node("file", file["id"], "", 0, 1, file["id"])
    writer.write(file["id"], paragraphs(pages, starts, joiner), urls,
                 {link["to"]: link["from"] for link in file.get("table_links", [])}, guesses)
    for n in {node["page"] for node in writer.model_nodes[first_model_node:]}:
        doubts[n].append("heading_found_by_model")
    nodes = writer.nodes[first_node:]
    tree(nodes, len(writer.text))   # the checks need the parents; the final tree is made over all files
    skipped = article_gaps(nodes), clause_gaps(nodes, writer.text)
    out = []
    for page in file["pages"]:
        n, why = page["page"], doubts[page["page"]]
        taken = Counter(solid("".join(l.raw for l, _ in removed[n])))
        if source[n] != kept[n] + taken:
            raise LostCharacters(f"{file['id']} page {n}: {source[n] - kept[n] - taken} {kept[n] + taken - source[n]}")
        used = scripts(kept[n])
        if n in pictures:
            why.append("likely_picture")
        if page["selected_engine"] == "poppler":
            if image_body(page):
                why.append("image_body_unread")
            elif unverified_image_body(page):
                why.append("image_body_unverified")
        elif page["selected_engine"] == "indra_tiny" and image_body_remaining(page):
            why.append("image_body_partly_unread")
        if used and used[0] != "LATIN":
            why.append("other_script")
        for pages_of_gap, name in zip(skipped, ("article_number_skipped", "clause_number_skipped")):
            if (file["id"], n) in pages_of_gap:
                why.append(name)
        if UNREADABLE.search(" ".join(l.text for l in pages[n])):
            why.append("unreadable_number")
        if page["status"] in ("needs_review", "tier3_queued"):
            why.append("reader_check")
        second = page.get("second_reading") or {}
        indra = page["candidates"].get("indra_tiny") or {}   # its line indexes are those of the raw reading
        differing = (disagreements(indra["lines"], second["lines"])
                     if second and page["selected_engine"] == "indra_tiny" and indra.get("lines") else [])
        if differing:   # two readers read other numbers on a line; neither reading is changed
            why.append("two_readers_disagree_on_a_number")
        quality = QUALITY.get(page["status"]) if source[n] else None
        out.append({
            "id": f"{file['id']}:p{n}", "file": file["id"], "page": n, "url": page["source_url"],
            "reader": READER.get(page["selected_engine"], page["selected_engine"]),
            "picture": "likely" if n in pictures else None, "caption": captions.get(n), "scripts": used,
            "quality": "unread" if quality is None else "doubtful" if why else quality, "doubts": why,
            "readings": {READER.get(name, name): reading.get("text") or reading.get("markdown") or ""
                         for name, reading in page["candidates"].items()},
            "second_reading": {"engine": second["engine"], "model_sha256": second["model_sha256"], "lines": second["lines"],
                               "disagreements": differing} if second else None,
            "possible_missed_headings": page.get("possible_missed_headings", []),
            "removed": [{"text": l.text, "why": reason} for l, reason in removed[n]],
            "line_end_hyphens": [{k: v for k, v in entry.items() if k != "page"}
                                 for entry in joiner.log if entry["page"] == n]})
    return out


def reading_characters(page: dict) -> Counter:
    """Every non-space character of the chosen reading, taken from the reader's own output."""
    if page["selected_engine"] == "poppler":
        return Counter(solid(page["candidates"]["poppler"]["text"]))
    candidate = page["candidates"].get(page["selected_engine"]) or {}
    return Counter(solid("".join(block["text"] for block in candidate.get("blocks", page["blocks"]))))


PUBLISHED_FACTS = {"title": "Judul", "issuer": "T.E.U.", "date_enacted": "Tanggal Penetapan",
                   "date_promulgated": "Tanggal Pengundangan", "date_effective": "Tanggal Berlaku",
                   "gazette": "Sumber", "status": "Status"}


def bpk_facts(facts: dict | None) -> dict:
    """What BPK's page says, as printed there. Unknown is null, never "none"."""
    meta = (facts or {}).get("meta", {})
    return {**{key: meta.get(label) or None for key, label in PUBLISHED_FACTS.items()},
            "relations": (facts or {}).get("relations"), "court_rulings": (facts or {}).get("uji_materi"),
            "read_at": (facts or {}).get("read_at")}


AMENDS = "Mengubah"   # how BPK's page names the regulations a regulation changes


def amends(facts: dict | None) -> bool | None:
    """Whether BPK lists regulations this one changes. Unknown stays None: the numbering decides then."""
    relations = (facts or {}).get("relations")
    return None if relations is None else AMENDS in relations


def scope(record: dict) -> tuple[str, str | None]:
    """The type of a regulation and its region: ("perda", "kab-kudus"), or ("uu", None)."""
    jenis = jenis_of(record["files"][0]["id"])
    kind = base_jenis(jenis)
    return kind, jenis[len(kind) + 1:] or None


def build(record: dict, facts: dict | None, *, model: HeadingModel | None = None,
          in_outline: bool = False) -> tuple[dict, list[dict]]:
    """The published regulation and the evidence of its pages.

    The ``model`` proposes lines the exact parser missed. They go to the page evidence as
    ``possible_missed_headings``; with ``in_outline`` they are also nodes of ``structure`` that need review.
    """
    files = [file for file in record["files"] if file["pages"]]
    if not files:
        raise ValueError("no page was read")
    first = files[0]["id"]
    kind, region = scope(record)
    number, year = re.match(r"_([^_]+)_(\d{4})", first.removeprefix(jenis_of(first))).groups()
    writer, evidence = Writer(), []
    for file in files:
        annotate(file, model=model, amends=amends(facts), in_outline=in_outline)
        evidence += read_file(file, writer)
    pages = []
    identifier = language.packaged()
    for row in evidence:
        start, end = writer.spans.get((row["file"], row["page"]), (None, None))
        body = writer.text[start:end] if start is not None else ""
        row["language"] = identifier.page(language.page_body(body, row))
        pages.append({"file": row["file"], "page": row["page"], "start": start, "end": end,
                      **{key: row[key] for key in ("reader", "picture", "caption", "scripts", "quality", "url", "language")}})
        row["regulation"] = first
    for block in writer.blocks:
        block["language"] = identifier.passage(writer.text[block["start"]:block["end"]])
    count = Counter(row["quality"] for row in evidence)
    return {
        "id": first, "bpk_id": record["bpk_id"], "type": kind, "region": region, "number": number,
        "year": int(year), "bpk": bpk_facts(facts),
        "quality": {"checked_by_person": False, "pages": len(evidence),
                    **{f"pages_{name}": count[name] for name in ("no_problem_found", "doubtful", "unread")},
                    "pages_likely_picture": sum(row["picture"] is not None for row in evidence)},
        "files": [{"id": file["id"], "name": file["bpk_filename"], "archive_url": file["archive_url"],
                   "bpk_url": file["bpk_detail_url"], "sha256": file["sha256"], "pages": len(file["pages"])}
                  for file in files],
        "text": writer.text, "structure": writer.structure(), "tables": writer.tables,
        "blocks": writer.blocks, "pages": pages}, evidence
