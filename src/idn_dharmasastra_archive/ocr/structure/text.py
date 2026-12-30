"""The text of one regulation as geometry: lines, columns, furniture, paragraphs, hyphens and the tree.

``dataset.build`` puts these together into the published regulation and its page evidence. Every non-space
character of the chosen reading is in the text or in ``removed``; ``dataset.read_file`` raises ``LostCharacters``
when one is in neither.

No word is interpreted. The only fixed words are the six headings in ``HEAD``. Everything else is
geometry (where a line starts and ends), repetition between pages, the reader's layout labels, and the
character model for a hyphen the document itself cannot settle, which the caller passes to ``Joiner``.
What cannot be put right makes the page ``doubtful``, with the reason in ``doubts``, which ``judge.page`` gives.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import groupby, islice, pairwise
from statistics import median

from ..record import FURNITURE, POPPLER


NUMBER = r"(\d+\s?[a-z]?|[ivxlcdm]+)"
# "LAMPIRAN I : PERATURAN MENTERI ..." opens an annex, "PENJELASAN PASAL DEMI PASAL" and "PENJELASAN ATAS ..." an explanation
REST = {"lampiran": rf"(?:\s+{NUMBER})?\s*(?:\.|:.*)?", "penjelasan": r"(?:\s*[.:]?|\s+.+)", "bab": rf"\s*{NUMBER}\s*\.?",
        "bagian": r"\s+(\w+(?:\s\w+)?)\s*\.?", "paragraf": rf"\s+{NUMBER}\s*\.?", "pasal": rf"\s+{NUMBER}\s*\.?"}
# also printed with a quotation mark before it in an amending law, and letter-spaced: "Pasal 11, B A B II
HEAD = {kind: re.compile(r"[\"'“”„]?" + r"\s?".join(kind) + rest, re.I) for kind, rest in REST.items()}
ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
ROMAN_NUMBER = re.compile(r"m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
CAPITAL_NUMERAL = re.compile(r"l*[IVXCDM][IVXLCDMl]*")   # "BAB Xl": a small l among capitals is an I, not fifty
MISSED = 3   # headings in a row that may all be misread
RESTART = 5   # articles in a division before its numbers can start again for an explanation
LEVEL = {"lampiran": 1, "penjelasan": 1, "bab": 2, "bagian": 3, "paragraf": 4, "pasal": 5}
MARK = re.compile(r"(\(\s*(?:\d{1,3}[a-z]?|[a-z])\s*\)|[a-z]\.(?=\s)|\d{1,3}\.(?=\s)|[a-z]\)|\d{1,3}\))\s*(?=\S)")
# "7/Pd/?4": a number the reader could not read
UNREADABLE = re.compile(r"\d\?\d|[/.-]\?\d|\d\?[/-]|[©®]")
AMOUNTS = re.compile(r"(?:(?<!\S)\d{1,3}(?:\.\d{3})+(?:,\d+)?(?:\s+|$)){2}")   # two amounts side by side: a table row
DOTTED = re.compile(r"(?:…|\s\.|\.\s?\.)\s*$")   # "Pasal 5 ...", the way a catchword ends
SMALL = re.compile(r"\W*\w{0,3}\W*")   # a list mark, a colon, a stray sign: not a column of its own
KIND = {".a": "huruf", ".1": "angka", ")a": "huruf-kurung", ")1": "angka-kurung"}
# "Menimbang : a. bahwa", "Mengingat pula :": the left column of the opening, one or two words, the first in
# capitals, and a colon. The word is not read; the colon and the place make the label.
LABEL = re.compile(r"([^\W\d_]+(?: [^\W\d_]+)?)\s*:(?:\s*[:;.])*\s*")   # "Menimbang : : a.": a sign read twice
BARE = re.compile(r"([a-z]|\d{1,2}) (?=\S)")   # a list mark whose sign was lost: "d bahwa"
OPENING = 5   # pages an opening may run over before the first heading
BLOCK = "pembuka"   # a labelled block of the opening; its level puts it under the file and over its items
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
UNSPACED = {"CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC"}   # Unicode names of scripts without word spaces
SAME_ROW = 0.5     # centres closer than this many line heights share a printed line
CONTENT = 0.5      # share of the nearby pages that print a line in mid-page: it is part of the text
REPEATED = 0.8    # share of the nearby pages that print a line in its place: a running header or footer
GUTTER = 1.5      # the strip between two texts printed side by side, in line heights
OVER = 1.5        # a line that runs over two texts side by side reaches this far past the strip between them, in line heights
HOLE = 6          # the most a line of such a text may stand from the one before it, in line heights
TOUCH = 1.5        # a line within this many usual gaps between lines of a line of the text stands in its flow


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
    text = text.strip()
    for kind, pattern in HEAD.items():
        if match := pattern.fullmatch(text):
            if kind == "penjelasan" and letters(text) != "penjelasan" and not text.isupper():
                return None   # "Penjelasan pasal demi pasal kiranya tidak diperlukan." is a sentence
            number = squash(match[1] or "") if match.groups() else ""
            if CAPITAL_NUMERAL.fullmatch(number):
                number = number.replace("l", "I")
            return kind, number
    return None


def misread_numbered(text: str, kind: str, expected: int, next_number: int | None, *,
                     printed: str | None = None) -> tuple[str, str] | None:
    """Match the expected heading against a line, with the next clean number as a witness.

    The printed form is supplied for a new structure node on an isolated, centred line.
    Without it, preserve the article matches that already determine paragraph breaks.
    """
    witnessed = next_number is not None and expected < next_number <= expected + MISSED
    if printed is None:
        match = re.fullmatch(r"([^\W\d_]+)[\s.:]{0,3}(\d{1,3})[^\w()\[\]]{0,3}", text)
        if match and int(match[2]) == expected and (letters(match[1]) == kind or witnessed):
            return kind, match[2]
    elif witnessed:
        # Allow one missing, extra or changed character, including a digit or a Roman numeral.
        label = solid(text.casefold()).strip(".,:…")
        target = kind + printed.casefold()
        shorter, longer = sorted((label, target), key=len)
        if len(shorter) == len(longer):
            close = sum(a != b for a, b in zip(shorter, longer)) <= 1
        elif len(longer) == len(shorter) + 1:
            first = next((i for i, (a, b) in enumerate(zip(shorter, longer)) if a != b), len(shorter))
            close = longer[first + 1:] == shorter[first:]
        else:
            close = False
        if close:
            return kind, printed
    return None


class Line:
    """One printed line, or one whole table (``table`` holds its block)."""

    __slots__ = ("block", "gap", "hang", "label", "last", "page", "pre", "raw", "table", "text", "x0", "x1", "y0", "y1")

    def __init__(self, text, x0, y0, x1, y1, page, block=0, label="Text", table=None):
        self.raw, self.text = text, squash(text)
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.page, self.block, self.label, self.table = page, block, label, table
        self.gap, self.pre = 0, False
        self.hang = None   # where the second line of the paragraph it opens starts, on the same page
        self.last = None   # the last line of the paragraph it opens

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


def block_text(block: dict) -> str:
    """The text of a block as printed. A reader without positions (Office, the VLM) writes a table row as
    "cell | cell": the bars are not print."""
    if "table" in block and not block.get("bbox"):
        return "\n".join(" ".join(cell["text"] for cell in row) for row in block["table"]["rows"] if row)
    return block["text"]


def block_pieces(page: dict) -> list[tuple[dict, list[Line]]]:
    """Each layout block with its printed pieces and their boxes."""
    boxes = defaultdict(list)
    for line in page["lines"]:
        boxes[squash(line["text"])].append(line["box"])
    out = []
    for number, block in enumerate(page["blocks"]):
        texts = [text for text in block_text(block).split("\n") if text.strip()]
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


def rejoin_rows(blocks: list[tuple[dict, list[Line]]], apart: dict[int, tuple[int, int]]) -> list[tuple[dict, list[Line]]]:
    """Bring the pieces of one printed line together when the reader put them in two text blocks.

    The piece that stands further from the rest of its own block moves to the other one. Pieces that ``side_by_side``
    found in two texts (``apart``) stay on their own side."""
    text = [pieces for block, pieces in blocks if block["label"] != "Table" and block.get("bbox")]

    def alone(piece, pieces):
        return min((abs(o.middle - piece.middle) for o in pieces if o is not piece), default=float("inf"))

    def beside(a, b):
        return (abs(a.middle - b.middle) < SAME_ROW * min(a.height, b.height)
                and -a.height < max(a.x0 - b.x1, b.x0 - a.x1) < 2 * a.height and apart.get(id(a)) == apart.get(id(b)))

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


def side_by_side(blocks: list[tuple[dict, list[Line]]]) -> tuple[list[tuple[dict, list[Line]]], dict[int, tuple[int, int]]]:
    """Two texts printed side by side (two officials who sign next to each other): each one whole, the left one first.

    Take a vertical line through a strip of at least ``GUTTER`` line heights between two pieces on one row. The pieces
    between the nearest pieces that cross the line, over and under, are one text on its left and one on its right when
    a piece runs well over both above them (a spread of two printed pages has none), the strip stays that wide over all of
    them, each side holds two pieces or more and is a third of the page wide or more, no piece stands more than ``HOLE``
    heights from the one before it in its text, the two share two rows or more and open on one row, and no
    block lies on both sides or holds a table. A footer or a bare number is left where it was. A text is never cut: each is
    read whole, top to bottom, the left one first, unless the right one starts more than a line higher than the left
    one (it prints a date over itself): then the right one. Returns the blocks and, for each piece of the
    texts, (text, side), so that ``rejoin_rows`` does not put a printed line together
    over the strip."""
    pieces = [piece for _, row in blocks for piece in row]
    if len(blocks) < 4 or any(not block.get("bbox") for block, _ in blocks):
        return blocks, {}
    unit = median([p.height for p in pieces]) or 1
    span = max(p.x1 for p in pieces) - min(p.x0 for p in pieces)
    home = {id(p): at for at, (_, row) in enumerate(blocks) for p in row}
    furniture = lambda p: blocks[home[id(p)]][0]["label"] in FURNITURE or bool(re.fullmatch(r"\W*\d{1,4}\W*", p.text))   # a page number stays where it was
    found, sides, tried = [], {}, set()
    for a in pieces:
        for b in pieces:
            line = (a.x1 + b.x0) / 2
            if b.x0 - a.x1 < GUTTER * unit or abs(a.middle - b.middle) >= SAME_ROW * unit or round(line / unit) in tried:
                continue
            tried.add(round(line / unit))
            cross = [p for p in pieces if p.x0 < line - OVER * unit and p.x1 > line + OVER * unit]
            row = (a.middle + b.middle) / 2
            top = max((p.y1 for p in cross if p.middle < row), default=-float("inf"))   # a line that only reaches over the strip is the edge of a page, not a text over both
            end = min((p.y0 for p in cross if p.middle > row), default=float("inf"))
            wide = {home[id(p)] for p in cross}   # blocks that run over the strip belong to neither text
            inside = [p for p in pieces if top < p.middle < end and home[id(p)] not in wide and not furniture(p)]
            left, right = [p for p in inside if p.x0 + p.x1 < 2 * line], [p for p in inside if p.x0 + p.x1 >= 2 * line]
            blocked = {home[id(p)] for p in inside}
            if (top == -float("inf") or len(left) < 2 or len(right) < 2 or len(left) + len(right) != len(inside) or any(sides.get(id(p)) for p in inside)
                    or any(blocks[at][0]["label"] == "Table" or any(not top < q.middle < end for q in blocks[at][1])
                           or len({q.x0 + q.x1 < 2 * line for q in blocks[at][1]}) > 1 for at in blocked)):
                continue
            shared = sorted(p.middle for p in left if any(abs(p.middle - q.middle) < SAME_ROW * unit for q in right))
            rows = len(shared) and 1 + sum(b - a >= SAME_ROW * unit for a, b in pairwise(shared))
            over = min(blocks[home[id(p)]][0]["bbox"][1] for p in left)
            abreast = abs(min((blocks[home[id(q)]][0]["bbox"][1] for q in right if blocks[home[id(q)]][0]["bbox"][3] > over),
                              default=-float("inf")) - over) <= SAME_ROW * unit
            clear = min(p.x0 for p in right) - max(p.x1 for p in left) >= unit
            apart = all(max(p.x1 for p in side) - min(p.x0 for p in side) >= span / 3 for side in (left, right))
            held = all(q.y0 - p.y1 <= HOLE * unit for side in (left, right) for p, q in pairwise(sorted(side, key=lambda p: p.y0)))
            joined = end - max(p.y1 for p in inside) < GUTTER * unit   # a line over both right under them: the two texts go on as one
            if rows >= 2 and abreast and clear and apart and held and not joined:
                found.append((sorted({home[id(p)] for p in left}), sorted({home[id(p)] for p in right})))
                sides.update({id(p): (len(found), int(p in right)) for p in inside})
    order = list(range(len(blocks)))
    for lefts, rights in found:
        higher = min(q.y0 for at in lefts for q in blocks[at][1]) - min(q.y0 for at in rights for q in blocks[at][1])   # by the printed lines: a block's box can reach up over a signature
        first = (rights, lefts) if higher > unit else (lefts, rights)   # a ragged top is no start above: it takes a whole line
        group = [at for side in first for at in sorted(side, key=lambda at: blocks[at][0]["bbox"][1])]   # a side is never cut
        for slot, at in zip(sorted(order.index(at) for at in group), group):
            order[slot] = at
    return [blocks[at] for at in order], sides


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
    for y, raw in enumerate(page["candidates"][POPPLER]["text"].replace("\f", "\n").split("\n")):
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
    if page["selected_engine"] == POPPLER:
        out = text_layer_lines(page)
    else:
        out = []
        for block, pieces in printed_order(rejoin_rows(*side_by_side(block_pieces(page))), doubts):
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
        if (lines and letters(lines[-1].text) == "pasal" and not re.search(r"\d", lines[-1].text)
                and line.text[:1].isdigit() and not letters(line.text)):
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
        return [Line(block_text(block), *box, page, pieces[0].block, "Table", block)]
    first, last = wide[0], wide[-1] + 1
    outside = [[Line(cell["text"], *box, page, (pieces[0].block, side, k)) for k, row in enumerate(part)
                for cell in row if cell["text"]] for side, part in enumerate((rows[:first], rows[last:]))]
    kept = {**block, "table": {**block["table"], "rows": rows[first:last]}}
    text = " ".join(cell["text"] for row in rows[first:last] for cell in row)
    return [*outside[0], Line(text, *box, page, pieces[0].block, "Table", kept), *outside[1]]


# --- page furniture ----------------------------------------------------------------------------------------------

def body_facts(body: list[Line]) -> tuple[list[Line], float, tuple[float, float] | None]:
    """What the choice of ``kept_lines`` asks of the body of a page: its lines of eight letters or more (a shorter one may
    be a piece of a letterhead the reader cut up), the page's usual gap between lines, and the margins of its long lines:
    where most of them start (a centred title is a few lines, not the margin) and the furthest any of them ends."""
    ordered = sorted(body, key=lambda o: o.y0)
    gaps = [b.y0 - a.y1 for a, b in zip(ordered, ordered[1:]) if b.y0 > a.y1]
    long = [o for o in body if len(o.text) > 40]
    margins = None
    if long:
        left, right = min(o.x0 for o in long), max(o.x1 for o in long)
        flush = [o for o in long if o.x0 - left <= 0.05 * (right - left) or abs((o.x0 + o.x1 - left - right) / 2) > 0.03 * (right - left)]
        margins = min(o.x0 for o in flush), right   # a long line in the middle of the page is a title, not the margin
    return [o for o in body if len(letters(o.text)) >= 8], median(gaps or [0]), margins


def touching(a: Line, b: Line, reach: float) -> bool:
    """Does ``b`` stand right above or under ``a``, in the same column, no further than ``reach``?"""
    shared = min(a.x1, b.x1) - max(a.x0, b.x0)
    return shared > 0.3 * min(a.x1 - a.x0, b.x1 - b.x0) and 0 <= max(b.y0 - a.y1, a.y0 - b.y1) <= reach


def kept_lines(taken: list[Line], facts: tuple[list[Line], float, tuple[float, float] | None], unit: float,
               echo: dict[int, float], foot: set[int]) -> set[int]:
    """Which of the lines that the reader or the repetition took for furniture are lines of the text (their ``id``)?

    A line that nearly every page prints in its place (``echo`` of the nearby pages, ``REPEATED`` or more), or that a
    fourth of all pages print at their edge, is furniture whatever stands beside it, and so are a text-layer line, a
    stray mark, a web address (one word with a dot between letters), a flourish (it starts with a run of dashes) and a
    box as tall as many lines (``unit`` is the usual height of a printed line). Of the others, a scanned line is text when it stands in the flow of the body: right above
    or under a line of the body in its column, no further than ``TOUCH`` of the page's usual gap between lines. A block
    of lines that touch each other and stand clear of the body is decided as a whole by its topmost line, and only when
    the reader alone labelled that line and hardly another page prints it (``echo`` under 0.3): it opens like a heading
    ("LAMPIRAN II PERATURAN ..."), is set like body text, from the left margin over half the width ("Mengingat : 1."),
    or stands centred, in a few words, at the foot of the page ("ARTICLE III"), where a letterhead or a running title
    is centred at the top or repeats. So the lines of a letterhead address under the text stay out, whatever one of them
    is like. ``foot`` holds the ``id`` of the lines of the page's foot zone."""
    near, gap, margins = facts
    fit = [l for l in taken if l.height != 1 and len(l.text) >= 4 and l.height <= 2.5 * unit and echo.get(id(l), 0) < REPEATED
           and not re.fullmatch(r"\S*[^\W\d_]\.[^\W\d_]\S*", l.text) and not re.match(r"[-–—_=~]{2}", l.text)]   # a text layer has no printed gaps to read
    kept = {id(l) for l in fit if any(touching(l, o, min(TOUCH * gap, l.height)) for o in near)}
    blocks: list[list[Line]] = []
    for l in sorted(taken, key=lambda o: o.y0):
        if blocks and touching(blocks[-1][-1], l, min(TOUCH * gap, l.height)):
            blocks[-1].append(l)
        else:
            blocks.append([l])
    for block in blocks:
        top = block[0]
        if margins is None or top not in fit or top.label not in FURNITURE or echo.get(id(top), 0) >= 0.3:
            continue
        left, right = margins
        flush = top.x1 - top.x0 >= 0.5 * (right - left) and top.x0 <= left + 0.04 * (right - left)
        opens = any(match := pattern.match(top.text) for pattern in HEAD.values()) and not re.match(r"\w", top.text[match.end():])
        centred = (id(top) in foot and is_centred(top, left, right, 0.15) and len(top.text.split()) <= 3
                   and not ROMAN_NUMBER.fullmatch(letters(top.text)))
        if flush or opens or centred:
            kept |= {id(l) for l in block if l in fit}
    return kept


def strip_furniture(pages: dict[int, list[Line]]) -> dict[int, list[tuple[Line, str]]]:
    """Take page furniture off the edges of each page. Returns what was taken, with the reason, by page."""
    zones = {n: (lines[:5], lines[::-1][:4]) for n, lines in pages.items()}
    unit = median([l.height for lines in pages.values() for l in lines] or [1]) or 1
    scan = median([l.height for lines in pages.values() for l in lines if l.height > 1] or [1])   # a text layer counts characters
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
    middle = {n: {letters(l.text) for l in lines[5:-4]} for n, lines in pages.items()}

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
        text, echo, measured = set(), {}, {}   # lines found to be text on a second look; for a line, whether other pages print it; its share
        while True:
            removed[n] = []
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

                        if (id(l), side) not in measured:   # a second look at the zone does not change what the other pages print
                            share = share_of(key)
                            pair = None
                            if side == 0 and share < 0.5:
                                pair = next((b for a, b in zip(zone[0], zone[0][1:]) if a is l and not b.table), None)
                                if pair and (both := share_of(key + letters(pair.text))) >= 0.5:
                                    share = both
                                else:
                                    pair = None
                            measured[id(l), side] = share, pair
                        share, pair = measured[id(l), side]
                        echo[id(l)] = 1.0 if edge[key] > 0.25 * len(zones) + 1 else share   # also a line most pages print, wherever
                        # a line that the pages around also print between their other lines is content ("Cukup jelas."), however
                        # many of them end with it; a letterhead stands there on the signed page alone
                        near = [key in middle[m] for m in zones if abs(m - n) <= 6]
                        if (not MARK.match(l.text) and id(l) not in text and sum(near) < CONTENT * len(near)
                                and (share >= REPEATED or share >= 0.5 and inner[key] * 2 < edge[key])):
                            reason = "repeated_on_other_pages"
                            if pair:
                                removed[n].append((pair, reason))
                    if not reason and l.label in FURNITURE and id(l) not in text:
                        reason = "reader_label"
                    if reason:
                        removed[n].append((l, reason))
                    elif len(l.text) > 40 and id(l) not in text:   # real text: stop. A short garbled letterhead line: look one further in
                        break
            taken = [l for l, reason in removed[n] if reason != "page_number"]
            if not taken:
                break
            gone = {id(l) for l, _ in removed[n]}
            facts = body_facts([l for l in pages[n] if id(l) not in gone and not l.table and not l.pre])
            found = kept_lines(taken, facts, scan, echo, {id(l) for l in zone[1]}) - text
            if not found:
                break
            text |= found   # it can hold the next line of a chain, so look again
        for l, _ in removed[n]:
            pages[n].remove(l)
    order = sorted(pages)
    for a, b in zip(order, [*order[1:], None]):   # a catchword repeats the next page's first words at the foot
        lines, following = pages[a], pages[b][:6] if b else []
        for l in lines[::-1]:   # one PDF page can hold the end of one printed page and the start of the next
            if l.table or l.pre or len(l.text) > 45 or not DOTTED.search(l.text):
                continue
            at = next(i for i, x in enumerate(lines) if x is l)
            words = solid(l.text).rstrip(".…")
            near = (lines[at + 1:] + following)[:6]
            if words and any(solid(x.text).startswith(words) for x in (near[:1] if not at else near)):   # the first line only repeats the next
                lines.pop(at)
                removed[a].append((l, "catchword_of_next_page"))
        if len(lines) < 2 or not following:
            continue
        l, key = lines[-1], letters(lines[-1].text)
        left, right = min(x.x0 for x in lines), max(x.x1 for x in lines)
        if not key or l.table or len(l.text) > 45 or l.x0 < (left + right) / 2:
            continue
        if (named := heading(l.text)) and (opens := heading(following[0].text)) and named != opens:
            continue   # a heading left alone at the foot, and another opens the next page: not a catchword
        first = letters("".join(x.text for x in following[:2]))
        numbers = re.findall(r"\d+", l.text)   # a map coordinate ("124° 55' 15" BT") has three numbers of its own; a catchword one or two
        if len(numbers) >= 3 and not re.sub(r"\D", "", "".join(x.text for x in following[:2])).startswith("".join(numbers)):
            continue
        if alike(first[:len(key)], key) or DOTTED.search(l.text) and key in first[:300]:
            removed[a].append((lines.pop(), "catchword_of_next_page"))
    return removed


# --- joining lines -----------------------------------------------------------------------------------------------

class Joiner:
    """Decides what a hyphen at a line end is, and logs every decision."""

    def __init__(self, vocabulary: Counter, bits):
        """``bits(token)``: what the character language model says ``token`` costs."""
        self.vocabulary, self.bits, self.log = vocabulary, bits, []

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
            keep = self.bits(one + two) >= self.bits(one) + self.bits(two)
            evidence = "character_model"
        self.log.append({"page": page, "printed": f"{left[1]}-|{right[0]}", "kept_hyphen": keep, "evidence": evidence})
        return a if keep else a[:-1]


def is_centred(l: Line, left: float, right: float, off: float = 0.08) -> bool:
    """Is the line in the middle of the text, off it by ``off`` of the width at most?"""
    wide = right - left
    return (abs((l.x0 + l.x1) / 2 - (left + right) / 2) <= wide * off
            and l.x0 - left > wide * 0.08 and right - l.x1 > wide * 0.04)


def right_margin(body: list[Line]) -> float:
    ends = sorted(l.x1 for l in body)
    return ends[int(len(ends) * 0.9)] if len(ends) > 3 else ends[-1]   # a caption in small print may run past it


CLAUSE = re.compile(r"\(\s*(\d{1,3})[a-z]?\s*\)\s*(?=\S)")


def unfinished(text: str) -> bool:
    """The sentence goes on: it does not end with a full stop, semicolon or colon, a closing quotation mark aside."""
    return text.rstrip("\"'”’)")[-1:] not in ".;:"


def is_reference(l: Line, p: Line, clause: int) -> bool:
    """"... pada ayat / (3) dilakukan": a number at the start of a printed line that is no clause of its own.

    The sentence before it is not finished, and it goes on in small letters or the number is one already seen."""
    mark = CLAUSE.match(l.text)
    if not mark or p.text[-1:] in ".;:":
        return False
    after = l.text[mark.end():].lstrip(" .,;)")
    return not after or after[0].islower() or int(mark[1]) <= clause


def paragraphs(pages: dict[int, list[Line]], starts: dict[int, list],
               joiner: Joiner) -> tuple[list[list], dict[int, list[tuple[int, Line]]]]:
    """[kind, [(page, text)], line]: kind is "p", "centred", "table", "pre", or ("h", heading, number).

    ``starts`` holds paragraphs to put before a page (a picture hint, an unread page). Also
    return the positions of centred lines even when the prose layout joins them to other lines.
    """
    out, previous, clause = [], None, 0
    centred_lines = defaultdict(list)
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
            on_centre = not MARK.match(l.text) and is_centred(l, left, right)
            centred = on_centre and not any(
                abs(o.x0 - l.x0) <= (1 if by_characters else l.height * 0.6) for o in beside)
            found = strict[id(l)] or misread_numbered(l.text, "pasal", article + 1, next_article[id(l)])
            if found and found[0] == "penjelasan" and letters(l.text) == "penjelasan":   # as a title only: the word also heads table columns
                under = [abs(o.x0 + o.x1 - l.x0 - l.x1) <= 4 * l.height for o in lines[at + 1:at + 4]]
                if not (centred or at <= 5 and any(under[:1]) or len(under) == 3 and all(under)):
                    found = None
            if (found and previous and previous[1] and previous[0].page == n and unfinished(previous[0].text)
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
                if len(segments) == 1 and out[-1][2].page == n:
                    out[-1][2].hang = l.x0
                out[-1][2].last = l
                segments.append((n, l.text))
            else:
                out.append([("h", *found) if found else "centred" if centred else "p", [(n, l.text)], l])
                mark = CLAUSE.match(l.text)
                clause = 0 if found else int(mark[1]) if mark else clause
            if on_centre and not found and not DOTTED.search(l.text):
                centred_lines[len(out) - 1].append((len(out[-1][1]) - 1, l))
            letter = (l.x1 - l.x0) / max(1, len(l.raw.strip()))
            following = lines[at + 1].text.split() if at + 1 < len(lines) else []
            need = len(following[0]) + 1 if following else 8
            full = l.x1 + need * letter > edge + letter
            entry = re.search(r"\.{4,}\s*\d[\d.,]{4,}$", l.text)   # "Penerimaan ....... 1.573.069.000,00" is complete
            previous = None if found or entry else (l, full, centred)
            fresh = False
    return out, centred_lines


def restore_letter_l(found: list[list], known: Callable[[Line], bool]) -> list[tuple[Line, str]]:
    """Put the letter l back where a list of letters has "1." or "I." between "k." and "m." in one column.

    Only a mark that stands alone as a paragraph between the two, not under a "k." that ends in a colon (the
    list under it is another list), counts, and ``known`` says whether the reading still holds the line, so that
    its change can be told. Returns the lines changed, with the mark they held."""
    changed = []
    for at in range(1, len(found) - 1):
        (before, one, _), (kind, segments, line), (after, two, _) = found[at - 1:at + 2]
        mark = re.match(r"([1I])\.\s", segments[0][1])
        if not (mark and kind == before == after == "p" and re.match(r"k\.\s", one[0][1]) and re.match(r"m\.\s", two[0][1])):
            continue
        near = [other for other in (found[at - 1][2], found[at + 1][2]) if other.page == line.page]
        if one[-1][1].rstrip()[-1:] != ":" and all(abs(other.x0 - line.x0) <= column(line) for other in near) and known(line):
            segments[0] = segments[0][0], "l" + segments[0][1][1:]
            changed.append((line, mark[1] + "."))
    return changed


def explanation_title(paragraphs: list[list], centred_lines: dict[int, list[tuple[int, Line]]], first: int,
                      stop: int) -> tuple[int, int] | None:
    """The one centred line or first line of a page between two paragraphs that is like the word Penjelasan."""
    titles = set()
    for at in range(first + 1, stop):
        kind, segments, _ = paragraphs[at]
        if kind not in ("p", "centred"):
            continue
        before = paragraphs[at - 1][1][-1][0]
        rows = {row for row, _ in centred_lines.get(at, ())}
        rows |= {row for row, (page, _) in enumerate(segments) if page != (segments[row - 1][0] if row else before)}
        titles |= {(at, row) for row in rows if alike(letters(segments[row][1]), "penjelasan")}
    return titles.pop() if len(titles) == 1 else None


def recovered_headings(
    paragraphs: list[list], centred_lines: dict[int, list[tuple[int, Line]]],
) -> dict[tuple[int, int], tuple[str, str, str]]:
    """Find a single missing heading between clean numbers in the same division.

    Only isolated, centred lines can supply a new node. Paragraph layout has already been
    decided, so the new headings have no effect on the published text.
    """
    found = {}
    anchors = {"bab": [], "pasal": []}
    boundary = -1
    last = None   # the paragraph, the number and the count of the articles of this division, up to the last one

    def recover(kind, headings):
        # The second and third headings can also witness the first one.
        if len(headings) >= 2 and [number for _, number, _, clean in headings[:2] if clean] == [2, 3]:
            headings = [(boundary, 0, headings[0][2], True), *headings]
        for (start, before, _, left), (stop, after, style, right) in zip(headings, headings[1:]):
            if not (left and right and after == before + 2):
                continue
            value = before + 1
            expected = str(value) if style.isdecimal() else roman(value)
            matches = []
            for at in range(start + 1, stop):
                for row, line in centred_lines.get(at, ()):
                    if match := misread_numbered(line.text, kind, value, after, printed=expected):
                        matches.append(((at, row), (*match, line.text)))
            if len(matches) == 1:
                position, match = matches[0]
                found[position] = match

    for at, (layout, _, line) in enumerate(paragraphs):
        if not isinstance(layout, tuple):
            continue
        _, kind, number = layout
        if kind == "pasal" and number and not number[0].isdigit():
            return found   # amendments can quote several unrelated sequences
        if kind in ("lampiran", "penjelasan"):
            for name, headings in anchors.items():
                recover(name, headings)
                headings.clear()
            boundary, last = at, None
        elif kind in anchors:
            value = numeral(number)
            if value is not None and (kind == "bab" or number.isdecimal()):
                anchors[kind].append((at, value, number, heading(line.text) == (kind, number)))
        if kind == "pasal" and number.isdecimal():
            if last and int(number) <= 2 and last[1] >= RESTART <= last[2] and (
                    title := explanation_title(paragraphs, centred_lines, last[0], at)):
                found[title] = "penjelasan", "", squash(paragraphs[title[0]][1][title[1]][1])   # the numbers start again: the explanation
            last = at, int(number), 1 + (last[2] if last else 0)
    for kind, headings in anchors.items():
        recover(kind, headings)
    return found


def roman(value: int) -> str:
    """Write a positive Roman numeral using the same notation accepted by numeral()."""
    thousands, value = divmod(value, 1000)
    digits = ["m" * thousands]
    for one, five, ten in ("cdm", "xlc", "ivx"):
        digit, value = divmod(value, ROMAN[one])
        if digit == 9:
            digits.append(one + ten)
        elif digit == 4:
            digits.append(one + five)
        else:
            digits.append((five if digit >= 5 else "") + one * (digit % 5))
    return "".join(digits).upper()


# --- structure ---------------------------------------------------------------------------------------------------

def item(mark: str) -> tuple[str, str]:
    """The type and number of a list mark: "(2)" is ayat 2, "b." and "b" huruf b, "3)" angka-kurung 3."""
    label = solid(mark)
    core = label.strip("().")
    if label[0] == "(" and core[0].isdigit():
        return "ayat", core
    sign = label[-1] if not label[-1].isalnum() else "."   # a mark whose sign was lost is read as the usual one
    return KIND[sign + ("1" if core.isdigit() else "a")], core


def follows(before: str, after: str) -> bool:
    """Is ``after`` the number that comes next: "b" after "a", "3" after "2"?"""
    a, b = before.casefold(), after.casefold()
    if a.isdigit() and b.isdigit():
        return int(b) == int(a) + 1
    return len(a) == len(b) == 1 and a.isalpha() and b.isalpha() and ord(b) == ord(a) + 1


def place(number: str) -> int:
    """Where a mark stands in its list: "c" is 3, "12a" 12."""
    return ord(number) - 96 if number.isalpha() else int(re.match(r"\d+", number)[0])


def column(line: Line) -> float:
    """How far apart two marks may stand and still share a column: a text layer counts characters."""
    return 1.5 if line.height == 1 else 0.75 * line.height


def opening(found: list[list]) -> dict[int, list[tuple]]:
    """The labelled blocks of the opening of a file, before its first heading, from the print's own form.

    A block opens with a row at the left edge of the opening that starts with a label and a colon
    ("Menimbang : a. bahwa ..."); its items hang beside it. A label whose colon was misread or lost counts when it
    is one word alone on its row, not in capitals, when its text hangs at a column of its own (a word in capitals
    there is a title that runs over two lines), or when the first mark of a list stands behind it and the next mark
    follows it ("Mengingat • 1. ...", then "2."). A row is a paragraph, or a printed line of a layout block
    (``pre``), where no other rule finds the marks. A printed line at the left edge that holds only a label and its
    colon ("Mengingat :") opens a block also at the end of the paragraph it was joined to; one in the middle, away
    from the paragraph's column ("Memutuskan :"), closes the block there.

    A block closes at anything but such a row, at a row in the middle of the opening ("Dengan persetujuan ...")
    unless it stands where the block's text or marks do (a mark lost: "d bahwa", a title over two lines), and at a
    row that stands at the label's column again. The first row under a label alone on its line ("Menimbang:",
    "Menetapkan :", "Kedua : Menetapkan :") is its text wherever it stands, and only a colon makes it a label. A
    list that goes on after such a row (the rest of a letterhead) keeps its block open. A row that starts with the
    next letter or number of an open list without its sign ("d bahwa" after "c."), or of a list that goes on behind
    the label ("Menimbang a bahwa", then "b."), is its item. A mark that starts no list, follows none of its kind
    in the block or before it, is not followed by the next one and looks cut from the line before (a number in
    brackets past 9 or after a line that ends in a word: "Nomor / 23)", "ayat / (2)") is no item. A label whose text starts with
    a number is none ("NOMOR : 17 TAHUN 1990").

    Returns, by paragraph, what its rows hold: ("close", row, offset), ("block", row, offset, label) and
    ("item", row, offset, mark, line or None), with offsets into a printed line of the paragraph or layout block.
    A paragraph with an empty list holds a mark that is no item."""
    head = next((at for at, (kind, _, _) in enumerate(found) if isinstance(kind, tuple)), None)
    if head is None or found[head][1][0][0] > found[0][1][0][0] + OPENING:
        return {}   # no heading follows soon: an annex or a treaty without the six headings, not an opening
    rows = []   # paragraph, row, kind, text, where its words start, line
    for at, (kind, segments, line) in enumerate(found[:head]):
        if kind == "pre":
            for row, (page, raw) in enumerate(segments):
                indent = len(raw) - len(raw.lstrip())
                rows.append((at, row, kind, raw, indent, Line(raw, indent, 0, len(raw.rstrip()), 1, page)))
        elif line:   # a picture hint and an unread page hold no printed line
            rows.append((at, 0, kind, segments[0][1], 0, line))
            if kind == "p" and line.last:   # its last printed line, which may belong to the next row
                raw = segments[-1][1]
                rows.append((at, len(segments) - 1, "last", raw, len(raw) - len(raw.lstrip()), line.last))
    edges = defaultdict(list)
    for _, _, kind, _, _, line in rows:
        if kind in ("p", "centred", "pre"):
            edges[line.page].append(line)
    edge = {n: (min(l.x0 for l in lines), max(l.x1 for l in lines)) for n, lines in edges.items()}
    marks = [MARK.match(text, base) if kind in ("p", "pre") else None for _, _, kind, text, base, _ in rows]
    events, label, last, closing, hung = defaultdict(list), None, {}, None, None   # hung: where its text stands
    loose = set()   # the kinds of list outside the blocks

    def is_item(index: int, kind: str, number: str, seen) -> bool:
        """Is the mark of row ``index`` an item: of a kind ``seen`` before, the first of a list, followed by the next
        mark of its kind, or at least no number cut from the line before ("Nomor / 23)", "ayat / (2)")?"""
        after = next((m for m in marks[index + 1:] if m), None)
        if kind in seen or place(number) == 1 or after and item(after[1])[0] == kind and follows(number, item(after[1])[1]):
            return True
        before = found[rows[index - 1][0]][1][-1][1].rstrip() if index else ""
        return kind not in ("ayat", "angka-kurung", "huruf-kurung") or not (place(number) > 9 or before[-1:].isalnum())

    for index, (at, row, kind, text, base, line) in enumerate(rows):
        mark = marks[index]
        left, right = edge.get(getattr(line, "page", None), (0, 0))
        if kind == "last":
            if line.x0 <= left + 0.1 * (right - left) and (alone := LABEL.fullmatch(text.strip())) \
                    and alone[1][0].isupper():   # "Mengingat :" alone on its line
                if closing:
                    events[closing[0]].append(("close", *closing[1:]))
                events[at].append(("block", row, base, alone[1]))
                last, closing, label, hung = {}, None, (line, True), None
            elif label and not closing and is_centred(line, left, right) and found[at][2].hang is not None \
                    and abs(line.x0 - found[at][2].hang) > column(line):   # "Memutuskan :" in the middle
                closing = at, row, base
            continue
        if kind in ("p", "pre") and not mark and line.x0 <= left + 0.1 * (right - left):
            name, behind = None, None
            if (printed := LABEL.match(text, base)) and printed[1][0].isupper() and (
                    not text[printed.end():][:1].isdigit() or MARK.match(text, printed.end())):   # not "NOMOR : 17 TAHUN"
                name, behind = printed[1], printed.end()
            elif label and label[1]:
                pass   # the text under a label alone on its line
            elif WORD.fullmatch(lone := text[base:].strip()) and lone[0].isupper() and not lone.isupper():
                name, behind = lone, len(text)   # "Menetapkan" alone on its line, its colon lost
            elif (word := re.compile(r"([^\W\d_]+) ?[^\w\s]? ").match(text, base)) and word[1][0].isupper():
                inner, after = MARK.match(text, word.end()), next((m for m in marks[index + 1:] if m), None)
                listed = inner and after and item(inner[1])[1] in ("a", "1") and item(after[1])[0] == item(inner[1])[0] \
                    and follows(item(inner[1])[1], item(after[1])[1])
                if listed or not word[1].isupper() and line.hang is not None and line.hang - line.x0 >= 0.15 * (right - left):
                    name, behind = word[1], word.end()
            if name:
                if closing:
                    events[closing[0]].append(("close", *closing[1:]))
                events[at].append(("block", row, base, name))
                last, closing, label = {}, None, (line, behind == len(text) or bool(LABEL.fullmatch(text, behind)))
                # where its text hangs: where its next line starts, or behind the label in a layout block's characters
                hung = (line.page, line.hang) if line.hang is not None else (line.page, line.x0 + behind - base) \
                    if kind == "pre" else None
                after = next((m for m in marks[index + 1:] if m), None)
                if (inner := MARK.match(text, behind)) or (bare := BARE.match(text, behind)) and after and (
                        item(after[1])[0] == item(bare[1])[0] and follows(item(bare[1])[1], item(after[1])[1])):
                    inner = inner or bare   # "Menimbang a bahwa", then "b.": its sign lost
                    events[at].append(("item", row, behind, inner[1], None))
                    last = dict([item(inner[1])])
                continue
        if label is None:
            if mark:
                kind_of, number = item(mark[1])
                if is_item(index, kind_of, number, loose):
                    loose.add(kind_of)
                else:
                    events.setdefault(at, [])   # a number cut from the title's line before ("No. / 611)") is no item
            continue
        start, alone = label
        label = start, False   # only the first row under a label alone on its line stands at its column
        if not mark and kind in ("p", "pre", "centred") and (bare := BARE.match(text, base)) and (
                (read := item(bare[1]))[0] in last and follows(last[read[0]], read[1])):
            mark = bare   # "d bahwa" after "c.": its dot was lost
        if mark:
            kind_of, number = item(mark[1])
            if closing and not (kind_of in last and 0 < place(number) - place(last[kind_of]) <= 3):
                events[closing[0]].append(("close", *closing[1:]))
                closing = label = None   # the block ended where it was closed: this list is not its own
                continue
            closing = None   # it goes on after a line between ("PR", the rest of a letterhead), a mark or two misread
            if is_item(index, kind_of, number, last):
                events[at].append(("item", row, mark.start(), mark[1], line))
                last[kind_of], hung = number, (line.page, line.x0)
            else:
                events.setdefault(at, [])   # nothing: the mark is no item
        elif not closing:
            at_marks = hung and hung[0] == line.page and abs(hung[1] - line.x0) <= column(line)
            middle = (kind == "centred" or is_centred(line, left, right)) and not at_marks
            at_label = line.page == start.page and line.x0 <= start.x0 + column(start)
            if kind not in ("p", "pre", "centred") or not alone and (middle or at_label):
                closing = at, row, base
    if closing:
        events[closing[0]].append(("close", *closing[1:]))
    return dict(events)


def place_item(stack: list[dict], node: dict) -> list[dict]:
    """The open nodes left once list item ``node`` has closed the items it ends; the last one is its parent.

    A mark that follows an open mark of its kind ("c" after "b", also over an amended article in between) is its
    sibling. Then the column decides, where both marks were measured on one page: a mark at the column of the last
    open marks is their sibling whatever its kind ("k." and then "1.", an "l" misread), and the mark after it in
    the other list ("m.") is its sibling too; one further right is a child. In a block of the opening a list that starts again at its first number is a child of the item before.
    Without these the type decides: a mark of an open kind closes that one, else it is a child."""
    kind, number = node["type"], node["number"]
    for at in range(len(stack) - 1, -1, -1):
        if stack[at]["type"] == kind and follows(stack[at]["number"], number):
            return stack[:at]
        took = stack[at].get("took")   # "m." after "k." and the "1." that stands in for "l."
        if took and took[0] == kind and took[1].isalpha() == number.isalpha() and place(number) - place(took[1]) == 2:
            return stack[:at]
    base = len(stack)
    while base and stack[base - 1]["level"] == 6:
        base -= 1
    if node.get("x") is not None:
        for at in range(len(stack) - 1, base - 1, -1):
            other = stack[at]
            if other.get("x") is None or other["page"] != node["page"]:
                break
            if abs(other["x"] - node["x"]) <= node["column"]:
                if other["type"] != kind:
                    node["took"] = other["type"], other["number"]   # the place of the next mark of that list
                return stack[:at]
            if other["x"] < node["x"]:
                return stack[:at + 1]
        else:
            return stack[:base]
    if number in ("a", "1") and any(s["type"] == BLOCK for s in stack):
        return stack
    if kind in [s["type"] for s in stack]:
        while stack.pop()["type"] != kind:
            pass
    return stack


def roman_article(node: dict) -> bool:
    """An article numbered I, II, ...: the articles of a law that amends others."""
    return node["type"] == "pasal" and bool(node.get("number")) and not node["number"][:1].isdigit()


def numeral(number: str) -> int | None:
    """The value of a number in digits or Roman numerals: "IV" is 4, "12" 12; None for a word ("Kedua") or "3a"."""
    value = number.casefold()
    if value.isdecimal() and len(value) <= 5:
        return int(value)
    if not value or not ROMAN_NUMBER.fullmatch(value):
        return None
    digits = [ROMAN[c] for c in value]
    return digits[-1] + sum(a if a >= b else -a for a, b in zip(digits, digits[1:]))


def step(mark: dict, other: dict) -> float | None:
    """How far right of ``other`` the mark stands, in columns: on one page any clear step counts, across pages, whose
    margins move, only a step of a few columns. None where either was not measured."""
    if None in (mark.get("x"), other.get("x")):
        return None
    return (mark["x"] - other["x"]) / (mark["column"] * (1 if mark["page"] == other["page"] else 4))


def comes_back(node: dict, point: dict, later: Iterable[dict], rival: bool) -> bool:
    """Whether the run of marks that ``node`` starts ("2.", "3.", ...) was a list inside ``point`` whose "1." stood
    behind a colon or is still open (``rival``): after the run comes the point's next number again, a clear ``step``
    left of the run. Without a clear step either way, an open "1." settles it: the number that comes back can then
    only follow the point."""
    if place(node["number"]) != 2:   # a list behind a colon hides its "1." only
        return False
    run, last_on = node, {node["page"]: node}
    for other in later:
        if other["level"] <= 1 or other.get("amends"):
            return False
        if other["type"] != node["type"]:
            continue
        if follows(run["number"], other["number"]):
            run = last_on[other["page"]] = other
            continue
        left = step(last_on.get(other["page"], run), other)
        return follows(point["number"], other["number"]) and left is not None and (left > 1 or rival and left >= -1)
    return False


def amended(stack: list[dict], node: dict, later: Iterable[dict] = ()) -> list[dict] | None:
    """The open nodes ``node`` stands in when a Roman article is open, or None when none is.

    Everything up to the next Roman article belongs to the open one ("Pasal I"); only an annex or an explanation,
    or a heading that goes on from one of the law's own before it ("BAB II" after "BAB I"), ends it. Its first list
    item is a point, and a point holds what it changes or inserts: the headings, articles and items printed after
    it nest under it in the usual way, until the next point. The next point is the next number of its list; when a
    list inside the inserted text could go on with the same number, the nearer column decides. A mark at the
    point's own column, or of a kind no list inside has, is the next point too when it is a few numbers on or the same
    number printed twice ("2." twice, then "4."), but not a number printed twice away from the point on its page.
    Any other mark of the point's kind is inside the point when it stands a clear ``step`` right of it, or is a first
    number ("1.") away from the point's column on the point's page; so is a run of next numbers that turns out to be
    a list inside the point (``comes_back``, over the ``later`` nodes)."""
    at = next((at for at in range(len(stack) - 1, -1, -1) if stack[at].get("amends")), None)
    if at is None:
        return None
    level, kind = node["level"], node["type"]
    value = numeral(node.get("number", "")) if level < 6 else None
    if node.get("amends") or roman_article(node) or level == 1 or value and any(
            s["type"] == kind and numeral(s.get("number", "")) == value - 1 for s in stack[:at]):
        return None
    point = at + 1 if len(stack) > at + 1 and stack[at + 1]["level"] == 6 else None
    anchor = at if point is None else point
    inside = stack[anchor + 1:]
    if level < 6:
        keep = 0
        while keep < len(inside) and inside[keep]["level"] < level:
            keep += 1
        return stack[:anchor + 1] + inside[:keep]
    if point is not None and stack[point]["type"] == kind:
        last, number = stack[point], node["number"]
        rival = next((s for s in reversed(inside) if s["type"] == kind and follows(s["number"], number)), None)
        apart = {k: abs(node["x"] - s["x"]) for k, s in (("point", last), ("rival", rival))
                 if s and None not in (node.get("x"), s.get("x"))}
        beside = last["page"] == node["page"] and "point" in apart   # measured on the point's page
        at_point = beside and apart["point"] <= node["column"]
        if follows(last["number"], number) and (rival is None or apart.get("point", 1) < apart.get("rival", 0)) \
                or rival is None and (apart.get("point", node["column"] + 1) <= node["column"] or all(
                    s["type"] != kind for s in inside) and not (beside and number == last["number"])) \
                and 0 <= place(number) - place(last["number"]) <= 3 and place(number) > 1:
            if not comes_back(node, last, later, rival is not None):
                return stack[:point]
        elif not (place(number) == 1 and not at_point or (step(node, last) or 0) > 1):
            return stack[:at + 1] + place_item(stack[at + 1:], node)
        return stack[:point + 1] + place_item(inside, node)
    return stack[:at + 1] + place_item(stack[at + 1:], node)


def tree(nodes: list[dict], end: int) -> list[dict]:
    """Give every node a parent, an end and an id shaped like a citation.

    A block of the opening ends at its ``until`` when the next paragraph does not belong to it, and so do its items."""
    stack, used = [], Counter()
    part = []   # the Roman articles of one file before an annex or an explanation
    for node in [*nodes, None]:
        if node is None or node["level"] <= 1 or node["type"] == "file":
            values = {numeral(n["number"]) for n in part}
            for n in part:   # "Pasal I" with a "Pasal II" beside it; a lone one is an "1" misread
                n["amends"] = numeral(n["number"]) + 1 in values or numeral(n["number"]) - 1 in values
            part = []
        elif roman_article(node) and numeral(node["number"]):
            part.append(node)
    for index, node in enumerate(nodes):
        level, kind = node["level"], node["type"]
        if (ended := next((at for at, s in enumerate(stack) if s.get("until", end) <= node["start"]), None)) is not None:
            stack = stack[:ended]   # a block of the opening that the paragraphs before have closed
        if (inside := amended(stack, node, islice(nodes, index + 1, None))) is not None:
            stack = inside
        elif level == 6:
            stack = place_item(stack, node)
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
        if level < 6:   # a heading ends the opening
            stack = [s for s in stack if s["type"] != BLOCK]
        parent = stack[-1] if stack else None
        if kind == "file":
            ident = node["label"]
        else:
            anchor = parent
            if kind == "pasal":   # articles are numbered through the whole law, so their id skips the chapter
                anchor = next((s for s in reversed(stack) if s["type"] not in ("bab", "bagian", "paragraf")), None)
            number = re.sub(r"\W+", "-", node["label"] if kind == BLOCK else node.get("number", "")).strip("-")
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
    ends = {}
    for node in nodes:
        node["end"] = min(node["end"], node.get("until", end), ends.get(node["parent"], end))
        ends[node["id"]] = node["end"]
    keys = ("id", "parent", "type", "label", "number", "title", "file", "page", "start", "end")
    return [{k: node[k] for k in keys if node.get(k) not in (None, "")} for node in nodes]


def missing_chapters(nodes: list[dict]) -> list[dict]:
    """The numbers absent from each division's chapter sequence, with inclusive page bounds."""
    starts, chapters = {}, defaultdict(list)
    for node in nodes:
        if node["type"] in ("file", "lampiran", "penjelasan"):
            starts[node["id"]] = node["page"]
        elif node["type"] == "bab" and node.get("parent") in starts:
            if value := numeral(node["number"]):
                chapters[node["parent"]].append((value, node))
    missing = []
    for parent, headings in chapters.items():
        seen = {value for value, _ in headings}
        before, first_page = 0, starts[parent]
        for value, node in headings:
            for number in range(before + 1, value):
                if number not in seen:
                    missing.append({"number": number, "file": node["file"],
                                    "from_page": first_page, "to_page": node["page"]})
                    seen.add(number)
            before, first_page = value, node["page"]
    return missing


# --- pictures ----------------------------------------------------------------------------------------------------

def likely_picture(page: dict) -> bool:
    """A hint from stored boxes only: few, scattered pieces of text and no heading of the law."""
    candidate = page["candidates"].get(page["selected_engine"]) or {}
    texts = ([l["text"] for l in candidate["lines"]] if "lines" in candidate
             else (candidate.get("text") or "").split("\n"))
    if any(heading(text) for text in texts if text.strip()):
        return False
    if page["selected_engine"] == POPPLER:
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
