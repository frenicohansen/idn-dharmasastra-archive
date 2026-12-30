"""Assemble the printed lines, columns and tables in page reading order."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from statistics import median

from ..record import FURNITURE, POPPLER
from .geometry import Line, solid, squash
from .headings import heading, letters


MARK = re.compile(r"(\(\s*(?:\d{1,3}[a-z]?|[a-z])\s*\)|[a-z]\.(?=\s)|\d{1,3}\.(?=\s)|[a-z]\)|\d{1,3}\))\s*(?=\S)")
# "7/Pd/?4": a number the reader could not read
UNREADABLE = re.compile(r"\d\?\d|[/.-]\?\d|\d\?[/-]|[©®]")
AMOUNTS = re.compile(r"(?:(?<!\S)\d{1,3}(?:\.\d{3})+(?:,\d+)?(?:\s+|$)){2}")   # two amounts side by side: a table row
DOTTED = re.compile(r"(?:…|\s\.|\.\s?\.)\s*$")   # "Pasal 5 ...", the way a catchword ends
SMALL = re.compile(r"\W*\w{0,3}\W*")   # a list mark, a colon, a stray sign: not a column of its own
KIND = {".a": "huruf", ".1": "angka", ")a": "huruf-kurung", ")1": "angka-kurung"}
SAME_ROW = 0.5     # centres closer than this many line heights share a printed line
GUTTER = 1.5      # the strip between two texts printed side by side, in line heights
OVER = 1.5        # a line that runs over two texts side by side reaches this far past the strip between them, in line heights
HOLE = 6          # the most a line of such a text may stand from the one before it, in line heights


class LostCharacters(ValueError):
    """A character of the reading reached neither the text nor the list of removals."""


def script(char: str) -> str:
    return unicodedata.name(char, "").replace("-", " ").split(" ")[0] if char else ""


def scripts(counts: Counter) -> list[str]:
    """The writing systems of a page, most used first; one is listed when it holds a tenth of the letters."""
    found = Counter()
    for char, count in counts.items():
        if char.isalpha():
            found[script(char)] += count
    return [name for name, count in found.most_common() if count * 10 >= sum(found.values())]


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


def block_text(block: dict, *, omit_nested_tables: bool = False) -> str:
    """The text of a block as printed. A reader without positions (Office, the VLM) writes a table row as
    "cell | cell": the bars are not print."""
    if "table" in block and not block.get("bbox"):
        if omit_nested_tables:
            return "\n".join(" ".join(cell.get("text_without_nested_tables", cell["text"]) for cell in row)
                             for row in block["table"]["rows"] if row)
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
