"""Tables of a digital page, from the position of every word and the lines the page draws.

``pdftotext -layout`` turns a table into spaces, and the rows and cells that the dataset builds from them can put a
number in the wrong row or column. The PDF knows where every word stands, so this module finds the columns from the
words alone (a vertical strip that no word of the table crosses) and the rows from the vertical gaps and the drawn
horizontal rules, and assigns every word to the cell it stands in. No word is read: only boxes and lines.

``find_tables(words, rules)`` returns one dict per table; ``poppler_words`` wraps them as the candidate that
``records-pass`` stores beside the exact text layer. When the geometry is not clear, no table is returned for that
region and the reason is returned in ``doubts``: the text stays as printed.
"""

from __future__ import annotations

import re
from collections import Counter
from statistics import median

from ..record import POPPLER_WORDS

ENGINE = POPPLER_WORDS
VERSION = 1
SAME_LINE = 0.5       # word centres closer than this many heights share a visual line
JOIN = 0.45           # a gap shorter than this many heights is a word space inside one segment
GUTTER = 0.9          # a column gap is at least this many heights wide
MIN_ROWS = 3          # rows of a table
WINDOW = 6            # lines looked at together for a strip that stays free
SEED_ROWS = 4         # lines of a window with words on both sides of that strip


class Word:
    __slots__ = ("x0", "y0", "x1", "y1", "text")

    def __init__(self, x0, y0, x1, y1, text):
        self.x0, self.y0, self.x1, self.y1, self.text = x0, y0, x1, y1, text

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def middle(self):
        return (self.y0 + self.y1) / 2


class Line:
    """The words of one printed line, left to right."""

    __slots__ = ("words", "x0", "y0", "x1", "y1")

    def __init__(self, words: list[Word]):
        self.words = sorted(words, key=lambda w: w.x0)
        self.x0 = min(w.x0 for w in words)
        self.x1 = max(w.x1 for w in words)
        self.y0 = min(w.y0 for w in words)
        self.y1 = max(w.y1 for w in words)

    @property
    def height(self):
        return median(w.height for w in self.words)

    @property
    def middle(self):
        return median(w.middle for w in self.words)

    @property
    def text(self):
        return " ".join(w.text for w in self.words)

    def segments(self, join: float = JOIN) -> list[list[Word]]:
        """Runs of words whose gaps are word spaces; a wider gap starts the next segment."""
        unit = self.height
        runs = [[self.words[0]]]
        for word in self.words[1:]:
            if word.x0 - runs[-1][-1].x1 > join * unit:
                runs.append([])
            runs[-1].append(word)
        return runs


def visual_lines(words: list[Word]) -> list[Line]:
    """Words that stand on one printed line, whichever block or line Poppler put them in, top to bottom."""
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.middle, w.x0)):
        if word.height <= 0:
            continue
        for rows in reversed(lines[-6:]):
            mid = median(w.middle for w in rows)
            unit = min(median(w.height for w in rows), word.height)
            if abs(mid - word.middle) < SAME_LINE * unit:
                rows.append(word)
                break
        else:
            lines.append([word])
    return sorted((Line(rows) for rows in lines), key=lambda line: line.middle)


def span(words: list[Word]) -> tuple[float, float]:
    return min(w.x0 for w in words), max(w.x1 for w in words)


# --- gutters: vertical strips that no word crosses ---------------------------------------------------------------

def free_strips(lines: list[Line], need: float, tolerate: int) -> list[tuple[float, float]]:
    """The vertical strips at least ``need`` wide that at most ``tolerate`` of ``lines`` put a word into, inside the
    extent of the lines."""
    left, right = min(line.x0 for line in lines), max(line.x1 for line in lines)
    edges = sorted({left, right, *(w.x0 for line in lines for w in line.words), *(w.x1 for line in lines for w in line.words)})
    strips: list[tuple[float, float]] = []
    for a, b in zip(edges, edges[1:]):
        middle = (a + b) / 2
        if sum(any(w.x0 < middle < w.x1 for w in line.words) for line in lines) <= tolerate:
            if strips and strips[-1][1] == a:
                strips[-1] = strips[-1][0], b
            else:
                strips.append((a, b))
    return [(a, b) for a, b in strips if b - a >= need]


def sides(line: Line, strip: tuple[float, float]) -> tuple[bool, bool]:
    """Does ``line`` have words wholly left of the strip, and wholly right of it?"""
    return any(w.x1 <= strip[0] + 0.5 for w in line.words), any(w.x0 >= strip[1] - 0.5 for w in line.words)


def two_sided(lines: list[Line], strip: tuple[float, float]) -> int:
    return sum(all(sides(line, strip)) for line in lines)


def seeds(lines: list[Line], unit: float) -> list[bool]:
    """Lines between the first and last line that has words on both sides of a strip that is free in a window of
    six lines, when at least four of the window's lines have them."""
    marked = [False] * len(lines)
    need = GUTTER * unit
    for at in range(max(1, len(lines) - WINDOW + 1)):
        window = lines[at:at + WINDOW]
        for strip in free_strips(window, need, 1 if len(window) >= WINDOW else 0):
            both = [k for k, line in enumerate(window) if all(sides(line, strip))]
            if len(both) >= SEED_ROWS:
                for k in range(at + both[0], at + both[-1] + 1):
                    marked[k] = True
                break
    return marked


def regions(lines: list[Line], marked: list[bool]) -> list[tuple[int, int]]:
    """Runs of marked lines, joined across one unmarked line: ``[first, last]`` line numbers."""
    found: list[list[int]] = []
    for at, flag in enumerate(marked):
        if not flag:
            continue
        if found and at - found[-1][1] <= 4:
            found[-1][1] = at
        else:
            found.append([at, at])
    return [(a, b) for a, b in found]


def region_columns(lines: list[Line], unit: float) -> list[tuple[float, float]]:
    """The strips between the columns of the lines of a region, left to right."""
    tolerate = max(1, len(lines) // 10)
    strips = free_strips(lines, GUTTER * unit, tolerate)
    return [s for s in strips if two_sided(lines, s) >= max(MIN_ROWS, 0.15 * len(lines))]


def narrows(line: Line, strips: list[tuple[float, float]], need: float) -> bool:
    """Does every strip keep a free stretch of ``need`` points when the words of ``line`` stand in it? A line that
    leaves the columns apart, with a cell that runs further into a gutter, still belongs to the table."""
    for a, b in strips:
        edge, best = a, 0.0
        for word in line.words:
            if word.x1 > a and word.x0 < b:
                best = max(best, word.x0 - edge)
                edge = max(edge, word.x1)
        if max(best, b - edge) < need:
            return False
    return True


def grow(lines: list[Line], first: int, last: int, strips: list[tuple[float, float]], unit: float) -> tuple[int, int]:
    """Take in the lines next to the region that stand in its columns: a header over the first row, a cell that
    wraps under the last. A line that leaves no room in a gutter ends the region. A line of the first column alone is taken
    in only when a line with cells in two columns follows it, so a caption or a stray word stays out."""
    def reach(step: int, at: int) -> int:
        best = at - step
        while 0 <= at < len(lines):
            line, near = lines[at], lines[at - step]
            gap = max(line.y0 - near.y1, near.y0 - line.y1)
            if gap > 2.0 * unit or not narrows(line, strips, GUTTER * unit):
                break
            if any(w.x0 >= strips[0][1] - 0.5 for w in line.words) or any(all(sides(line, s)) for s in strips):
                best = at
            at += step
        return best

    top = reach(-1, first - 1) if first else first
    bottom = reach(1, last + 1) if last + 1 < len(lines) else last
    return top, bottom


# --- drawn lines ---------------------------------------------------------------------------------------------------

RULE_DPI = 100
TOUCH = 3.0           # points: rules this close belong to one drawing


class Rule:
    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1


def parse_rules(rules: dict) -> tuple[list[Rule], list[Rule]]:
    """``"x y w h"`` strings at 100 DPI (``page_facts.find_rules``) as boxes in points: horizontal, vertical."""
    scale = 72 / RULE_DPI
    out = []
    for name in ("h", "v"):
        boxes = []
        for item in rules.get(name, ()):
            x, y, w, h = (int(v) * scale for v in item.split())
            boxes.append(Rule(x, y, x + w, y + h))
        out.append(boxes)
    return out[0], out[1]


def drawings(horizontal: list[Rule], vertical: list[Rule]) -> list[tuple[list[Rule], list[Rule]]]:
    """Rules that touch one another, as ``(horizontal, vertical)`` per drawing."""
    items = [(r, 0) for r in horizontal] + [(r, 1) for r in vertical]
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (a, _) in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j][0]
            if a.x0 - TOUCH <= b.x1 and b.x0 - TOUCH <= a.x1 and a.y0 - TOUCH <= b.y1 and b.y0 - TOUCH <= a.y1:
                parent[find(i)] = find(j)
    groups: dict[int, tuple[list[Rule], list[Rule]]] = {}
    for i, (rule, kind) in enumerate(items):
        groups.setdefault(find(i), ([], []))[kind].append(rule)
    return list(groups.values())


# --- rows and cells ------------------------------------------------------------------------------------------------

SUBLINE = 0.85     # a step under this many line heights puts two lines of one row at different heights
PADDED = 1.35      # a step this many times the tight line step is a gap between rows
PADDED_SHARE = 0.25
MAX_DRAWN_LINES = 20   # a space between rules that holds more lines than this is not one row: its rows are not drawn
DRAWN_ROWS = 3     # rules between the lines of a table before they are taken for its row lines


def line_cells(line: Line, boundaries: list[float]) -> list[list]:
    """The cells a line puts into the columns: ``[first, last, text, x0, y0, x1, y1]``, one per run of words."""
    cells: list[list] = []
    for run in line.segments():
        first, last = column_of(boundaries, run[0].x0), column_of(boundaries, run[-1].x1)
        piece = [first, last, " ".join(w.text for w in run), run[0].x0, line.y0, run[-1].x1, line.y1]
        if cells and cells[-1][1] >= first:   # two runs in one column are one cell
            before = cells[-1]
            before[1], before[2], before[5] = max(before[1], last), before[2] + " " + piece[2], piece[5]
        else:
            cells.append(piece)
    return cells


def column_of(boundaries: list[float], x: float) -> int:
    return sum(x > b for b in boundaries)


def goes_on(text: str) -> bool:
    """A cell that starts with a small letter or a mark that closes or joins ("/", ",", ")") continues the text above it."""
    return text[:1].islower() or text[:1] in "/,;:)"


def split_rows(lines: list[Line], cells: list[list[list]], cuts: list[float], ruled: bool) -> tuple[list[int], list[int]]:
    """The lines that begin a row, and the lines whose place cannot be told.

    A drawn rule between two lines ends a row. So does a step well over the tight step between lines when the table
    keeps space between its rows. A line with a tight step wraps the row above when its first cell goes on in small
    letters or when it starts in a later column than the row does. Otherwise a line of two cells begins a row and so
    does one that starts with a list mark, unless the table keeps space between its rows, where a line of two cells
    under a row is either its wrap or a row set tight, and is reported. A lone cell in that table is a wrapped label;
    in a table that does not keep space it may be a row of its own, and is reported. A table with
    three or more rules between its lines has its rows drawn, and so has one with drawn columns whose lines under
    the first rule all stand in one column: what lies between two rules is one row, whatever its cells hold."""
    steps = [lines[k].middle - lines[k - 1].middle for k in range(1, len(lines))]
    centred = [step < SUBLINE * max(lines[k].height, lines[k + 1].height) for k, step in enumerate(steps)]
    whole = [step for step, flag in zip(steps, centred) if not flag]   # a smaller step is a cell centred between two lines
    tight = sorted(whole)[len(whole) // 4] if whole else 0
    wide = [step > PADDED * tight for step in steps]
    padded = bool(whole) and sum(wide) >= PADDED_SHARE * len(whole)
    occupied = [{c for cell in row for c in range(cell[0], cell[1] + 1)} for row in cells]
    below = [k for k in range(len(lines)) if cuts and lines[k].middle > cuts[0]]
    bands = Counter(sum(y < lines[k].middle for y in cuts) for k in range(len(lines)))
    drawn = (len(cuts) >= DRAWN_ROWS and max(bands.values()) <= MAX_DRAWN_LINES
             or ruled and bool(cuts) and len(set().union(*(occupied[k] for k in below))) <= 1)
    starts, unclear = [0], []
    for k in range(1, len(lines)):
        if any(lines[k - 1].middle < y < lines[k].middle for y in cuts):
            starts.append(k)
        elif drawn:
            continue    # the rows are drawn: what lies between two rules is one row
        elif centred[k - 1]:
            continue
        elif wide[k - 1]:
            starts.append(k)
        elif is_marker(cells[k][0][2].split()[0]) and len(cells[k][0][2].split()) > 1 \
                and min(occupied[k]) <= min(occupied[starts[-1]]) \
                and (cells[k][0][0] == 0 or not goes_on(cells[k][0][2])):
            starts.append(k)    # "a." and "(2)" begin an item, but "a." inside a later column is a list in a cell
        elif goes_on(cells[k][0][2]):
            continue
        elif occupied[k] and min(occupied[k]) > min(occupied[starts[-1]]):
            continue
        elif len(cells[k]) >= 2 and not padded:
            starts.append(k)
        elif not padded or len(cells[k]) >= 2:
            unclear.append(k)
    return starts, unclear


def make_table(lines: list[Line], boundaries: list[float], cuts: list[float], box: tuple, ruled: bool) -> dict:
    """Rows and cells of ``lines`` between the column ``boundaries`` (x, ascending). ``unclear`` lists the lines
    whose row is a guess."""
    cells = [line_cells(line, boundaries) for line in lines]
    starts, unclear = split_rows(lines, cells, cuts, ruled)
    begin = set(starts)
    rows: list[dict[tuple[int, int], dict]] = []
    for k, found in enumerate(cells):
        fresh = {(first, last): {"text": text, "column": first, "colspan": last - first + 1, "rowspan": 1,
                                 "header": False, "box": [x0, y0, x1, y1]}
                 for first, last, text, x0, y0, x1, y1 in found}
        if rows and k not in begin:
            row = rows[-1]
            taken = {c for key in row for c in range(key[0], key[1] + 1)}
            if all(key in row or not taken.intersection(range(key[0], key[1] + 1)) for key in fresh):
                for key, cell in fresh.items():   # the cells of this line stand under cells of the row: they wrap
                    if key in row:
                        old = row[key]["box"]
                        row[key]["text"] += " " + cell["text"]
                        row[key]["box"] = [min(old[0], cell["box"][0]), min(old[1], cell["box"][1]),
                                           max(old[2], cell["box"][2]), max(old[3], cell["box"][3])]
                    else:
                        row[key] = cell
                continue
        rows.append(fresh)   # the first line, a line that begins a row, or one that cuts across the cells above
    return {"box": [round(v, 1) for v in box], "ruled": ruled, "columns": [round(b, 1) for b in boundaries],
            "column_count": len(boundaries) + 1,
            "rows": [sorted(row.values(), key=lambda c: c["column"]) for row in rows], "unclear": unclear,
            "lines": [{"text": line.text, "box": [round(v, 1) for v in (line.x0, line.y0, line.x1, line.y1)]}
                      for line in lines]}


# --- tables --------------------------------------------------------------------------------------------------------

def is_marker(text: str) -> bool:
    """One short token with a stop or a bracket, or a single letter: the mark of a list item ("a.", "(1)", "XXIV.")."""
    return len(text) <= 7 and " " not in text and (len(text) == 1 and text.isalpha() or any(not c.isalnum() for c in text))


def columns_used(table: dict) -> set[int]:
    return {cell["column"] for row in table["rows"] for cell in row}


ALIGNED = 0.6     # share of a column's cells that share an edge or a middle
TOLERANCE = 0.6   # lines heights: how far apart cells of one column may stand and still share it


def aligned_columns(table: dict) -> int:
    """How many columns keep their cells at one left edge, one right edge or one middle. The gaps that justified
    text leaves between its words do not: they fall in different places from line to line."""
    columns: dict[int, list[list[float]]] = {}
    for row in table["rows"]:
        for cell in row:
            columns.setdefault(cell["column"], []).append(cell["box"])
    found = 0
    for boxes in columns.values():
        tolerance = TOLERANCE * median(b[3] - b[1] for b in boxes)
        for edges in ([b[0] for b in boxes], [b[2] for b in boxes], [(b[0] + b[2]) / 2 for b in boxes]):
            at = median(edges)
            if sum(abs(e - at) <= tolerance for e in edges) >= ALIGNED * len(boxes):
                found += 1
                break
    return found


def is_justified(line: Line) -> bool:
    """A line of four words or more whose gaps are nearly all one width: text that is spread over the measure.
    The gaps of a table line are small inside a cell and wide between cells."""
    words = line.words
    if len(words) < 4:
        return False
    gaps = [b.x0 - a.x1 for a, b in zip(words, words[1:])]
    middle = median(gaps)
    return middle > JOIN * line.height and sum(abs(g - middle) <= 0.35 * middle for g in gaps) >= 0.75 * len(gaps)


def is_spread_text(lines: list[Line]) -> bool:
    """Do most of the lines of four words or more spread their words evenly: prose, not columns?"""
    long = [line for line in lines if len(line.words) >= 4]
    return len(long) >= 3 and sum(is_justified(line) for line in long) >= 0.5 * len(long)


def is_list_or_prose(table: dict) -> bool:
    """Not a table: a column of list marks beside one column of text, or too few rows with two cells in them.
    Without drawn lines a table also has three rows and columns, because two columns of text can be a list or prose."""
    cells: dict[int, list[str]] = {}
    for row in table["rows"]:
        for cell in row:
            cells.setdefault(cell["column"], []).append(cell["text"])
    content = [c for c, texts in cells.items() if not all(is_marker(t) for t in texts)]
    full = sum(sum(c["column"] in content for c in row) >= 2 for row in table["rows"])
    if table["ruled"]:   # drawn columns need no more than a header and a row
        return len(content) < 2 or full < 1 or len(table["rows"]) < 2
    return (len(content) < 2 or full < 2 or len(table["rows"]) < MIN_ROWS or table["column_count"] < 3
            or 2 * aligned_columns(table) < len(columns_used(table)))


def merge_positions(values: list[float], within: float) -> list[float]:
    merged: list[list[float]] = []
    for value in sorted(values):
        if merged and value - merged[-1][-1] <= within:
            merged[-1].append(value)
        else:
            merged.append([value])
    return [sum(group) / len(group) for group in merged]


def cuts_in(horizontal: list[Rule], x0: float, y0: float, x1: float, y1: float) -> list[float]:
    """The y of the drawn rules that run across at least half of ``x0..x1`` between ``y0`` and ``y1``."""
    return sorted((r.y0 + r.y1) / 2 for r in horizontal
                  if y0 + 3 < (r.y0 + r.y1) / 2 < y1 - 3 and min(r.x1, x1) - max(r.x0, x0) >= 0.5 * (x1 - x0))


def fits_columns(line: Line, boundaries: list[float]) -> bool:
    """A line with words in two columns that crosses no column boundary: the header of a table."""
    cells = line_cells(line, boundaries)
    return len(cells) >= 2 and all(first == last for first, last, *_ in cells)


def k_not_used(k: int, used: set) -> bool:
    return k not in used


def find_tables(words: list[Word], rules: dict | None = None) -> tuple[list[dict], list[dict]]:
    """The tables of a page, and the regions that look like one but whose rows or columns are not clear.

    ``rules`` is the page's ``"h"`` and ``"v"`` ruling lines (``page_facts.find_rules``)."""
    if len(words) < 2 * MIN_ROWS:
        return [], []
    lines = visual_lines(words)
    if len(lines) < MIN_ROWS:
        return [], []
    unit = median(line.height for line in lines)
    horizontal, vertical = parse_rules(rules or {})
    tables, doubts, used = [], [], set()

    def accept(table: dict, rows: range) -> None:
        if is_list_or_prose(table) or not table["ruled"] and is_spread_text([lines[k] for k in rows]):
            return
        if table.pop("unclear"):
            doubts.append({"reason": "table_rows_unclear", "box": table["box"]})
        else:
            for row in table["rows"]:
                for cell in row:
                    cell["box"] = [round(v, 1) for v in cell["box"]]
            tables.append(table)
        used.update(rows)

    for hs, vs in drawings(horizontal, vertical):
        if len(vs) < 2:
            continue
        box = (min(r.x0 for r in hs + vs), min(r.y0 for r in hs + vs), max(r.x1 for r in hs + vs), max(r.y1 for r in hs + vs))
        inside = [k for k, line in enumerate(lines) if box[1] - 2 <= line.middle <= box[3] + 2
                  and line.x1 >= box[0] - 2 and line.x0 <= box[2] + 2 and k not in used]
        if len(inside) < MIN_ROWS or inside[-1] - inside[0] + 1 != len(inside):
            continue
        height = box[3] - box[1]
        reach: dict[float, float] = {}
        for r in vs:
            x = (r.x0 + r.x1) / 2
            if box[0] + 3 < x < box[2] - 3:
                reach[x] = reach.get(x, 0) + r.y1 - r.y0
        near = merge_positions(list(reach), 4)
        boundaries = [x for x in near if sum(v for k, v in reach.items() if abs(k - x) <= 4) >= 0.4 * height]
        if boundaries:
            strips = [(b, b) for b in boundaries]
            first, last = inside[0], inside[-1]
            while first and lines[first - 1].y1 + 2.0 * unit >= lines[first].y0 and fits_columns(lines[first - 1], boundaries) \
                    and k_not_used(first - 1, used):
                first -= 1    # the header of a table whose header cells are filled in, which hides the rules around it
            part = lines[first:last + 1]
            box = (min(box[0], min(l.x0 for l in part)), min(box[1], part[0].y0), max(box[2], max(l.x1 for l in part)), box[3])
            accept(make_table(part, boundaries, cuts_in(hs, *box), box, True), range(first, last + 1))
    marked = seeds(lines, unit)
    marked = [flag and k not in used for k, flag in enumerate(marked)]
    grown: list[list[int]] = []
    for first, last in regions(lines, marked):
        strips = region_columns(lines[first:last + 1], unit)
        if not strips:
            continue
        first, last = grow(lines, first, last, strips, unit)
        if grown and first <= grown[-1][1] + 1:
            grown[-1][1] = max(grown[-1][1], last)
        else:
            grown.append([first, last])
    for first, last in grown:
        part = lines[first:last + 1]
        strips = region_columns(part, unit)
        if not strips or any(k in used for k in range(first, last + 1)):
            continue
        box = (min(l.x0 for l in part), min(l.y0 for l in part), max(l.x1 for l in part), max(l.y1 for l in part))
        accept(make_table(part, [(a + b) / 2 for a, b in strips], cuts_in(horizontal, *box), box, False),
               range(first, last + 1))
    return sorted(tables, key=lambda t: (t["box"][1], t["box"][0])), doubts


def candidate(boxes: list[tuple[float, float, float, float]], texts: list[str], rules: dict | None) -> dict | None:
    """The ``poppler_words`` reading of a page, from the word boxes and words of ``pdftotext -bbox-layout`` (in
    points) and the page's ruling lines; None when the page has no table and nothing that looks like one."""
    words = [Word(*box, text) for box, text in zip(boxes, texts)]
    tables, doubts = find_tables(words, rules)
    if not tables and not doubts:
        return None
    # a table beside a region that is not clear is left as printed too: half a table is worse than none
    return {"version": VERSION, "tables": [] if doubts else tables, "doubts": doubts}
