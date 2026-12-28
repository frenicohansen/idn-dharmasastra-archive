"""Facts about a page that only its PDF holds, stored beside the readings and never inside ``candidates``.

``page["pdf_facts_v1"]`` has, for every page:

- ``size``: ``"width height rotation"`` in points, from ``pdfinfo -box``.
- ``ink``: 192 digits, a 12 x 16 grid (columns across, rows down, row by row) of the ink outside every box we
  have text for. A digit is ``round(9 * sqrt(share))`` of the cell, so 0 is almost clean paper and 9 a cell that is
  mostly ink. Ink is a pixel darker than ``INK``. The outer 2% of the page is ignored and each text box grows by
  3 px at 100 DPI. Text boxes are the Indra line boxes of a page that has an Indra reading and the word boxes of
  the text layer.
- ``ink_all`` and ``ink_out``: the share of the page's inner area that is ink, and ink outside the text boxes.
- ``rules``: ``h`` and ``v``, the horizontal and vertical ruling lines as ``"x y w h"`` strings at 100 DPI, at most
  400 each. An empty list means the page was looked at and has none.
- ``words``, only when the page has a text layer: one string per printed line, ``"yMin yMax xMin xMax word ..."``
  in points with one decimal, in the order of ``pdftotext -bbox-layout``. An empty string starts a new block.
- ``ink_layer``, only with ``words``: the share of ink outside the word boxes alone. ``image_body`` reads it:
  a page is an image body when at least 80% of its ink and 0.5% of its area lie outside the word boxes.
  ``drawn_visual`` reads ``ink_out``: 0.7% of the area or more is a chart or a picture.

A file gets ``pdf_facts_v1`` with the Poppler version and the render DPI. A later version writes its own key and
leaves this one alone.
"""

from __future__ import annotations

import html
import math
import re
import subprocess
from pathlib import Path

from .sources import capture

VERSION = 1
KEY = f"pdf_facts_v{VERSION}"
DPI = 100
INK = 150             # a pixel darker than this is ink
RULE_INK = 190        # ruling lines are thin and anti-aliased, so they use a lighter threshold
GRID = (12, 16)       # columns, rows
MARGIN = 0.02
GROW = 3              # pixels at 100 DPI
MIN_RULE = 25         # pixels at 100 DPI, about ruled_tables' 36 px at 150 DPI; odd, so the kernels do not shift boxes
RULE_GAP = 7          # a gap this short inside a line is closed
MAX_RULE_THICKNESS = 6
MAX_RULES = 400
IMAGE_BODY_SHARE = 0.8    # share of a page's ink that lies outside its word boxes: a header over an image body
IMAGE_BODY_INK = 0.005    # and the least ink there, so that a nearly blank page is not flagged
UNVERIFIED_RASTER = 0.2   # one raster spans at least this much of both page axes
SPARSE_RASTER = 0.1       # a smaller raster warrants review when very little native layout is visible
SPARSE_LINES = 5
VISUAL_INK = 0.007         # share of the inner page that is ink outside every text box: a chart, a seal or a photograph
PAGE = re.compile(r'<page width="([\d.]+)" height="([\d.]+)"')
BLOCK = re.compile(r"<block\b")
LINE = re.compile(r'<line xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)"')
WORD = re.compile(r'<word xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)">(.*?)</word>')


# --- from Poppler's text output ------------------------------------------------------------------------------------

def poppler_version() -> str:
    """The version Poppler's tools print on stderr, for the file's record."""
    out = subprocess.run(["pdftotext", "-v"], capture_output=True, encoding="utf-8", timeout=30).stderr
    match = re.search(r"version\s+(\S+)", out)
    return match[1] if match else "unknown"


def page_sizes(pdfinfo: str) -> dict[int, str]:
    """``"width height rotation"`` by page number from ``pdfinfo -f 1 -l N -box``."""
    sizes = {int(n): [width, height] for n, width, height in re.findall(
        r"(?m)^Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", pdfinfo)}
    rotation = {int(n): turn for n, turn in re.findall(r"(?m)^Page\s+(\d+) rot:\s+(\d+)", pdfinfo)}
    return {n: f"{float(w):.1f} {float(h):.1f} {rotation.get(n, '0')}" for n, (w, h) in sizes.items()}


def parse_words(xhtml: str) -> dict[int, tuple[list[str], list[tuple[float, float, float, float]]]]:
    """Per page of ``pdftotext -bbox-layout`` output, counted from 1 in the order of the file: the line strings
    and the word boxes in points. An empty string starts a block."""
    pages = {}
    for number, part in enumerate(xhtml.split("</page>")[:-1], start=1):
        lines: list[str] = []
        boxes: list[tuple[float, float, float, float]] = []
        for block in BLOCK.split(part)[1:]:
            printed = []
            for line in re.split(r"<line\b", block)[1:]:
                text = "<line" + line
                head, words = LINE.match(text), WORD.findall(text)
                if head and words:
                    pieces = [f"{float(head[2]):.1f} {float(head[4]):.1f}"]
                    for x0, y0, x1, y1, word in words:
                        pieces.append(f"{float(x0):.1f} {float(x1):.1f} {html.unescape(word)}")
                        boxes.append((float(x0), float(y0), float(x1), float(y1)))
                    printed.append(" ".join(pieces))
            if printed:
                lines += ["", *printed]
        pages[number] = (lines, boxes)
    return pages


def read_words(pdf: Path, first: int, last: int) -> dict[int, tuple[list[str], list[tuple[float, float, float, float]]]]:
    """Words of pages ``first`` to ``last``, keyed by page number."""
    out = capture(["pdftotext", "-bbox-layout", "-f", str(first), "-l", str(last), str(pdf.resolve()), "-"], timeout=300)
    return {first + number - 1: value for number, value in parse_words(out).items()}


# --- from the pixels -----------------------------------------------------------------------------------------------

def digit(share: float) -> int:
    return min(9, int(round(9 * math.sqrt(share))))


def scaled(value: int, dpi: int, odd: bool = False) -> int:
    """A length of the 100 DPI definitions at ``dpi``, at least 1 and, when ``odd``, odd."""
    pixels = max(1, round(value * dpi / 100))
    return pixels + 1 - pixels % 2 if odd else pixels


def ink_facts(gray, boxes: list[tuple[float, float, float, float]], layer: list[tuple] | None = None,
              dpi: int = DPI) -> dict:
    """``ink``, ``ink_all``, ``ink_out`` and, with ``layer`` (word boxes), ``ink_layer`` for a gray page at ``dpi``.

    ``boxes`` and ``layer`` are text boxes in pixels of ``gray``."""
    import numpy as np

    grow = scaled(GROW, dpi)

    height, width = gray.shape
    top, left = round(height * MARGIN), round(width * MARGIN)
    inner = np.zeros(gray.shape, bool)
    inner[top:height - top, left:width - left] = True
    ink = (gray < INK) & inner
    area = max(int(inner.sum()), 1)

    def outside(rectangles):
        covered = np.zeros(gray.shape, bool)
        for x0, y0, x1, y1 in rectangles:
            covered[max(int(y0) - grow, 0):int(y1) + grow + 1, max(int(x0) - grow, 0):int(x1) + grow + 1] = True
        return ink & ~covered

    free = outside(boxes)
    columns, rows = GRID
    edges_x = np.linspace(left, width - left, columns + 1).astype(int)
    edges_y = np.linspace(top, height - top, rows + 1).astype(int)
    counts = np.add.reduceat(np.add.reduceat(free.astype(np.uint32), edges_y[:-1], axis=0), edges_x[:-1], axis=1)
    cells = np.outer(np.diff(edges_y), np.diff(edges_x))
    facts = {"ink": "".join(str(digit(share)) for share in (counts / np.maximum(cells, 1)).ravel()),
             "ink_all": round(float(ink.sum()) / area, 4), "ink_out": round(float(free.sum()) / area, 4)}
    if layer is not None:
        facts["ink_layer"] = round(float(outside(layer).sum()) / area, 4)
    return facts


def find_rules(gray, dpi: int = DPI) -> dict[str, list[str]]:
    """Horizontal and vertical ruling lines of a gray page at ``dpi`` as ``"x y w h"`` strings at 100 DPI."""
    import cv2
    import numpy as np

    mask = (gray < RULE_INK).astype(np.uint8) * 255
    length, gap, thick = scaled(MIN_RULE, dpi, odd=True), scaled(RULE_GAP, dpi, odd=True), scaled(MAX_RULE_THICKNESS, dpi)
    back = 100 / dpi
    rules = {}
    for name, kernel, close in (("h", (length, 1), (gap, 1)), ("v", (1, length), (1, gap))):
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel[::-1], np.uint8))
        joined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones(close[::-1], np.uint8))
        boxes = cv2.connectedComponentsWithStats(joined, connectivity=8)[2][1:]
        thin = boxes[:, 3] <= thick if name == "h" else boxes[:, 2] <= thick
        long = boxes[:, 2] >= length if name == "h" else boxes[:, 3] >= length
        kept = sorted(map(tuple, boxes[thin & long][:, :4].tolist()), key=lambda box: (box[1], box[0]))
        rules[name] = [" ".join(str(round(value * back)) for value in box) for box in kept[:MAX_RULES]]
    return rules


def page_facts(gray, size: str, words: tuple[list[str], list[tuple]] | None, indra_boxes: list[list[int]] | None,
               dpi: int = DPI) -> dict:
    """All facts of one page. ``gray`` is the page at ``dpi``, ``words`` its text layer as ``parse_words`` gives it,
    ``indra_boxes`` the ``[left, top, right, bottom]`` line boxes of its Indra reading at 300 DPI."""
    scale = dpi / 72
    layer = [(x0 * scale, y0 * scale, x1 * scale, y1 * scale) for x0, y0, x1, y1 in words[1]] if words else []
    reading = [(left * dpi / 300, top * dpi / 300, right * dpi / 300, bottom * dpi / 300)
               for left, top, right, bottom in indra_boxes or ()]
    facts = {"size": size, **ink_facts(gray, layer + reading, layer if layer else None, dpi)}
    facts["rules"] = find_rules(gray, dpi)
    if words and words[0]:
        facts["words"] = words[0]
    return facts


# --- reading the facts back ----------------------------------------------------------------------------------------

def image_body(page: dict) -> bool:
    """The text layer leaves a lot of ink unread: its body is probably an image, so Tier 1 cannot take the page."""
    facts = page.get(KEY)
    if not facts or "ink_layer" not in facts:
        return False
    return facts["ink_layer"] >= IMAGE_BODY_INK and facts["ink_layer"] >= IMAGE_BODY_SHARE * facts["ink_all"]


def unverified_image_body(page: dict) -> bool:
    """A legacy text layer over an appreciable raster has no pixel evidence to clear it."""
    raster = page.get("raster_axis_coverage") or 0
    if page.get(KEY) is not None or raster < SPARSE_RASTER:
        return False
    if raster >= UNVERIFIED_RASTER:
        return True
    layer = page["candidates"]["poppler"]["text"]
    return sum(bool(line.strip()) for line in layer.splitlines()) <= SPARSE_LINES


def image_body_remaining(page: dict) -> bool:
    """Even after OCR, at least half the image body's original ink is still outside text boxes."""
    return image_body(page) and page[KEY]["ink_out"] >= max(IMAGE_BODY_INK, page[KEY]["ink_layer"] / 2)


def drawn_visual(page: dict) -> bool:
    """The page carries ink that no text box covers, so it holds a chart or a picture that needs a crop.

    Indra labels no pictures, so this is how a chart without a printed title is found. A page without
    facts says nothing."""
    facts = page.get(KEY)
    return bool(facts) and facts["ink_out"] >= VISUAL_INK


def invalid_facts(facts: object) -> str | None:
    """Why ``facts`` is not a page's facts, or None."""
    if not isinstance(facts, dict) or not re.fullmatch(r"[\d.]+ [\d.]+ \d+", str(facts.get("size", ""))):
        return "has no size"
    if not re.fullmatch(r"[0-9]{%d}" % (GRID[0] * GRID[1]), str(facts.get("ink", ""))):
        return "has an invalid ink map"
    for key in ("ink_all", "ink_out", *(("ink_layer",) if "ink_layer" in facts else ())):
        if type(facts.get(key)) not in (int, float) or not 0 <= facts[key] <= 1:
            return f"has an invalid {key}"
    rules = facts.get("rules")
    if not (isinstance(rules, dict) and set(rules) == {"h", "v"} and all(
            isinstance(items, list) and len(items) <= MAX_RULES
            and all(isinstance(item, str) and re.fullmatch(r"\d+ \d+ \d+ \d+", item) for item in items)
            for items in rules.values())):
        return "has invalid rules"
    if "words" in facts and not (isinstance(facts["words"], list) and all(isinstance(line, str) for line in facts["words"])):
        return "has invalid words"
    if set(facts) - {"size", "ink", "ink_all", "ink_out", "ink_layer", "rules", "words"}:
        return "has unknown fields"
    return None
