"""The turn of a page: what Indra reports, what the stored line boxes point at, and when a GPU render is turned upright.

Indra turns a sideways or upside-down page by itself before it reads (``Page.rotation``, degrees the content was
turned counter-clockwise, undone before reading) and straightens a small tilt (``Page.skew``). Its boxes are in the
frame it read in, so a record keeps boxes that do not fit the page as it lies in the PDF. ``report`` takes the two
numbers from an Indra page; ``derive`` finds the quarter turn of a stored reading from the page render and the boxes.

``Orientation`` is what the record keeps under ``page["orientation"]``. The GPU render is turned only on clear
evidence (``gpu_turn``): vertical Japanese or Chinese pages look turned to Indra too, and a wrong turn would hand
LightOnOCR a sideways page. No word is read: the evidence is the geometry of the boxes and the share of Latin letters.

``numpy`` and ``cv2`` are imported where used, so the module loads with the standard library only.
"""

from __future__ import annotations

from .indra_worker import LATIN_LETTERS, LATIN_SHARE, MIN_CONF, latin_share  # noqa: F401  (the worker keeps them: it runs without this package)

INK_MARGIN = 1.25      # the turned frame's ink in the boxes is at least this times the next best frame's
EDGE = 1.02            # a box may end this far over the page's width or height: Indra straightens a small tilt first


def report(page) -> dict:
    """The orientation an Indra page reports."""
    return {"rotation": int(page.rotation), "skew": float(page.skew), "vertical": bool(page.vertical), "by": "indra"}


def invalid(value: object) -> str | None:
    """Why ``value`` cannot be stored as ``page["orientation"]``, or None."""
    if not isinstance(value, dict) or set(value) != {"rotation", "skew", "vertical", "by"}:
        return "is not an orientation"
    if value["rotation"] not in (0, 90, 180, 270) or isinstance(value["rotation"], bool):
        return "has a rotation that is not a quarter turn"
    if value["by"] not in ("indra", "boxes"):
        return "names an unknown source"
    if value["skew"] is not None and not isinstance(value["skew"], (int, float)):
        return "has a skew that is not a number"
    if value["vertical"] is not None and not isinstance(value["vertical"], bool):
        return "has a vertical flag that is not true or false"
    return None


def box_ink(gray, boxes) -> float:
    """The share of dark pixels inside the boxes. Text lines hold ink where the page's own frame is."""
    import numpy

    high, wide = gray.shape[:2]
    dark = (gray < min(180, numpy.percentile(gray, 10) + 60)).astype(numpy.float32)
    table = numpy.pad(dark.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ink = area = 0.0
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(wide, int(x1)), min(high, int(y1))
        if x1 > x0 and y1 > y0:
            ink += table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]
            area += (x1 - x0) * (y1 - y0)
    return ink / area if area else 0.0


def fitting_turns(gray, lines: list[dict]) -> list[int]:
    """The quarter turns whose frame holds the line boxes. A frame whose edge they run over is not the one they were
    made in, however dark the page is under the rest. All four when they fit none."""
    high, wide = gray.shape[:2]
    boxes = [line["box"] for line in lines if len(line.get("box") or ()) == 4]
    right, bottom = (max((box[side] for box in boxes), default=0) for side in (2, 3))
    fits = [right <= x * EDGE and bottom <= y * EDGE for x, y in ((wide, high), (high, wide))] * 2
    return [turns for turns in range(4) if fits[turns]] or [0, 1, 2, 3]


def quarter_turns(gray, lines: list[dict]) -> tuple[int, float]:
    """The quarter turns (0 to 3, clockwise) that bring a page as it lies to the frame its line boxes were made in,
    and how much more ink the boxes hold there than in the next best frame (1.0 when no frame is better).

    Only ``fitting_turns`` count. Judged on a quarter-size copy of the page."""
    import cv2
    import numpy

    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    boxes = [[value / 4 for value in line["box"]] for line in lines if len(line.get("box") or ()) == 4]
    fits = fitting_turns(gray, lines)
    scores = [box_ink(numpy.rot90(small, -turns), boxes) if turns in fits else 0.0 for turns in range(4)]
    best = int(numpy.argmax(scores))
    rest = max(score for turns, score in enumerate(scores) if turns != best)
    return best, (scores[best] / rest if rest else float("inf"))


def derive(gray, lines: list[dict]) -> dict:
    """What the boxes of a stored reading say of the page's turn, from the render alone. Skew and the vertical flag
    are not known. A turn is named only when the boxes hold clearly the most ink in that frame; it is a pointer for
    Indra to confirm, not a result (on 1 of 308 upright pages a show-through page pointed at a quarter turn)."""
    turns, margin = quarter_turns(gray, lines)
    return {"rotation": 90 * turns if margin >= INK_MARGIN else 0, "skew": None, "vertical": None, "by": "boxes"}


def gpu_turn(orientation: dict | None, gray, lines: list[dict]) -> int:
    """Degrees to turn the page image clockwise to make it upright for the GPU reader, 0 when it is not clearly needed.

    All of these must hold: the orientation is not vertical and names a turn; the boxes hold clearly the most ink in
    that same quarter-turned frame (so Indra's number matches the page); the reading is Latin script, long enough and
    read with confidence (a vertical Japanese page is turned by Indra and read as noise, which fails here)."""
    if not orientation or orientation["vertical"] or not orientation["rotation"] or not lines:
        return 0
    turns, margin = quarter_turns(gray, lines)
    if 90 * turns != orientation["rotation"] or margin < INK_MARGIN:
        return 0
    share, latin = latin_share("".join(line["text"] for line in lines))
    conf = sum(line.get("conf", 0.0) for line in lines) / len(lines)
    return orientation["rotation"] if share >= LATIN_SHARE and latin >= LATIN_LETTERS and conf >= MIN_CONF else 0
