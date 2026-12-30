"""Line coordinates and whitespace shared by the structure modules."""

from __future__ import annotations


def squash(text: str) -> str:
    return " ".join(text.split())


def solid(text: str) -> str:
    return "".join(text.split())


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


def column(line: Line) -> float:
    """How far apart two marks may stand and still share a column: a text layer counts characters."""
    return 1.5 if line.height == 1 else 0.75 * line.height


def is_centred(l: Line, left: float, right: float, off: float = 0.08) -> bool:
    """Is the line in the middle of the text, off it by ``off`` of the width at most?"""
    wide = right - left
    return (abs((l.x0 + l.x1) / 2 - (left + right) / 2) <= wide * off
            and l.x0 - left > wide * 0.08 and right - l.x1 > wide * 0.04)
