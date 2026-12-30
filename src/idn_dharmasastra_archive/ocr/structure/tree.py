"""Place headings, list items and amending points in the citation tree."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from itertools import islice

from .headings import numeral
from .lines import follows, place
from .opening import BLOCK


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
