"""Remove page numbers, running headers and footers, and catchwords."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from statistics import median

from ..record import FURNITURE
from .geometry import Line, is_centred, solid
from .headings import HEAD, ROMAN_NUMBER, alike, heading, letters
from .lines import DOTTED, MARK


CONTENT = 0.5      # share of the nearby pages that print a line in mid-page: it is part of the text
REPEATED = 0.8    # share of the nearby pages that print a line in its place: a running header or footer
TOUCH = 1.5        # a line within this many usual gaps between lines of a line of the text stands in its flow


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


def _page_number_offsets(zones: dict[int, tuple[list[Line], list[Line]]]) -> tuple[dict[int, int], Counter]:
    """The difference between printed and PDF page numbers, and how often that difference appears."""
    number, offsets = {}, Counter()
    for n, zone in zones.items():
        for l in (*zone[0], *zone[1]):
            if match := re.fullmatch(r"[\W_]*(?:[IVXLCDM]+\s?[-–.]\s?)?(\d{1,4})[\W_]*(?:/\s*\d+[\W_]*)?", l.text):
                offset = number[id(l)] = int(match[1]) - n
                offsets[offset] += 1
    return number, offsets


def _strip_catchwords(lines: list[Line], following: list[Line]) -> list[Line]:
    """Take off the lines that repeat the next printed page's first words."""
    taken = []
    for l in lines[::-1]:   # one PDF page can hold the end of one printed page and the start of the next
        if l.table or l.pre or len(l.text) > 45 or not DOTTED.search(l.text):
            continue
        at = next(i for i, x in enumerate(lines) if x is l)
        words = solid(l.text).rstrip(".…")
        near = (lines[at + 1:] + following)[:6]
        if words and any(solid(x.text).startswith(words) for x in (near[:1] if not at else near)):   # the first line only repeats the next
            taken.append(lines.pop(at))
    if len(lines) < 2 or not following:
        return taken
    l, key = lines[-1], letters(lines[-1].text)
    left, right = min(x.x0 for x in lines), max(x.x1 for x in lines)
    if not key or l.table or len(l.text) > 45 or l.x0 < (left + right) / 2:
        return taken
    if (named := heading(l.text)) and (opens := heading(following[0].text)) and named != opens:
        return taken   # a heading left alone at the foot, and another opens the next page: not a catchword
    first = letters("".join(x.text for x in following[:2]))
    numbers = re.findall(r"\d+", l.text)   # a map coordinate ("124° 55' 15" BT") has three numbers of its own; a catchword one or two
    if len(numbers) >= 3 and not re.sub(r"\D", "", "".join(x.text for x in following[:2])).startswith("".join(numbers)):
        return taken
    if alike(first[:len(key)], key) or DOTTED.search(l.text) and key in first[:300]:
        taken.append(lines.pop())
    return taken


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
    number, offsets = _page_number_offsets(zones)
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
    for a, b in zip(order, [*order[1:], None]):
        lines, following = pages[a], pages[b][:6] if b else []
        removed[a].extend((l, "catchword_of_next_page") for l in _strip_catchwords(lines, following))
    return removed
