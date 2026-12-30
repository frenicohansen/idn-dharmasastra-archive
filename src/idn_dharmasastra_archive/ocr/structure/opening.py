"""Find labelled blocks and their items before the first heading."""

from __future__ import annotations

import re
from collections import defaultdict

from .geometry import Line, column, is_centred
from .lines import MARK, follows, item, place


# "Menimbang : a. bahwa", "Mengingat pula :": the left column of the opening, one or two words, the first in
# capitals, and a colon. The word is not read; the colon and the place make the label.
LABEL = re.compile(r"([^\W\d_]+(?: [^\W\d_]+)?)\s*:(?:\s*[:;.])*\s*")   # "Menimbang : : a.": a sign read twice
BARE = re.compile(r"([a-z]|\d{1,2}) (?=\S)")   # a list mark whose sign was lost: "d bahwa"
OPENING = 5   # pages an opening may run over before the first heading
BLOCK = "pembuka"   # a labelled block of the opening; its level puts it under the file and over its items
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def _opening_rows(found: list[list]) -> list[tuple]:
    """The first and last printed rows of paragraphs, and all rows of layout blocks."""
    rows = []   # paragraph, row, kind, text, where its words start, line
    for at, (kind, segments, line) in enumerate(found):
        if kind == "pre":
            for row, (page, raw) in enumerate(segments):
                indent = len(raw) - len(raw.lstrip())
                rows.append((at, row, kind, raw, indent, Line(raw, indent, 0, len(raw.rstrip()), 1, page)))
        elif line:   # a picture hint and an unread page hold no printed line
            rows.append((at, 0, kind, segments[0][1], 0, line))
            if kind == "p" and line.last:   # its last printed line, which may belong to the next row
                raw = segments[-1][1]
                rows.append((at, len(segments) - 1, "last", raw, len(raw) - len(raw.lstrip()), line.last))
    return rows


def _opening_label(printed_row: tuple, width: float, waiting_for_text: bool,
                   later_marks: list) -> tuple[str, int] | None:
    """Read the label and the offset just after it, including labels with a lost colon."""
    _, _, _, text, base, line = printed_row
    if (printed := LABEL.match(text, base)) and printed[1][0].isupper() and (
            not text[printed.end():][:1].isdigit() or MARK.match(text, printed.end())):   # not "NOMOR : 17 TAHUN"
        return printed[1], printed.end()
    if waiting_for_text:
        return None   # the text under a label alone on its line
    if WORD.fullmatch(lone := text[base:].strip()) and lone[0].isupper() and not lone.isupper():
        return lone, len(text)   # "Menetapkan" alone on its line, its colon lost
    if (word := re.compile(r"([^\W\d_]+) ?[^\w\s]? ").match(text, base)) and word[1][0].isupper():
        inner, after = MARK.match(text, word.end()), next((m for m in later_marks if m), None)
        listed = inner and after and item(inner[1])[1] in ("a", "1") and item(after[1])[0] == item(inner[1])[0] \
            and follows(item(inner[1])[1], item(after[1])[1])
        if listed or not word[1].isupper() and line.hang is not None and line.hang - line.x0 >= 0.15 * width:
            return word[1], word.end()
    return None


def opening(found: list[list]) -> dict[int, list[tuple]]:
    """Find labelled blocks before the first heading and the list items that hang beside them.

    Events by paragraph are ("close", row, offset), ("block", row, offset, label), and
    ("item", row, offset, mark, line or None). Offsets are into printed lines. An empty
    event list means the paragraph holds a mark that is no item.
    """
    head = next((at for at, (kind, _, _) in enumerate(found) if isinstance(kind, tuple)), None)
    if head is None or found[head][1][0][0] > found[0][1][0][0] + OPENING:
        return {}   # no heading follows soon: an annex or a treaty without the six headings, not an opening
    rows = _opening_rows(found[:head])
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

    for index, printed_row in enumerate(rows):
        at, row, kind, text, base, line = printed_row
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
            if named := _opening_label(printed_row, right - left, bool(label and label[1]), marks[index + 1:]):
                name, behind = named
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
