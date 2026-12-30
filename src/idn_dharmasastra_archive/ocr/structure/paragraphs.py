"""Join printed lines into paragraphs and track paragraph margins."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from statistics import median

from .geometry import Line, is_centred
from .headings import heading, letters, misread_numbered
from .lines import DOTTED, MARK, script


UNSPACED = {"CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC"}   # Unicode names of scripts without word spaces
CLAUSE = re.compile(r"\(\s*(\d{1,3})[a-z]?\s*\)\s*(?=\S)")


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


def right_margin(body: list[Line]) -> float:
    ends = sorted(l.x1 for l in body)
    return ends[int(len(ends) * 0.9)] if len(ends) > 3 else ends[-1]   # a caption in small print may run past it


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


def _heading_lookahead(pages: dict[int, list[Line]]) -> tuple[dict, dict]:
    """The clean heading at each line and the next clean article number after it."""
    strict, next_article = {}, {}
    ordered = [l for n in sorted(pages) for l in pages[n] if not l.table and not l.pre]
    ahead = None
    for l in reversed(ordered):
        strict[id(l)] = found = heading(l.text)
        next_article[id(l)] = ahead
        if found and found[0] == "pasal" and found[1].isdigit():
            ahead = int(found[1])
    return strict, next_article


def _append_joined_line(paragraph: list, l: Line, n: int, joiner: Joiner) -> None:
    """Extend the active paragraph, tracking its hanging indent and last printed line."""
    _, segments, first = paragraph
    page, text = segments[-1]
    if re.search(r"[^\W\d_]-$", text):
        text = joiner.join(text, l.text, n)
    elif not (script(text[-1:]) in UNSPACED and script(l.text[:1]) in UNSPACED):
        text += " "
    segments[-1] = page, text
    if len(segments) == 1 and first.page == n:
        first.hang = l.x0
    first.last = l
    segments.append((n, l.text))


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
    strict, next_article = _heading_lookahead(pages)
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
                _append_joined_line(out[-1], l, n, joiner)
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
