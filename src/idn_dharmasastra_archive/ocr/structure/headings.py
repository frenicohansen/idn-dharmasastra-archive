"""Recognize printed headings and recover gaps in their numbering."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from difflib import SequenceMatcher
from functools import lru_cache

from .geometry import Line, column, solid, squash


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


def letters(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalpha())


@lru_cache(maxsize=100_000)   # the same few header lines are compared on every page
def alike(a: str, b: str) -> bool:
    match = SequenceMatcher(None, a, b, autojunk=False)
    return a == b or match.quick_ratio() >= 0.75 and match.ratio() >= 0.75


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


def numeral(number: str) -> int | None:
    """The value of a number in digits or Roman numerals: "IV" is 4, "12" 12; None for a word ("Kedua") or "3a"."""
    value = number.casefold()
    if value.isdecimal() and len(value) <= 5:
        return int(value)
    if not value or not ROMAN_NUMBER.fullmatch(value):
        return None
    digits = [ROMAN[c] for c in value]
    return digits[-1] + sum(a if a >= b else -a for a, b in zip(digits, digits[1:]))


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
