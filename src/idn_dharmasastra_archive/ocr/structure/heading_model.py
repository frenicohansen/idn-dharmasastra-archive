"""CPU inference and page context for the legal heading classifier."""

from __future__ import annotations

from ..record import FURNITURE, INDRA
from .text import heading

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from importlib.resources import files
from importlib.resources.abc import Traversable
import json
from math import exp
from pathlib import Path
import re

KINDS = ("pasal", "bab", "bagian", "paragraf", "lampiran", "penjelasan")
NUMBERED = KINDS[:4]
ORDINALS = ("pertama", "kedua", "ketiga", "keempat", "kelima", "keenam", "ketujuh", "kedelapan",
            "kesembilan", "kesepuluh", "kesebelas", "keduabelas")
ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
ROMAN_NUMBER = re.compile(r"m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
DIGITS = re.compile(r"\d")
TOKENS = re.compile(r"[^\W_]+")
NUMBER_PREFIXES = {kind: re.compile(r"\s*".join(kind) + r"(?=\s|\d|$)", re.IGNORECASE) for kind in NUMBERED}


def clean(text: str) -> str:
    return " ".join(text.strip().split())


def numeral(text: str) -> int | None:
    value = text.casefold().replace(" ", "")
    if value.isdecimal() and len(value) <= 5:
        return int(value)
    if value in ORDINALS:
        return ORDINALS.index(value) + 1
    if value == "kesatu":
        return 1
    if value and ROMAN_NUMBER.fullmatch(value):
        digits = [ROMAN[c] for c in value]
        return digits[-1] + sum(a if a >= b else -a for a, b in zip(digits, digits[1:]))
    return None


def number_as_read(text: str) -> str:
    """Keep the printed token apart from a sequence inference."""
    words = text.split(maxsplit=2)
    if len(words) >= 2:
        token = words[1].strip(".:;,'\"[]()")
        if token.lower() == "ke" and len(words) == 3:
            return f"{token} {words[2].split()[0].rstrip('.')}"
        return token
    return ""


def printed_number(text: str, kind: str) -> str:
    """Find the number field when OCR split the heading word or fused a digit to it."""
    if prefix := NUMBER_PREFIXES[kind].match(text):
        text = kind + " " + text[prefix.end():].lstrip()
    return number_as_read(text)


def has_number_slot(text: str, kind: str) -> bool:
    """Accept corrupted identifiers while rejecting bare heading words and prose continuations."""
    tokens = TOKENS.findall(text)
    if not tokens:
        return False
    if any(c.isdecimal() for token in tokens[:2] for c in token):
        return True
    number = printed_number(text, kind) or (tokens[1] if len(tokens) > 1 else "")
    if number.casefold() == "ini":
        return False
    if numeral(number) is not None:
        return True
    if kind == "bagian":
        return len(number) >= 2 and len(tokens) <= 4
    return bool(number) and (len(number) == 1 or len(number) <= 6 and number.isupper())


@dataclass(slots=True)
class Row:
    page: int
    block: int
    line: int
    text: str
    label: str
    box: list | None
    confidence: float | None
    position: float
    width: float
    centre: float
    scan: bool
    exact: str | None
    number: int | None
    before: dict
    after: dict

    def bounds(self, kind: str) -> tuple[int | None, int | None]:
        return self.before.get(kind), self.after.get(kind)

    def implied(self, kind: str) -> int | None:
        previous, following = self.bounds(kind)
        if previous is not None and following == previous + 2:
            return previous + 1
        return None


AMENDMENT_TITLE = re.compile(r"\bperubahan(?:\s+(?:pertama|ke\w+))?\s+atas\b", re.IGNORECASE)


def exact_headings(page: dict) -> dict[tuple[int, int], tuple[str, int | None]]:
    """The lines the exact parser reads as headings: (block index, line) -> (kind, number). They anchor the sequences."""
    found = {}
    for index, block in enumerate(page.get("blocks", [])):
        if block["label"] == "Page-Footer":
            continue
        for line, text in enumerate(block["text"].splitlines(), 1):
            if exact := heading(text):
                found[index, line] = exact[0], numeral(exact[1])
    return found


def rows(pages: list[dict]) -> list[Row]:
    """Collect block lines with their actual OCR measurements and exact-heading neighbours."""
    data = []
    for page in pages:
        n = page["page"]
        if page["status"] == "failed":
            continue
        positions = defaultdict(list)
        for line in page.get("lines", []):
            if line.get("box"):
                positions[clean(line["text"])].append(line)
        blocks = page.get("blocks", [])
        body = [block["bbox"] for block in blocks if block.get("bbox") and block["label"] in {"Text", "List-Group"}]
        if not body:
            body = [line["box"] for matches in positions.values() for line in matches]
        left = min((b[0] for b in body), default=0)
        right = max((b[2] for b in body), default=1)
        bottom = max((b[3] for b in body), default=1)
        span = max(right - left, 1)
        confirmed = exact_headings(page)
        for index, block in enumerate(blocks):
            area = block.get("bbox")
            for i, raw in enumerate(block["text"].splitlines(), 1):
                title = clean(raw)
                if not title:
                    continue
                matches = positions[title]
                match = next((line for line in matches if not area or
                              area[1] - 9 <= (line["box"][1] + line["box"][3]) / 2 <= area[3] + 9), None)
                if match is not None:
                    matches.remove(match)
                box = match["box"] if match else area
                position = (box[1] + box[3]) / max(2 * bottom, 1) if box else 0.5
                width = (box[2] - box[0]) / span if box else 1
                centre = abs(box[0] + box[2] - left - right) / (2 * span) if box else 0.5
                kind, number = confirmed.get((index, i), (None, None))
                data.append(Row(n, index, i, title, block["label"], box, match.get("conf") if match else None,
                                position, width, centre, page.get("selected_engine") == INDRA,
                                kind, number, {}, {}))
    for backwards in (False, True):
        anchor = {}
        previous_page = None
        for row in reversed(data) if backwards else data:
            if previous_page is not None and abs(previous_page - row.page) > 1:
                anchor.clear()
            previous_page = row.page
            if row.exact in ("lampiran", "penjelasan"):
                anchor.clear()
            for outer, inner in (("bab", ("bagian", "paragraf")), ("bagian", ("paragraf",))):
                if row.exact == outer:
                    for kind in inner:
                        anchor.pop(kind, None)
            if backwards:
                row.after = anchor.copy()
            else:
                row.before = anchor.copy()
            if row.exact in NUMBERED:
                anchor[row.exact] = row.number
    return data


def features(row: Row, text: str) -> dict[str, float]:
    value = DIGITS.sub("0", text.casefold())
    marked = f"^{value}$"
    grams = {marked[i:i + size] for size in (2, 3, 4) for i in range(len(marked) - size + 1)}
    terms = dict.fromkeys(grams, 1.0)
    tokens = TOKENS.findall(value)
    if tokens:
        word = f"^{tokens[0]}$"
        terms.update((f"@prefix:{word[i:i + size]}", 1.0)
                     for size in (1, 2, 3) for i in range(len(word) - size + 1))
        if len(tokens) > 1:
            terms[f"@suffix:{tokens[1][:3]}"] = 1.0
    terms[f"@{row.label}"] = 1.0
    terms[f"@words:{min(len(text.split()), 12)}"] = 1.0
    terms["@upper"] = sum(c.isupper() for c in text) / max(1, sum(c.isalpha() for c in text))
    terms["@length"] = min(len(text), 120) / 120
    terms["@position"] = min(row.position, 1)
    terms["@width"] = min(row.width, 1)
    terms["@centre"] = min(row.centre * 2, 1)
    terms["@confidence"] = row.confidence if row.confidence is not None else -1.0
    number = numeral(number_as_read(text))
    for kind in NUMBERED:
        previous, following = row.bounds(kind)
        if row.implied(kind) is not None:
            terms[f"@gap:{kind}"] = 1.0
        if number is not None and previous is not None and number == previous + 1:
            terms[f"@next:{kind}"] = 1.0
        if number is not None and following is not None and number + 1 == following:
            terms[f"@prev:{kind}"] = 1.0
    return terms


def eligible(row: Row) -> bool:
    return (row.scan and row.box is not None and row.label not in {"Page-Footer", "Picture"}
            and 2 <= len(row.text) <= 120 and any(c.isalpha() for c in row.text))


class HeadingModel:
    requires_number_slot = False

    def __init__(self, path: Path | Traversable):
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("version") != 1 or data.get("classes") != [*KINDS, "none"]:
            raise ValueError(f"{path}: unsupported heading model format")
        self.sha256 = sha256(raw).hexdigest()
        self.weights = data["weights"]
        self.bias = data["bias"]
        self.thresholds = data["thresholds"]
        self.requires_number_slot = data.get("requires_number_slot", False)

    def score(self, row: Row) -> tuple[str, float]:
        scores = self.bias.copy()
        for term, value in features(row, row.text).items():
            for index, weight in self.weights.get(term, ()):
                scores[index] += value * weight
        best = max(range(len(scores)), key=scores.__getitem__)
        probability = 1 / sum(exp(score - scores[best]) for score in scores)
        return (*KINDS, "none")[best], probability

    def find(self, row: Row) -> tuple[str, dict] | None:
        if row.exact or not eligible(row):
            return None
        kind, score = self.score(row)
        if self.requires_number_slot and kind in NUMBERED and not has_number_slot(row.text, kind):
            return None
        if kind in self.thresholds and score >= self.thresholds[kind]:
            return kind, {"reason": "heading_found_by_model", "score": round(score, 6),
                          "number_implied_by_sequence": row.implied(kind)}
        return None


def model_reading(row: Row, model: HeadingModel) -> tuple[str, int | None] | None:
    """The heading kind and number a line reads as, from the exact parser or else the model's best class."""
    if row.exact:
        return row.exact, row.number
    if not eligible(row):
        return None
    kind, _ = model.score(row)
    if kind == "none":
        return None
    return kind, numeral(printed_number(row.text, kind)) if kind in NUMBERED else None


def is_catchword(row: Row, kind: str, body: dict[int, list[Row]], model: HeadingModel) -> bool:
    """The last text line of a page that repeats a heading the next page opens with.

    "Opens" is the next page's first three text lines, so a letterhead above the heading does not hide
    it. The opening's reading may itself be garbled, so only kind and number are compared, and a number
    either side could not read matches. Layout decides, not spelling: a printed catchword is often
    misread more than the heading it announces.
    """
    lines, following = body.get(row.page), body.get(row.page + 1)
    if not lines or lines[-1] is not row or not following:
        return False
    number = numeral(printed_number(row.text, kind)) if kind in NUMBERED else None
    for line in following[:3]:
        if (opening := model_reading(line, model)) and opening[0] == kind and (
                number is None or opening[1] is None or number == opening[1]):
            return True
    return False


def model_headings(pages: list[dict], model: HeadingModel, amends: bool | None = None) -> dict:
    """Headings only the model sees. ``amends`` is what the regulation's facts say; unknown reads the title."""
    found = {}
    if not any(page.get("selected_engine") == INDRA for page in pages):
        return found
    if amends is None:
        title = " ".join(block["text"] for block in pages[0].get("blocks", []))
        amends = AMENDMENT_TITLE.search(title.casefold().partition("menimbang")[0][:1600]) is not None
    data = rows(pages)
    body = defaultdict(list)   # the text lines of each page, without header, footer, page number and stray marks
    for row in data:
        if row.label not in FURNITURE and sum(c.isalpha() for c in row.text) >= 3:
            body[row.page].append(row)
    for row in data:
        if row.label != "Page-Header" and (result := model.find(row)):
            kind, review = result
            # Number sequences in amendment quotations belong to the cited law.
            if not (amends and kind in NUMBERED) and not is_catchword(row, kind, body, model):
                found.setdefault((row.page, row.block), []).append((row, kind, review))
    return found


def mark_possible_missed_headings(pages: list[dict], model: HeadingModel, amends: bool | None = None) -> None:
    """Put the lines the model proposes on their page, and leave the text alone.

    Each page gets ``possible_missed_headings``: kind, score, the block and line, the line as read, and the number
    the neighbouring exact headings imply (None when they imply none).
    """
    by_page = {page["page"]: page for page in pages}
    for page in pages:
        page["possible_missed_headings"] = []
    for (n, index), proposals in model_headings(pages, model, amends).items():
        block_id = by_page[n]["blocks"][index]["id"]
        by_page[n]["possible_missed_headings"] += [
            {"kind": kind, "score": review["score"], "block_id": block_id, "line": row.line, "text": row.text,
             "number_implied_by_sequence": review["number_implied_by_sequence"]}
            for row, kind, review in sorted(proposals, key=lambda hit: hit[0].line)]


@cache
def packaged() -> HeadingModel:
    """The one model that ships with the code: round 3, cut 0.93150701 for every kind."""
    return HeadingModel(files("idn_dharmasastra_archive.ocr").joinpath("data", "heading_model.json"))
