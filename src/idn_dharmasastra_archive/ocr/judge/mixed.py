"""The mixed reader for laws before ``YEAR_BEFORE``: which pages it reads, and which of its words a page takes.

The rule was frozen before it was tested on 50 pages of 50 laws (`.work/indra-finetune/combine/FROZEN-old.json`).
A page of such a law whose Indra reading is Indonesian is read once more with a recognizer that mixes the stock
one with one trained on old scans, and both readings take the edits of the guided reading. The page then takes the
mixed words by line, and only where all of these hold:

* the stock line has text, the mixed line is read with a higher confidence, and both have the same number of words;
* a word whose digits the mixed reading changes stays as stock has it, and its line is noted as disputed. The
  other changed words of that line are taken.

The words that differ from the raw Indra reading, in the form of the guided edits, are what the page shows.
"""

from __future__ import annotations

from ..record import INDRA, MIXED
from . import language

YEAR_BEFORE = 1973   # laws of an earlier year; 1973 to 1998 are still being tested
LANGUAGE = "id"      # the language label of the raw reading's lines; any other label, "undetermined" too, keeps stock
RECOGNIZER_SHA256 = "88a80b802149af0b429c5b855723e0b8e1c78b548d6ad12e7d94c141992d54d6"
MATCH = 0.5          # two lines are the same line when their boxes overlap this much (intersection over union)


def covered(page: dict, year: int) -> bool:
    """A page of an early law that shows its Indra reading."""
    reading = page["candidates"].get(INDRA)
    return year < YEAR_BEFORE and page["selected_engine"] == INDRA and bool(reading and reading.get("lines"))


def disputed(page: dict) -> list[dict]:
    """The lines of a page that shows its Indra reading where the mixed reading read other digits and stock's stayed."""
    if page["selected_engine"] != INDRA:
        return []
    return (page["candidates"].get(MIXED) or {}).get("disputed", [])


def page_label(reading: dict) -> str:
    return language.packaged().page("\n".join(line["text"] for line in reading["lines"]))


def wants(page: dict, year: int, lm_sha256: str) -> bool:
    """Whether the page is read with the mixed recognizer: it is covered, its language is Indonesian, and it has
    no mixed reading made with this recognizer and this language model."""
    if not covered(page, year):
        return False
    have = page["candidates"].get(MIXED)
    if have and have.get("recognizer_sha256") == RECOGNIZER_SHA256 and have.get("model_sha256") == lm_sha256:
        return False
    return page_label(page["candidates"][INDRA]) == LANGUAGE


def overlap(a: list, b: list) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inside = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inside
    return inside / union if union > 0 else 0


def matches(stock: list[dict], mixed: list[dict]) -> dict[int, int]:
    """The line of the mixed reading for each line of stock: the best overlaps first, each line used once."""
    found = sorted(((overlap(a["box"], b["box"]), i, j) for i, a in enumerate(stock) for j, b in enumerate(mixed)),
                   reverse=True)
    taken, paired = set(), {}
    for share, i, j in found:
        if share < MATCH:
            break
        if i not in paired and j not in taken:
            paired[i] = j
            taken.add(j)
    return paired


def digits(word: str) -> str:
    return "".join(char for char in word if char.isdigit())


def keep_digits(stock: str, mixed: str) -> tuple[str, list[list[str]]]:
    """``mixed`` where the digits of a word are the same; the words where they are not stay as stock has them and
    are returned as ``[stock word, mixed word]``."""
    words, disputed = [], []
    for old, new in zip(stock.split(), mixed.split()):
        if old != new and digits(old) != digits(new):
            words.append(old)
            disputed.append([old, new])
        else:
            words.append(new)
    return " ".join(words), disputed


def combine(stock: list[dict], mixed: list[dict]) -> tuple[list[str], list[dict]]:
    """The text of each line of ``stock`` once the mixed words are taken, and the disputed lines.

    Both readings are the lines (``text``, ``conf``, ``box``) of a reading with the guided edits written in."""
    paired, texts, disputed = matches(stock, mixed), [], []
    for number, line in enumerate(stock):
        text, other = line["text"], mixed[paired[number]] if number in paired else None
        if (other is not None and other["text"] != text and text.strip() and other["conf"] > line["conf"]
                and len(text.split()) == len(other["text"].split())):
            taken, words = keep_digits(text, other["text"])
            if words:
                disputed.append({"line": number, "box": line["box"], "stock": text, "mixed": other["text"],
                                 "words": words})
            text = taken
        texts.append(text)
    return texts, disputed


def edits(raw: list[dict], texts: list[str]) -> list[dict]:
    """The words of ``texts`` that the raw lines print otherwise, as guided edits: the line, the word of the line,
    the box, the raw word as ``old`` and the shown word as ``new``."""
    found = []
    for number, (line, text) in enumerate(zip(raw, texts)):
        if text == line["text"]:
            continue
        old, new = line["text"].split(), text.split()
        if len(old) != len(new):
            continue
        found += [{"line": number, "token": at, "box": line["box"], "old": was, "new": now}
                  for at, (was, now) in enumerate(zip(old, new)) if was != now]
    return found
