"""Find the beginning of a copy and follow the printed lines of its column."""

from dataclasses import dataclass, replace
from functools import cache, lru_cache
import json
import math
import re
from pathlib import Path
from difflib import SequenceMatcher
from statistics import median
import unicodedata
from zlib import crc32

from ..structure.geometry import Line
from ..structure.headings import heading
from ..structure.lines import MARK, likely_picture

MODEL = Path(__file__).with_name("certification_weights.json")
SIZE = 32768
DIGITS = re.compile(r"[0-9]+")
YEAR = re.compile(r"(?<![0-9])(?:18|19|20)[0-9]{2}(?![0-9])")
DATE = re.compile(
    r"(?<![0-9])(?:0?[1-9]|[12][0-9]|3[01])(?:\s+[A-Za-zÀ-ž]{3,15}\s+|"
    r"\s*[-/.–]\s*(?:0?[1-9]|1[0-2])\s*[-/.–]\s*)(?:18|19|20)[0-9]{2}(?![0-9])"
)
COLUMNS = re.compile(r"\S\s{5,}\S")
WEB = re.compile(r"[A-Za-z]{2,}(?:\.[A-Za-z]{2,}){2,}")
BLANK = re.compile(r"…|\.{3}|\.(?: \.){2}")   # a model form leaves its date or number as dots
UNDATED_MINIMUM = 5.0   # a page that prints no closing needs a surer opening than a signed one
OPENING = 70   # an opening on a page without a closing is a short line with its own continuation
STRETCH = 1.4   # a line this much wider than its own characters hold two columns


@dataclass(frozen=True)
class Page:
    rows: list
    width: float
    unit: float
    dates: tuple[int, ...]
    gazettes: tuple[int, ...]
    pitch: float = 0.0
    undated: bool = False


def dated(text):
    words = text.split()
    return (
        3 <= len(words) <= 13
        and DATE.search(text) is not None
        and not (text.isupper() and len(words) <= 5 and sum(word.isdigit() for word in words) >= 2)
    )


def staff(text):
    digits = DIGITS.findall(text)
    return 15 <= sum(map(len, digits)) <= 22 and any(len(run) >= 6 for run in digits)


def gazette(text):
    words = text.split()
    nums = DIGITS.findall(text)
    if not nums or len(words) < 3 or staff(text) or not text.isupper():
        return False
    return (
        len(words) >= 5
        and (YEAR.search(text) is not None or any(len(n) <= 4 for n in nums))
        or len(words) <= 6
        and YEAR.search(text) is not None
        and len(nums) <= 4
        and not dated(text)
    )


def registrar(text):
    digits = DIGITS.findall(text)
    return (
        not staff(text)
        and bool(digits)
        and (
            (len(digits) >= 2 and bool(YEAR.search(text)) and ("/" in text or text.isupper()))
            or len(digits) >= 3
            and sum(map(len, digits)) < 15
            and sum(text.count(c) for c in "./:") >= 2
        )
    )


def signed(rows):
    """Locate a date with a nearby signature or gazette-shaped cluster."""
    if not rows:
        return Page(rows, 1.0, 1.0, (), ())
    unit = median(max(1, l[4] - l[2]) for l in rows)
    pitch = median([(l[3] - l[1]) / len(l[0]) for l in rows if len(l[0]) >= 12 and not l[6]] or [0.0])
    width = max(l[3] for l in rows) - min(l[1] for l in rows) or 1
    gazettes = tuple(i for i, row in enumerate(rows) if gazette(row[0]))
    marks = []
    for i, l in enumerate(rows):
        if l[6] or l[7] or gazette(l[0]) or not dated(l[0]) or len(rows) - i > 38:
            continue
        close = [
            r
            for r in rows[i + 1 : i + 10]
            if not r[6]
            and not heading(r[0])
            and len(r[0].split()) <= 11
            and r[2] - l[4] <= unit * 22
            and r[3] - r[1] <= width * 0.90
        ]
        capitals = sum(r[0].isupper() and len(r[0]) >= 5 and any(c.isalpha() for c in r[0]) for r in close)
        later_gazette = any(i < g <= i + 23 for g in gazettes)
        signature = any(
            2 <= len(r[0].split()) <= 8
            and r[0].isupper()
            and overlap(l, r) >= 0.20
            and not any(c.isdigit() for c in r[0])
            for r in close
        )
        if (capitals >= 2 and signature) or (capitals >= 1 and later_gazette):
            marks.append(i)
    return Page(rows, width, unit, tuple(marks), gazettes, pitch)


def overlap(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def distance(a, b):
    return max(0, b[2] - a[4])


def width(row):
    return row[3] - row[1]


def key(namespace, value):
    return crc32(value.encode("utf-8"), namespace) & (SIZE - 1)


@lru_cache(maxsize=16384)
def text_features(text, offset):
    text = unicodedata.normalize("NFKC", text.casefold()[:96])
    text = "^" + DIGITS.sub("0", text) + "$"
    widths = (2, 3, 4, 5) if offset == 0 else (3, 4)
    grams = {text[j : j + n] for n in widths for j in range(len(text) - n + 1)}
    weight = (3.1 if offset == 0 else 1.35 if offset == 1 else 0.82) / math.sqrt(max(1, len(grams)))
    return tuple((key(51 + offset, g), weight) for g in sorted(grams))


def follow(i, layout):
    row = layout.rows[i]
    tail = layout.rows[i + 1 : i + 8]
    return [
        l
        for l in tail
        if distance(row, l) <= layout.unit * 9
        and overlap(row, l) >= 0.35
        and not dated(l[0])
        and not gazette(l[0])
        and not heading(l[0])
    ][:2]


def features(i, layout, reader):
    """Score the opening as a window with its short, overlapping continuation lines."""
    row = layout.rows[i]
    text, _, y0, _, y1, label, _, pre, raw = row
    count = len(layout.rows)
    ahead = follow(i, layout)
    previous = layout.rows[max(0, i - 4) : i]
    behind = next((l for l in reversed(previous) if overlap(l, row) >= 0.32), None)
    yield 0, 1.0
    ratios = (
        min(i, 24) / 24,
        min(count - i - 1, 18) / 18,
        width(row) / layout.width,
        min((y1 - y0) / layout.unit, 3) / 3,
        min(len(text), 95) / 95,
        min(sum(c.isdigit() for c in text), 20) / 20,
        sum(c.isupper() for c in text) / max(len(text), 1),
        float(COLUMNS.search(raw) is not None),
        float(pre),
        0.5 * len(ahead),
        float(any(k < i for k in layout.gazettes)),
        float(any(k < i for k in layout.dates)),
    )
    for n, value in enumerate(ratios, 1):
        yield n, value
        yield key(96, f"{n}:{int(value * 8)}"), 0.45
    yield key(97, reader), 0.55
    yield key(98, label), 0.55
    if behind is not None:
        yield from text_features(behind[0], -1)
        yield key(99, str(min(int(distance(behind, row) / layout.unit), 9))), 0.5
    for j, l in enumerate(ahead, 1):
        yield from text_features(l[0], j)
    yield from text_features(text, 0)


def under_gazette(i, layout):
    """A gazette line closes the law above row ``i``: below the signing date, or right above when no date is read.
    The number and year at the head of an annex have the same shape and close nothing."""
    first = layout.dates[0] if layout.dates else i - 4
    return any(first < k < i for k in layout.gazettes)


def starts(layout, previous=False):
    if not layout.dates and not previous:   # the date is unread: the gazette line right above shows the closing
        return [i for i in range(len(layout.rows)) if under_gazette(i, layout)]
    start = 0
    if layout.dates:
        start = layout.dates[0]
        date = layout.rows[start]
        while start and distance(layout.rows[start - 1], date) <= 2.6 * layout.unit:
            if overlap(layout.rows[start - 1], date) > 0.30:
                break
            start -= 1
    return range(max(start, len(layout.rows) - 32), len(layout.rows))


def registration_heading(i, rows):
    row = rows[i]
    text = row[0]
    return (
        (text.isupper() or text.endswith(":"))
        and len(text.split()) >= 4
        and any(registrar(r[0]) for r in rows[i + 1 : i + 3] if overlap(row, r) >= 0.20)
    )


def holds_name(row, layout):
    """A line that may carry a signatory's name beside the stamp: two columns the reader joined, or a name in capitals
    after other words. Such a line stays whole."""
    text = row[0]
    if len(text) >= 8 and layout.pitch and width(row) / len(text) > STRETCH * layout.pitch:
        return True
    words = text.split()
    run = 0
    while run < len(words) and words[-1 - run].strip(".,;:").isupper() and words[-1 - run].strip(".,;:").isalpha():
        run += 1
    return 0 < run < len(words) and sum(len(w.strip(".,;:")) for w in words[-run:]) >= 4


def strong_boundary(row, layout):
    text = row[0]
    return (
        row[6]
        or row[7]
        or heading(text) is not None
        or dated(text)
        or gazette(text)
        or registrar(text)
        or bool(WEB.search(text))
        or (len(text) > 105 and width(row) > 0.5 * layout.width)
    )


def mixed(row, layout, legal):
    """Keep a reader line that crosses a legal column or contains a date."""
    text = row[0]
    if (
        dated(text)
        or (legal and COLUMNS.search(row[8]))
        or (len(text.split()) >= 10 and width(row) > 0.73 * layout.width)
    ):
        return True
    if legal and width(row) > 0.49 * layout.width and any(overlap(row, col) > 0.45 for col in legal):
        return True
    return False


def cut(i, layout, undated=False):
    """Follow the opening column and leave fused rows and legal boundaries in place."""
    rows = layout.rows
    opener = rows[i]
    date_rows = [rows[k] for k in layout.dates if k < i or abs(rows[k][2] - opener[2]) <= layout.unit * 4]
    before_gazette = not under_gazette(i, layout)
    distinct = [r for r in date_rows[-2:] if overlap(r, opener) < 0.35] if before_gazette else []
    mixed_open = (
        mixed(opener, layout, distinct)
        or (before_gazette and COLUMNS.search(opener[8]))
        or (undated and holds_name(opener, layout))
    )
    if mixed_open and before_gazette and not distinct:
        return []
    if strong_boundary(opener, layout) and not mixed_open:
        return []
    if mixed_open and width(opener) > 0.55 * layout.width:
        kept_lanes = [
            row
            for row in rows[i + 1 : i + 5]
            if not strong_boundary(row, layout)
            and width(row) < 0.62 * layout.width
            and overlap(row, opener) >= 0.35
            and all(overlap(row, col) < 0.38 for col in distinct)
        ]
        if len(kept_lanes) < 2 or overlap(kept_lanes[0], kept_lanes[1]) < 0.3:
            return []
        opener = kept_lanes[0]
    if before_gazette and date_rows and not distinct:
        nearest = date_rows[-1]
        between = [r for r in rows[:i] if r[2] > nearest[2] and overlap(r, opener) >= 0.15]
        if len(between) < 2:
            return []
    detached = [] if mixed_open else [i]
    previous = opener
    for j in range(i + 1, min(len(rows), i + 14)):
        row = rows[j]
        if (
            heading(row[0])
            or gazette(row[0])
            or registrar(row[0])
            or registration_heading(j, rows)
            or WEB.search(row[0])
        ):
            break
        if distinct and any(overlap(row, col) > 0.43 for col in distinct) and overlap(row, opener) < 0.6:
            continue
        slack = max(0.28 * width(opener), 1.8 * layout.unit)
        if (
            row[3] < opener[1] - slack
            or row[1] > opener[3] + slack
            or abs((row[1] + row[3]) - (opener[1] + opener[3]))
            > max(1.8 * width(opener), 0.37 * layout.width)
        ):
            if distinct or width(row) < 0.20 * layout.width:
                continue
            break
        # Under the gazette line only the copy is left, and a seal can push its name far down.
        if distance(previous, row) > layout.unit * (7 if before_gazette and not staff(row[0]) else 12):
            break
        if (
            mixed(row, layout, distinct)
            or (before_gazette and COLUMNS.search(row[8]))
            or strong_boundary(row, layout)
            or (undated and holds_name(row, layout))
        ):
            continue
        if MARK.match(row[0]) and not staff(row[0]):
            break
        if row[0].strip("–—- .").isdigit() and len(row[0].strip("–—- .")) < 5:
            if row[2] > previous[4] + 2 * layout.unit:
                break
        if len(detached) >= 10:
            return []
        detached.append(j)
        previous = row
        if staff(row[0]):
            break
    return detached


def load_weights(path):
    weights = [0.0] * SIZE
    for index, value in json.loads(path.read_text()):
        weights[index] = value / 256
    return weights


def connected_prefix(chosen, rows):
    """Stop when a detached short label opens a second block beside the copy's end."""
    for i, (last, current) in enumerate(zip(chosen, chosen[1:]), 1):
        previous, row = rows[last], rows[current]
        label = row[0]
        if (
            label.endswith(":")
            and len(label[:-1].split()) <= 2
            and row[2] > previous[4]
            and (row[3] < previous[1] or row[1] > previous[3])
        ):
            return chosen[:i]
    return chosen


def block(rows, layout, reader, weights, indexes, minimum, undated):
    """The best block that starts at one of ``indexes``: a scored opening, cut by position."""
    ranking = []
    for i in indexes:
        row = rows[i]
        if (
            row[6]
            or row[7]
            or heading(row[0])
            or gazette(row[0])
            or registrar(row[0])
            or registration_heading(i, rows)
            or WEB.search(row[0])
        ):
            continue
        if undated and not (len(row[0]) <= OPENING and width(row) <= 0.75 * layout.width and follow(i, layout)):
            continue
        score = sum(weights[k] * v for k, v in features(i, layout, reader))
        if score >= minimum and (follow(i, layout) or score >= minimum + 2):
            ranking.append((score, i))
    for _, i in sorted(ranking, reverse=True):
        if chosen := cut(i, layout, undated):
            return connected_prefix(chosen, rows)
    return []


def predict(rows, reader, weights, previous=False, minimum=2.2):
    layout = signed(rows)
    if not layout.dates and previous:
        previous = len(rows) <= 17 and not any(l[6] or heading(l[0]) for l in rows) and not layout.gazettes
    opened = starts(layout, previous)
    if chosen := block(rows, layout, reader, weights, opened, minimum, False):
        return chosen, layout
    undated = not (layout.dates or previous or any(BLANK.search(row[0]) for row in rows))
    return [], replace(layout, undated=undated)


def predict_undated(rows, layout, reader, weights):
    """The block of a page that prints no closing: an opening anywhere on it is a claim that the law must support."""
    opened = set(starts(layout))
    return block(rows, layout, reader, weights, [i for i in range(len(rows)) if i not in opened], UNDATED_MINIMUM, True)


@cache
def packaged_weights():
    return load_weights(MODEL)


class Family:
    """The openings of the copy certifications that a law prints, as its own pages show them."""

    SAME = 0.8

    def __init__(self):
        self.openings = set()

    @staticmethod
    def letters(text):
        return "".join(c for c in text.casefold() if c.isalpha())

    def knows(self, text):
        mine = self.letters(text)
        for other in self.openings:
            match = SequenceMatcher(None, mine, other)
            if match.real_quick_ratio() >= self.SAME and match.quick_ratio() >= self.SAME and match.ratio() >= self.SAME:
                return True
        return False

    def learn(self, text):
        self.openings.add(self.letters(text))


def omit(file: dict, pages: dict[int, list[Line]], removed: dict, family: Family | None = None) -> None:
    """Record detached copy certifications as omitted source lines.

    A page that prints no closing loses a block only when the law shows the same opening as a copy certification
    on a signed page, in this file or in the files read before it (``family``).
    """
    family = Family() if family is None else family
    previous_signed_page = None
    weights = packaged_weights()
    undated = []

    def take(number, ordered, chosen):
        for index in chosen:
            line = ordered[index]
            pages[number].remove(line)
            removed[number].append((line, "copy_certification"))

    for page in file["pages"]:
        number, reader = page["page"], page.get("selected_engine") or ""
        if likely_picture(page):
            previous_signed_page = None
            continue
        ordered = sorted(pages[number], key=lambda line: (line.y0, line.x0))
        rows = [
            (line.text, line.x0, line.y0, line.x1, line.y1, line.label, bool(line.table), line.pre, line.raw)
            for line in ordered
        ]
        chosen, layout = predict(rows, reader, weights, previous=previous_signed_page == number - 1)
        if chosen:
            take(number, ordered, chosen)
            family.learn(ordered[chosen[0]].text)
        elif layout.undated:
            undated.append((number, ordered, rows, layout, reader))
        previous_signed_page = number if layout.dates else None
    for number, ordered, rows, layout, reader in undated:   # after the signed pages, which show the law's own openings
        if any(family.knows(line.text) for line in ordered):   # cheap, and without such a line no block counts
            chosen = predict_undated(rows, layout, reader, weights)
            if chosen and family.knows(ordered[chosen[0]].text):
                take(number, ordered, chosen)
