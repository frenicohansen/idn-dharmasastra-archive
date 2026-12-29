"""Read-only cross-check of a VLM page transcription against a CPU OCR reading.

A flag means the two readings disagree, or the VLM text shows a known failure
shape: a loop, image markers, or commentary written in English. English is found
with the character language models, not phrases. No word list is used: a date,
an amount and a heading are compared by shape (see ``DATE``, ``AMOUNT``,
``HEADING``). It does not say which engine is right, and no flag does not prove
the VLM text is correct. Neither input is ever rewritten. A repeated line is a loop only
when the CPU reading does not show it printed as often, so a column of identical
lines in the document is not a loop; a read that hit the token cap or was cut by
the runner's loop stop always counts as one.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from html import unescape
import re

from ..record import INDRA, VLM
from .ocr_router import DualCharLM, load_packaged_router

REJECT = {"vlm_repetition_loop", "vlm_meta_commentary_or_placeholder", "vlm_length_divergence"}

IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# A line is English commentary when the English model beats the Indonesian one by this many
# bits per character and it is a sentence. The 9 stored pages the old phrase list caught all
# score 4.7 or more; the Latin lines of every other stored page that the OCR reading does not
# print score below 2.
ENGLISH_MARGIN = 3.0
ENGLISH_MIN_WORDS = 5
ENGLISH_MIN_LETTERS = 20
# A date is a day number, one word, a year. The word is not looked up, only compared between the
# two readings: "9 September 1984", "5 Nopember 1959" and "No. 3 Tahun 2022" have the same shape.
DATE = re.compile(r"(?<!\d)(\d{1,2})[\s,.]{1,3}([^\W\d_]{3,12})[\s,.]{1,3}((?:19|20)\d\d)(?!\d)")
# An amount is thousands groups, with or without cents, whatever stands before it ("Rp.", "IDR", "$").
AMOUNT = re.compile(r"(?<!\d)(?<!\d[.,])\d{1,3}(?:\.\d{3})+(?:,\d+|\.\d{2})?")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
HEADING = re.compile(r"\b(?:pasal|bab) (?:\d+|[ivxl]+)\b")
NEAR_WORD = 5     # a word of this many letters or more may differ by one letter ("Nopember", "Septembor")
ABBREVIATION = 3  # or be cut short to this many letters or more ("Des" for "Desember")


def plain(text: str) -> str:
    """Drop Markdown, HTML and LaTeX markup from a copy used only for comparison."""
    text = IMAGE.sub(" ", text)
    # One table row is one line, so identical cells are not read as repeated lines.
    text = re.sub(r"(?is)<tr\b.*?</tr>", lambda row: " ".join(row[0].split()), text)
    text = re.sub(r"(?i)</(?:tr|p|div|li|h[1-6])>|<br\s*/?>", "\n", text)
    text = re.sub(r"</?[a-zA-Z][^<>]*>", " ", text)
    text = re.sub(r"\\[a-zA-Z]+|[$*`{}|]|(?m:^\s*(?:#{1,6}|>)\s+)", " ", text)
    return unescape(text)


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def near(word: str, other: str) -> bool:
    """Whether two words are the same, one is cut short, or they are long and one letter apart (a misread,
    or an old spelling)."""
    if word == other or min(len(word), len(other)) >= ABBREVIATION and (word.startswith(other) or other.startswith(word)):
        return True
    if max(len(word), len(other)) < NEAR_WORD or abs(len(word) - len(other)) > 1:
        return False
    start = next((i for i, (a, b) in enumerate(zip(word, other)) if a != b), min(len(word), len(other)))
    return word[start + (len(word) >= len(other)):] == other[start + (len(other) >= len(word)):]


def dates(text: str) -> Counter:
    """The years of a reading and the day and word of each date (``9 september``), as one count."""
    return Counter(YEAR.findall(text) + [f"{day} {word}" for day, word, _ in DATE.findall(text.casefold())])


def date_difference(flag: str, vlm: Counter, ocr: Counter) -> dict | None:
    """The years and dates only one reading prints. A date counts as read twice when its day is the same
    and its word is near the other's."""
    added, missing = list((vlm - ocr).elements()), list((ocr - vlm).elements())
    for date in [date for date in added if " " in date]:
        day, word = date.split()
        match = next((other for other in missing if " " in other and other.split()[0] == day
                      and near(word, other.split()[1])), None)
        if match:
            added.remove(date)
            missing.remove(match)
    return {"type": flag, "vlm_only": sorted(added), "ocr_only": sorted(missing)} if added or missing else None


def replaced_numbers(matcher: SequenceMatcher, ocr: list[str], vlm: list[str]) -> tuple[list[str], list[str]]:
    """Numbers, with no thousands groups, that have a changed digit where the readings stand at the same place.

    A word stands before the number in both readings and the number is the same length in each: a tariff
    ``Rp. 100`` read as ``Rp. 900``. Which word it is does not matter. A year is left to ``YEAR``.
    """
    ocr_changed, vlm_changed = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace" or not i1 or re.search(r"\d", ocr[i1 - 1]):
            continue
        kept, added = ocr[i1:i2], vlm[j1:j2]
        if all(re.fullmatch(r"\d+", token) for token in kept + added) and kept != added \
                and [len(token) for token in kept] == [len(token) for token in added] \
                and not any(YEAR.fullmatch(token) for token in kept + added):
            ocr_changed += kept
            vlm_changed += added
    return ocr_changed, vlm_changed


def printed(unit: str, reference: str) -> int:
    """How often the words of ``unit`` occur in a space-joined word stream."""
    return len(re.findall(rf"(?<!\S){re.escape(unit)}(?!\S)", reference))


def longest_run(tokens: list[str], unit: list[str], *, tail: bool = False) -> int:
    """Most consecutive copies of ``unit`` in ``tokens``, or those ending the list when ``tail``."""
    size, best, index = len(unit), 0, 0
    if tail:
        while best < len(tokens) // size and tokens[len(tokens) - (best + 1) * size:len(tokens) - best * size] == unit:
            best += 1
        return best
    while index + size <= len(tokens):
        copies = 0
        while tokens[index + copies * size:index + (copies + 1) * size] == unit:
            copies += 1
        best, index = max(best, copies), index + max(copies * size, 1)
    return best


def repetition(vlm: str, ocr: str) -> list[str]:
    """Lines or a word tail that repeat far more often than the OCR shows.

    The CPU reading is counted as a word stream, because it may join lines the
    VLM keeps apart ("Huruf a" and "Cukup jelas." on one line). A line is a loop
    when the CPU reading shows fewer than half of its repeats.
    """
    tokens, ocr_tokens = words(plain(vlm)), words(plain(ocr))
    reference = " ".join(ocr_tokens)
    lines = [" ".join(words(line)) for line in plain(vlm).splitlines()]
    found = [line for line, count in Counter(lines).items()
             if len(line.split()) >= 2 and re.search(r"[^\W\d_]{2}", line) and count >= 4
             and count - printed(line, reference) >= max(3, count // 2)]
    for period in range(1, 31):
        repeats = max(5, -(-20 // period))  # at least 5 copies covering 20 words
        tail = tokens[-period * repeats:]
        if len(tail) == period * repeats and tail[period:] == tail[:-period] \
                and re.search(r"[^\W\d_]{2}", " ".join(tail)):
            unit = tail[:period]
            run, shown = longest_run(tokens, unit, tail=True), longest_run(ocr_tokens, unit)
            if run - shown >= max(3, run // 2):
                found.append("tail: " + " ".join(unit))
                break
    return found


def image_heavy(vlm: str) -> bool:
    """Whether image markers fill a quarter of the page. A crest is at most 12% of the 95 pilot pages;
    the loop that wrote 184 markers is 42% once cut after 363 tokens, and 94% uncut."""
    marked = sum(len("".join(match[0].split())) for match in IMAGE.finditer(vlm))
    return marked * 4 > marked + len("".join(plain(vlm).split()))


def english_lines(vlm: str, ocr: str, lm: DualCharLM) -> list[str]:
    """Lines the English model reads better than the Indonesian one and the CPU reading does not print.

    Only lines of Latin letters count, so a printed Cyrillic or Chinese treaty text is left alone.
    A line the CPU reading prints in the same words is a printed English text, not commentary.
    """
    if lm.en is None:
        return []
    known, found = set(words(ocr)), []
    for line in plain(vlm).splitlines():
        letters = [char for char in line if char.isalpha()]
        tokens = words(line)
        if (len(letters) < ENGLISH_MIN_LETTERS or len(tokens) < ENGLISH_MIN_WORDS
                or sum(char.isascii() for char in letters) < 0.9 * len(letters)):
            continue
        bits = lm.bits_per_char(line)
        if (bits["id_bpc"] - bits["en_bpc"] >= ENGLISH_MARGIN
                and len(set(tokens) - known) > len(set(tokens)) / 2):
            found.append(line.strip())
    return found


def meta_commentary(vlm: str, ocr: str, lm: DualCharLM) -> list[str]:
    # A crest marker beside real text is expected output; only an image-heavy page is reported.
    markers = [match[0].strip() for match in IMAGE.finditer(vlm)
               if image_heavy(vlm) and match[0].strip().casefold() not in ocr.casefold()]
    return markers + english_lines(vlm, ocr, lm)


def displaced_headings(vlm: list[str], ocr: list[str]) -> list[dict]:
    """Headings the VLM kept but no longer places before the text they introduce."""
    vlm_text, ocr_text = f" {' '.join(vlm)} ", f" {' '.join(ocr)} "
    found = []
    for match in HEADING.finditer(ocr_text):
        following = HEADING.split(ocr_text[match.end():])[0].split()[:4]
        # Shorten past trailing OCR noise until the phrase locates one VLM position.
        anchor = next((phrase for size in range(len(following), 1, -1)
                       if vlm_text.count(f" {(phrase := ' '.join(following[:size]))} ") == 1), None)
        if anchor is None:
            continue
        before = vlm_text[:vlm_text.index(f" {anchor} ") + 1]
        places = [m for m in HEADING.finditer(vlm_text) if m[0] == match[0]]
        # A few words may sit between, for instance a misread colon or number.
        if places and not any(m.end() <= len(before) and len(before[m.end():].split()) <= 3
                              for m in places):
            found.append({"heading": match[0], "text_after_in_ocr": anchor})
    return found


def difference(flag: str, vlm: Counter, ocr: Counter) -> dict | None:
    added, missing = vlm - ocr, ocr - vlm
    if not added and not missing:
        return None
    return {"type": flag, "vlm_only": sorted(added.elements()), "ocr_only": sorted(missing.elements())}


def check_page(vlm: str, ocr: str, *, token_cap_reached: bool = False, loop_stopped: bool = False,
               lm: DualCharLM | None = None) -> dict:
    """Return status, flag names, metrics and the evidence behind each flag.

    ``loop_stopped`` says the runner cut the read at a repeating tail, so the
    text no longer shows the loop but the page still failed like a capped one.
    ``lm`` defaults to the packaged Indonesian and English character models.
    """
    lm = lm or load_packaged_router()[0]
    vlm_words, ocr_words = words(plain(vlm)), words(plain(ocr))
    ratio = len(vlm_words) / len(ocr_words) if ocr_words else None
    diffs = []

    loops = repetition(vlm, ocr)
    if loops or token_cap_reached or loop_stopped:
        diffs.append({"type": "vlm_repetition_loop", "repeated": loops,
                      "token_cap_reached": token_cap_reached, "loop_stopped": loop_stopped})
    if meta := meta_commentary(vlm, ocr, lm):
        diffs.append({"type": "vlm_meta_commentary_or_placeholder", "vlm_only": meta})
    # Ratios are unstable on a handful of words; an empty side is always a mismatch.
    if (not vlm_words) != (not ocr_words) or (
            max(len(vlm_words), len(ocr_words)) >= 20 and not 0.5 <= (ratio or 0) <= 1.6):
        diffs.append({"type": "vlm_length_divergence", "vlm_words": len(vlm_words),
                      "ocr_words": len(ocr_words)})

    vlm_plain, ocr_plain = plain(vlm), plain(ocr)
    if diff := date_difference("vlm_date_or_month_mismatch", dates(vlm_plain), dates(ocr_plain)):
        diffs.append(diff)
    matcher = SequenceMatcher(None, ocr_words, vlm_words, autojunk=False)
    ocr_changed, vlm_changed = replaced_numbers(matcher, ocr_words, vlm_words)
    amounts = lambda text, tokens, changed: Counter(
        AMOUNT.findall(text) + re.findall(r"\bpasal \d+\b", " ".join(tokens)) + changed)
    if diff := difference("vlm_numeric_or_currency_mismatch", amounts(vlm_plain, vlm_words, vlm_changed),
                          amounts(ocr_plain, ocr_words, ocr_changed)):
        diffs.append(diff)

    if moved := displaced_headings(vlm_words, ocr_words):
        diffs.append({"type": "vlm_heading_order_mismatch", "headings": moved})

    flags = [diff["type"] for diff in diffs]
    # A page of bare image markers needs a look; commentary rejects the page.
    marker_only = bool(meta) and all(IMAGE.fullmatch(item) for item in meta)
    rejecting = REJECT - ({"vlm_meta_commentary_or_placeholder"} if marker_only else set())
    status = ("reject_fallback_to_ocr" if rejecting & set(flags)
              else "needs_review" if flags else "agree")
    return {"status": status, "flags": flags, "diffs": diffs, "metrics": {
        "vlm_words": len(vlm_words), "ocr_words": len(ocr_words), "length_ratio": ratio,
        "word_similarity": matcher.ratio()}}


def selection(guard: dict) -> tuple[str, str]:
    """The engine a page's reading view comes from and the page's status, given the guard's verdict."""
    engine = INDRA if guard["status"] == "reject_fallback_to_ocr" else VLM
    return engine, "auto_accepted" if guard["status"] == "agree" else "needs_review"
