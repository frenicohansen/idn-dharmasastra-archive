"""Read-only cross-check of a VLM page transcription against a CPU OCR reading.

A flag means the two readings disagree, or the VLM text shows a known failure
shape: a loop, image markers, or commentary written in English. English is found
with the character language models, not phrases. Month names are the one word
list left (see ``MONTHS``). It does not say which engine is right, and no flag
does not prove the VLM text is correct. Neither input is ever rewritten. A repeated line is a loop only
when the CPU reading does not show it printed as often, so a column of identical
lines in the document is not a loop; a read that hit the token cap or was cut by
the runner's loop stop always counts as one.

    python -m idn_dharmasastra_archive.ocr.vlm_guard --ocr ocr.json --vlm vlm.json

Both files map page IDs to raw page text. --timing takes a benchmark timing JSON
with measurements[].token_cap_reached and measurements[].loop_stopped.
"""
from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
from html import unescape
import json
from pathlib import Path
import re

from .router_ml import DualCharLM, load_packaged_router

REJECT = {"vlm_repetition_loop", "vlm_meta_commentary_or_placeholder", "vlm_length_divergence"}

IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# A line is English commentary when the English model beats the Indonesian one by this many
# bits per character and it is a sentence. The 9 stored pages the old phrase list caught all
# score 4.7 or more; the Latin lines of every other stored page that the OCR reading does not
# print score below 2.
ENGLISH_MARGIN = 3.0
ENGLISH_MIN_WORDS = 5
ENGLISH_MIN_LETTERS = 20
MONTHS = {
    "januari": "januari", "djanuari": "januari", "februari": "februari", "pebruari": "februari",
    "maret": "maret", "april": "april", "mei": "mei", "juni": "juni", "djuni": "juni",
    "juli": "juli", "djuli": "juli", "agustus": "agustus", "augustus": "agustus",
    "september": "september", "oktober": "oktober", "november": "november",
    "nopember": "november", "desember": "desember",
}
AMOUNT = re.compile(r"(?i)\brp\.?\s*\d[\d.,]*|\b\d{1,3}(?:\.\d{3})+(?:,\d+|\.\d{2})?")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
HEADING = re.compile(r"\b(?:pasal|bab) (?:\d+|[ivxl]+)\b(?: (?:s d|sampai dengan) pasal \d+\b)?")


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


def month_of(word: str) -> str | None:
    """Canonical month, tolerating one wrong letter in long names (Jopember)."""
    if word in MONTHS:
        return MONTHS[word]
    if len(word) >= 7:
        for name, month in MONTHS.items():
            if len(name) == len(word) and sum(a != b for a, b in zip(word, name)) == 1:
                return month
    return None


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

    for flag, read in (
        ("vlm_date_or_month_mismatch", lambda text, tokens: Counter(
            [m for token in tokens if (m := month_of(token))] + YEAR.findall(text))),
        ("vlm_numeric_or_currency_mismatch", lambda text, tokens: Counter(
            [re.sub(r"(?i)rp\.?|\s", "", m).rstrip(".,") for m in AMOUNT.findall(text)]
            + re.findall(r"\bpasal \d+\b", " ".join(tokens)))),
    ):
        if diff := difference(flag, read(plain(vlm), vlm_words), read(plain(ocr), ocr_words)):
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
        "word_similarity": SequenceMatcher(None, ocr_words, vlm_words, autojunk=False).ratio()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ocr", type=Path, required=True)
    parser.add_argument("--vlm", type=Path, required=True)
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    ocr, vlm = (json.loads(path.read_text(encoding="utf-8")) for path in (args.ocr, args.vlm))
    if set(ocr) != set(vlm):
        parser.error("OCR and VLM files must cover the same page IDs")
    capped, stopped = set(), set()
    if args.timing:
        report = json.loads(args.timing.read_text(encoding="utf-8"))
        capped = {item["case_id"] for item in report.get("measurements", [])
                  if item.get("token_cap_reached")}
        stopped = {item["case_id"] for item in report.get("measurements", []) if item.get("loop_stopped")}
        capped |= set(report.get("passes", {}).get("full", {}).get("token_caps", []))
    print(json.dumps({page: check_page(vlm[page], ocr[page], token_cap_reached=page in capped,
                                       loop_stopped=page in stopped) for page in ocr}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
