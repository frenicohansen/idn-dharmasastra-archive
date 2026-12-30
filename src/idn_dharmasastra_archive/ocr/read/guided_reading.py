"""The guarded language-guided reading as a candidate, and the words that keep a law's own names safe.

The greedy Indra reading stays under ``candidates["indra_tiny"]``. The worker proposes word edits
(``indra_worker.read_page``); ``apply_edits`` builds ``candidates["indra_tiny_lm"]`` from the greedy
reading and the edits that survive, one audit entry per changed word. No word lists: names are
protected by BPK metadata and by what the same law shows elsewhere.
"""

from __future__ import annotations

import copy
import re
from collections import Counter

from ..record import INDRA, POPPLER
from .indra_worker import ALPHA_TOKEN_RE, GUIDED_ENGINE, split_token_edges

SLUG_SPLIT_RE = re.compile(r"[^A-Za-zÀ-ÖØ-öø-ÿ]+")
EDIT_KEYS = frozenset({"line", "token", "box", "old", "new", "min_p", "support_p"})
CLEAR_LINE = 0.95   # a line of an OCR reading vouches for its words from this mean confidence
SIGHTINGS = 2       # a word the clean corpus lacks is a name when this many clear lines of the law show it


def bpk_protected_tokens(file_id: str | None, bpk_detail_url: str | None) -> set[str]:
    """Lowercase words of the file id and of the BPK URL slug: the region and the title of the law."""
    slug = (bpk_detail_url or "").rstrip("/").rsplit("/", 1)[-1]
    return {part.lower() for raw in (file_id, slug) for part in SLUG_SPLIT_RE.split(raw or "") if len(part) >= 3}


def law_words(pages: list[dict]) -> set[str]:
    """Lowercase words one law vouches for, from its stored pages.

    A word of an accepted text layer counts at once. A word of an OCR line counts when ``SIGHTINGS`` clear
    lines show it: a misread seldom repeats, a name does, and one misread word on a clear line must not
    protect itself.
    """
    trusted: set[str] = set()
    seen: Counter[str] = Counter()
    for page in pages:
        candidates = page.get("candidates") or {}
        layer = candidates.get(POPPLER)
        if page.get("tier") == 1 and page.get("status") == "auto_accepted" and isinstance(layer, dict):
            trusted.update(ALPHA_TOKEN_RE.findall(layer.get("text", "").lower()))
        reading = candidates.get(INDRA)
        for line in (reading.get("lines") or ()) if isinstance(reading, dict) else ():
            if float(line.get("conf", 0.0)) >= CLEAR_LINE:
                seen.update(set(ALPHA_TOKEN_RE.findall(line.get("text", "").lower())))
    return trusted | {word for word, count in seen.items() if count >= SIGHTINGS}


def _edited_text(text: str, edits: list[dict]) -> str | None:
    """``text`` with each edit's token replaced and the spacing kept, or None when a token is not the old word."""
    tokens = [found.span() for found in re.finditer(r"\S+", text)]
    out, last = [], 0
    for edit in sorted(edits, key=lambda e: e["token"]):
        if edit["token"] >= len(tokens) or text[slice(*tokens[edit["token"]])] != edit["old"]:
            return None
        start, end = tokens[edit["token"]]
        out += [text[last:start], edit["new"]]
        last = end
    return "".join(out) + text[last:]


def _block_ranges(blocks: list[dict], lines: list[dict]) -> list[tuple[int, int]] | None:
    """The lines of each block. Indra makes a block of consecutive lines and joins their texts with newlines,
    a picture block has no lines. None when the blocks do not lie exactly over the lines."""
    ranges, at = [], 0
    for block in blocks:
        count = 0 if block.get("label") == "Picture" else len(block["text"].split("\n"))
        if "\n".join(line["text"] for line in lines[at:at + count]) != block["text"]:
            return None
        ranges.append((at, at + count))
        at += count
    return ranges if at == len(lines) else None


def apply_edits(reading: dict, edits: list[dict], model_sha256: str, protected: set[str] | frozenset = frozenset()) -> dict:
    """The guided candidate: ``reading`` with the edits whose old word is not ``protected``.

    Lines, blocks and markdown change at the same line. Blocks are consecutive lines, so each edit lands in
    its own block. The markdown holds the lines in reading order, so each line is looked for after the one
    before it (a line-end hyphen that Indra joined to the next line is looked for without it), and an edit whose
    line cannot be found there is dropped. ``reading`` is not changed.
    """
    return rewrite(reading, _unprotected(reading, edits, protected), model_sha256)


def _unprotected(reading: dict, edits: list[dict], protected: set[str] | frozenset) -> dict[int, list[dict]]:
    """The edits on lines of ``reading`` whose old word is not ``protected``, by line."""
    by_line: dict[int, list[dict]] = {}
    for edit in edits:
        core = split_token_edges(edit["old"])
        if core and core[1].lower() not in protected and 0 <= edit["line"] < len(reading["lines"]):
            by_line.setdefault(edit["line"], []).append(edit)
    return by_line


def edited_lines(reading: dict, edits: list[dict], protected: set[str] | frozenset = frozenset()) -> list[dict]:
    """The lines of ``reading`` with the unprotected edits written into their texts alone. Markdown and blocks are not
    looked at, so a line inside a table cell takes its edits too. ``reading`` is not changed."""
    lines = copy.deepcopy(reading["lines"])
    for number, found in _unprotected(reading, edits, protected).items():
        if (text := _edited_text(lines[number]["text"], found)) is not None:
            lines[number]["text"] = text
    return lines


def rewrite_lines(reading: dict, replacements: dict[int, str | None]) -> dict:
    """``reading`` with whole-line text ``replacements`` written into its lines, blocks and markdown.

    A replacement whose line cannot be found in ``markdown`` (or that drops a joined line-end hyphen) is
    dropped. ``reading`` is not changed. Returns ``markdown``, ``lines``, ``blocks`` and ``kept`` (the
    line indices that were applied)."""
    lines, blocks = reading["lines"], reading["blocks"]
    ranges = _block_ranges(blocks, lines) if blocks else []
    markdown, at, spans = reading["markdown"], 0, {}
    for number, line in enumerate(lines):
        text = line["text"].strip()
        for shown in (text, text[:-1]) if text.endswith("-") else (text,):
            found = markdown.find(shown, at) if shown else -1
            if found >= 0:
                at = found + len(shown)
                spans[number] = (found, at, shown != text)
                break
    kept = {number for number, text in replacements.items()
            if text is not None and number in spans and (not spans[number][2] or text.endswith("-"))} if ranges is not None else set()

    candidate_lines = copy.deepcopy(lines)
    candidate_blocks = copy.deepcopy(blocks)
    for number in sorted(kept, reverse=True):
        candidate_lines[number]["text"] = replacements[number]
        shown = replacements[number].strip()[:-1] if spans[number][2] else replacements[number].strip()
        markdown = markdown[:spans[number][0]] + shown + markdown[spans[number][1]:]
    for block, (first, last) in zip(candidate_blocks, ranges or ()):
        if any(first <= number < last for number in kept):
            block["text"] = "\n".join(line["text"] for line in candidate_lines[first:last])
    return {"markdown": markdown, "lines": candidate_lines, "blocks": candidate_blocks, "kept": sorted(kept)}


def rewrite(reading: dict, by_line: dict[int, list[dict]], model_sha256: str) -> dict:
    """``reading`` with the word edits ``by_line`` written into its lines, blocks and markdown; the same reading
    as ``apply_edits`` makes, for edits that are already chosen. An edit that does not fit is dropped."""
    new_text = {number: _edited_text(reading["lines"][number]["text"], found) for number, found in by_line.items()}
    rewritten = rewrite_lines(reading, new_text)
    return {"markdown": rewritten["markdown"], "lines": rewritten["lines"], "blocks": rewritten["blocks"],
            "model_sha256": model_sha256,
            "edits": [edit for number in rewritten["kept"] for edit in sorted(by_line[number], key=lambda e: e["token"])]}


def attach(pages: list[dict], edits: dict[int, list], model_sha256: str, file_id: str | None,
           bpk_detail_url: str | None) -> list[str]:
    """Store ``candidates["indra_tiny_lm"]`` on the pages of one file that the worker proposed edits for.

    ``pages`` are all pages of the file, ``edits`` the worker's edits by page number. A name of the title or of
    the law protects its word on every page. Returns the problems found, for pages that got no candidate."""
    protected = bpk_protected_tokens(file_id, bpk_detail_url) | law_words(pages)
    by_number, problems = {page["page"]: page for page in pages}, []
    for number, found in edits.items():
        greedy = by_number[number]["candidates"].get(INDRA)
        if greedy is None:
            continue
        candidate = apply_edits(greedy, found, model_sha256, protected)
        if problem := invalid_guided_reading(candidate, model_sha256):
            problems.append(f"Guided page {number} {problem}")
        else:
            by_number[number]["candidates"][GUIDED_ENGINE] = candidate
    return problems


def invalid_guided_reading(value: object, expected_sha256: str | None = None) -> str | None:
    """Why ``value`` cannot be stored as ``candidates['indra_tiny_lm']``, or None."""
    if not isinstance(value, dict):
        return "is not an object"
    required = {"markdown", "lines", "blocks", "model_sha256", "edits"}
    if not required <= set(value):
        return f"missing keys: {sorted(required - set(value))}"
    if not isinstance(value["markdown"], str) or not isinstance(value["lines"], list) or not isinstance(value["blocks"], list):
        return "has invalid markdown, lines or blocks"
    sha = value["model_sha256"]
    if not isinstance(sha, str) or len(sha) != 64:
        return "has invalid model_sha256"
    if expected_sha256 and sha != expected_sha256:
        return "is by another LM model"
    edits = value["edits"]
    if not isinstance(edits, list):
        return "has edits that are not a list"
    for edit in edits:
        if not isinstance(edit, dict) or not EDIT_KEYS <= set(edit):
            return "has a malformed edit entry"
        if not isinstance(edit["line"], int) or not isinstance(edit["token"], int):
            return "has non-integer edit position"
        if not isinstance(edit["old"], str) or not isinstance(edit["new"], str) or edit["old"] == edit["new"]:
            return "has invalid old/new edit text"
        if not isinstance(edit["min_p"], (int, float)) or not isinstance(edit["support_p"], (int, float)):
            return "has non-numeric edit probability"
    return None
