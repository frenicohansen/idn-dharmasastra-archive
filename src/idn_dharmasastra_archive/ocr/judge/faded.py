"""Combine a scanned page's Indra reading with its colour-faded reading using stored evidence alone.

Only lines touched by genuine coloured ink over black print are eligible, matched 1-to-1 by box overlap
without duplicating or dropping any line of the first reading. A faded line replaces the first reading's
line only when stored confidence and cleanliness evidence says it is better. Any digit difference on an
eligible line keeps a doubt on the page; a number seen only in the first reading is never lost, and a
digit change is taken only when the stored second reader (PP-OCRv5 on the original render) confirms the
exact ordered numbers of the faded line.
"""

from __future__ import annotations

import difflib

from ..read import guided_reading
from ..read.colour_ink import (LINE_MIN_BLACK, LINE_MIN_BLACK_RATIO, LINE_MIN_COLOUR, LINE_MIN_OVERLAP,
                               LINE_MIN_PIXELS)
from ..read.second_reader import digit_runs, numbers
from ..record import FADED, INDRA

MATCH_IOU = 0.50
COVER_LIMIT = 0.40       # reject a faded box that covers a second non-empty raw line by this much
MIN_CONF = 0.85
CONF_MARGIN = 0.02       # pure ASCII same-length replacements need this much confidence gain
MAX_DIGIT_ORIG_CONF = 0.95
MIN_LETTER_RATIO = 0.85  # never truncate a line to much fewer letters


def _iou(a: list, b: list) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inside = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inside
    return inside / union if union > 0 else 0.0


def _cover_frac(outer: list, inner: list) -> float:
    x0, y0, x1, y1 = max(outer[0], inner[0]), max(outer[1], inner[1]), min(outer[2], inner[2]), min(outer[3], inner[3])
    inside = max(0, x1 - x0) * max(0, y1 - y0)
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return inside / area if area > 0 else 0.0


def _digits_only(text: str) -> str:
    return "".join(ch for ch in text if ch.isdecimal())


def _letters_only(text: str) -> str:
    return "".join(ch for ch in text if ch.isalpha())


def _non_ascii(text: str) -> int:
    return sum(ord(ch) > 127 for ch in text)


def _matches(base: list[dict], faded: list[dict]) -> dict[int, int]:
    """1-to-1 line matches by box IoU >= ``MATCH_IOU``, best overlaps first."""
    pairs = sorted(((_iou(a["box"], b["box"]), i, j) for i, a in enumerate(base) for j, b in enumerate(faded)
                    if len(a.get("box") or ()) == 4 and len(b.get("box") or ()) == 4),
                   reverse=True)
    taken, paired = set(), {}
    for share, i, j in pairs:
        if share < MATCH_IOU:
            break
        if i not in paired and j not in taken:
            paired[i] = j
            taken.add(j)
    return paired


def _eligible_touched(touched: dict) -> set[int]:
    eligible: set[int] = set()
    for key, info in (touched or {}).items():
        if not (isinstance(key, str) and key.isdigit() and isinstance(info, dict)):
            continue
        colour = float(info.get("colour", 0.0))
        black = float(info.get("black", 0.0))
        if (int(info.get("pixels", 0)) >= LINE_MIN_PIXELS
                and colour >= LINE_MIN_COLOUR
                and int(info.get("overlap", 0)) >= LINE_MIN_OVERLAP
                and black >= LINE_MIN_BLACK
                and black >= LINE_MIN_BLACK_RATIO * colour):
            eligible.add(int(key))
    return eligible


def _digit_word_pairs(old_text: str, new_text: str) -> list[list[str]]:
    """Changed word pairs involving digits between ``old_text`` and ``new_text``."""
    old_toks, new_toks = old_text.split(), new_text.split()
    pairs: list[list[str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_toks, new_toks, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        old_piece = " ".join(old_toks[i1:i2])
        new_piece = " ".join(new_toks[j1:j2])
        if _digits_only(old_piece) != _digits_only(new_piece):
            pairs.append([old_piece, new_piece])
    return pairs or [[old_text, new_text]]


def combine(base_lines: list[dict], faded_lines: list[dict], touched: dict,
            second_lines: dict | None = None) -> tuple[dict[int, str], list[dict]]:
    """Line replacements ``{line_index: new_text}`` and digit disputes from stored readings alone."""
    eligible = _eligible_touched(touched)
    if not eligible:
        return {}, []
    paired = _matches(base_lines, faded_lines)
    replacements: dict[int, str] = {}
    disputes: list[dict] = []
    for idx in sorted(eligible):
        if idx >= len(base_lines) or idx not in paired:
            continue
        orig = base_lines[idx]
        other = faded_lines[paired[idx]]
        at, bt = orig["text"].strip(), other["text"].strip()
        if not at or not bt or at == bt:
            continue
        # Reject a faded box that spans across a second non-empty raw line (prevents duplication)
        if any(k != idx and base_lines[k]["text"].strip()
               and len(base_lines[k].get("box") or ()) == 4
               and _cover_frac(other["box"], base_lines[k]["box"]) >= COVER_LIMIT
               for k in range(len(base_lines))):
            continue
        orig_conf, faded_conf = float(orig.get("conf", 0.0)), float(other.get("conf", 0.0))
        if faded_conf < MIN_CONF or faded_conf <= orig_conf:
            continue
        na_a, na_b = _non_ascii(at), _non_ascii(bt)
        if na_b > na_a:
            continue
        la, lb = _letters_only(at), _letters_only(bt)
        if len(lb) < max(len(la) - 1, int(MIN_LETTER_RATIO * len(la))):
            continue
        da, db = _digits_only(at), _digits_only(bt)
        if la == lb and da == db and digit_runs(at) == digit_runs(bt):
            continue   # pure punctuation swap
        # Pure ASCII same-length substitutions need a clear confidence gain
        if na_b == na_a and len(lb) <= len(la) and faded_conf < orig_conf + CONF_MARGIN:
            continue
        if da == db:
            replacements[idx] = bt
            continue
        # Digits differ: always record a dispute so the page keeps a doubt
        sec_entry = (second_lines or {}).get(str(idx))
        sec_txt = sec_entry["text"] if isinstance(sec_entry, dict) and isinstance(sec_entry.get("text"), str) else None
        confirmed = (
            sec_txt is not None
            and orig_conf < MAX_DIGIT_ORIG_CONF
            and len(digit_runs(bt)) >= len(digit_runs(at))
            and bool(numbers(bt))
            and numbers(bt) == numbers(sec_txt)
        )
        disputes.append({
            "line": idx, "box": orig["box"], "stock": at, "faded": bt,
            "words": _digit_word_pairs(at, bt), "second": sec_txt, "taken": confirmed,
        })
        if confirmed:
            replacements[idx] = bt
        else:
            # Keep every digit-bearing word from orig; take non-digit word fixes if token counts match
            ao, bo = at.split(), bt.split()
            if len(ao) == len(bo):
                merged = " ".join(ow if _digits_only(ow) != _digits_only(nw) else nw for ow, nw in zip(ao, bo))
                if merged != at and _letters_only(merged) != la:
                    replacements[idx] = merged
    return replacements, disputes


def word_edits(raw_lines: list[dict], published_lines: list[dict]) -> list[dict]:
    """Every word of ``published_lines`` that differs from ``raw_lines``, in guided-reading edit shape."""
    found: list[dict] = []
    for number, (raw, pub) in enumerate(zip(raw_lines, published_lines)):
        if raw["text"] == pub["text"]:
            continue
        old_toks, new_toks = raw["text"].split(), pub["text"].split()
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_toks, new_toks, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            if tag == "replace" and i2 - i1 == j2 - j1:
                for offset, (was, now) in enumerate(zip(old_toks[i1:i2], new_toks[j1:j2])):
                    if was != now:
                        found.append({"line": number, "token": i1 + offset, "box": raw["box"], "old": was, "new": now})
            else:
                found.append({
                    "line": number, "token": i1, "box": raw["box"],
                    "old": " ".join(old_toks[i1:i2]), "new": " ".join(new_toks[j1:j2]),
                })
    return found


def resolve(page: dict, base_engine: str | None) -> tuple[str | None, dict | None, list[dict]]:
    """Resolve the published ``(engine, candidate, faded_disputes)`` of ``page`` given its ``base_engine``.

    For pages without an ``indra_tiny_faded`` candidate (or whose selected engine is not Indra), returns
    ``(base_engine, page['candidates'].get(base_engine), [])`` unchanged.
    """
    candidates = page.get("candidates") or {}
    base = candidates.get(base_engine) if base_engine else None
    if page.get("selected_engine") != INDRA or FADED not in candidates or not base or not base.get("lines"):
        return base_engine, base, []
    faded = candidates[FADED]
    raw = candidates.get(INDRA)
    if not raw or not raw.get("lines") or not faded.get("lines"):
        return base_engine, base, []
    second_lines = (page.get("second_reading") or {}).get("lines")
    replacements, disputes = combine(base["lines"], faded["lines"], faded.get("touched") or {}, second_lines)
    if not replacements:
        for entry in disputes:
            entry["taken"] = False
        return base_engine, base, disputes
    rewritten = guided_reading.rewrite_lines(base, replacements)
    kept = set(rewritten["kept"])
    for entry in disputes:
        entry["taken"] = entry["taken"] and entry["line"] in kept
    if not kept:
        return base_engine, base, disputes
    combined = {
        "markdown": rewritten["markdown"],
        "lines": rewritten["lines"],
        "blocks": rewritten["blocks"],
        "edits": word_edits(raw["lines"], rewritten["lines"]),
    }
    return FADED, combined, disputes
