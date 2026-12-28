"""Guarded language-guided OCR candidate support, BPK/law-wide name protection, and validation.

The greedy Indra tiny reading always stays untouched under ``candidates["indra_tiny"]``.
The guarded CTC beam-search reading is stored separately under ``candidates["indra_tiny_lm"]``
with one audit entry per changed word (``old``, ``new``, ``min_p``, ``support_p``, ``line``,
``token``, ``box``). Publishing decides later which reading to display.

No hand-written word lists are used anywhere: proper names and real words are protected by
corpus document frequency (learned from clean born-digital Tier-1 laws), BPK title/region
metadata, and confident readings elsewhere in the same law.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

from .indra_worker import (
    ALPHA_TOKEN_RE,
    DEFAULT_GUARD,
    GUIDED_ENGINE,
    GuardConfig,
    apply_line_replacements,
    split_token_edges,
    verify_lm_file,
    word_hash64,
)

ENGINE = GUIDED_ENGINE
MODEL_NAME = "indra_id_law_lm.npz"
MODEL_SHA256 = "76451ea32a30454c1606e228d5e1151efd3d5b1ee12b89be2eabbdef5b5c2931"
BPK_FACT_FIELDS = ("Judul", "Lokasi", "Tempat Penetapan", "T.E.U.", "Bentuk")
SLUG_SPLIT_RE = re.compile(r"[^A-Za-zÀ-ÖØ-öø-ÿ]+")
EDIT_KEYS = frozenset({"line", "token", "box", "old", "new", "min_p", "support_p"})


def bpk_protected_tokens(
    *,
    file_id: str | None = None,
    bpk_detail_url: str | None = None,
    facts: dict | None = None,
) -> set[str]:
    """Extract lowercased alphabetic tokens from BPK metadata (file_id, URL slug, and facts).

    Protects regional place names (e.g. ``bantaeng`` from ``perda-kab-bantaeng_1_1984`` or
    ``facts["meta"]["Lokasi"]``) and title terms without any hand-written list.
    """
    tokens: set[str] = set()

    def harvest(raw: str | None) -> None:
        if not raw:
            return
        for part in SLUG_SPLIT_RE.split(raw):
            if len(part) >= 3 and part.isalpha():
                tokens.add(part.lower())

    harvest(file_id)
    if bpk_detail_url:
        # Use only the path slug after /Details/<id>/
        slug = bpk_detail_url.rstrip("/").rsplit("/", 1)[-1]
        harvest(slug)
    if isinstance(facts, dict):
        meta = facts.get("meta") if isinstance(facts.get("meta"), dict) else facts
        for key in BPK_FACT_FIELDS:
            val = meta.get(key)
            if isinstance(val, str):
                harvest(val)
    return tokens


def law_confident_words(pages: list[dict], *, min_line_conf: float = 0.95) -> set[str]:
    """Collect lowercased alphabetic words from high-confidence lines across all pages of a law.

    Uses stored greedy ``indra_tiny`` (or ``poppler``) text so proper names, acronyms, and
    domain terms that appear cleanly elsewhere in the same regulation are never altered on a
    degraded page.
    """
    words: set[str] = set()
    for page in pages:
        candidates = page.get("candidates") or {}
        indra = candidates.get("indra_tiny")
        if isinstance(indra, dict):
            for line in indra.get("lines") or ():
                if float(line.get("conf", 0.0)) >= min_line_conf:
                    for match in ALPHA_TOKEN_RE.findall(line.get("text", "")):
                        words.add(match.lower())
        poppler = candidates.get("poppler")
        if page.get("tier") == 1 and page.get("status") == "auto_accepted" and isinstance(poppler, dict):
            for match in ALPHA_TOKEN_RE.findall(poppler.get("text", "")):
                words.add(match.lower())
    return words


def filter_law_edits(greedy_reading: dict, guided_reading: dict, protected_words: set[str]) -> dict:
    """Drop any edit in ``guided_reading`` whose original word is attested in ``protected_words``.

    Rebuilds ``markdown``, ``lines``, ``blocks``, and ``edits`` cleanly from ``greedy_reading``
    without mutating either input.
    """
    edits = guided_reading.get("edits") or []
    if not edits or not protected_words:
        return copy.deepcopy(guided_reading)

    kept_edits: list[dict] = []
    by_line: dict[int, list[dict]] = {}
    for edit in edits:
        parts = split_token_edges(edit["old"])
        core_lc = parts[1].lower() if parts else edit["old"].lower()
        if core_lc in protected_words:
            continue
        kept_edits.append(dict(edit))
        by_line.setdefault(int(edit["line"]), []).append(edit)

    if len(kept_edits) == len(edits):
        return copy.deepcopy(guided_reading)

    line_updates: dict[int, str] = {}
    for line_idx, line_edits in by_line.items():
        tokens = greedy_reading["lines"][line_idx]["text"].split()
        for ed in line_edits:
            tok_idx = int(ed["token"])
            if 0 <= tok_idx < len(tokens) and tokens[tok_idx] == ed["old"]:
                tokens[tok_idx] = ed["new"]
        line_updates[line_idx] = " ".join(tokens)

    return apply_line_replacements(greedy_reading, line_updates, kept_edits, guided_reading["model_sha256"])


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


__all__ = [
    "DEFAULT_GUARD",
    "ENGINE",
    "GuardConfig",
    "bpk_protected_tokens",
    "filter_law_edits",
    "invalid_guided_reading",
    "law_confident_words",
    "verify_lm_file",
    "word_hash64",
]
