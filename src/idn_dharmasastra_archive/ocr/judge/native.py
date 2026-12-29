"""Features and routing for the Poppler text layer of a page (Tier 1).

The decision uses a character language model, character classes, token length
statistics and the geometry of the ``pdftotext -layout`` text. It holds no word
list, spelling rule or word pattern, so a layer in a spelling or script it has
never met is scored by how text-like its characters are, not by which words it
contains. The model is a small JSON file run in pure Python, like ``ocr_router``.
"""
from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable
from functools import cache
from importlib.resources import files
from statistics import mean, pstdev

from .digital_text import unicode_guard
from .ocr_router import (CharNGramLM, LinearRouter, Router, TreeEnsembleRouter, fraction, load_router,
                         normalized_chars, percentile)

RASTER_THRESHOLD = 0.72
REPLACEMENT = "\ufffd"
MIN_LINE_CHARS = 8
SHORT_PIECE = 3
JOIN_MARGIN_BITS = 2.0
TOKEN_BPC_CUTOFFS = (4.0, 5.5)
LINE_BPC_CUTOFFS = (4.0, 5.5)


def longest_run(flags: Iterable[bool]) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def case_flips(token: str) -> int:
    """Lower-to-upper changes inside one token, as in a mis-decoded ``pErAtuRan``."""
    letters = [char for char in token if char.isalpha()]
    return sum(a.islower() and b.isupper() for a, b in zip(letters, letters[1:]))


def total_bits(lm: CharNGramLM, token: str) -> float:
    return lm.bits_per_char(token) * len(normalized_chars(token))


def join_gains(tokens: list[str], lm: CharNGramLM) -> list[float]:
    """Bits saved by reading two neighbouring pieces as one word, for pairs where one piece is short.

    A word split by a font's spacing (``Maj elis``) is cheaper to the language model joined than apart.
    """
    pairs = {(a, b) for a, b in zip(tokens, tokens[1:])
             if a.isalpha() and b.isalpha() and min(len(a), len(b)) <= SHORT_PIECE}
    gain = {pair: total_bits(lm, pair[0]) + total_bits(lm, pair[1]) - total_bits(lm, "".join(pair)) for pair in pairs}
    return [gain[(a, b)] for a, b in zip(tokens, tokens[1:]) if (a, b) in gain]


def extract_native_features(
    text: str, *, lm: CharNGramLM, year: int | None = None, raster: float = 0.0,
) -> dict[str, float]:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    tokens = text.split()
    chars = "".join(tokens)
    categories = [unicodedata.category(char) for char in chars]
    letters = [token for token in tokens if any(char.isalpha() for char in token)]
    unique_letters = sorted({token for token in letters if len(token) >= 3})
    token_bpc = {token: lm.bits_per_char(token) for token in unique_letters}
    scored = [token_bpc[token] for token in letters if token in token_bpc]
    line_bpc = [lm.bits_per_char(line) for line in lines if len(line.strip()) >= MIN_LINE_CHARS]
    line_weights = [len(line.strip()) for line in lines if len(line.strip()) >= MIN_LINE_CHARS]
    page_bpc = sum(b * w for b, w in zip(line_bpc, line_weights)) / sum(line_weights) if line_weights else 0.0
    widths = [len(line) for line in lines]
    indents = [len(line) - len(line.lstrip()) for line in lines]
    token_lengths = [len(token) for token in tokens]
    gains = join_gains(tokens, lm)
    features = {
        "page_bpc": page_bpc,
        "line_bpc_median": percentile(line_bpc, 0.50),
        "line_bpc_p75": percentile(line_bpc, 0.75),
        "line_bpc_p90": percentile(line_bpc, 0.90),
        "line_bpc_max": max(line_bpc, default=0.0),
        "token_bpc_mean": mean(scored) if scored else 0.0,
        "token_bpc_p90": percentile(scored, 0.90),
        "n_lines": len(lines),
        "n_tokens": len(tokens),
        "n_chars": len(chars),
        "digit_frac": fraction(sum(char.isdigit() for char in chars), len(chars)),
        "upper_frac": fraction(sum(char.isupper() for char in chars), len(chars)),
        "punct_frac": fraction(sum(c.startswith("P") for c in categories), len(chars)),
        "symbol_frac": fraction(sum(c.startswith("S") for c in categories), len(chars)),
        "non_ascii_frac": fraction(sum(not char.isascii() for char in chars), len(chars)),
        "replacement_frac": fraction(chars.count(REPLACEMENT), len(chars)),
        "odd_category_frac": fraction(sum(c in {"Co", "Cn", "Cs", "Cc", "Cf", "Mn"} for c in categories), len(chars)),
        "token_len_mean": mean(token_lengths) if token_lengths else 0.0,
        "token_len_std": pstdev(token_lengths) if len(token_lengths) > 1 else 0.0,
        "token_len_max": max(token_lengths, default=0),
        "single_char_token_frac": fraction(sum(n == 1 for n in token_lengths), len(tokens)),
        "long_token_frac": fraction(sum(n >= 20 for n in token_lengths), len(tokens)),
        "single_letter_run": longest_run(len(token) == 1 and token.isalpha() for token in tokens),
        "mixed_alnum_token_frac": fraction(
            sum(any(c.isalpha() for c in token) and any(c.isdigit() for c in token) for token in tokens), len(tokens)),
        "case_flip_token_frac": fraction(sum(case_flips(token) > 0 for token in tokens), len(tokens)),
        "inner_punct_token_frac": fraction(
            sum(any(a.isalpha() and not b.isalnum() and c.isalpha() for a, b, c in zip(t, t[1:], t[2:])) for t in tokens),
            len(tokens)),
        "repeat_char_frac": fraction(sum(a == b == c for a, b, c in zip(chars, chars[1:], chars[2:])), len(chars)),
        "duplicate_line_frac": fraction(len(lines) - len({line.strip() for line in lines}), len(lines)),
        "line_width_mean": mean(widths) if widths else 0.0,
        "line_width_std": pstdev(widths) if len(widths) > 1 else 0.0,
        "line_width_max": max(widths, default=0),
        "short_line_frac": fraction(sum(len(line.strip()) <= 12 for line in lines), len(lines)),
        "indent_mean": mean(indents) if indents else 0.0,
        "indent_std": pstdev(indents) if len(indents) > 1 else 0.0,
        "wide_gap_line_frac": fraction(sum("   " in line.strip() for line in lines), len(lines)),
        "blank_line_frac": fraction(text.count("\n\n"), text.count("\n") + 1),
        "space_frac": fraction(sum(char == " " for char in text), len(text)),
        "is_pre_1973": year is not None and year < 1973,
        "raster_axis_coverage": raster,
    }
    features["join_gain_pairs_frac"] = fraction(len(gains), max(1, len(tokens) - 1))
    features["join_gain_frac"] = fraction(sum(g > JOIN_MARGIN_BITS for g in gains), max(1, len(tokens) - 1))
    features["join_gain_mean"] = mean(gains) if gains else 0.0
    for cutoff in LINE_BPC_CUTOFFS:
        features[f"frac_lines_bpc_gt_{cutoff}"] = fraction(sum(b > cutoff for b in line_bpc), len(line_bpc))
    for cutoff in TOKEN_BPC_CUTOFFS:
        features[f"frac_tokens_bpc_gt_{cutoff}"] = fraction(sum(b > cutoff for b in scored), len(scored))
    return {key: float(value) for key, value in sorted(features.items())}


@cache
def load_packaged_native() -> tuple[CharNGramLM, LinearRouter | TreeEnsembleRouter]:
    data = files("idn_dharmasastra_archive.ocr").joinpath("data")
    lm = CharNGramLM.from_dict(json.loads(data.joinpath("native_lm.json").read_text(encoding="utf-8")))
    return lm, load_router(data.joinpath("native_router_model.json"))


def assess_native_page(text: str, *, lm: CharNGramLM, router: Router, year: int | None, raster: float = 0.0) -> dict:
    """Route one Poppler text layer. ``accept_native`` means no automatic check objected."""
    if not text.strip():
        return {"router": "ml_native", "route": "retry_contrast", "score": 1.0, "threshold": router.threshold,
                "reasons": ["empty_text_layer"]}
    ok_unicode, unicode_reason = unicode_guard(text)
    if not ok_unicode:
        return {"router": "ml_native", "route": "retry_contrast", "score": 1.0, "threshold": router.threshold,
                "reasons": [unicode_reason]}
    probability = router.predict_proba(extract_native_features(text, lm=lm, year=year, raster=raster))
    flagged = probability >= router.threshold
    return {"router": "ml_native", "route": "retry_contrast" if flagged else "accept_native",
            "score": round(probability, 5), "threshold": router.threshold,
            "reasons": ["ml_native_flagged"] if flagged else []}


def native_quality(text: str, year: int, raster: float) -> dict:
    lm, router = load_packaged_native()
    return assess_native_page(text, lm=lm, router=router, year=year, raster=raster)
