"""Read-only Indonesian page quality signals and local OCR escalation policy."""
from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from importlib.resources import files
import math
import re


# Package data contains the curated roots and document-frequency vocabulary.
LEXICON = frozenset(files(__package__).joinpath("data", "id_legal_lexicon.txt").read_text(
    encoding="utf-8"
).split())

ROMAN = re.compile(r"(?=[IVXLCDM]+$)M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
DIALECT = re.compile("oe|dj|tj|nj|sj|ch|j")
HISTORICAL = {"oe": "u", "dj": "j", "tj": "c", "nj": "ny", "sj": "sy", "ch": "kh", "j": "y"}
PREFIXES = ("memper", "diper", "meng", "meny", "men", "mem", "me", "di", "ber", "be",
            "ter", "ke", "peng", "peny", "pen", "pem", "pe", "per", "se")
RESTORE = {"meng": "k", "meny": "s", "men": "t", "mem": "p", "peng": "k",
           "peny": "s", "pen": "t", "pem": "p", "be": "r"}
SUFFIXES = ("kan", "nya", "lah", "kah", "pun", "an", "i")
LEGAL_ANCHORS = frozenset("kabupaten provinsi pasal tentang mengingat menimbang beberapa tahun sehubungan".split())
WORD = re.compile(r"[^\W\d_]+")
LOOSE_TOKEN = re.compile(r"\S+")
FORMATTING = re.compile(r"^\s*(?:#{1,6}\s+|[-*]\s+)")
CLAUSE = re.compile(r"(?im)^\s*(?:#{1,6}\s+)?pasal\s+(\d+)[a-z]?\s*(?:[.\-–—])?\s*$")
TABLE_HEAD = re.compile(r"(?i)\b(?:pasal|bab|bagian|paragraf)\s+(?:\d+|[IVXLCDM]+)\b")
RISK_PATTERNS = {
    "currency": r"(?i)\b(?:rp\.?\s*\d|rupiah)\b|\bRp\.(?=\s|$)",
    "measurement": r"(?i)\bm\?|\b\d[\d,.]*\s*(?:mm|cm|m[²³23]?|km|kg|ton|liter|hektar|ha)\b",
    "comparison": r"(?:[<>≥≤]=?\s*\d|\d\s*[<>≥≤])",
    "fraction": r"(?<![\w/])\d{1,3}\s*/\s*\d{1,3}(?![\w/])|[½¼¾⅓⅔⅛⅜⅝⅞]",
    "dot_leader_values": r"\.{3,}\s*[-+]?\s*\d",
}


def historical_spelling(word: str) -> str:
    """Map old digraphs in one pass so new j from dj is preserved."""
    return DIALECT.sub(lambda match: HISTORICAL[match[0]], word)


def suffix_roots(word: str) -> set[str]:
    roots = {word}
    for ending in SUFFIXES:
        if word.endswith(ending) and len(word) >= len(ending) + 3:
            roots.add(word[:-len(ending)])
    return roots


def affix_roots(word: str) -> set[str]:
    roots = suffix_roots(word)
    if word.endswith(("nya", "lah", "kah", "pun")) and len(word) >= 6:
        roots.update(suffix_roots(word[:-3]))
    for candidate in tuple(roots):
        for prefix in PREFIXES:
            tail = candidate.removeprefix(prefix)
            if tail != candidate and len(tail) >= 3:
                roots.add(tail)
                if prefix in RESTORE:
                    roots.add(RESTORE[prefix] + tail)
    return roots


@lru_cache(maxsize=16384)
def known(word: str, historical: bool) -> bool:
    return bool(LEXICON & affix_roots(word)
                or historical and LEXICON & affix_roots(historical_spelling(word)))


def near_legal_anchor(word: str) -> bool:
    for anchor in LEGAL_ANCHORS:
        if len(word) == len(anchor):
            if sum(a != b for a, b in zip(word, anchor)) == 1:
                return True
        elif len(word) == len(anchor) - 1:
            if any(anchor[:index] + anchor[index + 1:] == word for index in range(len(anchor))):
                return True
        elif len(word) == len(anchor) + 1:
            if any(word[:index] + word[index + 1:] == anchor for index in range(len(word))):
                return True
    return False


def plausible_name(word: str) -> bool:
    # Indonesian digraphs act as single consonants. Allow ordinary two-letter
    # clusters for loanwords, but reject vowelless strings and rare sequences.
    stem = re.sub(r"ng|ny|sy|kh", "n", word)
    return bool(re.search(r"[aiueo]", stem)) and not re.search(
        r"[bcdfghjklmnpqrstvwxyz]{3}|[^aiueo]y[^aiueo]", stem
    )


def table_rows(text: str) -> list[str]:
    pipes = [line for line in text.splitlines() if line.count("|") >= 3]
    rows = re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", text)
    cells = [re.findall(r"(?is)<t[dh]\b[^>]*>(.*?)</t[dh]>", row) for row in rows]
    numeric_cell = re.compile(r"(?:Rp\.?\s*)?\d+(?:[.,]\d+)*%?", re.I)
    data = [row for row in cells if sum(bool(cell.strip()) for cell in row) >= 2
            and any(numeric_cell.fullmatch(cell.strip()) for cell in row)]
    return pipes + [" | ".join(row) for row in data] if len(data) >= 2 else pipes


def assess_page(
    text: str,
    *,
    source: str = "ocr",
    year: int | None = None,
    line_confidences: Iterable[float | None] = (),
    blocks: Iterable[dict] = (),
    layout: str | None = None,
    previous_article: int | None = None,
) -> dict:
    """Return metrics, reason codes and a route without modifying input text."""
    if source not in {"native", "text", "ocr", "hybrid"}:
        raise ValueError(f"unrecognized page source: {source}")
    native = source in {"native", "text", "hybrid"}
    historical = year is None or year < 1973
    raw_confidence = list(line_confidences)
    confidence = [value if isinstance(value, (int, float)) and not isinstance(value, bool)
                  and math.isfinite(value) and 0 <= value <= 1 else None
                  for value in raw_confidence]
    lines = [FORMATTING.sub("", line) for line in text.splitlines()]
    lexical = unknown = odd = tokens = fragments = noise_lines = 0
    legal_typos = set()
    for index, line in enumerate(lines):
        line_conf = confidence[index] if index < len(confidence) else None
        words = WORD.findall(line)
        line_unknown = line_evaluated = implausible = upper_unknown = 0
        for word in words:
            folded = word.lower()
            plausible = known(folded, historical)
            if ROMAN.fullmatch(word) or (word.isascii() and word.isupper() and len(word) <= 4):
                continue
            if len(word) <= 2 and not plausible:
                continue
            if word.isupper() and not plausible:
                upper_unknown += 1
                implausible += not plausible_name(historical_spelling(folded) if historical else folded)
            if not plausible and near_legal_anchor(folded):
                legal_typos.add(word)
            elif not plausible and (word.istitle() or word.isupper()
                                    and plausible_name(historical_spelling(folded) if historical else folded)):
                continue
            line_evaluated += 1
            line_unknown += not plausible
        lexical += line_evaluated
        unknown += line_unknown
        line_tokens = LOOSE_TOKEN.findall(line)
        tokens += len(line_tokens)
        for token in line_tokens:
            if re.search(r'[¡�•»«¤Þ]|Ã.|Â.|â€|(?i:\bm\?)', token) or re.search(
                r'[^\W\d_][“”"\'’][^\W\d_]|(?<!\d)\d+[a-zA-Z]{2,}|[a-zA-Z]{2,}\d+', token
            ) or re.match(r'^["“][a-z]{3,}$', token):
                odd += 1
            if re.fullmatch(r"[a-z]{1,2}", token) and token not in LEXICON:
                fragments += 1
        if (line_evaluated >= 3 and line_unknown == line_evaluated
                or line.isupper() and upper_unknown and
                (implausible or upper_unknown == len(words) and line_conf is not None and line_conf < 0.80)):
            noise_lines += 1

    def rate(value: int, total: int) -> float:
        return round(value / total, 5) if total else 0.0

    confidence = [value for value in confidence if value is not None]
    metrics = {
        "tokens": tokens, "lexical_tokens": lexical, "oov_tokens": unknown,
        "oov_rate": rate(unknown, lexical), "anomalous_tokens": odd,
        "glyph_anomaly_rate": rate(odd, tokens), "short_fragments": fragments,
        "short_fragment_rate": rate(fragments, tokens), "bleed_candidate_lines": noise_lines,
        "confidence_lines": len(confidence),
        "below_070_fraction": rate(sum(value < 0.70 for value in confidence), len(confidence))
        if confidence else None,
        "below_080_fraction": rate(sum(value < 0.80 for value in confidence), len(confidence))
        if confidence else None,
        "suspect_legal_tokens": sorted(legal_typos),
    }
    rows = table_rows(text)
    if layout:
        rows.extend(table_rows(layout))
    for block in blocks:
        if "table" in block.get("label", "").lower():
            rows.extend(table_rows(block.get("text", "")))
    spaced_rows = [line for line in lines if re.search(r"\S {3,}\S {3,}\S", line)
                   and re.search(r" {3,}(?:Rp\.?\s*)?\d[\d,.]*(?:\s|$)", line)]
    if len(spaced_rows) >= 3:
        rows.extend(spaced_rows)
    risks = [name for name, pattern in RISK_PATTERNS.items() if re.search(pattern, text)]
    # An amount alone on its line; prose that merely wraps before "Rp" is not detached.
    if len(re.findall(r"(?im)^\s*Rp\.?[ \t]*\d[\d.,]*(?:[ \t]*-+)?[ \t]*$", text)) >= 2:
        risks.append("detached_currency_values")
    if rows:
        risks.append("table_candidate")
    if any(re.match(r"(?i)^(?:pasal|bab|bagian|paragraf)\s+(?:\d+|[IVXLCDM]+)\s*$", cell.strip())
           for row in rows for cell in re.split(r"\|| {3,}", row)):
        risks.append("legal_headings_inside_table_candidate")
    articles = [int(match) for match in CLAUSE.findall(text)]
    if previous_article is not None:
        articles.insert(0, previous_article)
    if any(right > left + 1 for left, right in zip(articles, articles[1:])):
        risks.append("possible_article_number_gap")
    reasons = list(risks)
    if tokens < (1 if native else 10):
        reasons.append("empty_or_sparse")
    if lexical >= 10 and metrics["oov_rate"] >= (0.44 if native and historical else 0.32 if native else 0.20):
        reasons.append("high_oov")
    if odd and (not native or metrics["glyph_anomaly_rate"] >= 0.03):
        reasons.append("glyph_anomalies")
    if fragments >= 3 and metrics["short_fragment_rate"] >= 0.08:
        reasons.append("short_fragments")
    if noise_lines and not native:
        reasons.append("bleed_through_candidate")
    if legal_typos and not native:
        reasons.append("suspect_legal_words")
    if re.search(r"(?m)^\s*(?i:pasal)\s+[ivxlcdm]+\s*$", text):
        reasons.append("lowercase_roman_article")
    if confidence and (metrics["below_070_fraction"] >= 0.1 or metrics["below_080_fraction"] >= 0.2):
        reasons.append("low_confidence_tail")

    quality_reasons = set(reasons) - set(risks)
    structural = {"legal_headings_inside_table_candidate", "possible_article_number_gap"}
    if (structural.intersection(risks) and (not native or quality_reasons)
            or not native and ("table_candidate" in risks or len(risks) >= 2)
            or "detached_currency_values" in risks
            or metrics["oov_rate"] >= 0.45 and lexical >= 10
            or metrics["glyph_anomaly_rate"] >= 0.10 and odd >= 3):
        route = "escalate_hard_page"
    elif quality_reasons:
        route = "retry_contrast"
    else:
        route = "accept_native" if native else "accept_local_ocr"
    return {"metrics": metrics, "reasons": reasons, "route": route}
