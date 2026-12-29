"""Unicode integrity guard and cross-source proof for a PDF's digital text layer.

One idea, one function: a PDF text layer is trusted when an independent reading of the
same page prints the same text. The same comparator ``layer_matches_reading`` verifies
Latin pages against Indra and non-Latin pages against a script reader.

Zero word lists and zero word regexes. Simplified from the frozen study rule (rule_v2)
by removing every condition that changed no decision on the Round 1/2 judged pages and
the 13,503 national rejected pages, while leaving Wingdings bullets (U+F000..F0FF) alone.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter

from ..read import script_reader
from ..record import INDRA, POPPLER, SCRIPT_READER, reading_text
from .ocr_router import DualCharLM

RASTER_THRESHOLD = 0.72
MIN_NONSPACE = 80
MAX_C0_CTRL_FRAC = 0.005
MAX_PRES_FRAC = 0.05
MIN_NL_ALPHA_CHECK = 20
MIN_TOP_NL_SHARE = 0.95

MAX_TD_COUNT = 7
RASTER_STRICT_CUTOFF = 0.05
WF1_BORN_DIGITAL = 0.95
WR_BORN_DIGITAL = 0.95
WF1_WITH_RASTER = 0.990
WR_WITH_RASTER = 0.985
MIN_C3_REC = 0.95
MIN_DIG_COUNT = 5
MIN_DIG_REC = 0.92
MAX_ORDER_EXCESS = 0.035

# Text-level pre-gate before running the visual script classifier (other-alphabets study).
SCRIPT_GATE_MIN_LINES = 3
SCRIPT_GATE_MAX_CONF = 0.89
SCRIPT_GATE_MIN_BPC = 4.2
SCRIPT_GATE_MAX_DIGIT_FRAC = 0.35
SCRIPT_GATE_DIGIT_CONF_FLOOR = 0.70

TAG_RE = re.compile(r"<[^>]+>")
MD_HDR_RE = re.compile(r"(?m)^\s*#+\s*")
BIDI_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u0640]")
TD_RE = re.compile(r"<t[dh]\b", re.IGNORECASE)
DIG_RE = re.compile(r"\d+")
# Unspaced-script characters (CJK, Kana, Khmer, Thai) are tokenized individually so token
# F1 and bigram order work identically for spaced and unspaced scripts alike.
TOKEN_RE = re.compile(
    r"[\u0e00-\u0e7f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]|[^\W_]+",
    re.UNICODE,
)


def _script_family(char: str) -> str:
    name = unicodedata.name(char, "")
    if "LATIN" in name:
        return "LATIN"
    if "ARABIC" in name:
        return "ARABIC"
    if "CYRILLIC" in name:
        return "CYRILLIC"
    if "CJK" in name or "IDEOGRAPH" in name or "HIRAGANA" in name or "KATAKANA" in name:
        return "CJK"
    if "HANGUL" in name:
        return "HANGUL"
    if "DEVANAGARI" in name:
        return "DEVANAGARI"
    if "GREEK" in name:
        return "GREEK"
    if "HEBREW" in name:
        return "HEBREW"
    if "THAI" in name:
        return "THAI"
    if "KHMER" in name:
        return "KHMER"
    if "GEORGIAN" in name:
        return "GEORGIAN"
    return "OTHER"


def _is_wingdings_pua(char: str) -> bool:
    code = ord(char)
    return 0xF000 <= code <= 0xF0FF


def nonspace_count(text: str) -> int:
    return sum(1 for char in BIDI_RE.sub("", text) if not char.isspace())


def nonlatin_alpha_count(text: str) -> int:
    return sum(1 for char in text if char.isalpha() and _script_family(char) != "LATIN")


def unicode_guard(text: str) -> tuple[bool, str]:
    """Check a text layer for broken Unicode encoding before accepting it.

    Leaves Wingdings/Symbol bullet PUA (U+F000..F0FF) alone. Short clean pages pass;
    length gating belongs to cross-source promotion, not Tier 1 rejection.
    """
    stripped = BIDI_RE.sub("", text)
    nonspace = [char for char in stripped if not char.isspace()]
    n_ns = len(nonspace)
    if n_ns == 0:
        return True, "ok"
    if any(char == "\ufffd" for char in nonspace):
        return False, "replacement_chars"
    if any(unicodedata.category(char) == "Co" and not _is_wingdings_pua(char) for char in nonspace):
        return False, "pua_chars"
    controls = [sum(unicodedata.category(char) == "Cc" and char not in "\r\t\x0c" for char in line)
                for line in text.split("\n")]
    # On one line only it is a stamp or footer in a broken font, and the body is sound.
    if sum(map(bool, controls)) > 1 and sum(controls) / n_ns >= MAX_C0_CTRL_FRAC:
        return False, "c0_controls"
    pres = sum(
        1 for char in nonspace
        if (0xFB50 <= ord(char) <= 0xFDFF) or (0xFE70 <= ord(char) <= 0xFEFF)
    )
    if pres / n_ns >= MAX_PRES_FRAC:
        return False, "arabic_presentation_forms"
    nl_scripts: Counter[str] = Counter()
    for char in nonspace:
        if char.isalpha():
            family = _script_family(char)
            if family != "LATIN":
                nl_scripts[family] += 1
    nl_alpha = sum(nl_scripts.values())
    if nl_alpha >= MIN_NL_ALPHA_CHECK:
        top_share = max(nl_scripts.values()) / nl_alpha
        if top_share < MIN_TOP_NL_SHARE:
            return False, "mixed_nonlatin_scripts"
    return True, "ok"


def _multiset_prf(a: Counter, b: Counter) -> tuple[float, float, float]:
    sa, sb = sum(a.values()), sum(b.values())
    if not sa or not sb:
        return 0.0, 0.0, 0.0
    overlap = sum((a & b).values())
    precision = overlap / sa
    recall = overlap / sb
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return f1, precision, recall


def _clean_layer(raw: str) -> str:
    return BIDI_RE.sub("", unicodedata.normalize("NFKC", raw))


def _clean_other(raw: str) -> str:
    text = html.unescape(TAG_RE.sub(" ", raw))
    text = MD_HDR_RE.sub("", text)
    return BIDI_RE.sub("", unicodedata.normalize("NFKC", text))


def layer_matches_reading(
    poppler_text: str,
    other_text: str,
    *,
    raster: float = 0.0,
    image_body: bool = False,
) -> tuple[bool, str, dict]:
    """Whether ``poppler_text`` is proved by an independent reading ``other_text`` of the same page.

    Works identically for Latin pages (compared against Indra) and non-Latin pages (compared
    against a script reader).
    """
    if image_body:
        return False, "image_body", {}
    if raster >= RASTER_THRESHOLD:
        return False, "high_raster", {}
    if nonspace_count(poppler_text) < MIN_NONSPACE:
        return False, "short_text", {}
    ok_u, why_u = unicode_guard(poppler_text)
    if not ok_u:
        return False, why_u, {}
    if not other_text or not other_text.strip():
        return False, "no_other_reading", {}

    td_count = len(TD_RE.findall(other_text))
    if td_count > MAX_TD_COUNT:
        return False, "keep_structured_table", {"td_count": td_count}

    pop = _clean_layer(poppler_text)
    other = _clean_other(other_text)

    pw = [token.lower() for token in TOKEN_RE.findall(pop)]
    ow = [token.lower() for token in TOKEN_RE.findall(other)]
    w_f1, _, w_r = _multiset_prf(Counter(pw), Counter(ow))
    bg_f1, _, _ = _multiset_prf(Counter(zip(pw, pw[1:])), Counter(zip(ow, ow[1:])))

    pa = "".join(char.lower() for char in pop if char.isalnum())
    oa = "".join(char.lower() for char in other if char.isalnum())
    _, _, c3_r = _multiset_prf(
        Counter(pa[i:i + 3] for i in range(max(0, len(pa) - 2))),
        Counter(oa[i:i + 3] for i in range(max(0, len(oa) - 2))),
    )

    pd = Counter(DIG_RE.findall(pop))
    od = Counter(DIG_RE.findall(other))
    n_od = sum(od.values())
    _, _, d_r = _multiset_prf(pd, od) if (pd or od) else (0.0, 0.0, 1.0)

    order_excess = (2.0 * w_f1 - 1.0) - bg_f1
    metrics = {
        "w_f1": round(w_f1, 4),
        "w_r": round(w_r, 4),
        "c3_r": round(c3_r, 4),
        "d_r": round(d_r, 4) if n_od else None,
        "order_excess": round(order_excess, 4),
    }

    wf_min = WF1_WITH_RASTER if raster > RASTER_STRICT_CUTOFF else WF1_BORN_DIGITAL
    wr_min = WR_WITH_RASTER if raster > RASTER_STRICT_CUTOFF else WR_BORN_DIGITAL
    if w_f1 < wf_min or w_r < wr_min:
        return False, "low_token_agreement", metrics
    if c3_r < MIN_C3_REC:
        return False, "content_loss", metrics
    if n_od >= MIN_DIG_COUNT and d_r < MIN_DIG_REC:
        return False, "digit_loss", metrics
    if order_excess > MAX_ORDER_EXCESS:
        return False, "reading_order_mismatch", metrics
    return True, "accept_cross_source", metrics


def cross_source_quality(page: dict, *, image_body: bool = False,
                         engines: tuple[str, ...] = (INDRA, SCRIPT_READER)) -> dict | None:
    """Tier 1 quality verdict when an independent reading in ``page['candidates']`` proves the Poppler layer."""
    candidates = page.get("candidates") or {}
    poppler = candidates.get(POPPLER)
    if not poppler or not poppler.get("text"):
        return None
    raster = float(page.get("raster_axis_coverage") or 0.0)
    pop_text = poppler["text"]
    for engine in engines:
        reading = candidates.get(engine)
        if not reading or (engine == SCRIPT_READER and not script_reader.has_script_letters(reading)):
            continue
        other_text = reading.get("markdown") or reading.get("text") or ""
        ok, _, metrics = layer_matches_reading(pop_text, other_text, raster=raster, image_body=image_body)
        if ok:
            return {"router": "cross_source", "route": "accept_native", "reasons": [],
                    "metrics": {"verified_by": engine, **metrics}}
    return None


def wants_script_gate_from_reading(
    reading: dict | None,
    lm: DualCharLM,
    *,
    poppler_text: str = "",
) -> tuple[bool, float]:
    """Whether an Indra reading (or rejected digital text layer) should enter the visual script classifier."""
    lines = (reading or {}).get("lines") or []
    confs = [line["conf"] for line in lines if line.get("conf") is not None]
    mean_conf = (sum(confs) / len(confs)) if confs else 0.0
    if nonlatin_alpha_count(poppler_text) >= MIN_NL_ALPHA_CHECK:
        return True, round(mean_conf, 4)
    if len(lines) < SCRIPT_GATE_MIN_LINES or mean_conf >= SCRIPT_GATE_MAX_CONF:
        return False, round(mean_conf, 4)
    body = "\n".join(line["text"].strip() for line in lines)
    chars = "".join(body.split())
    if not chars:
        return False, round(mean_conf, 4)
    digit_frac = sum(char.isdigit() for char in chars) / len(chars)
    # When Indra's confidence is very low (< 0.70), Hangul/CJK blocks are misread as digits.
    if mean_conf >= SCRIPT_GATE_DIGIT_CONF_FLOOR and digit_frac > SCRIPT_GATE_MAX_DIGIT_FRAC:
        return False, round(mean_conf, 4)
    if lm.bits_per_char(body)["min_bpc"] < SCRIPT_GATE_MIN_BPC:
        return False, round(mean_conf, 4)
    return True, round(mean_conf, 4)


def wants_script_gate(page: dict, lm: DualCharLM, *, needs_indra: bool = False) -> tuple[bool, float]:
    """Whether a stored page needs the visual script classifier during ``records-pass``."""
    candidates = page.get("candidates") or {}
    if page.get("status") == "failed":
        return False, 0.0
    gate = page.get("script_gate") or {}
    if gate.get("model_sha256") == script_reader.CLASSIFIER_SHA256:
        if gate.get("revision") == script_reader.GATE_REVISION or not gate.get("routed"):
            return False, 0.0
        if script_reader.is_readable(candidates.get(SCRIPT_READER)):
            return False, 0.0
        # The old summary omitted the runner-up scores and only kept the chosen reader.
        # Retry an old rejected reading even if the Indra pre-gate would now skip it.
        _, confidence = wants_script_gate_from_reading(candidates.get(INDRA), lm)
        return True, confidence
    if SCRIPT_READER in candidates:
        _, confidence = wants_script_gate_from_reading(candidates.get(INDRA), lm)
        return True, confidence
    if page.get("selected_engine") == POPPLER and not needs_indra:
        return False, 0.0
    poppler_text = (candidates.get(POPPLER) or {}).get("text") or ""
    return wants_script_gate_from_reading(candidates.get(INDRA), lm, poppler_text=poppler_text)


def update_saved_script_gate(page: dict) -> None:
    """Apply a Latin decision from already stored evidence when it is sufficient."""
    gate = page.get("script_gate") or {}
    candidate = (page.get("candidates") or {}).get(SCRIPT_READER)
    if (gate.get("model_sha256") == script_reader.CLASSIFIER_SHA256
            and "revision" not in gate and candidate and candidate.get("script") == "chinese"
            and not script_reader.is_readable(candidate) and script_reader.can_recheck_latin(gate)
            and script_reader.latin_agrees(candidate, reading_text(page, INDRA), cjk=True)):
        page["script_gate"] = {**gate, "revision": script_reader.GATE_REVISION, "routed": None}


def active_script_reading(page: dict) -> dict | None:
    gate = page.get("script_gate") or {}
    if gate.get("revision") == script_reader.GATE_REVISION and gate.get("routed") is None:
        return None
    return page["candidates"].get(SCRIPT_READER)


def apply_script_verdict(page: dict, *, image_body: bool = False) -> bool:
    """Select the text layer if proved by ``script_reader``, else publish ``script_reader`` or mark unread.

    A Latin decision leaves selection to the normal router, with the probe kept as evidence.
    """
    candidate = active_script_reading(page)
    if candidate is None:
        return False
    if (proved := cross_source_quality(page, image_body=image_body, engines=(SCRIPT_READER,))) is not None:
        page.update(tier=1, selected_engine=POPPLER, status="auto_accepted", quality=proved)
        return True
    metrics = {
        "script": candidate.get("script"),
        "reader": candidate.get("reader"),
        "conf": candidate.get("conf"),
    }
    if script_reader.is_readable(candidate):
        page.update(
            tier=2,
            selected_engine=SCRIPT_READER,
            status="needs_review",
            quality={"router": "script_reader", "route": "accept_script_reader",
                     "reasons": ["non_latin_script_ocr"], "metrics": metrics},
        )
    else:
        page.update(
            tier=2,
            selected_engine=None,
            status="needs_review",
            quality={"router": "script_reader", "route": "unread_script",
                     "reasons": ["non_latin_script_unread"], "metrics": metrics},
        )
    return True


def script_doubts(page: dict) -> list[str]:
    """Doubt reasons contributed by a ``script_reader`` verdict on a published page."""
    if SCRIPT_READER not in (page.get("candidates") or {}):
        return []
    if page.get("selected_engine") == SCRIPT_READER:
        return ["non_latin_script_ocr"]
    if page.get("selected_engine") is None:
        return ["non_latin_script_unread"]
    return []
