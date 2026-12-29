"""A warm Indra tiny worker for Tier 2, and the client that drives it.

The worker loads the model once and reads page images it is sent, so a run pays
the ONNX start-up per worker, not per PDF. It reads each image as ``indra-ocr
--variant tiny`` reads a PNG from ``pdftoppm -png``, so the readings are identical.

With a verified ``--lm-model`` (.npz, no pickle) the worker also proposes word edits from the CTC logits of the
same pass, without changing the greedy reading. An edit needs visual doubt and support at the changed
characters, a replacement the clean corpus knows and an old word it does not, and Indonesian text around it.
The edits become the ``indra_tiny_lm`` candidate in ``guided_reading``. No word lists.

Protocol, one JSON object per line. The worker prints ``{"ready": "indra-ocr 1.3.1"}``
after loading, then answers each ``{"images": {"3": "/tmp/p3.ppm"}}`` (page number to
image path) with ``{"pages": {"3": {"markdown", "lines", "blocks"}}, "errors": [...]}``
(plus ``"guided": {"3": [edit, ...]}`` when an LM model is loaded). EOF on stdin ends the worker.

Run the worker with ``uv run --no-project --with indra-ocr==VERSION python indra_worker.py``.
The client half needs only the standard library.
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import hashlib
import json
import math
import queue
import re
import subprocess
import sys
import tempfile
import threading
import unicodedata
from pathlib import Path

KEYS = ("markdown", "lines", "blocks")
GUIDED_ENGINE = "indra_tiny_lm"
LATIN_SHARE = 0.8      # a reading is clear Latin script when at least this share of its letters is Latin,
LATIN_LETTERS = 30     # there are at least this many Latin letters (a page with less is too little to judge),
MIN_CONF = 0.7         # and its mean line confidence is at least this. The turn of a page needs all three.
UPSIDE_DOWN_BELOW = 0.92   # a page Indra reads at rotation 0 with a mean confidence under this is read once more upside down
UPSIDE_DOWN_GAIN = 0.05    # and that second reading is kept when its confidence is this much higher

# Limits of the guided reading, set on pages read before (docs/ocr-accuracy.md).
SCRIPT_PENALTY = 6.0   # logit cost of a symbol outside printable ASCII and a few typographic marks
LM_WEIGHT, WORD_BONUS, BEAM, CAND_FLOOR = 0.30, 1.20, 8, 3e-3   # the beam search
UNSURE_LINE = 0.82     # a line is decoded again only when one of its characters has a peak probability below this
CHANGED_MIN, CHANGED_MAX = 0.80, 0.90   # at the changed characters the lowest peak is below the first, the highest below the second
SUPPORT, SUPPORT_CAPS = 0.02, 0.03      # the image gives each new character at least this probability (capitals: this)
NEW_DF, NEW_DF_CAPS = 10, 20            # laws of the clean corpus that show the new word (the old word needs none)
PAGE_CONFIDENT = 0.92  # a word read this surely anywhere on the page is never changed
CONTEXT_PEAK = 0.80    # a word is context for the language fit when its characters are at least this sure
CONTEXT_BPC = 4.0      # bits per character of the context under the law model, at most this
CONTEXT_KNOWN = 0.50   # and this share of its words are known to the corpus (KNOWN_DF laws)
PAGE_BPC, PAGE_KNOWN = 5.0, 0.55       # the same for the sure words of a whole page
KNOWN_DF = 3
NON_LATIN_PEAK = 0.65  # one non-Latin letter this sure marks a line as foreign script (two such letters always do)
MIN_WORD, MAX_EDIT = 3, 2

ALLOWED_EXTRA_CHARS = frozenset("§°±–—‘’“”…•²³×÷½¼¾")
ROMAN_LETTERS = frozenset("IVXLCDM")
WORD_EDGE_RE = re.compile(r"^([^A-Za-zÀ-ÖØ-öø-ÿ0-9]*)([A-Za-zÀ-ÖØ-öø-ÿ0-9]+)([^A-Za-zÀ-ÖØ-öø-ÿ0-9]*)$")
ALPHA_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{3,}")


class WorkerError(RuntimeError):
    """The worker did not start, died, timed out or answered badly."""


def word_hash64(word_lower: str) -> int:
    """Deterministic 64-bit hash of a lowercased UTF-8 word."""
    return int.from_bytes(hashlib.blake2b(word_lower.encode("utf-8"), digest_size=8).digest(), "little")


def verify_lm_file(path: Path, expected_sha256: str | None = None) -> str:
    """Return the SHA-256 of ``path`` and verify it against ``expected_sha256`` if given."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"{path} is not the pinned LM model: sha256 {digest} != {expected_sha256}")
    return digest


def split_token_edges(token: str) -> tuple[str, str, str] | None:
    """Split a token into (leading_punct, alphanumeric_core, trailing_punct), or None."""
    match = WORD_EDGE_RE.match(token)
    return (match.group(1), match.group(2), match.group(3)) if match else None


def is_roman_numeral(core: str) -> bool:
    return 0 < len(core) <= 6 and all(ch in ROMAN_LETTERS for ch in core)


def _case_compatible(old_core: str, new_core: str, first_char_changed: bool) -> bool:
    if old_core.isupper():
        return new_core.isupper()
    if old_core.islower():
        if new_core.islower():
            return True
        return first_char_changed and new_core[0].isupper() and new_core[1:].islower()
    if old_core[0].isupper() and old_core[1:].islower():
        return new_core[0].isupper() and new_core[1:].islower()
    return False


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


class _DigitNeutralLM:
    """Wraps indra_ocr.lm.NgramLM so digits 0..9 share identical LM probability under every history."""

    def __init__(self, base_lm, vocab):
        self.base = base_lm
        self.bits = base_lm.bits
        self.order = base_lm.order
        self.vocab_size = base_lm.vocab_size
        self.digit_ids = frozenset(vocab.chars.index(d) + 1 for d in "0123456789")
        self.digit_packed = frozenset(d + 1 for d in self.digit_ids)
        self.canon_id = vocab.chars.index("0") + 1
        self.canon_packed = self.canon_id + 1
        self.log10 = math.log(10.0)
        self.max_logp = base_lm.max_logp

    def _canon_key(self, key: int) -> tuple[int, bool]:
        bits = self.bits
        mask = (1 << bits) - 1
        ct = key & mask
        is_dig = ct in self.digit_packed
        out = self.canon_packed if is_dig else ct
        hist = key >> bits
        shift = bits
        while hist:
            tok = hist & mask
            if tok in self.digit_packed:
                tok = self.canon_packed
            out |= tok << shift
            hist >>= bits
            shift += bits
        return out, is_dig

    def logp(self, hist: tuple, token: int) -> float:
        canon_hist = tuple(self.canon_id if x in self.digit_ids else x for x in hist)
        if token in self.digit_ids:
            return self.base.logp(canon_hist, self.canon_id) - self.log10
        return self.base.logp(canon_hist, token)

    def logp_keys(self, keys: list[int]) -> list[float]:
        mapped = [self._canon_key(key) for key in keys]
        vals = self.base.logp_keys([item[0] for item in mapped])
        return [val - self.log10 if item[1] else val for val, item in zip(vals, mapped)]


class GuidedLM:
    """No-pickle Indonesian-law 5-gram LM + corpus word-attestation table for Indra tiny."""

    def __init__(self, path: Path, vocab, expected_sha256: str | None = None):
        from indra_ocr import ctc, lm as indra_lm

        np = ctc.np
        self.sha256 = verify_lm_file(path, expected_sha256)
        self.vocab = vocab
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["vocab_size"]) != vocab.n_classes:
                raise ValueError(f"LM vocab size {int(archive['vocab_size'])} != Indra vocab {vocab.n_classes}")
            self.word_hashes = np.ascontiguousarray(archive["word_hashes"], dtype=np.uint64)
            self.word_dfs = np.ascontiguousarray(archive["word_df"], dtype=np.uint32)
        self.lm = _DigitNeutralLM(indra_lm.NgramLM(path), vocab)
        self.char_to_id = {ch: idx + 1 for idx, ch in enumerate(vocab.chars)}
        ok = np.zeros(vocab.n_classes, dtype=bool)
        ok[0] = True
        for idx, ch in enumerate(vocab.chars):
            if len(ch) == 1 and ((32 <= ord(ch) <= 126) or ch in ALLOWED_EXTRA_CHARS):
                ok[idx + 1] = True
        self.script_ok = ok
        self._np = np

    def word_df(self, word_lower: str) -> int:
        """In how many clean laws the corpus saw ``word_lower``."""
        np = self._np
        key = np.uint64(word_hash64(word_lower))
        pos = int(np.searchsorted(self.word_hashes, key))
        return int(self.word_dfs[pos]) if pos < len(self.word_hashes) and self.word_hashes[pos] == key else 0

    def decode_beam(self, logits) -> str:
        from indra_ocr import ctc, lm as indra_lm

        adj = logits.copy()
        adj[:, ~self.script_ok] -= SCRIPT_PENALTY
        ids, _ = indra_lm.beam_search(*ctc.lm_inputs(adj, floor=CAND_FLOOR), self.lm, alpha=LM_WEIGHT, beta=WORD_BONUS,
                                      beam=BEAM, cand_floor=CAND_FLOOR)
        return self.vocab.decode(ids)

    def text_bpc(self, text: str) -> float:
        """Mean bits per character of ``text`` under the Indonesian-law 5-gram LM. The case is kept: the model
        has seen the capitals of headings, and lower-casing them raised Indonesian capitals from a median of
        1.5 to 2.5 bits (docs/ocr-accuracy.md)."""
        ids = self.vocab.encode(text)
        if not ids:
            return 99.0
        hist: tuple[int, ...] = (-1,) * (self.lm.order - 1)
        total = 0.0
        for tid in ids:
            total += self.lm.logp(hist, tid)
            hist = hist[1:] + (tid,)
        return -total / (len(ids) * math.log(2.0))

    def fits(self, cores: list[str], bpc: float, known: float) -> bool:
        """Whether ``cores`` read as Indonesian: low bits per character and mostly words the corpus knows."""
        return (self.text_bpc(" ".join(cores)) <= bpc
                and sum(self.word_df(word.lower()) >= KNOWN_DF for word in cores) / len(cores) >= known)


def _probs(logits, frames: slice, np):
    sub = logits[frames]
    exp = np.exp(sub - sub.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)


def _spans(text: str) -> list[tuple[str, int, int]]:
    """The whitespace-separated tokens of ``text`` with their start and end."""
    return [(found.group(), found.start(), found.end()) for found in re.finditer(r"\S+", text)]


def line_has_non_latin(text: str, char_probs: list[float]) -> bool:
    """True if a line contains real non-Latin script (Arabic, Cyrillic, CJK, Greek, etc.): two such
    letters, or one with peak probability of at least ``NON_LATIN_PEAK``."""
    non_latin = 0
    for idx, ch in enumerate(text):
        if ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN"):
            non_latin += 1
            if non_latin >= 2 or (idx < len(char_probs) and char_probs[idx] >= NON_LATIN_PEAK):
                return True
    return False


def _cores(tokens: list[tuple[str, int, int]], probs: list[float], floor: float, skip: int | None = None) -> list[str]:
    """The alphabetic words of ``tokens`` (3 letters or more, no Roman numeral) whose characters all have a peak
    probability of at least ``floor``. Token number ``skip`` is left out."""
    cores = []
    for number, (token, start, _) in enumerate(tokens):
        parts = split_token_edges(token)
        if number == skip or parts is None or any(ch.isdecimal() for ch in token):
            continue
        pre, core, _ = parts
        if len(core) >= 3 and core.isalpha() and not is_roman_numeral(core) \
                and min(probs[start + len(pre):start + len(pre) + len(core)]) >= floor:
            cores.append(core)
    return cores


def _is_indonesian_around(tokens: list[tuple[str, int, int]], probs: list[float], number: int, model: GuidedLM,
                          page_fits: bool) -> bool:
    """Whether token ``number`` sits in Indonesian text, by the law model's own fit on the sure words around it
    (no word list). The sure words within three tokens must fit, as an English phrase inside an Indonesian line
    must not be pulled to Indonesian; then the sure words of the line. A line with fewer than two sure words
    takes the verdict of the page."""
    first = max(0, number - 3)
    near = _cores(tokens[first:number + 4], probs, CONTEXT_PEAK, skip=number - first)
    if len(near) >= 2 and not model.fits(near, CONTEXT_BPC, CONTEXT_KNOWN):
        return False
    line = _cores(tokens, probs, CONTEXT_PEAK, skip=number)
    if len(line) >= 2:
        return model.fits(line, CONTEXT_BPC, CONTEXT_KNOWN)
    return page_fits and (not line or model.word_df(line[0].lower()) >= KNOWN_DF or model.text_bpc(line[0]) <= CONTEXT_BPC)


def _evidence(old: str, new: str, probs: list[float], steps: list[int], logits, model: GuidedLM, floor: float):
    """What the image says about turning ``old`` into ``new``: ``(changed, support)``, or None.

    ``changed`` are the peak probabilities of the characters that change (for an inserted one, the lower of the
    gap's blank and its neighbours). ``support`` is the highest probability the image gives each new character
    (a blank for a deleted one) at those frames. None when a new character has less than ``floor``."""
    np, frames = model._np, len(logits)
    changed, support = [], []
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "insert":
            lo = max(0, steps[a1 - 1] if a1 > 0 else steps[0] - 2)
            hi = min(frames, steps[a1] + 1 if a1 < len(steps) else steps[-1] + 3)
            gap = _probs(logits, slice(lo, hi), np)[:, 0].min() if hi > lo else 1.0
            changed.append(min(float(gap), *(probs[k] for k in (a1 - 1, a1) if 0 <= k < len(probs))))
        else:
            changed += probs[a1:a2]
            lo, hi = (max(0, steps[a1] - 1), min(frames, steps[a2 - 1] + 2)) if op == "replace" \
                else (steps[a1], min(frames, steps[a2 - 1] + 1))
        for ch in (new[b1:b2] if op != "delete" else [None]):
            cid = 0 if ch is None else model.char_to_id.get(ch)
            peak = float(_probs(logits, slice(lo, hi), np)[:, cid].max()) if cid is not None and hi > lo else 0.0
            if peak < floor:
                return None
            support.append(peak)
    return (changed, support) if changed else None


def guard_line_edits(greedy_text: str, beam_text: str, probs: list[float], steps: list[int], logits, model: GuidedLM,
                     sure_words: set[str], page_fits: bool = True) -> list[dict]:
    """The word edits that turn the greedy line into the beam line and pass every guard.

    Words change one for one. Digits, line-end hyphens, punctuation, Roman numerals and words under three
    letters never change. The old word must be unknown to the clean corpus and not read surely elsewhere on the
    page (``sure_words``), the new one known to it. The characters that change must be uncertain in Indra's own
    reading and the image must give the new ones some probability. The line must read as Indonesian.
    Each edit has ``token``, ``old``, ``new``, ``min_p`` (the lowest peak at the changed characters) and ``support_p``."""
    if len(probs) != len(greedy_text) or len(steps) != len(greedy_text) or line_has_non_latin(greedy_text, probs):
        return []
    tokens, beam = _spans(greedy_text), beam_text.split()
    edits: list[dict] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [t[0] for t in tokens], beam, autojunk=False).get_opcodes():
        if tag != "replace" or i2 - i1 != j2 - j1:
            continue
        for number, new_token in zip(range(i1, i2), beam[j1:j2]):
            old_token, start, _ = tokens[number]
            old_parts, new_parts = split_token_edges(old_token), split_token_edges(new_token)
            if (old_parts is None or new_parts is None or old_parts[0] != new_parts[0] or old_parts[2] != new_parts[2]
                    or any(ch.isdecimal() for ch in old_token + new_token)
                    or (number == len(tokens) - 1 and old_token.endswith(("-", "–", "—")))):
                continue
            old, new = old_parts[1], new_parts[1]
            if (old == new or min(len(old), len(new)) < MIN_WORD or not old.isalpha() or not new.isalpha()
                    or is_roman_numeral(old) or is_roman_numeral(new)
                    or _levenshtein(old, new) > min(MAX_EDIT, max(1, min(len(old), len(new)) // 4))
                    or old.lower() in sure_words):
                continue
            caps = old[0].isupper() or old.isupper()
            if model.word_df(old.lower()) > 0 or model.word_df(new.lower()) < (NEW_DF_CAPS if caps else NEW_DF):
                continue
            first = start + len(old_parts[0])
            first_changed = any(op != "equal" and a1 == 0
                                for op, a1, *_ in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes())
            if not _case_compatible(old, new, first_changed) or not _is_indonesian_around(tokens, probs, number, model, page_fits):
                continue
            found = _evidence(old, new, probs[first:first + len(old)], steps[first:first + len(old)], logits, model,
                              SUPPORT_CAPS if caps else SUPPORT)
            if found is None or min(found[0]) >= CHANGED_MIN or max(found[0]) >= CHANGED_MAX:
                continue
            edits.append({"token": number, "old": old_token, "new": new_token, "min_p": round(min(found[0]), 4),
                          "support_p": round(min(found[1]), 4)})
    return edits


def _match_line_capture(line_text: str, captured: list[dict], used: set[int]) -> tuple[dict, int, int] | None:
    """Match a final assembled page line back to its captured rec.onnx logits slice."""
    for idx, rec in enumerate(captured):
        if idx not in used and rec["text"] == line_text:
            used.add(idx)
            return rec, 0, len(line_text)
    # Fallback for lines cut by Indra's split_line(): match exact token-aligned substring
    for rec in captured:
        pos = rec["text"].find(line_text)
        end = pos + len(line_text)
        if pos >= 0 and (pos == 0 or rec["text"][pos - 1].isspace()) and (end == len(rec["text"]) or rec["text"][end].isspace()):
            return rec, pos, end
    return None


def _guided_edits(greedy: dict, captured: list[dict], model: GuidedLM) -> list[dict]:
    """The guarded edits of a page, each with its ``line`` and ``box``."""
    readable = [rec for rec in captured if len(rec["char_probs"]) == len(rec["text"])
                and not line_has_non_latin(rec["text"], rec["char_probs"])]
    sure = [core for rec in readable for core in _cores(_spans(rec["text"]), rec["char_probs"], 0.85)]
    page_fits = len(sure) >= 5 and model.fits(sure[:120], PAGE_BPC, PAGE_KNOWN)
    sure_words = {core.lower() for rec in readable for core in _cores(_spans(rec["text"]), rec["char_probs"], PAGE_CONFIDENT)}
    used: set[int] = set()
    edits: list[dict] = []
    for number, line in enumerate(greedy["lines"]):
        text = line.get("text", "")
        matched = _match_line_capture(text, captured, used) if text and float(line.get("conf", 0.0)) >= 0.5 else None
        if matched is None or matched[0]["logits"] is None:
            continue
        rec, start, end = matched
        probs, steps = rec["char_probs"][start:end], rec["char_steps"][start:end]
        if not probs or min(probs) >= UNSURE_LINE:
            continue
        logits = rec["logits"]
        if (start, end) != (0, len(rec["text"])):   # a fragment of a line Indra cut: its own frames
            first = max(0, steps[0] - 2)
            logits = logits[first:min(len(logits), steps[-1] + 3)]
            steps = [step - first for step in steps]
        beam_text = model.decode_beam(logits)
        if beam_text != text:
            box = [round(float(v), 1) for v in line["box"]] if line.get("box") is not None else None
            edits += [{"line": number, "box": box, **edit}
                      for edit in guard_line_edits(text, beam_text, probs, steps, logits, model, sure_words, page_fits)]
    return edits


def gray_like_png(path: str):
    """Gray pixels exactly as OpenCV's PNG decoder makes them, from a raw PPM.

    ``pdftoppm -png`` takes 5 s a page to compress, and OpenCV's PPM decoder rounds
    gray differently by one level, which changes OCR on degraded scans. An
    uncompressed PNG round trip keeps the same colors and the PNG gray conversion.
    """
    import cv2

    ok, encoded = cv2.imencode(".png", cv2.imread(path, cv2.IMREAD_COLOR), [cv2.IMWRITE_PNG_COMPRESSION, 0])
    if not ok:
        raise ValueError(f"cannot read {path}")
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def latin_share(text: str) -> tuple[float, int]:
    """The share of Latin letters among the letters of ``text`` and how many Latin letters there are."""
    letters = [char for char in text if char.isalpha()]
    latin = sum(unicodedata.name(char, "").startswith("LATIN") for char in letters)
    return (latin / len(letters) if letters else 0.0), latin


def confidence(page) -> float:
    """The mean confidence of the lines of an Indra page, each weighted by its characters."""
    chars = sum(len(line.text) for line in page.lines)
    return sum(line.conf * len(line.text) for line in page.lines) / chars if chars else 0.0


def reads_as_latin(page) -> bool:
    """A reading of clear Latin script, long enough and confident."""
    share, letters = latin_share("".join(line.text for line in page.lines))
    return share >= LATIN_SHARE and letters >= LATIN_LETTERS and confidence(page) >= MIN_CONF


def _ocr_with_capture(converter, gray, lm_model: GuidedLM | None, rotation: int | None = None):
    """Run ``converter.ocr`` while capturing rec.onnx CTC logits in the same pass if ``lm_model`` is set."""
    if lm_model is None or not hasattr(converter, "ocr") or not hasattr(converter.ocr, "rec"):
        page = converter.ocr(gray) if rotation is None else converter.ocr(gray, rotation=rotation)
        return page, []

    from indra_ocr import ctc

    np = ctc.np
    rec_sess = converter.ocr.rec
    vocab = converter.ocr.vocab
    orig_run = rec_sess.run
    captured: list[dict] = []

    def hooked_run(output_names, input_feed, run_options=None):
        result = orig_run(output_names, input_feed) if run_options is None else orig_run(output_names, input_feed, run_options)
        if output_names is not None and "logits" in output_names:
            best, lengths, logits = result[0], result[1], result[2]
            for k in range(len(lengths)):
                n = int(lengths[k])
                seq = best[k, :n]
                keep = (seq != 0) & np.concatenate([[True], seq[1:] != seq[:-1]])
                t_idx = np.nonzero(keep)[0]
                if len(t_idx) == 0:
                    continue
                ids = seq[t_idx].tolist()
                pm = ctc.peak_prob(logits[k, :n][t_idx])
                conf = float(pm.mean())
                if conf < 0.5:
                    continue
                chars, c_probs, c_steps = [], [], []
                for cid, pr, st in zip(ids, pm.tolist(), t_idx.tolist()):
                    piece = vocab.chars[cid - 1]
                    chars.append(piece)
                    for _ in piece:
                        c_probs.append(pr)
                        c_steps.append(st)
                text = "".join(chars)
                keep_logits = logits[k, :n].copy() if min(c_probs) < UNSURE_LINE else None
                captured.append({"text": text, "conf": conf, "char_probs": c_probs, "char_steps": c_steps, "logits": keep_logits})
        return result

    rec_sess.run = hooked_run
    try:
        page = converter.ocr(gray) if rotation is None else converter.ocr(gray, rotation=rotation)
    finally:
        rec_sess.run = orig_run
    return page, captured


def read_page(
    converter,
    image,
    turn: dict | None = None,
    *,
    lm_model: GuidedLM | None = None,
    edits_out: list | None = None,
    rotation: int | None = None,
) -> dict:
    """One page read the way Tier 2 reads it: ``markdown``, ``lines`` and ``blocks`` of the reading.

    ``image`` is the path of a raw PPM, or the gray page ``gray_like_png`` made of one. A ``turn`` dict is filled with
    what Indra reports about the page: ``rotation`` (degrees the content was turned counter-clockwise, undone before
    the reading, so the boxes are in the upright frame), ``skew`` (degrees of tilt undone) and ``vertical``.

    With ``lm_model`` and ``edits_out`` the guarded word edits of the reading that is kept (at its own rotation)
    are appended to ``edits_out``; the greedy reading is unchanged.

    Indra misses some upside-down pages (it reports rotation 0 and reads noise at a low confidence). A page read at
    rotation 0 with a confidence under ``UPSIDE_DOWN_BELOW`` is read once more with the half turn given, and that
    reading replaces the first when it is clearly more confident and is clear Latin script. An upright page reads
    worse upside down, and an upright Arabic or Chinese page that Indra reads as noise stays as it is."""
    gray = gray_like_png(image) if isinstance(image, str) else image
    page, captured = _ocr_with_capture(converter, gray, lm_model, rotation=rotation)
    if page.source == "error":
        raise ValueError(page.note)
    if rotation is None and page.rotation == 0 and not page.vertical and confidence(page) < UPSIDE_DOWN_BELOW:
        again, again_cap = _ocr_with_capture(converter, gray, lm_model, rotation=180)
        if again.source != "error" and confidence(again) >= confidence(page) + UPSIDE_DOWN_GAIN and reads_as_latin(again):
            page, captured = again, again_cap
    if turn is not None:
        turn.update(rotation=int(page.rotation), skew=float(page.skew), vertical=bool(page.vertical))
    lines = []
    for item in page.lines:
        fields = dataclasses.asdict(item)
        if fields.get("words") is None:
            fields.pop("words", None)
        lines.append(fields)
    greedy = {"markdown": page.markdown, "lines": lines, "blocks": page.blocks}
    if lm_model is not None and edits_out is not None and latin_share("".join(ln["text"] for ln in lines))[1] >= LATIN_LETTERS:
        edits_out += _guided_edits(greedy, captured, lm_model)
    return greedy


def serve(threads: int, stdin=sys.stdin, stdout=sys.stdout,
          lm_path: Path | None = None, lm_sha256: str | None = None) -> None:
    import cv2
    import indra_ocr

    cv2.setNumThreads(threads)
    converter = indra_ocr.load(variant="tiny", threads=threads, math=False, furniture=True)
    lm_model = GuidedLM(lm_path, converter.ocr.vocab, expected_sha256=lm_sha256) if lm_path else None
    ready = {"ready": f"indra-ocr {indra_ocr.__version__}"}
    if lm_model is not None:
        ready["lm_sha256"] = lm_model.sha256
    stdout.write(json.dumps(ready) + "\n")
    stdout.flush()
    for line in stdin:
        request = json.loads(line)
        pages, guided_pages, errors = {}, {}, []
        for number, image in request["images"].items():
            try:
                edits: list[dict] = []
                pages[number] = read_page(converter, image, lm_model=lm_model, edits_out=edits if lm_model else None)
                guided_pages[number] = edits
            except Exception as exc:  # one bad page is an error entry, not the end of the worker
                errors.append(f"page {number}: {type(exc).__name__}: {exc}")
        reply = {"pages": pages, "errors": errors}
        if lm_model is not None:
            reply["guided"] = guided_pages
        stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
        stdout.flush()


class _Worker:
    def __init__(self, command: list[str], timeout: float):
        self.log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, encoding="utf-8")
        self.timeout = timeout
        self.expect_ready()

    def ask(self, request: dict | None) -> dict:
        timer = threading.Timer(self.timeout, self.process.kill)
        timer.start()
        try:
            if request is not None:
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
            line = self.process.stdout.readline()
        except OSError as exc:
            raise WorkerError(f"worker pipe failed: {exc}") from exc
        finally:
            timer.cancel()
        if not line:
            self.log.seek(0)
            tail = self.log.read().strip().splitlines()[-1:]
            raise WorkerError(f"worker stopped: {tail[0] if tail else 'no output'}")
        try:
            reply = json.loads(line)
        except ValueError as exc:
            raise WorkerError("worker sent invalid JSON") from exc
        if not isinstance(reply, dict):
            raise WorkerError("worker reply is not an object")
        return reply

    def expect_ready(self) -> None:
        try:
            ready = self.ask(None)
            if not isinstance(ready.get("ready"), str):
                raise WorkerError("worker did not report ready")
        except WorkerError:
            self.kill()
            raise
        self.version = ready["ready"]
        self.lm_sha256 = ready.get("lm_sha256")

    def kill(self) -> None:
        self.process.kill()
        self.process.wait()
        self.release()

    def close(self) -> None:
        try:
            self.process.stdin.close()
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        self.release()

    def release(self) -> None:
        for stream in (self.process.stdin, self.process.stdout, self.log):
            stream.close()


class IndraPool:
    """Up to ``size`` warm workers, started on first use. Each serves one request at a time.

    A worker that fails is killed and the error is raised; the next request starts a
    fresh one. After ``MAX_STARTUP_FAILURES`` failed starts the pool gives up, so a
    missing runtime costs one probe, not one per PDF.
    """

    MAX_STARTUP_FAILURES = 2

    def __init__(self, command: list[str], size: int, timeout: float):
        self.command, self.size, self.timeout = command, size, timeout
        self.idle: queue.LifoQueue[_Worker] = queue.LifoQueue()
        self.started = self.startup_failures = 0
        self.lock = threading.Lock()
        self.workers: list[_Worker] = []

    @property
    def usable(self) -> bool:
        return self.startup_failures < self.MAX_STARTUP_FAILURES

    def _acquire(self) -> _Worker:
        while True:
            try:
                return self.idle.get_nowait()
            except queue.Empty:
                pass
            with self.lock:
                if not self.usable:
                    raise WorkerError("warm Indra workers are unavailable")
                if self.started < self.size:
                    self.started += 1
                    break
            try:
                return self.idle.get(timeout=0.2)
            except queue.Empty:
                continue
        try:
            worker = _Worker(self.command, self.timeout)
        except (OSError, WorkerError):
            with self.lock:
                self.started -= 1
                self.startup_failures += 1
            raise
        with self.lock:
            self.workers.append(worker)
        return worker

    def read(self, images: dict[int, Path], *, edits_out: dict[int, list] | None = None) -> tuple[dict[int, dict], list[str]]:
        """Readings by page number for images by page number, and the errors for pages that failed."""
        worker = self._acquire()
        try:
            payload: dict = {"images": {str(number): str(path.resolve()) for number, path in images.items()}}
            reply = worker.ask(payload)
            readings = {int(number): {key: page[key] for key in KEYS} for number, page in reply["pages"].items()}
            if edits_out is not None and isinstance(reply.get("guided"), dict):
                for number, edits in reply["guided"].items():
                    edits_out[int(number)] = edits
            errors = [str(error) for error in reply["errors"]]
        except (KeyError, TypeError, ValueError, AttributeError, WorkerError) as exc:
            with self.lock:
                self.started -= 1
                self.workers.remove(worker)
            worker.kill()
            raise WorkerError(str(exc) or repr(exc)) from exc
        self.idle.put(worker)
        return readings, errors

    def close(self) -> None:
        with self.lock:
            workers, self.workers = self.workers, []
        for worker in workers:
            worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lm-model", type=Path, default=None)
    parser.add_argument("--lm-sha256", type=str, default=None)
    arguments = parser.parse_args()
    serve(arguments.threads, lm_path=arguments.lm_model, lm_sha256=arguments.lm_sha256)
