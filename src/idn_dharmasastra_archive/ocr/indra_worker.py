"""A warm Indra tiny worker for Tier 2, and the client that drives it.

The worker loads the model once and reads page images it is sent, so a run pays
the ONNX start-up per worker, not per PDF. It reads each image as ``indra-ocr
--variant tiny`` reads a PNG from ``pdftoppm -png``, so the readings are identical.

When given a verified ``--lm-model`` (.npz, no pickle), the worker also produces a
guarded language-guided candidate (``guided``) from the same CTC logits without
changing the greedy reading. Every edited word requires local visual uncertainty,
visual support in the CTC logits, corpus attestation of the replacement, absence
of the original form in the clean corpus, and non-conflict with confident words
elsewhere on the page or in BPK metadata. No hand-written word lists are used.

Protocol, one JSON object per line. The worker prints ``{"ready": "indra-ocr 1.3.1"}``
after loading, then answers each ``{"images": {"3": "/tmp/p3.ppm"}}`` (page number to
image path, with optional ``"protected_words": [...]``) with
``{"pages": {"3": {"markdown", "lines", "blocks"}}, "errors": [...]}`` (plus optional
``"guided": {"3": {...}}`` when an LM model is loaded). EOF on stdin ends the worker.

Run the worker with ``uv run --no-project --with indra-ocr==VERSION python indra_worker.py``.
The client half needs only the standard library.
"""

from __future__ import annotations

import argparse
import copy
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

ALLOWED_EXTRA_CHARS = frozenset("§°±–—‘’“”…•²³×÷½¼¾")
ROMAN_LETTERS = frozenset("IVXLCDM")
WORD_EDGE_RE = re.compile(r"^([^A-Za-zÀ-ÖØ-öø-ÿ0-9]*)([A-Za-zÀ-ÖØ-öø-ÿ0-9]+)([^A-Za-zÀ-ÖØ-öø-ÿ0-9]*)$")
ALPHA_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{3,}")


class WorkerError(RuntimeError):
    """The worker did not start, died, timed out or answered badly."""


@dataclasses.dataclass(frozen=True)
class GuardConfig:
    """Parameters for guarded CTC prefix beam decoding. Zero hand-written word lists."""

    script_penalty: float = 6.0
    alpha: float = 0.30
    beta: float = 1.20
    beam: int = 8
    cand_floor: float = 3e-3
    char_uncertain_gate: float = 0.82
    changed_min_p_max: float = 0.80
    changed_max_p_max: float = 0.90
    support_p_min: float = 0.02
    support_p_min_cap: float = 0.03
    min_new_df: int = 10
    min_new_df_cap: int = 20
    max_old_df: int = 0
    confident_word_min_p: float = 0.92
    min_word_len: int = 3
    max_edit_dist: int = 2
    max_context_bpc: float = 2.85
    min_context_known_frac: float = 0.50
    foreign_word_df_min: int = 3
    max_page_bpc: float = 2.80
    min_page_known_frac: float = 0.55
    non_latin_conf_min: float = 0.65


DEFAULT_GUARD = GuardConfig()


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

    def __init__(self, path: Path, vocab, expected_sha256: str | None = None, config: GuardConfig = DEFAULT_GUARD):
        from indra_ocr import ctc, lm as indra_lm

        np = ctc.np
        self.sha256 = verify_lm_file(path, expected_sha256)
        self.vocab = vocab
        self.config = config
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["vocab_size"]) != vocab.n_classes:
                raise ValueError(f"LM vocab size {int(archive['vocab_size'])} != Indra vocab {vocab.n_classes}")
            self.word_hashes = np.ascontiguousarray(archive["word_hashes"], dtype=np.uint64)
            self.word_dfs = np.ascontiguousarray(archive["word_df"], dtype=np.uint32)
            self.meta = json.loads(bytes(archive["meta_json"]).decode("utf-8")) if "meta_json" in archive else {}
        base_lm = indra_lm.NgramLM(path)
        self.lm = _DigitNeutralLM(base_lm, vocab)
        self.char_to_id = {ch: idx + 1 for idx, ch in enumerate(vocab.chars)}
        ok = np.zeros(vocab.n_classes, dtype=bool)
        ok[0] = True
        for idx, ch in enumerate(vocab.chars):
            if len(ch) == 1 and ((32 <= ord(ch) <= 126) or ch in ALLOWED_EXTRA_CHARS):
                ok[idx + 1] = True
        self.script_ok = ok
        self._np = np
        self._df_cache: dict[str, int] = {}

    def word_df(self, word_lower: str) -> int:
        cached = self._df_cache.get(word_lower)
        if cached is not None:
            return cached
        np = self._np
        key = np.uint64(word_hash64(word_lower))
        pos = int(np.searchsorted(self.word_hashes, key))
        df = int(self.word_dfs[pos]) if pos < len(self.word_hashes) and self.word_hashes[pos] == key else 0
        if len(self._df_cache) < 200_000:
            self._df_cache[word_lower] = df
        return df

    def decode_beam(self, logits) -> str:
        from indra_ocr import ctc, lm as indra_lm

        cfg = self.config
        adj = logits.copy()
        if cfg.script_penalty > 0.0:
            adj[:, ~self.script_ok] -= cfg.script_penalty
        lmin = ctc.lm_inputs(adj, floor=cfg.cand_floor)
        ids, _ = indra_lm.beam_search(
            *lmin, self.lm, alpha=cfg.alpha, beta=cfg.beta, beam=cfg.beam, cand_floor=cfg.cand_floor
        )
        return self.vocab.decode(ids)

    def text_bpc(self, text: str) -> float:
        """Mean bits per character of ``text`` under the Indonesian-law 5-gram LM."""
        ids = self.vocab.encode(text)
        if not ids:
            return 99.0
        hist: tuple[int, ...] = (-1,) * (self.lm.order - 1)
        total = 0.0
        for tid in ids:
            total += self.lm.logp(hist, tid)
            hist = hist[1:] + (tid,)
        return -total / (len(ids) * math.log(2.0))


def _frame_char_prob(logits, frame_slice, char_id: int, np) -> float:
    """Maximum softmax probability of ``char_id`` across frames in ``frame_slice``."""
    sub = logits[frame_slice]
    if len(sub) == 0:
        return 0.0
    m = sub.max(-1, keepdims=True)
    ex = np.exp(sub - m)
    probs = ex[:, char_id] / ex.sum(-1)
    return float(probs.max())


def _frame_min_blank_prob(logits, frame_slice, np) -> float:
    sub = logits[frame_slice]
    if len(sub) == 0:
        return 1.0
    m = sub.max(-1, keepdims=True)
    ex = np.exp(sub - m)
    blank_p = ex[:, 0] / ex.sum(-1)
    return float(blank_p.min())


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    out = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        j = i
        while j < n and not text[j].isspace():
            j += 1
        out.append((text[i:j], i, j))
        i = j
    return out


def line_has_non_latin(text: str, char_probs: list[float], conf_min: float = 0.65) -> bool:
    """True if a line contains real non-Latin script (Arabic, Cyrillic, CJK, Greek, etc.).

    Leaves non-Latin lines completely untouched by both the script mask and beam search:
    triggers on >= 2 non-Latin letters on the line or any single non-Latin letter with
    greedy probability >= ``conf_min``.
    """
    non_latin = 0
    for idx, ch in enumerate(text):
        if ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN"):
            non_latin += 1
            if non_latin >= 2 or (idx < len(char_probs) and char_probs[idx] >= conf_min):
                return True
    return False


def _context_is_indonesian(
    g_tokens: list[tuple[str, int, int]],
    char_probs: list[float],
    tok_idx: int,
    model: GuidedLM,
    page_is_indonesian: bool,
) -> bool:
    """Decide from the model's own fit on confident context words (no word list) whether
    this token sits inside Indonesian text rather than English or another foreign language."""
    cfg = model.config

    def confident_cores(indices) -> list[str]:
        cores = []
        for idx in indices:
            if idx == tok_idx:
                continue
            tok, c_start, _ = g_tokens[idx]
            if any(ch.isdecimal() for ch in tok):
                continue
            parts = split_token_edges(tok)
            if parts is None:
                continue
            pre, core, _ = parts
            if len(core) < 3 or not core.isalpha() or is_roman_numeral(core):
                continue
            cs = c_start + len(pre)
            if min(char_probs[cs : cs + len(core)]) >= 0.80:
                cores.append(core)
        return cores

    def passes(cores: list[str]) -> bool:
        bpc = model.text_bpc(" ".join(cores))
        known = sum(model.word_df(w.lower()) >= cfg.foreign_word_df_min for w in cores) / len(cores)
        return bpc <= cfg.max_context_bpc and known >= cfg.min_context_known_frac

    # 1. Local ±3-token window (protects English phrases inside mixed Indonesian+English lines)
    local_idx = range(max(0, tok_idx - 3), min(len(g_tokens), tok_idx + 4))
    local_cores = confident_cores(local_idx)
    if len(local_cores) >= 2 and not passes(local_cores):
        return False

    # 2. Full-line confident words
    line_cores = confident_cores(range(len(g_tokens)))
    if len(line_cores) >= 2:
        return passes(line_cores)

    # 3. Short line (< 2 confident neighbor words): require Indonesian page AND (if 1 neighbor, Indonesian neighbor)
    if not page_is_indonesian:
        return False
    if len(line_cores) == 1:
        w = line_cores[0]
        return model.word_df(w.lower()) >= cfg.foreign_word_df_min or model.text_bpc(w) <= cfg.max_context_bpc
    return True


def guard_line_edits(
    greedy_text: str,
    beam_text: str,
    char_probs: list[float],
    char_steps: list[int],
    logits,
    model: GuidedLM,
    protected_words: set[str],
    *,
    page_is_indonesian: bool = True,
) -> tuple[str, list[dict]]:
    """Apply zero-word-list, exact-character visual + attestation guard to one line.

    Returns ``(guided_text, edits)`` where each edit records ``token``, ``old``, ``new``,
    ``min_p`` (lowest greedy visual probability on changed characters), and ``support_p``
    (lowest CTC softmax support of the replacement character(s) at the exact frame(s)).
    """
    cfg = model.config
    np = model._np
    if len(char_probs) != len(greedy_text) or len(char_steps) != len(greedy_text):
        return greedy_text, []
    if line_has_non_latin(greedy_text, char_probs, cfg.non_latin_conf_min):
        return greedy_text, []
    g_tokens = _tokenize_with_spans(greedy_text)
    b_tokens = beam_text.split()
    if not g_tokens or not b_tokens:
        return greedy_text, []
    g_words = [tok for tok, _, _ in g_tokens]
    matcher = difflib.SequenceMatcher(None, g_words, b_tokens, autojunk=False)

    out_words: list[str] = []
    edits: list[dict] = []
    n_frames = len(logits)
    last_tok_idx = len(g_tokens) - 1

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out_words.extend(g_words[i1:i2])
            continue
        if tag != "replace" or (i2 - i1) != (j2 - j1):
            out_words.extend(g_words[i1:i2])
            continue

        for offset in range(i2 - i1):
            tok_idx = i1 + offset
            old_tok, c_start, c_end = g_tokens[tok_idx]
            new_tok = b_tokens[j1 + offset]
            if old_tok == new_tok:
                out_words.append(old_tok)
                continue

            # Rule 1: Digits and anything attached to them stay untouched.
            if any(ch.isdecimal() for ch in old_tok) or any(ch.isdecimal() for ch in new_tok):
                out_words.append(old_tok)
                continue

            # Rule 2: A line-end hyphen (or any hyphen-terminated line-break fragment) is never dropped or edited.
            if tok_idx == last_tok_idx and old_tok.endswith(("-", "–", "—")):
                out_words.append(old_tok)
                continue

            # Rule 3: Leading and trailing punctuation/signs are strictly preserved.
            old_parts = split_token_edges(old_tok)
            new_parts = split_token_edges(new_tok)
            if old_parts is None or new_parts is None:
                out_words.append(old_tok)
                continue
            pre_o, core_o, suf_o = old_parts
            pre_n, core_n, suf_n = new_parts
            if pre_o != pre_n or suf_o != suf_n:
                out_words.append(old_tok)
                continue
            if core_o == core_n:
                out_words.append(old_tok)
                continue

            # Rule 4: Pure Latin alphabetic core, min length, not Roman numeral, localized edit distance.
            if (len(core_o) < cfg.min_word_len or len(core_n) < cfg.min_word_len
                    or not core_o.isalpha() or not core_n.isalpha()):
                out_words.append(old_tok)
                continue
            if is_roman_numeral(core_o) or is_roman_numeral(core_n):
                out_words.append(old_tok)
                continue
            max_dist = min(cfg.max_edit_dist, max(1, min(len(core_o), len(core_n)) // 4))
            if _levenshtein(core_o, core_n) > max_dist:
                out_words.append(old_tok)
                continue

            # Rule 5: Learned corpus attestation & same-law / BPK protection (no hand-written lists).
            old_lc = core_o.lower()
            new_lc = core_n.lower()
            if old_lc in protected_words:
                out_words.append(old_tok)
                continue
            is_cap = core_o[0].isupper() or core_o.isupper()
            df_old = model.word_df(old_lc)
            df_new = model.word_df(new_lc)
            min_df = cfg.min_new_df_cap if is_cap else cfg.min_new_df
            if df_old > cfg.max_old_df or df_new < min_df:
                out_words.append(old_tok)
                continue

            # Rule 5b: Foreign-language protection (per-line & local-context Indonesian LM fit, no word list).
            if not _context_is_indonesian(g_tokens, char_probs, tok_idx, model, page_is_indonesian):
                out_words.append(old_tok)
                continue

            # Rule 6: Exact-character visual uncertainty AND exact-character CTC support in the image.
            core_offset = c_start + len(pre_o)
            core_probs = char_probs[core_offset : core_offset + len(core_o)]
            core_steps = char_steps[core_offset : core_offset + len(core_o)]
            c_ops = difflib.SequenceMatcher(None, core_o, core_n, autojunk=False).get_opcodes()
            first_changed = any(op != "equal" and a1 == 0 for op, a1, _, _, _ in c_ops)
            if not _case_compatible(core_o, core_n, first_changed):
                out_words.append(old_tok)
                continue

            changed_ps: list[float] = []
            support_ps: list[float] = []
            supported = True
            req_support = cfg.support_p_min_cap if is_cap else cfg.support_p_min

            for op, a1, a2, b1, b2 in c_ops:
                if op == "equal":
                    continue
                if op in ("replace", "delete"):
                    changed_ps.extend(core_probs[a1:a2])
                if op == "replace":
                    # Check CTC softmax support for every replacement character at the aligned timestep window
                    t_lo = max(0, core_steps[a1] - 1)
                    t_hi = min(n_frames, core_steps[a2 - 1] + 2)
                    for ch in core_n[b1:b2]:
                        cid = model.char_to_id.get(ch)
                        if cid is None:
                            supported = False
                            break
                        sp = _frame_char_prob(logits, slice(t_lo, t_hi), cid, np)
                        support_ps.append(sp)
                        if sp < req_support:
                            supported = False
                            break
                elif op == "insert":
                    # Insertion between core_o[a1-1] and core_o[a1]: require visual stroke + neighbor/gap uncertainty
                    t_lo = max(0, (core_steps[a1 - 1] if a1 > 0 else core_steps[0] - 2))
                    t_hi = min(n_frames, (core_steps[a1] + 1 if a1 < len(core_steps) else core_steps[-1] + 3))
                    gap_blank = _frame_min_blank_prob(logits, slice(t_lo, t_hi), np)
                    neigh = [core_probs[idx] for idx in (a1 - 1, a1) if 0 <= idx < len(core_probs)]
                    changed_ps.append(min(gap_blank, *(neigh or [1.0])))
                    for ch in core_n[b1:b2]:
                        cid = model.char_to_id.get(ch)
                        if cid is None:
                            supported = False
                            break
                        sp = _frame_char_prob(logits, slice(t_lo, t_hi), cid, np)
                        support_ps.append(sp)
                        if sp < req_support:
                            supported = False
                            break
                elif op == "delete":
                    # Deletion of spurious char: require blank support at its exact frame
                    t_lo = max(0, core_steps[a1])
                    t_hi = min(n_frames, core_steps[a2 - 1] + 1)
                    sp = _frame_char_prob(logits, slice(t_lo, t_hi), 0, np)
                    support_ps.append(sp)
                    if sp < req_support:
                        supported = False
                if not supported:
                    break

            if not supported or not changed_ps:
                out_words.append(old_tok)
                continue
            min_p = min(changed_ps)
            max_p = max(changed_ps)
            min_sup = min(support_ps) if support_ps else 0.0
            if min_p >= cfg.changed_min_p_max or max_p >= cfg.changed_max_p_max:
                out_words.append(old_tok)
                continue

            out_words.append(new_tok)
            edits.append({
                "token": tok_idx,
                "old": old_tok,
                "new": new_tok,
                "min_p": round(min_p, 4),
                "support_p": round(min_sup, 4),
            })

    return " ".join(out_words), edits


def apply_line_replacements(reading: dict, line_updates: dict[int, str], edits: list[dict], model_sha256: str) -> dict:
    """Build a separate guided reading candidate without mutating ``reading``."""
    lines = copy.deepcopy(reading["lines"])
    blocks = copy.deepcopy(reading["blocks"])
    markdown = reading["markdown"]
    if not line_updates:
        return {"markdown": markdown, "lines": lines, "blocks": blocks, "model_sha256": model_sha256, "edits": []}

    old_to_new: list[tuple[str, str]] = []
    for idx in sorted(line_updates):
        old_text = lines[idx]["text"]
        new_text = line_updates[idx]
        if old_text != new_text:
            lines[idx]["text"] = new_text
            old_to_new.append((old_text, new_text))

    # Apply the same exact line replacements inside blocks and markdown (in reading order)
    for old_text, new_text in old_to_new:
        for block in blocks:
            btext = block.get("text", "")
            if old_text in btext:
                block["text"] = btext.replace(old_text, new_text, 1)
                break
        if old_text in markdown:
            markdown = markdown.replace(old_text, new_text, 1)

    return {"markdown": markdown, "lines": lines, "blocks": blocks, "model_sha256": model_sha256, "edits": edits}


def _collect_page_confident_words(captured: list[dict], min_p: float) -> set[str]:
    """Words on this page whose every character had greedy peak probability >= ``min_p``."""
    confident: set[str] = set()
    for rec in captured:
        text = rec["text"]
        probs = rec["char_probs"]
        if len(probs) != len(text):
            continue
        for tok, start, end in _tokenize_with_spans(text):
            parts = split_token_edges(tok)
            if parts is None:
                continue
            pre, core, _ = parts
            if len(core) < 3 or not core.isalpha():
                continue
            cs = start + len(pre)
            if min(probs[cs : cs + len(core)]) >= min_p:
                confident.add(core.lower())
    return confident


def _match_line_capture(line_text: str, captured: list[dict], used: set[int]) -> tuple[dict, int, int] | None:
    """Match a final assembled page line back to its captured rec.onnx logits slice."""
    for idx, rec in enumerate(captured):
        if idx not in used and rec["text"] == line_text:
            used.add(idx)
            return rec, 0, len(line_text)
    # Fallback for lines cut by Indra's split_line(): match exact token-aligned substring
    for idx, rec in enumerate(captured):
        pos = rec["text"].find(line_text)
        if pos >= 0:
            end = pos + len(line_text)
            left_ok = pos == 0 or rec["text"][pos - 1].isspace()
            right_ok = end == len(rec["text"]) or rec["text"][end].isspace()
            if left_ok and right_ok:
                return rec, pos, end
    return None


def _page_indonesian_fit(captured: list[dict], model: GuidedLM) -> bool:
    """Whether confident alphabetic words on this page are well-explained by the Indonesian LM."""
    cfg = model.config
    cores: list[str] = []
    for rec in captured:
        text = rec["text"]
        probs = rec["char_probs"]
        if len(probs) != len(text) or line_has_non_latin(text, probs, cfg.non_latin_conf_min):
            continue
        for tok, start, _ in _tokenize_with_spans(text):
            if any(ch.isdecimal() for ch in tok):
                continue
            parts = split_token_edges(tok)
            if parts is None:
                continue
            pre, core, _ = parts
            if len(core) < 3 or not core.isalpha() or is_roman_numeral(core):
                continue
            cs = start + len(pre)
            if min(probs[cs : cs + len(core)]) >= 0.85:
                cores.append(core)
    if len(cores) < 5:
        return False
    sample = cores[:120]
    bpc = model.text_bpc(" ".join(sample))
    known = sum(model.word_df(w.lower()) >= cfg.foreign_word_df_min for w in sample) / len(sample)
    return bpc <= cfg.max_page_bpc and known >= cfg.min_page_known_frac


def _build_guided_candidate(
    greedy_reading: dict,
    captured: list[dict],
    lm_model: GuidedLM,
    protected_words: set[str] | None = None,
) -> dict:
    cfg = lm_model.config
    prot = set(protected_words or ()) | _collect_page_confident_words(captured, cfg.confident_word_min_p)
    page_is_id = _page_indonesian_fit(captured, lm_model)
    used: set[int] = set()
    line_updates: dict[int, str] = {}
    all_edits: list[dict] = []

    for line_idx, line in enumerate(greedy_reading["lines"]):
        text = line.get("text", "")
        if not text or float(line.get("conf", 0.0)) < 0.5:
            continue
        matched = _match_line_capture(text, captured, used)
        if matched is None:
            continue
        rec, c_start, c_end = matched
        if rec["logits"] is None:
            continue
        sub_probs = rec["char_probs"][c_start:c_end]
        sub_steps = rec["char_steps"][c_start:c_end]
        if not sub_probs or min(sub_probs) >= cfg.char_uncertain_gate:
            continue
        # Leave Arabic, Cyrillic, Chinese, Japanese and other non-Latin lines completely untouched
        if line_has_non_latin(text, sub_probs, cfg.non_latin_conf_min):
            continue
        # Fast pre-check: skip beam search altogether on clearly foreign lines (saves CPU too!)
        g_toks = _tokenize_with_spans(text)
        if not any(_context_is_indonesian(g_toks, sub_probs, ti, lm_model, page_is_id) for ti in range(len(g_toks))):
            continue
        # Slice logits to the exact span of this line (full logits if unsplit)
        if c_start == 0 and c_end == len(rec["text"]):
            sub_logits = rec["logits"]
            adj_steps = sub_steps
        else:
            t_lo = max(0, sub_steps[0] - 2)
            t_hi = min(len(rec["logits"]), sub_steps[-1] + 3)
            sub_logits = rec["logits"][t_lo:t_hi]
            adj_steps = [s - t_lo for s in sub_steps]

        beam_text = lm_model.decode_beam(sub_logits)
        if beam_text == text:
            continue
        guided_text, line_edits = guard_line_edits(
            text, beam_text, sub_probs, adj_steps, sub_logits, lm_model, prot, page_is_indonesian=page_is_id
        )
        if line_edits and guided_text != text:
            line_updates[line_idx] = guided_text
            box = [round(float(v), 1) for v in line["box"]] if line.get("box") is not None else None
            for ed in line_edits:
                all_edits.append({"line": line_idx, "box": box, **ed})

    return apply_line_replacements(greedy_reading, line_updates, all_edits, lm_model.sha256)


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
    gate = lm_model.config.char_uncertain_gate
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
                keep_logits = logits[k, :n].copy() if min(c_probs) < gate else None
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
    protected_words: set[str] | None = None,
    guided_out: dict | None = None,
    rotation: int | None = None,
) -> dict:
    """One page read the way Tier 2 reads it: ``markdown``, ``lines`` and ``blocks`` of the reading.

    ``image`` is the path of a raw PPM, or the gray page ``gray_like_png`` made of one. A ``turn`` dict is filled with
    what Indra reports about the page: ``rotation`` (degrees the content was turned counter-clockwise, undone before
    the reading, so the boxes are in the upright frame), ``skew`` (degrees of tilt undone) and ``vertical``.

    When ``lm_model`` and ``guided_out`` are supplied, ``guided_out`` is populated with the separate guarded
    ``indra_tiny_lm`` candidate derived from the same CTC logits; the returned greedy reading is unchanged.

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
    if lm_model is not None and guided_out is not None:
        _, letters = latin_share("".join(ln["text"] for ln in lines))
        if letters >= LATIN_LETTERS:
            guided_out.update(_build_guided_candidate(greedy, captured, lm_model, protected_words))
        else:
            guided_out.update(apply_line_replacements(greedy, {}, [], lm_model.sha256))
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
        protected = {str(w).lower() for w in request.get("protected_words", ())}
        pages, guided_pages, errors = {}, {}, []
        for number, image in request["images"].items():
            try:
                guided: dict = {}
                pages[number] = read_page(
                    converter, image, lm_model=lm_model, protected_words=protected,
                    guided_out=guided if lm_model is not None else None,
                )
                if lm_model is not None:
                    guided_pages[number] = guided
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

    def read(self, images: dict[int, Path], *, protected_words: set[str] | None = None,
             guided_out: dict[int, dict] | None = None) -> tuple[dict[int, dict], list[str]]:
        """Readings by page number for images by page number, and the errors for pages that failed."""
        worker = self._acquire()
        try:
            payload: dict = {"images": {str(number): str(path.resolve()) for number, path in images.items()}}
            if protected_words:
                payload["protected_words"] = sorted(protected_words)
            reply = worker.ask(payload)
            readings = {int(number): {key: page[key] for key in KEYS} for number, page in reply["pages"].items()}
            if guided_out is not None and isinstance(reply.get("guided"), dict):
                for number, gpage in reply["guided"].items():
                    guided_out[int(number)] = gpage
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
