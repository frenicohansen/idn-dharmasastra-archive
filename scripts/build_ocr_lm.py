"""Build the reproducible, no-pickle Indonesian legal character 5-gram LM and corpus
word-attestation table (.npz) for Indra tiny's guarded CTC prefix beam search.

Only born-digital Tier-1 pages verified clean by BOTH low raster coverage
(``raster_axis_coverage < 0.15``) and ``judge.native.assess_native_page`` (no bad OCR
layers, no replacement chars, no split-word layers) are used for training.

All held-out evaluation laws (``docs/examples/unseen-full-page-eval.json`` plus any
``--exclude-json`` manifests) are excluded by both ``bpk_id`` and ``file_id``.

Output ``.npz`` uses strictly numeric arrays (``allow_pickle=False``) and embeds
UTF-8 provenance JSON alongside a companion ``.meta.json`` carrying the file SHA-256
and the full list of training ``bpk_id``s.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

from idn_dharmasastra_archive.ocr.judge.native import extract_native_features, load_packaged_native
from idn_dharmasastra_archive.ocr.record import year_of

BITS = 11
BOS = -1
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{2,}")
DEFAULT_UNSEEN = Path(__file__).resolve().parents[1] / "docs/examples/unseen-full-page-eval.json"


def pack_tokens(tokens: tuple[int, ...], bits: int = BITS) -> int:
    key = 0
    for tok in tokens:
        key = (key << bits) | (0 if tok == BOS else tok + 1)
    return key


def word_hash64(word_lower: str) -> int:
    """Deterministic 64-bit hash of a lowercased UTF-8 word (no pickle, identical across runs)."""
    return int.from_bytes(hashlib.blake2b(word_lower.encode("utf-8"), digest_size=8).digest(), "little")


def collect_exclusions(paths: list[Path]) -> tuple[set[int], set[str]]:
    bpk_ids: set[int] = set()
    file_ids: set[str] = set()

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("bpk_id", "bpk") and isinstance(v, int):
                    bpk_ids.add(v)
                elif k in ("bpk_id", "bpk") and isinstance(v, str) and v.isdigit():
                    bpk_ids.add(int(v))
                elif k in ("file_id", "file") and isinstance(v, str) and "_" in v:
                    file_ids.add(v)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    for path in paths:
        if path.is_file():
            walk(json.loads(path.read_text(encoding="utf-8")))
    return bpk_ids, file_ids


def is_clean_born_digital_page(
    page: dict,
    year: int,
    native_model,
    max_raster: float = 0.15,
) -> tuple[bool, str]:
    """Verify a page is clean born-digital Poppler text and NOT a bad hidden OCR layer."""
    if page.get("tier") != 1 or page.get("selected_engine") != "poppler" or page.get("status") != "auto_accepted":
        return False, "not_tier1_accepted"
    rac = page.get("raster_axis_coverage")
    if rac is None or float(rac) >= max_raster:
        return False, "raster_too_high"
    text = (page.get("candidates", {}).get("poppler") or {}).get("text") or page.get("markdown") or ""
    if len(text.strip()) < 40:
        return False, "too_short"
    if "\ufffd" in text:
        return False, "replacement_char"
    lm, router = native_model
    feats = extract_native_features(text, lm=lm, year=year, raster=float(rac))
    if router.predict_proba(feats) >= router.threshold:
        return False, "native_ml_rejected"
    # Reject split-word font layers, case-flip noise, or high-entropy text even if marginal under router
    if (feats["replacement_frac"] > 0.0 or feats["odd_category_frac"] > 0.005
            or feats["case_flip_token_frac"] > 0.01 or feats["join_gain_frac"] > 0.05
            or feats["single_letter_run"] >= 6 or feats["page_bpc"] > 3.8):
        return False, "layer_hygiene_failed"
    return True, "ok"


def harvest_corpus(
    record_dirs: list[Path],
    excl_bpk: set[int],
    excl_fid: set[str],
    *,
    max_modern_lines: int = 160_000,
    max_pre1973_lines: int = 45_000,
    max_lines_per_reg: int = 220,
    max_raster: float = 0.15,
    seed: int = 20261228,
) -> tuple[list[str], collections.Counter, list[int], dict]:
    """Harvest verified born-digital lines and per-regulation word document frequencies."""
    native_model = load_packaged_native()
    all_files: list[Path] = []
    for root in record_dirs:
        reg_dir = root / "regulations" if (root / "regulations").is_dir() else root
        if reg_dir.is_dir():
            all_files.extend(sorted(reg_dir.glob("*.json")))
    rng = random.Random(seed)
    rng.shuffle(all_files)

    lines_pre: list[str] = []
    lines_mod: list[str] = []
    word_df: collections.Counter = collections.Counter()
    trained_bpk: list[int] = []
    seen_bpk: set[int] = set()
    reject_reasons: collections.Counter = collections.Counter()
    pre_regs = mod_regs = total_pages = 0

    for fp in all_files:
        if len(lines_pre) >= max_pre1973_lines and len(lines_mod) >= max_modern_lines:
            break
        if fp.stat().st_size > 15_000_000:
            continue
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        bpk_id = rec.get("bpk_id")
        if bpk_id is None:
            continue
        bpk_id = int(bpk_id)
        if bpk_id in excl_bpk or bpk_id in seen_bpk:
            continue

        reg_lines: list[str] = []
        reg_words: set[str] = set()
        reg_year: int | None = None
        reg_pages = 0

        for fobj in rec.get("files", []):
            if fobj.get("format") != "pdf" or fobj.get("status") != "processed":
                continue
            fid = fobj.get("id", "")
            if fid in excl_fid:
                continue
            yr = year_of(fid) or 2000
            reg_year = yr
            is_pre = yr < 1973
            if is_pre and len(lines_pre) >= max_pre1973_lines:
                continue
            if not is_pre and len(lines_mod) >= max_modern_lines:
                continue

            for pg in fobj.get("pages", []):
                if reg_pages >= 10 and len(reg_lines) >= max_lines_per_reg:
                    break
                ok, reason = is_clean_born_digital_page(pg, yr, native_model, max_raster=max_raster)
                if not ok:
                    reject_reasons[reason] += 1
                    continue
                reg_pages += 1
                md = pg.get("markdown") or (pg.get("candidates", {}).get("poppler") or {}).get("text") or ""
                for raw_ln in md.splitlines():
                    s = " ".join(unicodedata.normalize("NFC", raw_ln).split())
                    if len(s) >= 6:
                        for w in WORD_RE.findall(s):
                            reg_words.add(w.lower())
                        if len(reg_lines) < max_lines_per_reg:
                            reg_lines.append(s)
                if reg_pages >= 12:
                    break
            if reg_pages >= 12:
                break

        if not reg_lines:
            continue
        seen_bpk.add(bpk_id)
        trained_bpk.append(bpk_id)
        total_pages += reg_pages
        for w in reg_words:
            word_df[w] += 1
        if reg_year is not None and reg_year < 1973:
            take = reg_lines[: max_pre1973_lines - len(lines_pre)]
            lines_pre.extend(take)
            pre_regs += 1
        else:
            take = reg_lines[: max_modern_lines - len(lines_mod)]
            lines_mod.extend(take)
            mod_regs += 1

    stats = {
        "seed": seed,
        "max_raster": max_raster,
        "pre1973_regs": pre_regs,
        "pre1973_lines": len(lines_pre),
        "modern_regs": mod_regs,
        "modern_lines": len(lines_mod),
        "total_regs": len(trained_bpk),
        "total_pages": total_pages,
        "unique_words": len(word_df),
        "rejected_pages_by_reason": dict(reject_reasons),
    }
    return lines_pre + lines_mod, word_df, sorted(trained_bpk), stats


def build_model(
    lines: list[str],
    word_df: collections.Counter,
    trained_bpk: list[int],
    corpus_stats: dict,
    vocab,
    out_path: Path,
    *,
    order: int = 5,
    min_counts: tuple[int, ...] = (1, 2, 3, 5, 8),
    min_word_df: int = 1,
) -> dict:
    t0 = time.time()
    digit_ids = {vocab.chars.index(d) + 1 for d in "0123456789"}
    canon_digit = vocab.chars.index("0") + 1
    vocab_size = vocab.n_classes
    vocab_sha256 = hashlib.sha256(json.dumps(vocab.chars, ensure_ascii=False).encode("utf-8")).hexdigest()

    counts = [collections.defaultdict(collections.Counter) for _ in range(order)]
    total_tokens = 0
    for ln in lines:
        ids = vocab.encode(ln)
        if not ids:
            continue
        ids = [canon_digit if x in digit_ids else x for x in ids]
        seq = [BOS] * (order - 1) + ids
        total_tokens += len(ids)
        for i in range(order - 1, len(seq)):
            tok = seq[i]
            counts[0][()][tok] += 1
            for n in range(1, order):
                counts[n][tuple(seq[i - n : i])][tok] += 1

    # Witten-Bell interpolated backoff tables
    uni_counts = counts[0][()]
    uni_total = sum(uni_counts.values())
    uni_T = len(uni_counts)
    uni_denom = uni_total + uni_T
    probs: list[dict[tuple[int, ...], dict[int, float]]] = [{} for _ in range(order)]
    backoffs: list[dict[tuple[int, ...], float]] = [{} for _ in range(order)]
    backoffs[0][()] = math.log(max(uni_T, 1) / uni_denom)
    probs[0][()] = {
        tok: math.log((c / uni_denom) + (uni_T / uni_denom) * (1.0 / vocab_size))
        for tok, c in uni_counts.items()
    }

    def lookup_lower(n_level: int, hist: tuple[int, ...], tok: int) -> float:
        acc = 0.0
        for m in range(n_level, -1, -1):
            hm = hist[len(hist) - m :] if m > 0 else ()
            if hm in probs[m]:
                if tok in probs[m][hm]:
                    return acc + probs[m][hm][tok]
                acc += backoffs[m][hm]
        return acc - math.log(vocab_size)

    for n in range(1, order):
        mc = min_counts[n]
        for h, ctr in counts[n].items():
            kept = {t: c for t, c in ctr.items() if c >= mc}
            if not kept:
                continue
            N_h = sum(ctr.values())
            T_h = len(ctr)
            denom = N_h + T_h
            bo = T_h / denom
            backoffs[n][h] = math.log(bo)
            probs[n][h] = {}
            shorter = h[1:]
            for t, c in kept.items():
                p_low = math.exp(lookup_lower(n - 1, shorter, t))
                probs[n][h][t] = math.log((c / denom) + bo * p_low)

    # Corpus word document-frequency table as sorted uint64 hashes + uint32 df (no pickle!)
    word_pairs: dict[int, int] = {}
    for w, df in word_df.items():
        if df >= min_word_df:
            h = word_hash64(w)
            # In the astronomically unlikely event of a 64-bit collision, keep max df (safer)
            if h not in word_pairs or df > word_pairs[h]:
                word_pairs[h] = df
    w_keys = np.array(sorted(word_pairs), dtype=np.uint64)
    w_dfs = np.array([word_pairs[int(h)] for h in w_keys], dtype=np.uint32)

    provenance = {
        "format": "indra_guided_lm_v1",
        "order": order,
        "vocab_size": vocab_size,
        "vocab_sha256": vocab_sha256,
        "bits": BITS,
        "digit_neutral": True,
        "total_chars": total_tokens,
        "word_table_size": int(len(w_keys)),
        "corpus": corpus_stats,
    }
    meta_bytes = np.frombuffer(json.dumps(provenance, sort_keys=True).encode("utf-8"), dtype=np.uint8)

    arrays = {
        "order": np.array(order, dtype=np.int64),
        "vocab_size": np.array(vocab_size, dtype=np.int64),
        "bits": np.array(BITS, dtype=np.int64),
        "digit_neutral": np.array(1, dtype=np.int64),
        "word_hashes": w_keys,
        "word_df": w_dfs,
        "meta_json": meta_bytes,
    }
    entry_counts = {}
    for n in range(order):
        k_arr = np.array([pack_tokens(h + (t,), BITS) for h, td in probs[n].items() for t in td], dtype=np.uint64)
        v_arr = np.array([lp for td in probs[n].values() for lp in td.values()], dtype=np.float32)
        o = np.argsort(k_arr)
        arrays[f"k{n}"] = k_arr[o]
        arrays[f"v{n}"] = v_arr[o]

        hk_arr = np.array([pack_tokens(h, BITS) for h in backoffs[n]], dtype=np.uint64)
        hb_arr = np.array([bo for bo in backoffs[n].values()], dtype=np.float32)
        oh = np.argsort(hk_arr)
        arrays[f"hk{n}"] = hk_arr[oh]
        arrays[f"hb{n}"] = hb_arr[oh]
        entry_counts[f"n{n}"] = int(len(k_arr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)

    # Verify reload strictly with allow_pickle=False
    with np.load(out_path, allow_pickle=False) as check:
        assert int(check["order"]) == order and int(check["digit_neutral"]) == 1

    model_sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    sidecar = {
        **provenance,
        "model_file": out_path.name,
        "model_sha256": model_sha256,
        "size_bytes": out_path.stat().st_size,
        "ngram_entries": entry_counts,
        "build_seconds": round(time.time() - t0, 2),
        "trained_bpk_ids": trained_bpk,
    }
    sidecar_path = out_path.with_suffix(".meta.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sidecar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-dir", type=Path, action="append", required=True,
                        help="Conversion output directory (or its regulations/ subdir). Repeatable.")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz model path.")
    parser.add_argument("--exclude-json", type=Path, action="append", default=[],
                        help="JSON files containing bpk_id/file_id to exclude from training.")
    parser.add_argument("--unseen-eval", type=Path, default=DEFAULT_UNSEEN)
    parser.add_argument("--max-modern-lines", type=int, default=160_000)
    parser.add_argument("--max-pre1973-lines", type=int, default=45_000)
    parser.add_argument("--max-raster", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args(argv)

    import indra_ocr

    excl_paths = [args.unseen_eval, *args.exclude_json]
    excl_bpk, excl_fid = collect_exclusions(excl_paths)
    print(f"Excluding {len(excl_bpk)} bpk_ids and {len(excl_fid)} file_ids from LM training.", flush=True)

    lines, word_df, trained_bpk, stats = harvest_corpus(
        args.records_dir,
        excl_bpk,
        excl_fid,
        max_modern_lines=args.max_modern_lines,
        max_pre1973_lines=args.max_pre1973_lines,
        max_raster=args.max_raster,
        seed=args.seed,
    )
    print("Harvested verified born-digital corpus:", json.dumps(stats), flush=True)

    conv = indra_ocr.load(variant="tiny", threads=1, math=False, mode="ocr")
    sidecar = build_model(lines, word_df, trained_bpk, stats, conv.ocr.vocab, args.out)
    print(
        f"Built {args.out} ({sidecar['size_bytes']/1e6:.2f} MB) sha256={sidecar['model_sha256']} "
        f"in {sidecar['build_seconds']}s ({sidecar['corpus']['total_regs']} regs, "
        f"{sidecar['word_table_size']} learned word hashes)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
