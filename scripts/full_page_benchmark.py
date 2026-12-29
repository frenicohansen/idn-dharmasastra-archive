"""Score pinned local engines and a read-only page router on verified full pages."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import unicodedata
from collections import Counter
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from idn_dharmasastra_archive.ocr.judge.native import assess_native_page, load_packaged_native
from idn_dharmasastra_archive.ocr.judge.ocr_router import assess_ocr_page, furniture_line_indices, load_packaged_router

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/tmp/dharmasastra-triage")
CACHES = (Path("/tmp/dharmasastra-hard-pilot/sources"),)
ILLEGIBLE = "[ILLEGIBLE]"
OCR_COMMAND = ("uvx", "--from", "indra-ocr==1.3.1", "indra-ocr")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(reference, candidate) -> int:
    """Levenshtein distance with Myers' bit-vector update per candidate symbol."""
    if len(reference) > len(candidate):
        reference, candidate = candidate, reference
    if not reference:
        return len(candidate)

    # A bit in a symbol mask marks every matching position in the reference.
    masks = {}
    for index, symbol in enumerate(reference):
        masks[symbol] = masks.get(symbol, 0) | 1 << index
    last = 1 << (len(reference) - 1)
    positive, negative = ~0, 0
    distance = len(reference)
    for symbol in candidate:
        match = masks.get(symbol, 0)
        edges = match | negative
        horizontal = (((match & positive) + positive) ^ positive) | match
        positive_step = negative | ~(horizontal | positive)
        negative_step = positive & horizontal
        distance += bool(positive_step & last) - bool(negative_step & last)
        positive_step = (positive_step << 1) | 1
        negative_step <<= 1
        positive = negative_step | ~(edges | positive_step)
        negative = positive_step & edges
    return distance


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(row, root, timeout):
    """A mapped PDF verified by SHA-256, from a local cache or the Archive URL."""
    root.mkdir(parents=True, exist_ok=True)
    target = root / f'{row["file_id"]}-{row["sha256"][:12]}.pdf'
    for candidate in (target, *(cache / f'{row["file_id"]}.pdf' for cache in CACHES)):
        if candidate.is_file() and checksum(candidate) == row["sha256"]:
            if candidate != target:
                shutil.copyfile(candidate, target)
            return target
    temporary = target.with_suffix(".part")
    try:
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--max-time", str(timeout), "--output", str(temporary), row["archive_url"]],
                       check=True, capture_output=True, text=True, timeout=timeout + 5)
        if checksum(temporary) != row["sha256"]:
            raise ValueError("mapped SHA-256 mismatch")
        temporary.replace(target)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def load_cases(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mappings = ROOT / "data/mapping"
    cases = manifest["cases"]
    if not 12 <= len(cases) <= 15:
        raise ValueError("the evaluation manifest must contain 12–15 pages")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate case IDs")
    seen_files, seen_bpk = set(), set()
    for case in cases:
        row = yaml.safe_load((mappings / case["mapping"]).read_text(encoding="utf-8"))
        if any(case[key] != row[source_key] for key, source_key in (
            ("file_id", "id"), ("bpk_id", "bpk_id"), ("archive_url", "archive_url"), ("sha256", "sha256"),
        )):
            raise ValueError(f"{case['id']}: manifest disagrees with mapping")
        if case["file_id"] in seen_files or int(case["bpk_id"]) in seen_bpk:
            raise ValueError(f"{case['id']}: duplicate document")
        seen_files.add(case["file_id"])
        seen_bpk.add(int(case["bpk_id"]))
    return manifest


def measured(command, timing_path):
    result = subprocess.run(
        ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(timing_path), *command],
        check=True, capture_output=True, timeout=180, encoding="utf-8",
    )
    wall, user, kernel, rss = map(float, timing_path.read_text().split())
    return result.stdout, {"wall_seconds": wall, "cpu_seconds": round(user + kernel, 4), "peak_rss_kib": int(rss)}


def distance(reference, prediction, *, words):
    ref = normalized(reference)
    pred = normalized(prediction)
    if ILLEGIBLE not in ref:
        expected, actual = (ref.split(), pred.split()) if words else (ref, pred)
        return edit_distance(expected, actual), len(expected)
    chunks = re.split(r"\S*\[ILLEGIBLE\]\S*" if words else r"\[ILLEGIBLE\]", ref)
    expected = []
    for index, chunk in enumerate(chunks):
        if index:
            expected.append(None)
        expected.extend(chunk.split() if words else chunk)
    actual = pred.split() if words else pred
    previous = list(range(len(actual) + 1))
    for symbol in expected:
        if symbol is None:
            # A masked span can consume zero or more prediction tokens.
            current = [previous[0]]
            for value in previous[1:]:
                current.append(min(value, current[-1]))
        else:
            current = [previous[0] + 1]
            for column, value in enumerate(actual, 1):
                current.append(min(previous[column] + 1, current[-1] + 1,
                                   previous[column - 1] + (symbol != value)))
        previous = current
    return previous[-1], sum(symbol is not None for symbol in expected)


def exact_field(field, prediction):
    if field.get("illegible"):
        return None
    if "cells" in field:
        rows = [line for line in prediction.splitlines() if not line.lstrip().startswith("<")]
        for row in re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", prediction):
            cells = re.findall(r"(?is)<t[dh]\b[^>]*>(.*?)</t[dh]>", row)
            rows.append("|".join(unescape(re.sub(r"<[^>]*>", " ", cell)) for cell in cells))
        for line in rows:
            parts = re.split(r"\s*\|\s*|\t+| {2,}", line.strip().strip("|"))
            cells = [re.sub(r"^\d+\.\s+", "", normalized(part)) for part in parts if part.strip()]
            target = [normalized(value) for value in field["cells"]]
            if any(cells[index:index + len(target)] == target for index in range(len(cells))):
                return True
        return False
    if "row_label" in field:
        expected = re.escape(normalized(field["row_label"]))
        value = re.escape(normalized(field["row_value"]))
        return any(re.search(rf"(?<!\w){expected}\s*[.·…]*\s*{value}(?![\w.,])", normalized(line))
                   for line in prediction.splitlines())
    expected = normalized(field["text"])
    right_boundary = r"(?!\w|[.,]\d)" if expected[-1].isdigit() else r"(?!\w)"
    return bool(re.search(r"(?<!\w)" + re.escape(expected) + right_boundary, normalized(prediction)))


def prediction_text(raw):
    """Extract prose for scoring while retaining raw Markdown or HTML."""
    text = re.sub(r"(?im)^\s*```(?:html|md|markdown|text)?[ \t]*$", "", raw)
    text = re.sub(r"(?im)^ +(?=#+\s)", "", text)
    text = re.sub(r"(?m)^#{1,6}\s+", "", text)
    if re.search(r"(?i)</?(?:table|p|div|tr|h[1-6])\b", text):
        # Source newlines inside a table row are not row breaks.
        text = re.sub(r"(?is)<tr\b.*?</tr>", lambda row: " ".join(row[0].split()), text)
        text = re.sub(r"(?i)</(?:tr|p|div|h[1-6]|li)>|<br\s*/?>", "\n", text)
        text = re.sub(r"(?i)</t[dh]>", " ", text)
        text = unescape(re.sub(r"</?[a-zA-Z][\w:-]*(?:\s[^<>]*)?/?>", "", text))
    lines = []
    for line in text.splitlines():
        if line.strip().startswith("|") and line.count("|") >= 3:
            cells = line.strip().strip("|").split("|")
            if all(re.fullmatch(r"\s*:?-+:?\s*", cell) for cell in cells):
                continue
            line = " ".join(cell.strip() for cell in cells)
        lines.append(line)
    return "\n".join(lines)


def native_routing(text, year):
    lm, router = load_packaged_native()
    return assess_native_page(text, lm=lm, router=router, year=year)


def ocr_routing(reading, year):
    """Route an Indra reading with the packaged OCR router. Other engines have no router."""
    lm, router = load_packaged_router()
    page = {"candidates": {"indra_tiny": reading}}
    return assess_ocr_page(page, lm=lm, router=router, furniture_lines=furniture_line_indices([page])[0], year=year)


def score(case, raw, timing=None, *, routing=None, layout=None, formatted=False):
    # Raw engine output is retained. NFC/whitespace normalization is used only for scoring.
    text = prediction_text(raw) if formatted else raw
    layout = raw if formatted else layout
    char_errors, chars = distance(case["reference_text"], text, words=False)
    word_errors, words = distance(case["reference_text"], text, words=True)
    fields = {field["id"]: exact_field(field, layout if layout is not None and "cells" in field else text)
              for field in case["critical_fields"]}
    is_bad = char_errors > 0.08 * chars or False in fields.values()
    return {
        "raw": raw, "character_errors": char_errors, "characters": chars, "word_errors": word_errors,
        "words": words, "critical_fields": fields, "timing": timing, "quality": routing,
        "quality_failure": is_bad,
    }


def aggregate(results):
    totals = Counter()
    timings = []
    for row in results:
        for key in ("character_errors", "characters", "word_errors", "words"):
            totals[key] += row[key] or 0
        for match in row["critical_fields"].values():
            if match is not None:
                totals["fields"] += 1
                totals["exact_fields"] += match
        if row["timing"] is not None:
            timings.append(row["timing"])
        if row["quality_failure"] is not None and row["quality"] is not None:
            flagged = row["quality"]["route"] in {"retry_contrast", "escalate_hard_page"}
            if flagged:
                totals["flagged"] += 1
            if row["quality_failure"]:
                totals["bad"] += 1
                totals["true_positive"] += flagged

    def ratio(a, b):
        return totals[a] / totals[b] if totals[b] else None

    return {
        "pages": len(results), "text_scored_pages": sum(row["characters"] is not None for row in results),
        "cer": ratio("character_errors", "characters"), "wer": ratio("word_errors", "words"),
        "exact_critical_field_accuracy": ratio("exact_fields", "fields"),
        "routing_precision": ratio("true_positive", "flagged"), "routing_recall": ratio("true_positive", "bad"),
        "counts": dict(totals),
        "wall_seconds_per_page": sum(row["wall_seconds"] for row in timings) / len(timings) if timings else None,
        "cpu_seconds_per_page": sum(row["cpu_seconds"] for row in timings) / len(timings) if timings else None,
        "peak_rss_kib": max((row["peak_rss_kib"] for row in timings), default=None),
    }


def render_command(source, page, output, dpi):
    output.parent.mkdir(parents=True, exist_ok=True)
    return ("pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-singlefile", "-png",
            str(source), str(output.with_suffix("")))


def reference_digest(cases, dpi):
    payload = json.dumps({"dpi": dpi, "cases": cases}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def reuse_results(cache, cases, builtin_names, dpi):
    rows = {row["id"]: row for row in cache["results"]}
    if len(rows) != len(cache["results"]) or rows.keys() != {case["id"] for case in cases}:
        raise ValueError("Cached case IDs differ from the manifest")
    if cache.get("reference_sha256") != reference_digest(cases, dpi):
        raise ValueError("Cached reference digest differs or is missing; rerun the builtins")
    for case in cases:
        row = rows[case["id"]]
        if row["stratum"] != case["stratum"] or not set(builtin_names) <= row["engines"].keys():
            raise ValueError(f"{case['id']}: cached stratum or builtin engines differ")
        yield {**row, "engines": {name: row["engines"][name] for name in builtin_names}}


def evaluate(cases, predictions, *, out, dpi, cache=None):
    variants = {"default-2": ("default", 2), "tiny-2": ("tiny", 2),
                "default-4": ("default", 4), "tiny-4": ("tiny", 4)}
    for name, readings in predictions.items():
        if name in variants or name == "poppler":
            raise ValueError(f"{name}: name reserved for builtin engine")
        if not isinstance(readings, dict) or readings.keys() != {case["id"] for case in cases} or not all(
            isinstance(value, str) for value in readings.values()
        ):
            raise ValueError(f"{name}: expected one string per case ID")
    out.mkdir(parents=True, exist_ok=True)
    if cache is not None:
        results = list(reuse_results(cache, cases, ("poppler", *variants), dpi))
    else:
        results = []
        with TemporaryDirectory(dir=out, prefix="benchmark-") as work:
            timing = Path(work) / "time.txt"
            for case in cases:
                source = acquire(case, SCRATCH / "sources", 45)
                image = SCRATCH / "eval-renders" / f'{case["id"]}.png'
                _, render_timing = measured(render_command(source, case["page"], image, dpi), timing)
                page = str(case["page"])
                text, cost = measured(("pdftotext", "-f", page, "-l", page, "-layout", str(source), "-"), timing)
                scores = {"poppler": score(case, text, cost, routing=native_routing(text, case["year"]))}
                for name, (variant, cores) in variants.items():
                    extracted, cost = measured((*OCR_COMMAND, "--variant", variant, "--cores", str(cores),
                                                "--format", "json", "--keep-furniture", str(image)), timing)
                    reading = json.loads(extracted)
                    if reading["source"] == "error":
                        raise RuntimeError(f"{case['id']}/{name}: {reading['note']}")
                    stored = out / f'{case["id"]}.{name}.json'
                    stored.write_text(extracted, encoding="utf-8")
                    # Use ordered recognized lines for prose and preserve the original
                    # JSON, including Indra's separate layout and table predictions.
                    lines = reading["lines"]
                    text = "\n".join(line["text"] for line in lines)
                    scores[name] = score(case, text, cost, routing=ocr_routing(reading, case["year"]),
                                         layout=reading["markdown"])
                results.append({"id": case["id"], "stratum": case["stratum"],
                                "render_timing": render_timing, "engines": scores})
    for row, case in zip(results, cases, strict=True):
        for name, readings in predictions.items():
            row["engines"][name] = score(case, readings[case["id"]], formatted=True)
    summaries = {
        engine: {
            group: aggregate([row["engines"][engine] for row in results
                              if group == "overall" or row["stratum"] == group])
            for group in ("overall", *sorted({case["stratum"] for case in cases}))
        }
        for engine in ("poppler", *variants, *predictions)
    }
    return {"reference_sha256": reference_digest(cases, dpi), "summary": summaries, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, default=SCRATCH / "benchmark")
    parser.add_argument("--predictions", action="append", default=[], metavar="NAME=JSON")
    parser.add_argument("--reuse-builtins", type=Path, metavar="RESULTS_JSON")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(SCRATCH):
        parser.error(f"--out must be beneath {SCRATCH}")
    manifest = load_cases(args.manifest)
    predictions = {}
    for specification in args.predictions:
        name, separator, path = specification.partition("=")
        if not separator or not name or name in predictions:
            parser.error("--predictions needs a unique model name and a JSON path")
        predictions[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    cache = json.loads(args.reuse_builtins.read_text()) if args.reuse_builtins else None
    result = evaluate(manifest["cases"], predictions, out=args.out, dpi=manifest["dpi"], cache=cache)
    (args.out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
