"""Inventory archive mappings and measure a seeded, stratified PDF sample."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
from urllib.parse import urlsplit

import yaml

from idn_dharmasastra_archive.convert_laws import raster_coverage


ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/tmp/dharmasastra-triage")
CACHES = (Path("/tmp/dharmasastra-hard-pilot/sources"), Path("/tmp/dharmasastra-ocr-pq6_spme"))
NATIONAL = {"uu", "pp", "perppu", "undang-undang-darurat", "keputusan-presiden-keppres",
            "perpres", "instruksi-presiden-inpres"}
REGIONAL = {"pergub", "perbup", "perwali", "qanun", "perdasus-papua", "perda-istimewa"}
FORMATS = ("pdf", "doc", "docx", "rtf", "xlsx", "xls", "other")
CLASSES = ("native_clean", "native_suspect", "scanned_with_clean_text", "scanned_with_noisy_text",
           "scanned_image_only", "blank_or_minimal")


def stratum(bucket, year):
    national_period = "pre-2000" if year < 2000 else "2000-2009" if year < 2010 else "2010-2026"
    if bucket in NATIONAL:
        return f"national-{national_period}"
    if bucket == "perda":
        period = national_period if year < 2010 else "2010-2019" if year < 2020 else "2020-2026"
        return f"perda-{period}"
    if bucket in REGIONAL:
        return "other-regional-all"
    return "ministry-agency-all"


def inventory(mapping):
    dimensions = defaultdict(lambda: {"count": 0, "bytes": 0, "formats": dict.fromkeys(FORMATS, 0)})
    pdfs = defaultdict(list)
    for path in sorted(mapping.glob("*/*/*.yaml")):
        row = yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        bucket, year_folder, _ = path.relative_to(mapping).parts
        year = int(year_folder)
        suffix = Path(urlsplit(row["archive_url"]).path).suffix.lower().removeprefix(".")
        fmt = suffix if suffix in FORMATS else "other"
        for key in ("total", f"bucket/{bucket}", f"decade/{year // 10 * 10}s",
                    f"bucket_decade/{bucket}/{year // 10 * 10}s"):
            item = dimensions[key]
            item["count"] += 1
            item["bytes"] += row["bytes"]
            item["formats"][fmt] += 1
        if fmt == "pdf":
            pdfs[stratum(bucket, year)].append({
                "file_id": row["id"], "bpk_id": row["bpk_id"], "sha256": row["sha256"],
                "archive_url": row["archive_url"], "bytes": row["bytes"], "year": year,
                "mapping": path.relative_to(mapping).as_posix(), "bucket": bucket,
            })
    return dict(dimensions), dict(pdfs)


def command(*args, timeout=120):
    return subprocess.run(args, check=True, capture_output=True, timeout=timeout).stdout.decode(
        "utf-8", errors="replace"
    )


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_path(root, row):
    return root / f'{row["file_id"]}-{row["sha256"][:12]}.pdf'


def acquire(row, root, timeout):
    root.mkdir(parents=True, exist_ok=True)
    target = source_path(root, row)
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


def page_category(text, raster):
    tokens = re.findall(r"\S+", text)
    words = re.findall(r"[^\W\d_]+", text)
    noise = sum(bool(re.search(r"[�\x00-\x08\x0e-\x1f¡¤]|Ã.|Â.|â€|\(cid:", token))
                for token in tokens)
    words_with_letters = sum(len(word) >= 3 for word in words)
    readable = len(tokens) >= 25 and words_with_letters >= 0.45 * len(tokens) and noise <= 0.025 * len(tokens)
    if raster:
        if len(tokens) < 25:
            return "scanned_image_only"
        return "scanned_with_clean_text" if readable else "scanned_with_noisy_text"
    if readable:
        return "native_clean"
    if len(tokens) <= 5 and not noise:
        return "blank_or_minimal"
    return "native_suspect"


def layout_risk(text):
    return bool(re.search(r"(?im)\bRp\.?\s*\d|\d\s*[<>≥≤]|[<>≥≤]\s*\d|\d+\s*/\s*\d+\b", text)
                or sum(bool(re.search(r"\S {3,}\S {3,}\S", line)) for line in text.splitlines()) >= 3)


def inspect(path):
    info = command("pdfinfo", str(path))
    page_count = int(re.search(r"(?m)^Pages:\s+(\d+)", info)[1])
    rasters = raster_coverage(path, page_count)
    pages = command("pdftotext", "-layout", str(path), "-").split("\f")
    if pages[-1] == "":
        pages.pop()
    if len(pages) != page_count:
        raise ValueError(f"Poppler page count mismatch ({len(pages)} of {page_count})")
    return [{"page": number, "class": page_category(contents, rasters[number] >= 0.72),
             "raster_axis_coverage": round(rasters[number], 3),
             "tokens": len(contents.split()), "layout_risk": layout_risk(contents)}
            for number, contents in enumerate(pages, 1)]


def error_text(error):
    stderr = getattr(error, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    return (stderr or str(error)).strip()


def process(item, root, timeout):
    row = dict(item)
    try:
        path = acquire(row, root, timeout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {**row, "error_stage": "checksum" if isinstance(error, ValueError) else "download",
                "error": error_text(error)}
    try:
        return {**row, "pages": inspect(path)}
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as error:
        return {**row, "error_stage": "poppler", "error": error_text(error)}


def summarize(pdfs, rows):
    summaries = {}
    for name, population in pdfs.items():
        sampled = [row for row in rows if row["stratum"] == name]
        measured = [row for row in sampled if "pages" in row]
        pages = [page for row in measured for page in row["pages"]]
        counts = Counter(page["class"] for page in pages)
        tiers = Counter()
        for page in pages:
            category = page["class"]
            if category in {"native_clean", "blank_or_minimal"} and not page["layout_risk"]:
                tiers["tier1"] += 1
            elif (category in {"scanned_with_clean_text", "scanned_image_only"}
                  and not page["layout_risk"] and "pre-2000" not in name):
                tiers["tier2"] += 1
            else:
                tiers["tier3"] += 1
        weight = len(population) / len(measured) if measured else None
        summaries[name] = {
            "pdf_population": len(population), "selected": len(sampled), "measured": len(measured),
            "errors": dict(Counter(row["error_stage"] for row in sampled if "error_stage" in row)),
            "page_counts": {category: counts[category] for category in CLASSES},
            "tier_counts": dict(tiers), "pdf_weight": weight,
            "projected_pages": round(len(pages) * weight) if weight is not None else None,
            "projected_tier_pages": {key: round(tiers[key] * weight) for key in ("tier1", "tier2", "tier3")}
            if weight is not None else None,
        }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=ROOT / "data/mapping")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/examples/corpus-triage-sample.json")
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--per-stratum", type=int, choices=range(1, 26), default=25)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args()
    dimensions, pdfs = inventory(args.mapping)
    rng = random.Random(args.seed)
    sample = [{**row, "stratum": name} for name, population in sorted(pdfs.items())
              for row in rng.sample(population, min(args.per_stratum, len(population)))]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda row: process(row, SCRATCH / "sources", args.timeout), sample))
    report = {"seed": args.seed, "per_stratum": args.per_stratum, "timeout_seconds": args.timeout,
              "inventory": dimensions, "strata": summarize(pdfs, rows), "sample": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
