"""Rebuild the Indonesian lexicon from verified, document-disjoint native pages."""
from collections import Counter
import json
from pathlib import Path
import re

import yaml

from corpus_triage import ROOT, SCRATCH, checksum, command, source_path

EXAMPLES = ROOT / "docs/examples"
MAPPING = ROOT / "data/mapping"
DATA = ROOT / "src/idn_dharmasastra_archive/ocr/data"


def excluded_documents():
    rows = json.loads((EXAMPLES / "unseen-full-page-eval.json").read_text())["cases"]
    crop_ids = {row["file_id"] for row in json.loads(
        (EXAMPLES / "ocr-regression-crops.json").read_text())["cases"]}
    paths = [ROOT / value for value in (EXAMPLES / "hard-scan-mappings.txt").read_text().splitlines() if value]
    for file_id in sorted(crop_ids):
        matches = list(MAPPING.glob(f"*/*/{file_id}.yaml"))
        if not matches:
            raise ValueError(f"Unresolved crop mapping: {file_id}")
        paths.extend(matches)
    mapped = [yaml.safe_load(path.read_text()) for path in paths]
    return ({row["file_id"] for row in rows} | crop_ids | {row["id"] for row in mapped},
            {int(row["bpk_id"]) for row in rows + mapped})


def build():
    excluded_files, excluded_bpk = excluded_documents()
    sample = json.loads((EXAMPLES / "corpus-triage-sample.json").read_text())["sample"]
    training = [row for row in sample if row["file_id"] not in excluded_files
                and int(row["bpk_id"]) not in excluded_bpk
                and any(page["class"] == "native_clean" for page in row.get("pages", []))]
    assert excluded_files.isdisjoint(row["file_id"] for row in training)
    assert excluded_bpk.isdisjoint(int(row["bpk_id"]) for row in training)
    words_by_law = {}
    for row in training:
        path = source_path(SCRATCH / "sources", row)
        if checksum(path) != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        pages = command("pdftotext", "-layout", str(path), "-").split("\f")
        words = words_by_law.setdefault(int(row["bpk_id"]), set())
        for page in row["pages"]:
            if page["class"] == "native_clean":
                words.update(re.findall(r"(?<!\w)[a-z]{3,30}(?!\w)", pages[page["page"] - 1]))
    counts = Counter(word for words in words_by_law.values() for word in words)
    lexicon = set((DATA / "id_legal_roots.txt").read_text().split())
    lexicon.update(word for word, count in counts.items() if count >= 3)
    output = "\n".join(sorted(lexicon)) + "\n"
    if len(output.encode()) >= 100_000:
        raise ValueError("Lexicon exceeds 100 KB")
    (DATA / "id_legal_lexicon.txt").write_text(output, encoding="utf-8")
    print(f"{len(lexicon)} words from {len(words_by_law)} eligible regulations plus curated roots")


if __name__ == "__main__":
    build()
