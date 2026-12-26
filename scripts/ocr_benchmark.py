"""Export reviewed OCR crops and compare pinned Indra line recognizers."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from contextlib import closing
from itertools import groupby
from pathlib import Path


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predictions", action="append", default=[], metavar="NAME=JSON",
                        help="score another model's JSON object of case IDs and raw readings")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import cv2
    import indra_ocr
    import numpy as np
    import pypdfium2

    manifest = json.loads(args.manifest.read_text())
    dpi = manifest["dpi"]
    candidates = {
        variant: indra_ocr.load(variant=variant, threads=2, dpi=dpi, math=False)
        for variant in ("default", "tiny")
    }
    reader = next(iter(candidates.values()))
    ordered = sorted(manifest["cases"], key=lambda row: (row["file_id"], row["page"]))
    results = []
    for file_id, entries in groupby(ordered, key=lambda row: row["file_id"]):
        source = args.sources / f"{file_id}.pdf"
        entries = list(entries)
        if not source.is_file() and args.sources.resolve() == Path("/tmp/dharmasastra-triage/sources"):
            from corpus_triage import acquire

            row = entries[0]
            source = acquire({**row, "archive_url": row["url"]}, args.sources, 90)
        with source.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if any(checksum != entry["sha256"] for entry in entries):
            raise ValueError(f"{file_id}: source checksum differs")
        with pypdfium2.PdfDocument(str(source)) as document:
            for number, rows in groupby(entries, key=lambda row: row["page"]):
                with closing(document[number - 1]) as page:
                    with closing(page.render(scale=reader.page_scale(page), grayscale=True)) as bitmap:
                        image = np.ascontiguousarray(bitmap.to_numpy().squeeze()).copy()
                for row in rows:
                    x1, y1, x2, y2 = row["box"]
                    if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
                        raise ValueError(f"{row['id']}: crop outside the rendered page")
                    crop = image[y1:y2, x1:x2]
                    if not cv2.imwrite(str(args.out / f"{row['id']}.png"), crop):
                        raise OSError(f"{row['id']}: failed to write crop")
                    (args.out / f"{row['id']}.gt.txt").write_text(row["text"] + "\n", encoding="utf-8")
                    boxes = np.array([row["box"]], dtype=np.float32)
                    readings = {name: model.ocr.recognize(image, boxes)[0][0] for name, model in candidates.items()}
                    results.append({**row, "predictions": readings})

    variants = list(candidates)
    for spec in args.predictions:
        name, sep, path = spec.partition("=")
        if not sep or not name or name in variants:
            parser.error("--predictions needs a unique model name and a JSON path")
        readings = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(readings, dict)
            or readings.keys() != {r["id"] for r in results}
            or not all(isinstance(text, str) for text in readings.values())
        ):
            parser.error(f"{path}: expected one string reading for each case ID")
        for row in results:
            row["predictions"][name] = readings[row["id"]]
        variants.append(name)

    for variant in variants:
        for kind in sorted({row["kind"] for row in results} | {"all"}):
            selected = [r for r in results if kind == "all" or r["kind"] == kind]
            pairs = [(normalized(r["text"]), normalized(r["predictions"][variant])) for r in selected]
            exact = sum(expected == predicted for expected, predicted in pairs)
            edits = sum(edit_distance(expected, predicted) for expected, predicted in pairs)
            chars = sum(len(expected) for expected, _ in pairs)
            print(f"{variant:7} {kind:8} exact {exact}/{len(selected)}  CER {edits}/{chars} ({edits / chars:.1%})")
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
