"""Re-read narrow table symbols as optional, unverified alternatives to Indra OCR."""

from __future__ import annotations

import argparse
import json
import math
import re
from contextlib import closing
from pathlib import Path

NUMBER = r"\d+(?:[.,]\d+)*"
NUMBER_TOKEN = re.compile(NUMBER)
COMPARISON = re.compile(rf"(\\geq|\\leq|≥|≤)\s*({NUMBER})")
UNIT_DRAFT = re.compile(r"m[?23]?")
UNIT_POWER = re.compile(r"m\^([23])")
INCLUSIVE = {"\\geq": "≥", "\\leq": "≤", "≥": "≥", "≤": "≤"}
MATCHING_DIRECTION = {">": "≥", "<": "≤"}
MIN_CONFIDENCE = 0.75


def _box(value) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(type(coord) in (float, int) and math.isfinite(coord) for coord in value):
        return None
    left, top, right, bottom = value
    if left < 0 or top < 0 or left >= right or top >= bottom:
        return None
    return value


def _inside(box: list[float], tables: list[list[float]]) -> bool:
    x1, y1, x2, y2 = box
    return any(a1 <= x1 <= x2 <= a2 and b1 <= y1 <= y2 <= b2 for a1, b1, a2, b2 in tables)


def math_targets(page: dict) -> list[dict]:
    """Select operator and number pairs and isolated meter units inside table boxes."""
    if page.get("rotation") != 0 or page.get("skew") not in (0, 0.0) or page.get("vertical"):
        return []
    tables = [
        bbox for block in (page.get("blocks") or [])
        if block.get("label") == "Table" and (bbox := _box(block.get("bbox"))) is not None
    ]
    if not tables:
        return []
    targets = []
    for line in page.get("lines") or []:
        line_box = _box(line.get("box"))
        if line_box is None or not _inside(line_box, tables):
            continue
        text = (line.get("text") or "").strip()
        if UNIT_DRAFT.fullmatch(text):
            targets.append({"kind": "unit", "bbox": line_box, "original": text})
        words = line.get("words") or []
        for left, right in zip(words, words[1:]):
            operator, numeral = left.get("text"), right.get("text") or ""
            if operator not in MATCHING_DIRECTION or not NUMBER_TOKEN.fullmatch(numeral):
                continue
            left_box = _box(left.get("box"))
            right_box = _box(right.get("box"))
            if left_box is None or right_box is None or right_box[0] < left_box[2]:
                continue
            bbox = [left_box[0], min(left_box[1], right_box[1]),
                    right_box[2], max(left_box[3], right_box[3])]
            if _inside(bbox, tables):
                targets.append({"kind": "comparison", "bbox": bbox, "original": f"{operator} {numeral}"})
    return targets


def suggestion(target: dict, reading: str, confidence: float) -> dict | None:
    """Keep only grammar-compatible candidates that differ from the input."""
    if not math.isfinite(confidence) or not MIN_CONFIDENCE <= confidence <= 1:
        return None
    text = reading.strip()
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    original = target["original"]
    if target["kind"] == "comparison":
        match = COMPARISON.fullmatch(text)
        if match is None:
            return None
        operator, numeral = original.split()
        inclusive = INCLUSIVE[match[1]]
        if inclusive != MATCHING_DIRECTION[operator] or numeral != match[2]:
            return None
        value = f"{inclusive} {numeral}"
    else:
        body = re.sub(r"\\(?:mathbf|mathrm|text)\b|[{}\s]", "", text)
        match = UNIT_POWER.fullmatch(body)
        if match is None or original == f"m{match[1]}":
            return None
        value = f"m{'²' if match[1] == '2' else '³'}"
    return {**target, "suggestion": value, "status": "needs_review", "confidence": round(confidence, 4)}


def run(pdf: Path, raw: Path, dpi: float, cores: int) -> dict[int, list[dict]]:
    targets_by_page = {}
    with raw.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                page = json.loads(line)
                targets = math_targets(page)
                if targets:
                    targets_by_page[page["page"]] = targets
    if not targets_by_page:
        return {}

    import indra_ocr
    import numpy as np
    import pypdfium2

    converter = indra_ocr.load(threads=cores, dpi=dpi, math=True, math_rescore=True)
    reader = converter.ocr.math
    results = {}
    with pypdfium2.PdfDocument(str(pdf)) as document:
        for index, targets in sorted(targets_by_page.items()):
            if type(index) is not int or not 0 <= index < len(document):
                continue
            with closing(document[index]) as page:
                # Match Indra's reduced render scale for oversized pages.
                scale = converter.page_scale(page)
                with closing(page.render(scale=scale, grayscale=True)) as bitmap:
                    image = bitmap.to_numpy()
                    if image.ndim == 3:
                        image = image[..., 0]
                    height, width = image.shape
                    usable = [t for t in targets if t["bbox"][2] <= width and t["bbox"][3] <= height]
                    if not usable:
                        continue
                    boxes = np.array([
                        [max(0, x1 - 5), max(0, y1 - 5), min(width, x2 + 5), min(height, y2 + 5)]
                        for x1, y1, x2, y2 in (target["bbox"] for target in usable)
                    ], dtype=np.float32)
                    readings = reader.read(np.ascontiguousarray(image), boxes)
            candidates = [
                {**candidate, "render_dpi": scale * 72}
                for target, (reading, confidence) in zip(usable, readings, strict=True)
                if (candidate := suggestion(target, reading, confidence)) is not None
            ]
            if candidates:
                results[index] = candidates
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("jsonl", type=Path, help="Indra page output including word boxes")
    parser.add_argument("--dpi", type=float, default=300)
    parser.add_argument("--cores", type=int, default=2)
    args = parser.parse_args()
    if not math.isfinite(args.dpi) or args.dpi <= 0 or args.cores < 1:
        parser.error("--dpi and --cores must be positive")
    print(json.dumps(run(args.pdf, args.jsonl, args.dpi, args.cores), ensure_ascii=False))


if __name__ == "__main__":
    main()
