"""Add review candidates for ruled tables in copies of stored regulations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from difflib import SequenceMatcher
import fcntl
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

from .indra_worker import gray_like_png
from .sources import DPI, INDRA_VERSION, capture, file_hash, source_file, write_record
from .tables import TABLE_HTML, parse_table

ENGINE = "indra_tiny_ruled_v2"
MIN_AGREEMENT_CONFIDENCE = 0.85
MIN_SPATIAL_SUPPORT_CONFIDENCE = 0.995
MIN_LINE_COVERAGE = 0.86


def _components(mask):
    import cv2

    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    return stats[1:]


def _ruling_mask(gray):
    import cv2
    import numpy as np

    height, width = gray.shape
    half = cv2.resize(gray, (round(width / 2), round(height / 2)), interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(half, 205, 255, cv2.THRESH_BINARY_INV)[1]

    def direction(across, opening, closing):
        expanded = cv2.dilate(ink, np.ones(across, np.uint8))
        opened = cv2.morphologyEx(expanded, cv2.MORPH_OPEN, np.ones(opening, np.uint8))
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones(closing, np.uint8))

    return cv2.bitwise_or(direction((3, 1), (1, 36), (1, 9)),
                         direction((1, 3), (23, 1), (9, 1)))


def _axes(positions):
    groups = []
    for position in sorted(positions):
        if not groups or position - groups[-1][-1] > 9:
            groups.append([])
        groups[-1].append(position)
    return [round(sum(group) / len(group)) for group in groups]


def _cells(rectangles):
    columns = _axes(pos for x, y, width, height in rectangles for pos in (x, x + width))
    rows = _axes(pos for x, y, width, height in rectangles for pos in (y, y + height))
    if min(len(rows), len(columns)) < 3:
        return []

    def nearest(axis, position):
        return min(range(len(axis)), key=lambda index: abs(position - axis[index]))

    cells = []
    for x, y, width, height in rectangles:
        row, column = nearest(rows, y), nearest(columns, x)
        cells.append({
            "row": row, "column": column,
            "rowspan": nearest(rows, y + height) - row,
            "colspan": nearest(columns, x + width) - column,
            "box": [2 * x, 2 * y, 2 * (x + width), 2 * (y + height)],
            "text": "", "confidence": None,
        })
    slots = {(cell["row"], cell["column"]) for cell in cells}
    if (len(slots) != len(cells) or any(min(cell["rowspan"], cell["colspan"]) < 1 for cell in cells)
            or len(slots) < 0.30 * (len(rows) - 1) * (len(columns) - 1)):
        return []
    return sorted(cells, key=lambda cell: (cell["row"], cell["box"][0]))


def find_tables(gray):
    import cv2
    import numpy as np

    rules = _ruling_mask(gray)
    height, width = rules.shape
    enclosed = [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in _components(255 - rules)
                if x > 0 and y > 0 and x + w < width and y + h < height
                and w >= 10 and h >= 8 and area >= 0.93 * w * h]
    tables = []
    for x, y, w, h, _ in _components(cv2.dilate(rules, np.ones((3, 3), np.uint8))):
        if w < 0.24 * width or h < 0.045 * height:
            continue
        inside = [cell for cell in enclosed if x <= cell[0] and y <= cell[1]
                  and cell[0] + cell[2] <= x + w and cell[1] + cell[3] <= y + h]
        if len(inside) < 6 or sum(cw * ch for _, _, cw, ch in inside) < 0.50 * w * h:
            continue
        cells = _cells(inside)
        if cells:
            tables.append({"box": [int(2 * edge) for edge in (x, y, x + w, y + h)], "cells": cells})
    return sorted(tables, key=lambda table: (table["box"][1], table["box"][0])), rules


def split_regions(cells, lines, has_ink, trim_ink):
    """Clip the same detected line independently to every cell it crosses."""
    for cell in cells:
        x1, y1, x2, y2 = cell["box"]
        if not has_ink(cell["box"]):
            continue
        for left, top, right, bottom in lines:
            if min(bottom, y2) - max(top, y1) < 0.45 * (bottom - top):
                continue
            x, y = max(x1, int(left)), max(y1, int(top))
            w, h = min(x2, int(right) + 1), min(y2, int(bottom) + 1)
            if w - x < 3 or h - y < 4:
                continue
            region = trim_ink((x, y, w, h))
            if region is not None:
                yield cell, region, (y, x)


def set_cell_text(regions, readings):
    pieces = defaultdict(list)
    for (cell, _, (top, left)), (text, confidence, _) in zip(regions, readings, strict=True):
        if text.strip():
            pieces[id(cell)].append((top, left, text.strip(), float(confidence)))
    for cell, _, _ in regions:
        fragments = sorted(pieces[id(cell)])
        cell["text"] = " ".join(text for _, _, text, _ in fragments)
        cell["confidence"] = min((confidence for _, _, _, confidence in fragments), default=None)


def read_tables(gray, engine):
    import cv2
    import numpy as np

    tables, rules = find_tables(gray)
    if not tables:
        return []
    mask = cv2.resize(rules, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    clean = gray.copy()
    clean[cv2.dilate(mask, np.ones((3, 3), np.uint8)) != 0] = 255
    lines = engine.detect(clean)[:, :4]

    def has_ink(box):
        left, top, right, bottom = box
        return np.count_nonzero(clean[top:bottom, left:right] < 145) >= 8

    def trim_ink(box):
        left, top, right, bottom = box
        _, ink_x = np.where(clean[top:bottom, left:right] < 145)
        if len(ink_x) < 5:
            return None
        return (max(left, left + int(ink_x.min()) - 3), top,
                min(right, left + int(ink_x.max()) + 4), bottom)

    regions = list(split_regions((cell for table in tables for cell in table["cells"]),
                                 lines, has_ink, trim_ink))
    if regions:
        boxes = np.array([box for _, box, _ in regions], dtype=np.float32)
        set_cell_text(regions, engine.recognize(clean, boxes))
    return tables


def _saved_fragments(cells, lines):
    """Assign a saved line only when one cell contains nearly all its box."""
    fragments = defaultdict(list)
    for line in lines:
        box = line.get("box")
        text = line.get("text", "").strip()
        if not box or len(box) != 4 or not text:
            continue
        left, top, right, bottom = box
        area = (right - left) * (bottom - top)
        if area <= 0:
            continue
        overlaps = []
        for index, cell in enumerate(cells):
            x1, y1, x2, y2 = cell["box"]
            width = max(0, min(right, x2) - max(left, x1))
            height = max(0, min(bottom, y2) - max(top, y1))
            overlaps.append((index, width * height / area))
        index, fraction = max(overlaps, key=lambda match: match[1], default=(0, 0))
        if (fraction < MIN_LINE_COVERAGE
                or sum(other > 1 - MIN_LINE_COVERAGE for _, other in overlaps) != 1):
            continue
        fragments[index].append((top, left, text, float(line.get("conf") or 0)))
    return {index: (" ".join(text for _, _, text, _ in sorted(pieces)),
                    min(confidence for _, _, _, confidence in pieces))
            for index, pieces in fragments.items()}


def _text_key(text):
    return " ".join(text.split())


def _may_reuse(saved, split, confidence):
    return (len(split) >= 4 and len(saved) >= 0.82 * len(split) and confidence >= 0.72
            and "".join(filter(str.isdigit, saved)) == "".join(filter(str.isdigit, split))
            and SequenceMatcher(None, saved, split, autojunk=False).ratio() >= 0.55)


def _review_cell(cell, existing, spatial):
    split = _text_key(cell["text"])
    confidence = cell["confidence"] or 0
    agreement = bool(split) and split == existing and confidence >= MIN_AGREEMENT_CONFIDENCE
    text, source, supported = cell["text"], "split", False
    if agreement:
        text, source, supported = existing, "saved_cell", True
    if spatial is not None:
        saved_text, saved_confidence = spatial
        saved = _text_key(saved_text)
        if saved == split:
            text, source = saved_text, "saved_lines"
            supported = agreement or min(confidence, saved_confidence) >= MIN_SPATIAL_SUPPORT_CONFIDENCE
        elif _may_reuse(saved, split, saved_confidence):
            text, source, supported = saved_text, "saved_lines", False
        if source == "saved_lines":
            cell["saved_confidence"] = saved_confidence

    if text != cell["text"]:
        cell["split_text"] = cell["text"]
    cell["text"] = text
    cell["text_source"] = source
    cell["agrees_with_indra"] = bool(text) and _text_key(text) == existing
    cell["review_status"] = "supported" if supported else "doubtful"


def review_candidate(tables, indra_markdown, saved_lines=()):
    """Combine saved text with ruled geometry and preserve explicit doubts."""
    if not tables:
        return None
    current = []
    for match in TABLE_HTML.finditer(indra_markdown):
        try:
            current.append(parse_table(match[0], check_amount_units=False)["rows"])
        except ValueError:
            continue

    for index, table in enumerate(tables):
        existing = {(row, cell["column"]): cell["text"]
                    for row, cells in enumerate(current[index]) for cell in cells} if index < len(current) else {}
        cells = table["cells"]
        spatial = _saved_fragments(cells, saved_lines)
        for position, cell in enumerate(cells):
            _review_cell(cell, existing.get((cell["row"], cell["column"]), ""), spatial.get(position))

    return {"status": "needs_review", "dpi": DPI, "tables": tables}


def add_candidate(page, reading):
    candidates = page["candidates"]
    if reading is None or ENGINE in candidates:
        return False
    candidates[ENGINE] = reading
    return True


def _reader(temp):
    import cv2
    import indra_ocr

    if indra_ocr.__version__ != INDRA_VERSION:
        raise ValueError(f"{ENGINE} requires indra-ocr {INDRA_VERSION}")
    cv2.setNumThreads(1)
    engine = indra_ocr.load(variant="tiny", threads=1, math=False, furniture=True).ocr
    stem = temp / "page"
    image = stem.with_suffix(".ppm")

    def read(pdf, page):
        number = str(page["page"])
        image.unlink(missing_ok=True)
        capture(["pdftoppm", "-f", number, "-l", number, "-r", str(DPI), "-singlefile",
                 str(pdf.resolve()), str(stem)], timeout=120)
        gray = gray_like_png(str(image))
        indra = page["candidates"]["indra_tiny"]
        return review_candidate(read_tables(gray, engine), indra["markdown"], indra.get("lines", ()))

    return read


def _repair_record(path, outputs, local_dir, db, read):
    digest = file_hash(path)
    target = outputs / path.name
    state = db.execute("SELECT digest FROM inputs WHERE name = ?", (path.name,)).fetchone()
    if state is not None and state[0] != digest:
        raise ValueError(f"{path.name} changed since this output directory began processing it")
    if target.exists():
        if state is None:
            raise ValueError(f"{target} already exists outside this run")
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    with db:
        db.execute("INSERT OR IGNORE INTO inputs VALUES (?, ?)", (path.name, digest))

    for file in record["files"]:
        if file.get("format") != "pdf":
            continue
        pdf = None
        for page in file["pages"]:
            candidates = page["candidates"]
            if ENGINE in candidates or "indra_tiny" not in candidates:
                continue
            key = (digest, file["id"], page["page"])
            found = db.execute("SELECT reading FROM pages WHERE digest = ? AND file_id = ? AND page = ?", key).fetchone()
            if found is None:
                if pdf is None:
                    pdf = source_file(file, local_dir, local_dir, fetch=False)
                reading = read(pdf, page)
                with db:
                    db.execute("INSERT INTO pages VALUES (?, ?, ?, ?)", (*key, json.dumps(reading, ensure_ascii=False)))
            else:
                reading = json.loads(found[0])
            add_candidate(page, reading)

    write_record(target, record)
    with db:
        db.execute("DELETE FROM pages WHERE digest = ?", (digest,))


def repair_records(records, local_dir, outputs, read):
    """Checkpoint completed and abstained pages until the record copy is installed."""
    if records == outputs or records in outputs.parents or outputs in records.parents:
        raise ValueError("the input and output record directories must be separate")
    paths = sorted(records.glob("*.json"))
    if not paths:
        raise ValueError(f"no JSON regulation records in {records}")
    outputs.mkdir(parents=True, exist_ok=True)
    with (outputs / ".ruled-table-repair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(outputs / f".{ENGINE}.sqlite")) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS inputs (name TEXT PRIMARY KEY, digest TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pages (
                    digest TEXT NOT NULL,
                    file_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    reading TEXT NOT NULL,
                    PRIMARY KEY (digest, file_id, page)
                );
            """)
            for path in paths:
                _repair_record(path, outputs, local_dir, db, read)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="directory containing regulation JSON files")
    parser.add_argument("--local-dir", type=Path, required=True, help="original PDFs or an existing source cache")
    parser.add_argument("--out", type=Path, required=True, help="separate directory for record copies and checkpoints")
    args = parser.parse_args(argv)
    try:
        with tempfile.TemporaryDirectory() as temp:
            reader = None

            def read(pdf, page):
                nonlocal reader
                if reader is None:
                    reader = _reader(Path(temp))
                return reader(pdf, page)

            repair_records(args.records.resolve(), args.local_dir.resolve(), args.out.resolve(), read)
    except (OSError, sqlite3.Error, ValueError, ImportError) as error:
        print(f"ruled tables: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
