"""Automatic table cells for a scanned page whose Indra reading holds a table, found by methods that must agree.

A cell detector (RT-DETR-L wired), a structure model (SLANet_plus) and the ruled lines of ``ruled_tables`` each
build a grid for the table that PP-DocLayoutV4 finds. No model writes a word: every cell is filled with the saved
Indra lines (their text and boxes), so the text stays Indra's reading and only its place changes. A table is
kept when the cell detector's grid, with its text, equals the grid of one of the other two and no guard finds
a doubt; otherwise the page has no automatic table. The reading is stored as ``candidates[ENGINE]``. Nothing reads
it but the dataset, which lists it apart from the text as ``automatic_tables``; no selection, router, guard or
view looks at it. The guards use shapes only, no words:

- a line goes to a cell only when at least half of its area lies inside the cells, so a caption above the table
  stays out, and a line inside the cells' box that no cell takes makes the table abstain;
- a cell without text that holds ink (a dash, a one or an asterisk Indra missed) is read by the second reader
  (PP-OCRv5) and filled when it is sure; otherwise the table abstains;
- a table with several unruled sub-rows in two columns or more (a semi-ruled box) is left alone.

The three ONNX models are Apache 2.0 (PaddlePaddle on Hugging Face), pinned by SHA-256 in ``MODELS`` and kept
outside the repository in one folder (see ``docs/tiered-pipeline.md``). ``numpy``, ``cv2`` and ``onnxruntime``
come with ``indra-ocr`` and are imported when a reader is made.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

from ..record import DPI, INDRA
from . import ruled_tables

ENGINE = "indra_tiny_table_agree_v2"   # the frozen rule agree_v2; another rule gets another name and is read anew
NOTE = "table_cells"                   # ``page[NOTE] = {ENGINE: tables found}`` says the page was looked at
MODELS = {
    "layout": {"file": "PP-DocLayoutV4.onnx", "repo": "PaddlePaddle/PP-DocLayoutV4_onnx",
               "revision": "beb3488e0d7f3a3610d5dc9c2277de8fbdf40d1c",
               "sha256": "47e158c877ba082674a00463e01a52aa84917f3ba5a2c77731688c85eb4b6e75"},
    "cells": {"file": "RT-DETR-L_wired_table_cell_det.onnx", "repo": "PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx",
              "revision": "b2c0720b5fe6f1c0dd40f8a7993a3f28e04252f8",
              "sha256": "bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f"},
    "structure": {"file": "SLANet_plus.onnx", "repo": "PaddlePaddle/SLANet_plus_onnx",
                  "revision": "7dbe640e127602bf506815e822c09758de73c482",
                  "sha256": "7790c0c13ce064782c9d22ebeb16b4da8216f83d3ba576da962c106ef58386da"},
}
TABLE_CLASS = 21            # "table" among the 25 classes of PP-DocLayoutV4
LAYOUT_SIZE, CELLS_SIZE, STRUCTURE_SIZE = 800, 640, 488
LAYOUT_SCORE, CELL_SCORE = 0.5, 0.4
MIN_RULED_OVERLAP = 0.65    # IoU of the ruled-lines table with the layout table
SECOND_CONFIDENCE = 0.9     # the second reader fills an empty cell with ink only when it is this sure
MAX_PIXELS = 100_000_000
COLUMN_SPANS = {f' colspan="{n}"': n for n in range(2, 21)}
ROW_SPANS = {f' rowspan="{n}"': n for n in range(2, 21)}
STRUCTURE_TOKENS = ["<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td>", "<td", ">", "</td>",
                    *COLUMN_SPANS, *ROW_SPANS]
STRUCTURE_VOCAB = ["sos"] + [t for t in STRUCTURE_TOKENS if t != "<td>"] + ["<td></td>", "eos"]


def wants(page: dict) -> bool:
    """The page shows its Indra reading, which holds a Table block with a box, and nobody has looked at it with this rule.

    The condition the measurement drew its pages by: a scanned page, not a failed one, not a page of a digital PDF."""
    reading = (page.get("candidates") or {}).get(INDRA) or {}
    return (page["selected_engine"] == INDRA and page["status"] != "failed" and ENGINE not in page["candidates"]
            and ENGINE not in (page.get(NOTE) or {})
            and any(block.get("label") == "Table" and block.get("bbox") for block in reading.get("blocks") or ()))


def verify_models(folder: Path) -> dict[str, Path]:
    """The three model files of ``folder``, each checked against its pinned SHA-256. Raises ``OSError`` or ``ValueError``."""
    paths = {}
    for name, model in MODELS.items():
        path = Path(folder) / model["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != model["sha256"]:
            raise ValueError(f"{path} is not the pinned {name} model: sha256 {digest}")
        paths[name] = path
    return paths


def box_iou(a: list[float], b: list[float]) -> float:
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def non_maximum(items: list[dict], threshold: float) -> list[dict]:
    kept: list[dict] = []
    for item in sorted(items, key=lambda x: x["score"], reverse=True):
        if all(box_iou(item["box"], other["box"]) < threshold for other in kept):
            kept.append(item)
    return kept


def structure_cells(tokens: list[str], boxes: list[list[float]]) -> list[dict] | None:
    """Cells with row, column and spans from the structure tokens of SLANet_plus, one box per cell, or None."""
    cells, row, occupied, at = [], -1, {}, 0
    while at < len(tokens):
        token = tokens[at]
        at += 1
        if token == "<tr>":
            row, column = row + 1, 0
        elif token in ("<td></td>", "<td"):
            span = {"colspan": 1, "rowspan": 1}
            if token == "<td":
                while at < len(tokens) and tokens[at] != ">":
                    if tokens[at] in COLUMN_SPANS:
                        span["colspan"] = COLUMN_SPANS[tokens[at]]
                    elif tokens[at] in ROW_SPANS:
                        span["rowspan"] = ROW_SPANS[tokens[at]]
                    else:
                        return None
                    at += 1
                at += 1
            if row < 0:
                return None
            while occupied.get(column, -1) >= row:
                column += 1
            width = range(column, column + span["colspan"])
            if any(occupied.get(c, -1) >= row for c in width):
                return None
            for c in width:
                occupied[c] = row + span["rowspan"] - 1
            cells.append({"row": row, "column": column, "rowspan": span["rowspan"], "colspan": span["colspan"], "text": ""})
            column += span["colspan"]
    if len(cells) != len(boxes) or len(cells) < 4:
        return None
    for cell, box in zip(cells, boxes):
        cell["box"] = [round(v, 1) for v in box]
    return sorted(cells, key=lambda c: (c["row"], c["column"]))


def cluster(values: list[float], tolerance: float) -> list[float]:
    groups: list[list[float]] = []
    for value in sorted(values):
        if not groups or value - groups[-1][-1] > tolerance:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [sum(g) / len(g) for g in groups]


def tilt(boxes: list[list[float]]) -> float:
    """The small tilt of a table, in radians, from the cells that sit side by side; 0 when there is no clear one."""
    import numpy as np

    slopes = []
    for i, (ax0, ay0, ax1, ay1) in enumerate(boxes):
        best = None
        for j, (bx0, by0, bx1, by1) in enumerate(boxes):
            if i == j or bx0 < ax1 - 0.2 * (ax1 - ax0):
                continue
            if min(ay1, by1) - max(ay0, by0) < 0.5 * min(ay1 - ay0, by1 - by0):
                continue
            gap = bx0 - ax1
            if -0.2 * (ax1 - ax0) <= gap <= max(ay1 - ay0, by1 - by0) * 1.5 and (best is None or gap < best[0]):
                best = (gap, (bx0 + bx1) / 2 - (ax0 + ax1) / 2, (by0 + by1) / 2 - (ay0 + ay1) / 2)
        if best is not None and best[1] > 20:
            slopes.append(best[2] / best[1])
    median = float(np.median(slopes)) if len(slopes) >= 3 else 0.0
    return float(np.arctan(median)) if abs(median) <= 0.15 else 0.0


def detected_cells(detections: list[dict]) -> list[dict] | None:
    """A grid from the cell detector's boxes: rows and columns are the clusters of the (untilted) box edges."""
    import numpy as np

    if len(detections) < 4:
        return None
    items = sorted(detections, key=lambda d: d["score"], reverse=True)
    raw = [d["box"] for d in items]
    theta = tilt(raw)
    cx = float(np.mean([(b[0] + b[2]) / 2 for b in raw]))
    cy = float(np.mean([(b[1] + b[3]) / 2 for b in raw]))
    cos, sin = np.cos(-theta), np.sin(-theta)

    def untilted(b):
        if theta == 0.0:
            return b
        points = [((x - cx) * cos - (y - cy) * sin + cx, (x - cx) * sin + (y - cy) * cos + cy)
                  for x, y in ((b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3]))]
        return [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)]

    flat = [untilted(b) for b in raw]
    tolerance_x = max(10.0, min(35.0, 0.35 * float(np.percentile([b[2] - b[0] for b in flat], 15))))
    tolerance_y = max(8.0, min(30.0, 0.35 * float(np.percentile([b[3] - b[1] for b in flat], 15))))
    columns = cluster([v for b in flat for v in (b[0], b[2])], tolerance_x)
    rows = cluster([v for b in flat for v in (b[1], b[3])], tolerance_y)
    if len(rows) < 3 or len(columns) < 3:
        return None

    def nearest(axis, value):
        return min(range(len(axis)), key=lambda i: abs(value - axis[i]))

    taken, cells = set(), []
    for box, edges in zip(raw, flat):
        top, bottom, left, right = nearest(rows, edges[1]), nearest(rows, edges[3]), nearest(columns, edges[0]), nearest(columns, edges[2])
        if bottom <= top or right <= left:
            continue
        slots = {(r, c) for r in range(top, bottom) for c in range(left, right)}
        if slots & taken:
            continue
        taken |= slots
        cells.append({"row": top, "column": left, "rowspan": bottom - top, "colspan": right - left,
                      "box": [round(v, 1) for v in box], "text": ""})
    if len(cells) < 4 or len(taken) < 0.30 * (len(rows) - 1) * (len(columns) - 1):
        return None
    return sorted(cells, key=lambda c: (c["row"], c["column"]))


def inside(box: list[float], boxes: list[list[float]]) -> float:
    """The fraction of ``box``'s area that lies inside the (not overlapping) ``boxes``."""
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    total = 0.0
    for other in boxes:
        width, height = min(box[2], other[2]) - max(box[0], other[0]), min(box[3], other[3]) - max(box[1], other[1])
        if width > 0 and height > 0:
            total += width * height
    return total / area


def fill(cells: list[dict], lines: list[dict]) -> tuple[list[dict], int, float]:
    """The cells with the saved Indra lines in them, the characters of lines inside the cells' box that no cell took,
    and the median line height."""
    from statistics import median

    out = [dict(cell, text="") for cell in cells]
    boxes = [cell["box"] for cell in out]
    hull = [[min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]]
    usable = []
    for line in lines:
        text, box = (line.get("text") or "").strip(), line.get("box")
        if text and box and len(box) == 4 and box[2] > box[0] and box[3] > box[1] and inside(box, hull) >= 0.5:
            usable.append((*box, text))
    height = median(bottom - top for _, top, _, bottom, _ in usable) if usable else 24.0
    pieces, lost = defaultdict(list), 0
    for left, top, right, bottom, text in usable:
        if inside([left, top, right, bottom], boxes) < 0.5:
            lost += len("".join(text.split()))
            continue
        width, tall = right - left, bottom - top
        overlaps = []
        for index, (x0, y0, x1, y1) in enumerate(boxes):
            across, down = min(right, x1) - max(left, x0), min(bottom, y1) - max(top, y0)
            if across > 0 and down > 0:
                overlaps.append((index, across * down / (width * tall), across / width, down / tall))
        overlaps.sort(key=lambda item: item[1], reverse=True)
        row_cells = [i for i, _, across, down in overlaps if down >= 0.35 and across * width >= max(20.0, 0.7 * tall)]
        words = list(re.finditer(r"\S+", text))
        if len(row_cells) >= 2 and len(words) >= 2:   # one printed line across cells: each word goes to the cell it sits in
            for word in words:
                x = left + (word.start() + word.end()) / (2.0 * max(1, len(text))) * width
                nearest = min(row_cells, key=lambda i: max(0.0, boxes[i][0] - x, x - boxes[i][2]))
                pieces[nearest].append(((top + bottom) / 2, x, word.group()))
        else:
            pieces[overlaps[0][0]].append(((top + bottom) / 2, left, text))
    for index, fragments in pieces.items():
        fragments.sort(key=lambda f: (f[0], f[1]))
        rows: list[list[tuple[float, float, str]]] = []
        for fragment in fragments:
            if not rows or abs(fragment[0] - rows[-1][0][0]) > 0.55 * height:
                rows.append([fragment])
            else:
                rows[-1].append(fragment)
        out[index]["text"] = " ".join(" ".join(t for _, _, t in sorted(row, key=lambda f: f[1])) for row in rows)
    return out, lost, height


def slots(cells: list[dict]) -> int:
    return len({(r, c) for cell in cells for r in range(cell["row"], cell["row"] + cell["rowspan"])
                for c in range(cell["column"], cell["column"] + cell["colspan"])})


def signature(cells: list[dict] | None) -> tuple | None:
    """The size of the grid and every cell with text, so that one empty cell over two rows and two empty cells are
    the same table."""
    if not cells:
        return None
    rows = max(c["row"] + c["rowspan"] for c in cells)
    columns = max(c["column"] + c["colspan"] for c in cells)
    texts = tuple((c["row"], c["column"], c["rowspan"], c["colspan"], " ".join(c["text"].split()))
                  for c in sorted(cells, key=lambda c: (c["row"], c["column"])) if c["text"])
    return rows, columns, texts, slots(cells)


def has_unruled_subrows(cells: list[dict], lines: list[dict]) -> bool:
    """Whether two or more cells of a row each hold three or more printed lines with digits: a box that is ruled
    only round the outside, with unruled rows inside it."""
    by_row: dict[int, list[dict]] = defaultdict(list)
    for cell in cells:
        by_row[cell["row"]].append(cell)
    for row in by_row.values():
        if len(row) < 2:
            continue
        stacked = 0
        for cell in row:
            x0, y0, x1, y1 = cell["box"]
            held = [line for line in lines if line.get("box") and (line.get("text") or "").strip()
                    and x0 - 4 <= (line["box"][0] + line["box"][2]) / 2 <= x1 + 4
                    and y0 - 4 <= (line["box"][1] + line["box"][3]) / 2 <= y1 + 4]
            if not held:
                continue
            centres = sorted((line["box"][1] + line["box"][3]) / 2 for line in held)
            tall = sorted(line["box"][3] - line["box"][1] for line in held)[len(held) // 2] or 20.0
            groups = 0
            for k, y in enumerate(centres):
                groups += k == 0 or y - centres[k - 1] > 0.65 * tall
            if groups >= 3 and sum(any(ch.isdigit() for ch in line["text"]) for line in held) >= 3:
                stacked += 1
        if stacked >= 2:
            return True
    return False


class TableReader:
    """PP-DocLayoutV4, the wired cell detector and SLANet_plus on ONNX Runtime, one thread each."""

    def __init__(self, folder: Path, second=None, threads: int = 1):
        import numpy
        import onnxruntime

        self.np, self.second = numpy, second
        self.paths = verify_models(folder)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads, options.log_severity_level = threads, 1, 3
        self.sessions = {name: onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                         for name, path in self.paths.items()}

    def tables(self, bgr) -> list[list[float]]:
        """The boxes of the tables PP-DocLayoutV4 finds, largest first."""
        import cv2

        np = self.np
        high, wide = bgr.shape[:2]
        blob = (cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (LAYOUT_SIZE, LAYOUT_SIZE), interpolation=cv2.INTER_CUBIC)
                .astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        found = self.sessions["layout"].run(None, {
            "im_shape": np.array([[LAYOUT_SIZE, LAYOUT_SIZE]], np.float32), "image": blob,
            "scale_factor": np.array([[LAYOUT_SIZE / high, LAYOUT_SIZE / wide]], np.float32)})
        kept: list[tuple[int, list[float]]] = []   # layout-aware suppression: 0.6 inside a class, 0.95 across classes
        for row in sorted(found[0][:int(found[1][0])], key=lambda r: -r[1]):
            if row[1] < LAYOUT_SCORE:
                continue
            xs, ys = row[2:10:2], row[3:10:2]
            box = [max(0.0, float(xs.min())), max(0.0, float(ys.min())), min(float(wide), float(xs.max())), min(float(high), float(ys.max()))]
            if not any(box_iou(box, other) >= (0.6 if int(row[0]) == cls else 0.95) for cls, other in kept):
                kept.append((int(row[0]), box))
        tables = [box for cls, box in kept if cls == TABLE_CLASS]
        return sorted(tables, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))

    def cell_boxes(self, bgr) -> list[dict]:
        import cv2

        np = self.np
        high, wide = bgr.shape[:2]
        blob = (cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (CELLS_SIZE, CELLS_SIZE), interpolation=cv2.INTER_CUBIC)
                .astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        boxes = self.sessions["cells"].run(None, {
            "im_shape": np.array([[CELLS_SIZE, CELLS_SIZE]], np.float32), "image": blob,
            "scale_factor": np.array([[CELLS_SIZE / high, CELLS_SIZE / wide]], np.float32)})[0]
        kept = []
        for row in boxes:
            x0, y0, x1, y1 = max(0.0, float(row[2])), max(0.0, float(row[3])), min(float(wide), float(row[4])), min(float(high), float(row[5]))
            if row[1] >= CELL_SCORE and x1 - x0 >= 4 and y1 - y0 >= 4:
                kept.append({"score": float(row[1]), "box": [x0, y0, x1, y1]})
        return non_maximum(kept, 0.5)

    def structure(self, bgr) -> tuple[list[str], list[list[float]]]:
        import cv2

        np = self.np
        high, wide = bgr.shape[:2]
        ratio = STRUCTURE_SIZE / float(max(high, wide))
        fit_h, fit_w = max(1, round(high * ratio)), max(1, round(wide * ratio))
        mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
        padded = np.zeros((STRUCTURE_SIZE, STRUCTURE_SIZE, 3), np.float32)
        padded[:fit_h, :fit_w] = (cv2.resize(bgr, (fit_w, fit_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 - mean) / std
        session = self.sessions["structure"]
        places, probabilities = session.run(None, {session.get_inputs()[0].name: padded.transpose(2, 0, 1)[None]})
        tokens, boxes = [], []
        for step, index in enumerate(probabilities[0].argmax(axis=1)):
            if step > 0 and index == len(STRUCTURE_VOCAB) - 1:
                break
            if index in (0, len(STRUCTURE_VOCAB) - 1):
                continue
            tokens.append(STRUCTURE_VOCAB[index])
            if tokens[-1] in ("<td></td>", "<td"):
                point = places[0, step].copy()
                xs, ys = point[0::2] * STRUCTURE_SIZE / (fit_w / wide), point[1::2] * STRUCTURE_SIZE / (fit_h / high)
                boxes.append([max(0.0, float(xs.min())), max(0.0, float(ys.min())), min(float(wide), float(xs.max())), min(float(high), float(ys.max()))])
        return tokens, boxes

    def read(self, gray) -> tuple[list[dict], list[float]] | None:
        """The cell grids of the largest table on a 300 DPI gray page, each filled later: ``(grids, table box)`` or None.

        ``grids`` holds ``ruled``, ``cells`` and ``structure`` (the ones that found a grid), in page coordinates.
        """
        import cv2

        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        found = self.tables(bgr)
        if not found:
            return None
        table = found[0]
        grids = {}
        ruled = max(((box_iou(table, [float(v) for v in t["box"]]), t) for t in ruled_tables.find_tables(gray)[0]),
                    key=lambda m: m[0], default=(0.0, None))
        if ruled[1] is not None and ruled[0] >= MIN_RULED_OVERLAP:
            grids["ruled"] = ruled[1]["cells"]
        high, wide = gray.shape[:2]
        x0, y0, x1, y1 = (max(0, int(table[0]) - 10), max(0, int(table[1]) - 10), min(wide, int(table[2]) + 10), min(high, int(table[3]) + 10))
        crop = bgr[y0:y1, x0:x1]

        def moved(cells):
            return [dict(c, box=[c["box"][0] + x0, c["box"][1] + y0, c["box"][2] + x0, c["box"][3] + y0]) for c in cells] if cells else None

        detected = detected_cells(self.cell_boxes(crop))
        if detected:
            grids["cells"] = moved(detected)
        tokens, boxes = self.structure(crop)
        built = structure_cells(tokens, boxes)
        if built:
            grids["structure"] = moved(built)
        return grids, table


def ink_cells(cells: list[dict], gray, height: float) -> list[tuple[int, list[int]]]:
    """The cells without text that hold ink: a stroke at least a quarter of a line high or wide, away from the border.

    Returns ``(index, box of the stroke)``. A long thin stroke that touches the edge of the cell is its border.
    """
    import cv2

    left, top = max(0, int(min(c["box"][0] for c in cells)) - 5), max(0, int(min(c["box"][1] for c in cells)) - 5)
    right, bottom = min(gray.shape[1], int(max(c["box"][2] for c in cells)) + 5), min(gray.shape[0], int(max(c["box"][3] for c in cells)) + 5)
    ink = cv2.threshold(gray[top:bottom, left:right], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    found = []
    for index, cell in enumerate(cells):
        if cell["text"]:
            continue
        x0, y0 = int(cell["box"][0] - left) + 10, int(cell["box"][1] - top) + 10
        x1, y1 = int(cell["box"][2] - left) - 10, int(cell["box"][3] - top) - 10
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        region = ink[y0:y1, x0:x1]
        count, _, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
        for k in range(1, count):
            x, y, w, h, area = stats[k]
            border = (x == 0 or y == 0 or x + w == region.shape[1] or y + h == region.shape[0]) and (
                (w >= 0.6 * region.shape[1] and h <= 14) or (h >= 0.6 * region.shape[0] and w <= 14))
            if not border and max(w, h) >= 0.25 * height and area >= 30:
                found.append((index, [int(x + x0 + left), int(y + y0 + top), int(x + x0 + left + w), int(y + y0 + top + h)]))
                break
    return found


def publish(grids: dict, table: list[float], gray, lines: list[dict], second=None) -> dict | None:
    """The table candidate when the grids agree and no guard objects, else None."""
    filled = {name: fill(cells, lines) for name, cells in grids.items()}
    signs = {name: signature(cells) for name, (cells, _, _) in filled.items()}
    detector = signs.get("cells")
    partners = [name for name in ("ruled", "structure") if detector and signs.get(name) == detector]
    if not partners:
        return None
    cells, lost, height = filled["cells"]
    if lost or not any(c["text"] for c in cells) or has_unruled_subrows(cells, lines):
        return None
    for index, stroke in ink_cells(cells, gray, height):
        text, confidence = "", 0.0
        if second is not None:
            crop = gray[max(0, stroke[1] - 12):stroke[3] + 12, max(0, stroke[0] - 20):stroke[2] + 20]
            (text, confidence), = second.read([crop])
        if not " ".join(text.split()) or confidence < SECOND_CONFIDENCE:
            return None
        cells[index].update(text=" ".join(text.split()), source="second_reader")
    return {"box": [round(v, 1) for v in table], "agreement": partners,
            "rows": max(c["row"] + c["rowspan"] for c in cells), "columns": max(c["column"] + c["colspan"] for c in cells),
            "cells": [{key: cell[key] for key in ("row", "column", "rowspan", "colspan", "box", "text", "source") if key in cell}
                      for cell in cells]}


def read_page(reader: TableReader, gray, lines: list[dict]) -> dict | None:
    """What the PDF pass stores under ``page["candidates"][ENGINE]``, or None when no table is published.

    ``gray`` is the 300 DPI gray render in the frame the stored line boxes were made in; ``lines`` are the stored
    Indra lines. Pages above ``MAX_PIXELS`` are skipped.
    """
    if gray.shape[0] * gray.shape[1] > MAX_PIXELS:
        return None
    found = reader.read(gray)
    table = publish(*found, gray, lines, reader.second) if found else None
    if table is None:
        return None
    return {"dpi": DPI, "models": {name: model["sha256"] for name, model in MODELS.items()}, "tables": [table]}


def invalid_reading(value: object) -> str | None:
    """Why ``value`` cannot be stored as ``candidates[ENGINE]``, or None."""
    if not isinstance(value, dict) or set(value) != {"dpi", "models", "tables"}:
        return "is not a table-cells reading"
    if value["models"] != {name: model["sha256"] for name, model in MODELS.items()}:
        return "is by other models"
    if not isinstance(value["tables"], list) or not value["tables"]:
        return "has no table"
    for table in value["tables"]:
        cells = table.get("cells") if isinstance(table, dict) else None
        rows, columns = (table.get("rows"), table.get("columns")) if isinstance(table, dict) else (None, None)
        if not (isinstance(rows, int) and isinstance(columns, int) and rows >= 1 and columns >= 1
                and isinstance(cells, list) and cells and all(
                    isinstance(c, dict) and isinstance(c.get("text"), str)
                    and all(isinstance(c.get(k), int) and c[k] >= 0 for k in ("row", "column"))
                    and all(isinstance(c.get(k), int) and c[k] >= 1 for k in ("rowspan", "colspan"))
                    and c["row"] + c["rowspan"] <= rows and c["column"] + c["colspan"] <= columns for c in cells)):
            return "has cells that are not {row, column, rowspan, colspan, text} inside the grid"
    return None
