"""What the readers of ``records-pass`` share: the engines one process loads, the helpers that work on a page's
render and boxes, and the shape of the outcome that a reader hands back, with its check and its JSON."""

from __future__ import annotations

import os
from pathlib import Path

from ..record import INDRA_VERSION
from ..read import colour_ink, mixed_reader, orientation, page_facts, script_reader, second_reader, table_cells
from ..read.indra import invalid_page
from ..read.indra_worker import GuidedLM
from ..read.poppler import capture

KEY = page_facts.KEY
PNG = b"\x89PNG\r\n\x1a\n"
PNG_COMPRESSION = 6   # lossless either way; costs no more than level 1 here and stays within 5% of poppler's own file size
JOBS = ("facts", "indra", "tables", "gpu", "second", "mixed", "script", "guided", "cells")


_engines: dict = {}


def engines() -> dict:
    if "read" not in _engines:
        import cv2
        import indra_ocr

        if indra_ocr.__version__ != INDRA_VERSION:
            raise ValueError(f"records-pass requires indra-ocr {INDRA_VERSION}")
        cv2.setNumThreads(1)
        _engines["read"] = indra_ocr.load(variant="tiny", threads=2, math=False, furniture=True)
        _engines["ruled"] = indra_ocr.load(variant="tiny", threads=1, math=False, furniture=True).ocr
    return _engines


def second_engine(model: str) -> second_reader.SecondReader:
    if "second" not in _engines:
        _engines["second"] = second_reader.SecondReader(Path(model), threads=2)
    return _engines["second"]


def mixed_engine():
    """Indra tiny with the mixed recognizer in its place, loaded once per process."""
    if "mixed" not in _engines:
        import indra_ocr

        folder = mixed_reader.model_folder(indra_ocr.model_dir(variant="tiny"))
        _engines["mixed"] = indra_ocr.load(path=folder, variant="tiny", threads=2, math=False, furniture=True)
    return _engines["mixed"]


def script_engine(models_dir: str) -> script_reader.ScriptReaderSuite:
    if "script" not in _engines:
        _engines["script"] = script_reader.ScriptReaderSuite(Path(models_dir), threads=2)
    return _engines["script"]


def table_engine(models_dir: str, second_model: str) -> table_cells.TableReader:
    """The table models and the second reader, loaded once per process."""
    if "tables" not in _engines:
        _engines["tables"] = table_cells.TableReader(Path(models_dir), second_engine(second_model))
    return _engines["tables"]


def lm_engine(task: dict) -> GuidedLM | None:
    """The language model of the guided reading, loaded once per process, or None when the run has none."""
    if not task["lm_model"]:
        return None
    if "lm" not in _engines:
        _engines["lm"] = GuidedLM(Path(task["lm_model"]), engines()["read"].ocr.vocab, expected_sha256=task["lm_sha256"])
    return _engines["lm"]


def cpu() -> float:
    """CPU seconds of this process and the children it waited for, so a loaded machine does not inflate a cost."""
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


def render_gray(pdf: Path, numbers: list[int], temp: Path) -> dict[int, object]:
    """The pages ``numbers`` at the facts' DPI as gray arrays, from one Poppler call."""
    import cv2

    capture(["pdftoppm", "-f", str(min(numbers)), "-l", str(max(numbers)), "-r", str(page_facts.DPI), "-gray",
             str(pdf.resolve()), str(temp / "g")], timeout=300)
    grays = {}
    for path in temp.glob("g-*.pgm"):
        number = int(path.stem.split("-")[1])
        if number in numbers:
            grays[number] = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        path.unlink()
    return grays


def save_png(ppm: Path, target: Path) -> Path:
    """``target``, a lossless PNG of a render that ``pdftoppm`` has written as a PPM: the page is rendered once for
    every use of its 300 DPI pixels."""
    import cv2

    if not cv2.imwrite(str(target), cv2.imread(str(ppm), cv2.IMREAD_COLOR), [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]):
        raise ValueError(f"cannot write {target.name}")
    return target


def line_boxes(reading: dict | None) -> list[list[int]]:
    return [line["box"] for line in (reading or {}).get("lines", ()) if len(line.get("box") or ()) == 4]


def pdf_frame_boxes(boxes: list[list[int]], turn: int, shape: tuple[int, int]) -> list[list[int]]:
    """Map upright Indra rectangles back to the original page raster."""
    h, w = shape
    if turn == 90:
        return [[y0, h - x1, y1, h - x0] for x0, y0, x1, y1 in boxes]
    if turn == 180:
        return [[w - x1, h - y1, w - x0, h - y0] for x0, y0, x1, y1 in boxes]
    if turn == 270:
        return [[w - y1, x0, w - y0, x1] for x0, y0, x1, y1 in boxes]
    return boxes


def ruled_strip(facts: dict, shape: tuple[int, int]) -> bool:
    """Several long vertical rules confined to a narrow strip suggest a landscape table on a portrait page."""
    h, w = shape
    rules = [tuple(map(int, box.split())) for box in facts["rules"]["v"]]
    long = [x for x, _, _, length in rules if length >= h / 12]  # 100 DPI length vs 300 DPI height
    return h > w and len(long) >= 2 and max(long) - min(long) <= w / 12


def reading_strength(reading: dict) -> float:
    return sum(sum(char.isalpha() for char in line["text"]) * line.get("conf", 0.0) for line in reading["lines"])


def turn_upright(png: Path, result: dict, job: dict) -> int:
    """Turn the GPU render of a page upright, in place, when its turn is clear; returns the degrees (clockwise), 0 for none.

    The orientation is what Indra reported in this visit or what the record keeps. A page that is upright, or whose
    orientation is not known, is not read or written again: its file stays as ``pdftoppm`` made it."""
    import cv2
    import numpy

    lines = result["indra"]["lines"] if "indra" in result else job["lines"]
    known = result.get("orientation") or job["orientation"]
    if not known or not known["rotation"] or not lines:
        return 0
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    degrees = orientation.gpu_turn(known, gray, lines)
    if degrees:
        image = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        if not cv2.imwrite(str(png), numpy.ascontiguousarray(numpy.rot90(image, -degrees // 90))):
            raise ValueError("cannot write the turned render")
    return degrees


def empty_outcome() -> dict:
    return {"indra": {}, "guided": {}, "ruled": {}, "png": set(), "facts": {}, "second": {}, "mixed": {}, "faded": {},
            "orientation": {}, "turn": {}, "script": {}, "script_gate": {}, "again": {}, "cells": {}, "unlike": set(), "poppler": None,
            "errors": []}


def remaining(work: dict, outcome: dict) -> dict | None:
    """``work`` less what ``outcome`` delivered, or None when nothing is left."""
    left = {}
    for file_id, item in work.items():
        got = outcome.get(file_id) or empty_outcome()
        rest = {"entry": item["entry"], "facts": [n for n in item["facts"] if n not in got["facts"]],
                "indra": [n for n in item["indra"] if n not in got["indra"]],
                "tables": [n for n in item["tables"] if n not in got["ruled"]],
                "gpu": [n for n in item["gpu"] if n not in got["png"]],
                "second": [n for n in item["second"] if n not in got["second"]],
                "mixed": [n for n in item["mixed"] if n not in got["mixed"] and n not in got.get("unlike", ())]}
        if "guided" in item:
            rest["guided"] = [n for n in item["guided"] if n not in got.get("again", {}) and n not in got.get("unlike", ())]
        if "cells" in item:
            rest["cells"] = [n for n in item["cells"] if n not in got.get("cells", {})]
        if "script" in item:
            rest["script"] = [n for n in item["script"]
                              if n not in got.get("script", {}) and n not in got.get("script_gate", {})]
        if any(rest.get(job) for job in JOBS):
            left[file_id] = rest
    return left or None


def merge_outcome(total: dict, new: dict) -> dict:
    for file_id, got in new.items():
        have = total.setdefault(file_id, empty_outcome())
        have["indra"].update(got["indra"])
        have["guided"].update(got["guided"])
        have["ruled"].update(got["ruled"])
        have["facts"].update(got["facts"])
        have["second"].update(got["second"])
        have["mixed"].update(got["mixed"])
        have["faded"].update(got.get("faded", {}))
        have["orientation"].update(got["orientation"])
        have["turn"].update(got["turn"])
        have["script"].update(got.get("script", {}))
        have["script_gate"].update(got.get("script_gate", {}))
        have["again"].update(got.get("again", {}))
        have["cells"].update(got.get("cells", {}))
        have["unlike"] |= got.get("unlike", set())
        have["png"] |= got["png"]
        have["poppler"] = got["poppler"] or have["poppler"]
        have["errors"].extend(got["errors"])
    return total


def check_outcome(work: dict, outcome: dict) -> None:
    """Reject an outcome with anything the plan did not ask for or a reading or fact that is not usable.

    A page the plan only wanted facts for may also come back with an Indra reading, because its ink map showed
    that the text layer leaves the body unread, and with a ruled candidate and a second reading for that reading."""
    for file_id, got in outcome.items():
        item = work.get(file_id)
        if item is None:
            raise ValueError(f"unplanned file {file_id}")
        asked = set(item["facts"]) | set(item["indra"])
        if (not set(got["facts"]) <= set(item["facts"]) or not set(got["indra"]) <= asked
                or not set(got["ruled"]) <= asked | set(item["tables"])):
            raise ValueError(f"{file_id}: results for pages that were not planned")
        if not set(got["guided"]) <= set(got["indra"]) or not all(isinstance(e, list) for e in got["guided"].values()):
            raise ValueError(f"{file_id}: guided edits for pages without a new Indra reading")
        if not set(got["second"]) <= set(item["second"]) | asked:
            raise ValueError(f"{file_id}: second readings for pages that were not planned")
        if not set(got["mixed"]) <= set(item["mixed"]):
            raise ValueError(f"{file_id}: mixed readings for pages that were not planned")
        faded_allowed = asked | set(item["tables"]) | set(item["second"]) | set(item["mixed"]) | set(item.get("guided", ()))
        if not set(got.get("faded", {})) <= faded_allowed:
            raise ValueError(f"{file_id}: faded readings for pages that were not planned")
        guided, again, unlike = set(item.get("guided", ())), got.get("again", {}), got.get("unlike", set())
        if not set(again) <= guided or not all(
                isinstance(edits, list) and all(isinstance(edit, dict) for edit in edits) for edits in again.values()):
            raise ValueError(f"{file_id}: guided edits for pages that were not planned, or not a list of objects")
        if not unlike <= guided | set(item["mixed"]) or unlike & (set(again) | set(got["mixed"])):
            raise ValueError(f"{file_id}: pages that are not the stored reading and were not planned, or were read all the same")
        if not set(got["orientation"]) <= set().union(*(item.get(job, ()) for job in JOBS)) | asked:
            raise ValueError(f"{file_id}: orientations for pages that were not planned")
        if not set(got.get("cells", {})) <= set(item.get("cells", ())):
            raise ValueError(f"{file_id}: table cells for pages that were not planned")
        script_allowed = set(item.get("script", ())) | asked
        if not set(got.get("script", {})) <= script_allowed or not set(got.get("script_gate", {})) <= script_allowed:
            raise ValueError(f"{file_id}: script readings for pages that were not planned")
        for number, value in got["orientation"].items():
            if problem := orientation.invalid(value):
                raise ValueError(f"{file_id} page {number}: orientation {problem}")
        if not set(got["turn"]) <= got["png"] or not set(got["turn"].values()) <= {90, 180, 270}:
            raise ValueError(f"{file_id}: turns of pages that were not rendered, or not quarter turns")
        if not got["png"] <= set(item["gpu"]):
            raise ValueError(f"{file_id}: renders of pages that were not planned")
        for number, reading in got["indra"].items():
            if not isinstance(reading, dict) or (problem := invalid_page(reading)):
                raise ValueError(f"{file_id} page {number}: Indra reading {problem or 'is not an object'}")
        for number, reading in got["ruled"].items():
            if reading is not None and not (isinstance(reading, dict) and isinstance(reading.get("tables"), list)):
                raise ValueError(f"{file_id} page {number}: invalid ruled-table reading")
        for number, reading in got.get("cells", {}).items():
            if reading is not None and (problem := table_cells.invalid_reading(reading)):
                raise ValueError(f"{file_id} page {number}: table cells {problem}")
        for number, facts in got["facts"].items():
            if problem := page_facts.invalid_facts(facts):
                raise ValueError(f"{file_id} page {number}: facts {problem}")
        for number, reading in got["second"].items():
            if problem := second_reader.invalid_second_reading(reading):
                raise ValueError(f"{file_id} page {number}: second reading {problem}")
        for number, found in got["mixed"].items():
            if problem := invalid_mixed(found):
                raise ValueError(f"{file_id} page {number}: mixed reading {problem}")
        for number, reading in got.get("faded", {}).items():
            if problem := colour_ink.invalid_faded_reading(reading):
                raise ValueError(f"{file_id} page {number}: faded reading {problem}")
        for number, reading in got.get("script", {}).items():
            if problem := script_reader.invalid_script_reading(reading):
                raise ValueError(f"{file_id} page {number}: script reading {problem}")
        for number, gate in got.get("script_gate", {}).items():
            if problem := script_reader.invalid_script_gate(gate):
                raise ValueError(f"{file_id} page {number}: script gate {problem}")
            candidate = got.get("script", {}).get(number) or {}
            if gate.get("revision") == script_reader.GATE_REVISION and (script := gate["routed"]):
                if script != candidate.get("script"):
                    raise ValueError(f"{file_id} page {number}: gate and script reading disagree")


def invalid_mixed(found: object) -> str | None:
    """Why ``found`` is not what the mixed job hands back for a page, or None: the rotation, the guided edits of the
    stock and of the mixed reading, the mixed reading, and the second reader's text for the lines it looked at."""
    if not isinstance(found, dict) or set(found) != {"rotation", "stock_edits", "reading", "edits", "second"}:
        return "is not a mixed reading"
    if found["rotation"] not in (0, 90, 180, 270):
        return "has a rotation that is not a quarter turn"
    if not all(isinstance(found[key], list) and all(isinstance(edit, dict) for edit in found[key])
               for key in ("stock_edits", "edits")):
        return "has edits that are not a list of objects"
    if not isinstance(found["reading"], dict) or (problem := invalid_page(found["reading"])):
        return f"has a reading that {problem or 'is not an object'}"
    if not (isinstance(found["second"], dict) and all(
            isinstance(key, str) and key.isdigit() and isinstance(text, str) for key, text in found["second"].items())):
        return "has second readings that are not {line: text}"
    return None


def outcome_to_json(outcome: dict) -> dict:
    return {file_id: {"indra": {str(n): v for n, v in got["indra"].items()},
                      "guided": {str(n): v for n, v in got["guided"].items()},
                      "ruled": {str(n): v for n, v in got["ruled"].items()},
                      "facts": {str(n): v for n, v in got["facts"].items()},
                      "second": {str(n): v for n, v in got["second"].items()},
                      "mixed": {str(n): v for n, v in got["mixed"].items()},
                      "faded": {str(n): v for n, v in got.get("faded", {}).items()},
                      "orientation": {str(n): v for n, v in got["orientation"].items()},
                      "turn": {str(n): v for n, v in got["turn"].items()},
                      "script": {str(n): v for n, v in got.get("script", {}).items()},
                      "script_gate": {str(n): v for n, v in got.get("script_gate", {}).items()},
                      "again": {str(n): v for n, v in got.get("again", {}).items()},
                      "cells": {str(n): v for n, v in got.get("cells", {}).items()}, "unlike": sorted(got.get("unlike", ())),
                      "poppler": got["poppler"],
                      "png": sorted(got["png"]), "errors": got["errors"]} for file_id, got in outcome.items()}


def outcome_from_json(data: object) -> dict:
    try:
        result = {file_id: {"indra": {int(n): v for n, v in got["indra"].items()},
                            "guided": {int(n): v for n, v in got.get("guided", {}).items()},
                            "ruled": {int(n): v for n, v in got["ruled"].items()},
                            "facts": {int(n): v for n, v in got["facts"].items()},
                            "second": {int(n): v for n, v in got.get("second", {}).items()},
                            "mixed": {int(n): v for n, v in got.get("mixed", {}).items()},
                            "faded": {int(n): v for n, v in got.get("faded", {}).items()},
                            "orientation": {int(n): v for n, v in got.get("orientation", {}).items()},
                            "turn": {int(n): v for n, v in got.get("turn", {}).items()},
                            "script": {int(n): v for n, v in got.get("script", {}).items()},
                            "script_gate": {int(n): v for n, v in got.get("script_gate", {}).items()},
                            "again": {int(n): v for n, v in got.get("again", {}).items()},
                            "cells": {int(n): v for n, v in got.get("cells", {}).items()},
                            "unlike": {int(n) for n in got.get("unlike", ())},
                            "poppler": got["poppler"],
                            "png": {int(n) for n in got["png"]}, "errors": [str(e) for e in got["errors"]]}
                  for file_id, got in data.items()}
        if not all(got["poppler"] is None or isinstance(got["poppler"], str) for got in result.values()):
            raise TypeError("poppler")
        return result
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unreadable outcome: {exc!r}") from None
