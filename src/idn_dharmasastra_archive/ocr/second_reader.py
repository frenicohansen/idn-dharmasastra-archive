"""A second reader for the lines of a scanned page that hold numbers.

Indra tiny reads a page well, but a single wrong digit ("XII/1993" read as "XI/1993") looks as
plausible as the right one, and no check on the text can see it. PP-OCRv5 mobile Latin is a
different recognizer, so a digit that two readers do not share is worth a look. It costs about 300 ms
a line, so only the lines that hold a number are sent: ``wants_second_reading``.

The reader changes nothing in a reading. It returns its own text for a line, and ``disagreements``
names the lines where the numbers differ. The model is an ONNX export of the Apache 2.0
``PaddlePaddle/latin_PP-OCRv5_mobile_rec`` checkpoint, 8 MB, kept outside the repository: pass its
path and the SHA-256 is checked. Imports of ``numpy``, ``cv2`` and ``onnxruntime`` are lazy, so the
module loads where only the standard library is installed (they come with ``indra-ocr``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

ENGINE = "pp_ocrv5_latin_mobile"
MODEL_SHA256 = "7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498"
MODEL_NAME = "latin_PP-OCRv5_mobile_rec.onnx"
HEIGHT = 48
MIN_WIDTH, MAX_WIDTH = 320, 3200
CHARACTERS = Path(__file__).parent / "data" / "pp_latin_chars.json"
ROMAN_LETTERS = frozenset("IVXLCDM")
EDGE = ".,;:()[]"
JOINERS = ".,/-:"
LOOKALIKES = {"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "s": "5", "B": "8"}


def is_numeral_token(token: str) -> bool:
    """A token made only of the Roman numeral letters, upper case: "XII", "III.", "(IV)"."""
    word = token.strip(EDGE)
    return 0 < len(word) <= 6 and all(letter in ROMAN_LETTERS for letter in word)


def numerals(text: str) -> list[str]:
    """The numeral tokens of a line: letters of numerals only, at the start, at the end or beside "/" or "-".

    No word list: a word spelled with those letters at such a place is taken for a numeral, which
    costs one wasted reading.
    """
    tokens = text.split()
    found = []
    for position, token in enumerate(tokens):
        parts = token.replace("-", "/").split("/")
        for part_position, part in enumerate(parts):
            at_start = position == 0 and part_position == 0
            at_end = position == len(tokens) - 1 and part_position == len(parts) - 1
            if is_numeral_token(part) and (len(parts) > 1 or at_start or at_end):
                found.append(part.strip(EDGE))
    return found


def fold_digit_lookalikes(text: str) -> str:
    """Letters that look like digits, read inside a word that already holds a digit: "2O23" is 2023.

    Only a word (a run of letters and digits) with at least one digit and nothing else but look-alikes is
    folded, so "Pasal" and "P3A" stay as they are.
    """
    out, word = [], ""
    for char in text + " ":
        if char.isalnum():
            word += char
            continue
        if any(c.isdecimal() for c in word) and all(c.isdecimal() or c in LOOKALIKES for c in word):
            word = "".join(LOOKALIKES.get(c, c) for c in word)
        out.append(word + char)
        word = ""
    return "".join(out)[:-1]


def numbers(text: str) -> list[str]:
    """Digit runs with the separators inside them, then the numerals, in reading order.

    A "/" may have spaces around it ("4 /56/2025"); digit look-alikes inside a number are folded.
    """
    folded = re.sub(r"(?<=\d) +/ *(?=\d)|(?<=\d) */ +(?=\d)", "/", fold_digit_lookalikes(text))
    found, run = [], ""
    for position, char in enumerate(folded):
        if char.isdecimal() or (run and char in JOINERS and folded[position + 1:position + 2].isdecimal()):
            run += char
        elif run:
            found.append(run)
            run = ""
    if run:
        found.append(run)
    return found + numerals(text)


def wants_second_reading(text: str) -> bool:
    """Whether a line holds a number, a digit or a numeral, so the second reader should look at it."""
    return bool(numbers(text))


def same_numbers(first: str, second: str) -> bool:
    return sorted(numbers(first)) == sorted(numbers(second))


def disagreements(lines: list[dict], readings: dict) -> list[dict]:
    """The lines where the two readers do not give the same numbers, with both readings.

    ``readings`` is the ``lines`` of a stored second reading, keyed by line index (a string after JSON).
    """
    found = []
    for index, reading in sorted(((int(key), value) for key, value in readings.items())):
        if not same_numbers(lines[index]["text"], reading["text"]):
            found.append({"line": index, "indra": lines[index]["text"], "second": reading["text"],
                          "indra_numbers": numbers(lines[index]["text"]), "second_numbers": numbers(reading["text"])})
    return found


def verify_model(model: Path, sha256: str | None = None) -> str:
    """The SHA-256 of ``model`` when it is the pinned file. Raises ``OSError`` (missing) or ``ValueError`` (other file)."""
    digest = hashlib.sha256(Path(model).read_bytes()).hexdigest()
    if digest != (sha256 or MODEL_SHA256):
        raise ValueError(f"{model} is not the pinned model: sha256 {digest}")
    return digest


def invalid_second_reading(value: object) -> str | None:
    """Why ``value`` cannot be stored as ``page["second_reading"]``, or None."""
    if not isinstance(value, dict) or set(value) != {"engine", "model_sha256", "lines"}:
        return "is not a second reading"
    if value["engine"] != ENGINE or value["model_sha256"] != MODEL_SHA256:
        return "is by another engine or model"
    lines = value["lines"]
    if not isinstance(lines, dict) or not all(
            isinstance(key, str) and key.isdigit() and isinstance(line, dict) and isinstance(line.get("text"), str)
            and isinstance(line.get("conf"), (int, float)) for key, line in lines.items()):
        return "has lines that are not {index: {text, conf}}"
    return None


class SecondReader:
    """PP-OCRv5 mobile Latin recognition on ONNX Runtime, one text line per crop."""

    def __init__(self, model: Path, threads: int = 2, batch: int = 1, sha256: str | None = None):
        import numpy
        import onnxruntime

        digest = verify_model(model, sha256)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.np = numpy
        self.alphabet = [""] + json.loads(CHARACTERS.read_text(encoding="utf-8")) + [" "]
        self.batch = batch
        self.sha256 = digest

    def tensor(self, crop, width: int):
        """A gray crop as the model wants it: height 48, scaled to [-1, 1], zero padded to ``width``."""
        import cv2

        np = self.np
        high, wide = crop.shape[:2]
        fit = min(width, max(1, math.ceil(wide * HEIGHT / high)))
        resized = cv2.resize(crop, (fit, HEIGHT)).astype("float32") / 127.5 - 1
        out = np.zeros((3, HEIGHT, width), np.float32)
        out[:, :, :fit] = resized
        return out

    def decode(self, probabilities) -> tuple[str, float]:
        np = self.np
        best = probabilities.argmax(axis=1)
        keep = (best != 0) & np.r_[True, best[1:] != best[:-1]]
        score = float(probabilities.max(axis=1)[keep].mean()) if keep.any() else 0.0
        return "".join(self.alphabet[i] for i in best[keep]), score

    def read(self, crops: list) -> list[tuple[str, float]]:
        """Text and mean confidence for each gray crop, in order."""
        np = self.np
        results: list[tuple[str, float] | None] = [None] * len(crops)
        natural = [min(MAX_WIDTH, max(MIN_WIDTH, math.ceil(crop.shape[1] * HEIGHT / crop.shape[0]))) for crop in crops]
        order = sorted(range(len(crops)), key=lambda i: natural[i])
        for start in range(0, len(order), self.batch):
            group = order[start:start + self.batch]
            width = max(natural[i] for i in group)
            data = np.stack([self.tensor(crops[i], width) for i in group])
            out = self.session.run(None, {"x": data})[0]
            for slot, i in enumerate(group):
                results[i] = self.decode(out[slot])
        return results


def box_ink(gray, boxes) -> float:
    """The share of dark pixels inside the boxes. Text lines hold ink where the page's own frame is."""
    import numpy

    high, wide = gray.shape[:2]
    dark = (gray < min(180, numpy.percentile(gray, 10) + 60)).astype(numpy.float32)
    table = numpy.pad(dark.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ink = area = 0.0
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(wide, int(x1)), min(high, int(y1))
        if x1 > x0 and y1 > y0:
            ink += table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]
            area += (x1 - x0) * (y1 - y0)
    return ink / area if area else 0.0


def upright(gray, lines: list[dict]):
    """The page in the frame its stored line boxes were measured in.

    Indra turns a sideways page by quarter turns before it reads, and the stored boxes keep that frame.
    The frame is the quarter turn whose boxes hold the most ink, judged on a quarter-size copy.
    """
    import cv2
    import numpy

    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    boxes = [[value / 4 for value in line["box"]] for line in lines]
    scores = [box_ink(numpy.rot90(small, -turns), boxes) for turns in range(4)]
    turns = int(numpy.argmax(scores))
    return gray if turns == 0 else numpy.ascontiguousarray(numpy.rot90(gray, -turns))


def crop_line(gray, box, pad_x: int = 8, pad_y: int = 4):
    """The pixels of a stored line box, a little wider than the box, from a gray page."""
    high, wide = gray.shape[:2]
    x0, y0, x1, y1 = box
    return gray[max(0, int(y0) - pad_y):min(high, int(y1) + pad_y + 1), max(0, int(x0) - pad_x):min(wide, int(x1) + pad_x + 1)]


def read_page(reader: SecondReader, gray, lines: list[dict]) -> dict[int, dict]:
    """Second readings by line index for the lines of a 300 DPI gray page render that hold numbers."""
    wanted = [index for index, line in enumerate(lines) if wants_second_reading(line["text"])]
    if not wanted:
        return {}
    gray = upright(gray, lines)
    crops = [crop_line(gray, lines[index]["box"]) for index in wanted]
    return {index: {"text": text, "conf": round(conf, 4)} for index, (text, conf) in zip(wanted, reader.read(crops))}


def second_reading(reader: SecondReader, gray, lines: list[dict]) -> dict:
    """What the PDF pass stores on a page, under ``page["second_reading"]``, beside ``page["lines"]``.

    ``gray`` is the 300 DPI gray render the stored line boxes were made on, ``lines`` the stored
    Indra lines. The reading of each line is kept under its own key and never replaces ``text``.
    """
    return {"engine": ENGINE, "model_sha256": reader.sha256, "lines": {str(i): r for i, r in read_page(reader, gray, lines).items()}}
