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
import unicodedata
from difflib import SequenceMatcher
from importlib.resources import files
from pathlib import Path

from . import orientation

ENGINE = "pp_ocrv5_latin_mobile"
MODEL_SHA256 = "7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498"
MODEL_NAME = "latin_PP-OCRv5_mobile_rec.onnx"
HEIGHT = 48
MIN_WIDTH, MAX_WIDTH = 320, 3200
CHARACTERS = files("idn_dharmasastra_archive.ocr").joinpath("data", "pp_latin_chars.json")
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
    return digit_runs(text) + numerals(text)


def digit_runs(text: str) -> list[str]:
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
    return found


def wants_second_reading(text: str) -> bool:
    """Whether a line holds a number, a digit or a numeral, so the second reader should look at it."""
    return bool(numbers(text))


def plain_superscripts(text: str) -> str:
    """Raised digits as plain ones ("m³" is m3), apart from a digit before them: 10² is not 102."""
    return "".join((" " if before.isdecimal() else "") + str(unicodedata.digit(char))
                   if char.isdigit() and not char.isdecimal() else char
                   for before, char in zip(" " + text, text))


def same_numbers(first: str, second: str) -> bool:
    """Whether two readings of a line hold the same numbers. A raised digit counts as a digit, and a numeral that only
    one reading sets apart ("BAB V.." and "BABV...") is no difference when the letters of the line are the same."""
    first, second = plain_superscripts(first), plain_superscripts(second)
    if sorted(digit_runs(first)) != sorted(digit_runs(second)):
        return False
    return (sorted(numerals(first)) == sorted(numerals(second))
            or "".join(first.split()).strip(EDGE) == "".join(second.split()).strip(EDGE))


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


def frames(gray, lines: list[dict]) -> list:
    """The frames the stored line boxes may have been measured in: the page as it lies, and the turned one if the
    boxes hold more ink there, or every frame the boxes fit when they run over the edge of the page as it lies.

    Indra turns a sideways page by quarter turns before it reads, and the stored boxes keep that frame. Ink alone
    does not settle it: a dense upright page can hold more ink in a turned frame.
    """
    import numpy

    turns, _ = orientation.quarter_turns(gray, lines)
    if turns == 0:
        return [gray]
    fits = orientation.fitting_turns(gray, lines)
    return [numpy.ascontiguousarray(numpy.rot90(gray, -t)) for t in ((0, turns) if 0 in fits else fits)]


PAD_X, PAD_Y = 8, 4


def has_area(box) -> bool:
    """Whether the crop of a box holds any pixel. Indra gives a stray character at the page edge a box that ends
    before it starts."""
    x0, y0, x1, y1 = map(int, box)
    return x1 + PAD_X >= x0 - PAD_X and y1 + PAD_Y >= y0 - PAD_Y


def crop_line(gray, box):
    """The pixels of a stored line box, a little wider than the box, from a gray page."""
    high, wide = gray.shape[:2]
    x0, y0, x1, y1 = box
    return gray[max(0, int(y0) - PAD_Y):min(high, int(y1) + PAD_Y + 1), max(0, int(x0) - PAD_X):min(wide, int(x1) + PAD_X + 1)]


def read_page(reader: SecondReader, gray, lines: list[dict], only: list[int] | None = None) -> dict[int, dict]:
    """Second readings by line index for the lines of a 300 DPI gray page render that hold numbers, or for the
    lines ``only`` names. A line whose box has no area cannot be read and is left out."""
    wanted = (sorted(only) if only is not None
              else [index for index, line in enumerate(lines) if wants_second_reading(line["text"])])
    wanted = [index for index in wanted if has_area(lines[index]["box"])]
    if not wanted:
        return {}
    stored = [lines[index]["text"] for index in wanted]
    best, closest = [], -1.0
    for frame in frames(gray, lines):   # the right frame is the one whose reading is closest to the stored lines
        crops = [crop_line(frame, lines[index]["box"]) for index in wanted]
        if not all(crop.size for crop in crops):   # a box lies outside the page in this frame
            continue
        found = reader.read(crops)
        close = sum(SequenceMatcher(None, text, read, autojunk=False).ratio() for text, (read, _) in zip(stored, found))
        if close > closest:
            best, closest = found, close
    if not best:
        raise ValueError("the line boxes lie outside the page")
    return {index: {"text": text, "conf": round(conf, 4)} for index, (text, conf) in zip(wanted, best)}


def second_reading(reader: SecondReader, gray, lines: list[dict]) -> dict:
    """What the PDF pass stores on a page, under ``page["second_reading"]``, beside ``page["lines"]``.

    ``gray`` is the 300 DPI gray render the stored line boxes were made on, ``lines`` the stored
    Indra lines. The reading of each line is kept under its own key and never replaces ``text``.
    """
    return {"engine": ENGINE, "model_sha256": reader.sha256, "lines": {str(i): r for i, r in read_page(reader, gray, lines).items()}}
