"""The mixed recognizer for laws before 1986: Indra tiny with ``rec.onnx`` of ``data/indra-mixed`` in its place.

The file is a modified copy of the stock recognizer (see ``data/indra-mixed/NOTICE.md``) and is read by path after its
SHA-256 is checked. Indra loads a model folder, so a folder of the stock files and this recognizer is made once per
process. Which words of the reading a page takes is the judge's: ``judge/mixed.py``.
"""

from __future__ import annotations

import atexit
import hashlib
import shutil
import tempfile
from pathlib import Path

RECOGNIZER = Path(__file__).resolve().parent.parent / "data" / "indra-mixed" / "rec.onnx"
RECOGNIZER_SHA256 = "88a80b802149af0b429c5b855723e0b8e1c78b548d6ad12e7d94c141992d54d6"


def verify(path: Path = RECOGNIZER) -> str:
    """The SHA-256 of the recognizer when it is the pinned file. Raises ``OSError`` (missing) or ``ValueError``."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != RECOGNIZER_SHA256:
        raise ValueError(f"{path} is not the pinned recognizer: sha256 {digest}")
    return digest


def model_folder(stock: Path, recognizer: Path = RECOGNIZER) -> Path:
    """A folder with every file of the stock ``tiny`` model folder, except ``rec.onnx`` which is ``recognizer``.
    It is removed when the process ends."""
    verify(recognizer)
    folder = Path(tempfile.mkdtemp(prefix="indra-mixed-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    for path in stock.iterdir():
        if path.name != "rec.onnx":
            (folder / path.name).symlink_to(path.resolve())
    (folder / "rec.onnx").symlink_to(recognizer.resolve())
    return folder
