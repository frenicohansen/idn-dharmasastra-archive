"""Poppler: the text layer, page sizes and rasters of a PDF, and the command wrapper the other readers use."""

from __future__ import annotations

import math
import re
import subprocess
from collections import Counter
from pathlib import Path

from ..record import DPI

POPPLER_TOOLS = ("pdfinfo", "pdfimages", "pdftotext", "pdftoppm")


def capture(command: list[str], timeout: int) -> str:
    result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        last_line = (result.stderr.strip() or result.stdout.strip()).splitlines()
        raise ValueError(last_line[-1] if last_line else f"{command[0]} exited {result.returncode}")
    return result.stdout

def pdf_page_count(path: Path) -> int:
    result = capture(["pdfinfo", str(path.resolve())], timeout=30)
    match = re.search(r"^Pages:\s+([1-9]\d*)$", result, re.MULTILINE)
    if not match:
        raise ValueError(f"pdfinfo did not report a positive page count for {path.name}")
    return int(match[1])

def raster_coverage(path: Path, page_count: int) -> dict[int, float]:
    """Largest share of each page axis pair covered by one raster; >= 0.72 means a page scan."""
    resolved = str(path.resolve())
    boxes = capture(["pdfinfo", "-f", "1", "-l", str(page_count), "-box", resolved], timeout=60)
    sizes = {int(number): (float(width), float(height)) for number, width, height in re.findall(
        r"(?m)^Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", boxes)}
    if len(sizes) != page_count:
        raise ValueError("missing per-page dimensions")
    rasters = Counter()
    for line in capture(["pdfimages", "-list", resolved], timeout=120).splitlines()[2:]:
        cols = line.split()
        if len(cols) < 14 or cols[2] != "image":
            continue
        page = int(cols[0])
        xppi, yppi = (float(value) for value in cols[-4:-2])
        if not (math.isfinite(xppi) and math.isfinite(yppi) and min(xppi, yppi) > 0):
            continue
        width, height = sizes[page]
        w, h = 72 * int(cols[3]) / xppi, 72 * int(cols[4]) / yppi
        rasters[page] = max(rasters[page], min(w / width, h / height), min(w / height, h / width))
    return {page: rasters[page] for page in sizes}


def poppler_pages(path: Path, count: int) -> list[str]:
    pages = capture(["pdftotext", "-layout", str(path.resolve()), "-"], timeout=120).split("\f")
    if pages and pages[-1] == "":
        pages.pop()
    if len(pages) != count:
        raise ValueError(f"Poppler returned {len(pages)} of {count} pages")
    return pages


def render_page(path: Path, number: int, temp: Path, png: bool) -> Path:
    """Render one page at 300 DPI. Raw PPM skips PNG compression, which costs 5 s a page."""
    stem = temp / f"p{number:05}"
    capture(["pdftoppm", "-f", str(number), "-l", str(number), "-r", str(DPI), "-singlefile",
             *(["-png"] if png else []), str(path.resolve()), str(stem)], timeout=120)
    return stem.with_suffix(".png" if png else ".ppm")
