"""The facts a regulation's page on peraturan.bpk.go.id prints, kept as printed.

The archiver opens that page for every regulation; this module keeps what is on it: the labelled
fields (title, issuing body, the dates of enactment, promulgation and effect, the gazette, the
status ...), the relations to other regulations (amends, amended by, revokes ...) and the
constitutional court rulings. Nothing is parsed further (a date stays "27 April 2022") and no
word is interpreted: the only fixed words are the labels BPK prints.

They are in data/facts, beside data/mapping and not in it: everything that reads the mapping
takes every *.yaml under it. One file per scope of data/listing, so the shards of a run, which own
disjoint scopes, never write the same file:

    data/facts/<jenis>.jsonl
    data/facts/<jenis>/<region>.jsonl        (a regional type)

One JSON object per line, appended when a page is read; when a regulation has several lines, the
last one is the newest. A line:

    bpk_id       the number in /Details/<bpk_id>/..., the key (every PDF of a regulation shares it)
    path         the page, /Details/<bpk_id>/<slug>
    read_at      when the page was read (UTC)
    meta         every label BPK printed -> its value, as printed ("Judul", "Tanggal Penetapan",
                 "Sumber" (the gazette), "Status", "T.E.U." ...). A label that is not there was
                 not printed; "" was printed empty
    relations    {heading as printed: [{bpk_id, citation, tentang, note}]}, or null. null means
                 BPK printed "Belum Tersedia" (not available): unknown, NOT "no relations". A
                 heading that is not there is unknown too. bpk_id is null for a citation without
                 a link
    uji_materi   [{putusan, url, amar}] or null, the same way
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .bpk_session import BASE

FACTS = Path("data/facts")


class FactsError(ValueError):
    """The page does not have the layout this module reads. Nothing is saved from it, so a changed
    page can never turn into facts that look complete."""


def bpk_id_of(path: str) -> int:
    return int(path.split("/")[2])   # /Details/38578/uu-no-4-tahun-2009


def status_section(page: str) -> str:
    """The STATUS PERATURAN part of the page, up to the heading of the next part."""
    start = page.find("STATUS <span")
    if start < 0:
        raise FactsError("no STATUS section on the page")
    end = page.find("<h4", start)
    return page[start:] if end < 0 else page[start:end]


def relation(entry: dict) -> dict:
    """One related regulation of the STATUS section: what is printed, and the id of its link."""
    out = {"bpk_id": bpk_id_of(entry["url"].removeprefix(BASE)) if entry["url"] else None,
           "citation": entry["citation"]}
    for key in ("tentang", "note"):
        if entry[key] is not None:
            out[key] = entry[key]
    return out


def relations_of(page: str, detail: dict) -> dict[str, list[dict]] | None:
    """The relations as printed, or None when BPK says it has none to show (unknown)."""
    status = detail["status_peraturan"]
    if status:
        return {heading: [relation(e) for e in entries] for heading, entries in status.items()}
    section = status_section(page)
    if "<ol" in section or not re.search(r'<div class="text-danger">\s*\S.*?</div>', section, re.DOTALL):
        raise FactsError("the STATUS section neither lists regulations nor says none are available")
    return None


def record(path: str, page: str, detail: dict, read_at: str) -> dict:
    """The facts of one page. ``detail``: bpk.parse_detail(page); ``read_at``: ISO time of the read."""
    if not detail["meta"]:
        raise FactsError("no labelled fields on the page")
    return {
        "bpk_id": bpk_id_of(path),
        "path": path,
        "read_at": read_at,
        "meta": detail["meta"],
        "relations": relations_of(page, detail),
        "uji_materi": [{"putusan": u["putusan"], "url": u["url"].removeprefix(BASE), "amar": u["amar"]}
                       for u in detail["uji_materi"]] or None,
    }


def load(path: Path) -> dict[int, dict]:
    """bpk_id -> its newest line of one facts file. A line that is not JSON (a write cut short) is skipped."""
    found: dict[int, dict] = {}
    if path.exists():
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(text)
                found[rec["bpk_id"]] = rec
            except (ValueError, KeyError, TypeError):
                continue
    return found


def ends_with_newline(path: Path) -> bool:
    with path.open("rb") as f:
        if not f.seek(0, 2):
            return True
        f.seek(-1, 2)
        return f.read(1) == b"\n"


class Store:
    """The facts files under ``root``; remembers which regulations each already has."""

    def __init__(self, root: Path = FACTS):
        self.root = root
        self._known: dict[Path, set[int]] = {}

    def file(self, jenis: str, region: str | None = None) -> Path:
        return self.root / jenis / f"{region}.jsonl" if region else self.root / f"{jenis}.jsonl"

    def has(self, jenis: str, region: str | None, bpk_id: int) -> bool:
        path = self.file(jenis, region)
        if path not in self._known:
            self._known[path] = set(load(path))
        return bpk_id in self._known[path]

    def add(self, jenis: str, region: str | None, rec: dict) -> None:
        path = self.file(jenis, region)
        self.has(jenis, region, rec["bpk_id"])   # loads the file before it grows
        path.parent.mkdir(parents=True, exist_ok=True)
        cut = path.exists() and not ends_with_newline(path)
        with path.open("a", encoding="utf-8") as f:   # one write: a crash leaves at most one short line
            f.write(("\n" if cut else "") + json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._known[path].add(rec["bpk_id"])

    def save(self, jenis: str, region: str | None, path: str, page: str, detail: dict, read_at: str) -> bool:
        """Read the facts of ``page`` and append them, unless the regulation has them already."""
        if self.has(jenis, region, bpk_id_of(path)):
            return False
        self.add(jenis, region, record(path, page, detail, read_at))
        return True
