"""Build the open dataset from finished records.

    build-dataset OUT RECORD_DIR...

Every ``regulations/*.json`` at any depth of the record directories is one regulation. The BPK facts are
read from ``data/facts`` of the current directory; a regulation without facts gets null fields. BPK attaches a file
to more than one law in some cases, so every file is compared with its law (``file_owner``, from ``data/mapping``):
the text of a file that belongs to another law stays out of the text of the regulation (a regulation whose every
file is another law's has no text) and is listed under
``files_of_other_laws`` with its label, its link and, if known, the law it belongs to; its pages stay in the pages
files, marked ``left_out``. A file that cannot be told stays in the text with its label. OUT gets

    index.csv                       one line per regulation: what it is, and how many pages are doubtful
    regulations/<type>.jsonl.gz     one regulation per line: text, structure, tables, automatic_tables, pages, BPK facts
    pages/<type>.jsonl.gz           one page per line: every raw reading, what was left out and why
    build.sqlite                    what is built so far

``automatic_tables`` lists apart from the text the tables that ``records-pass --table-models`` found by methods that
must agree (``read/table_cells.py``). They are an extra: the text, ``structure``, ``tables`` and ``blocks`` are the same
with or without them. A file that belongs to another law has none.

A labelled block of a law's opening ("Menimbang :", "Mengingat :", "Menetapkan :") is a ``pembuka`` node of
``structure`` whose ``label`` is the label as printed; the items of the block are its children.

One regulation is built and saved at a time, so a stopped run goes on where it was. A regulation is
built again when its record, its facts, the laws of ``data/mapping`` that its files compete with, or this code changed. One that fails, for example because a
character of its reading would be lost, stays out of the files, is printed, and makes the exit status 1.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from idn_dharmasastra_archive import ocr
from ... import facts as bpk
from ..judge import file_owner, language, mixed, office
from ..judge.native import load_packaged_native, total_bits
from ..judge.page import (article_gaps, clause_gaps, page_doubts, shown_engine, shown_reading, sound_scan, stamp_boxes,
                          stamped, touches)
from ..read.second_reader import disagreements
from ..read.table_cells import ENGINE as TABLE_CELLS
from ..record import INDRA, POPPLER, base_jenis, jenis_of
from ..structure.furniture import strip_furniture
from ..structure.geometry import Line, column, solid, squash
from ..structure.headings import LEVEL, letters, missing_chapters, recovered_headings, restore_letter_l
from ..structure.lines import KIND, MARK, UNREADABLE, LostCharacters, block_text, item, likely_picture, page_lines, scripts
from ..structure.opening import BLOCK, WORD, opening
from ..structure.paragraphs import Joiner, paragraphs
from ..structure.tree import tree
from ..structure.view import annotate
from . import certification

COLUMNS = ("id", "bpk_id", "type", "region", "number", "year", "title", "status", "date_enacted", "pages",
           "pages_no_problem_found", "pages_doubtful", "pages_unread", "pages_likely_picture",
           "files_of_other_laws", "files_cannot_tell")
MAPPING = bpk.FACTS.parent / "mapping"
SCHEMA = """CREATE TABLE IF NOT EXISTS regulation(
    bpk_id INTEGER PRIMARY KEY, key TEXT NOT NULL, error TEXT,
    type TEXT, row TEXT, regulation BLOB, pages BLOB)"""


QUALITY = {"auto_accepted": "no_problem_found", "needs_review": "doubtful", "tier3_queued": "doubtful"}
READER = {POPPLER: "text_layer"}   # the published name; the other engines keep theirs


class Doubt(TypedDict):
    """One reason and its place on the published page. Offsets and the 300 DPI box can be unknown."""

    reason: str
    start: int | None
    end: int | None
    box: tuple[float, float, float, float] | None


LineSpans = list[tuple[Line, int, int]]


class Writer:
    """Collects the text of a regulation with its nodes, tables and page spans, all by character offset."""

    def __init__(self):
        self.text, self.nodes, self.tables, self.spans = "", [], [], {}
        self.blocks = []
        self.block = None   # the open block of the opening

    def add(self, file: str, page: int, text: str) -> None:
        start = len(self.text)
        self.text += text
        first, _ = self.spans.get((file, page), (start, 0))
        self.spans[file, page] = first, len(self.text)

    def node(self, kind, label, number, level, page, file, start=None, **place) -> dict:
        """``place``: the column of a list mark (``x``, and how far off a mark of the same column may stand)."""
        self.nodes.append({"type": kind, "label": label, "number": number, "level": level,
                           "start": len(self.text) if start is None else start, "page": page, "file": file, **place})
        return self.nodes[-1]

    def item(self, mark: str, page: int, file: str, start: int, line=None) -> None:
        kind, number = item(mark)
        place = {"x": line.x0, "column": column(line)} if line else {}
        self.node(kind, solid(mark), number, 6, page, file, start, **place)

    def opening(self, held: list[tuple], rows: list[int], pages: list[int], file: str) -> None:
        """The blocks and items ``structure.opening`` found in a paragraph whose rows start at ``rows``."""
        for kind, row, offset, *rest in held:
            if kind == "close":
                self.block["until"] = rows[row] + offset
            elif kind == "block":
                self.block = self.node(BLOCK, rest[0], "", 1, pages[row], file, rows[row] + offset)
            else:
                self.item(rest[0], pages[row], file, rows[row] + offset, rest[1])

    def write(self, file: str, found: list[list], urls: dict[int, str], links: dict[str, str],
              recovered: dict[tuple[int, int], tuple[str, str, str]], pages: dict[int, list[Line]], *,
              pageless: bool = False) -> dict[int, LineSpans]:
        positioned = {page: [] for page in pages}
        lines = {page: iter(lines) for page, lines in pages.items()}

        def place(page, start, end):
            positioned[page].append((next(lines[page]), start, end))

        title_of, before = None, None
        held = opening(found)
        first_node = len(self.nodes)
        recovered_nodes = []
        for at, (kind, segments, line) in enumerate(found):
            n = segments[0][0]
            self.text += "" if not self.text else "\n" if kind == before == "centred" else "\n\n"
            before, start = kind, len(self.text)
            if at in held and kind != "pre":   # the rows of a paragraph are its printed lines, added one after another
                rows = [start + sum(len(text) for _, text in segments[:k]) for k in range(len(segments))]
                self.opening(held[at], rows, [page for page, _ in segments], file)
            if kind == "picture":
                caption = f": {segments[0][1]}" if segments[0][1] else ""
                location = "" if pageless else f" (halaman {n})"
                self.add(file, n, f"[Kemungkinan gambar{caption}{location}]({urls[n]})")
            elif kind == "unread":
                location = "Dokumen" if pageless else f"Halaman {n}"
                self.add(file, n, f"[{location} tidak terbaca]({urls[n]})")
            elif kind == "table":
                table = line.table["table"]
                grid = [[""] * table["column_count"] for _ in table["rows"]]
                for r, row in enumerate(table["rows"]):
                    for cell in row:
                        grid[r][cell["column"]] = squash(cell["text"]).replace("|", "\\|")
                rows = ["| " + " | ".join(row) + " |" for row in grid]
                rows.insert(1, "|" + " --- |" * table["column_count"])
                self.add(file, n, "\n".join(rows))
                place(n, start, len(self.text))
                for block in (line.table, *line.table.get("nested", ())):   # a nested grid lies inside this text
                    self.tables.append({
                        "id": block["id"], "file": file, "page": n, "start": start, "end": len(self.text),
                        "columns": block["table"]["column_count"], "continues": links.get(block["id"]),
                        **({"nested": True} if block.get("nested_table") else {}),
                        "rows": [[{k: cell[k] for k in ("text", "column", "colspan", "rowspan", "header")}
                                  for cell in row] for row in block["table"]["rows"]]})
            elif kind == "pre":
                cut = min(len(text) - len(text.lstrip()) for _, text in segments)
                self.add(file, n, "```\n" + "\n".join(text[cut:] for _, text in segments) + "\n```")
                rows = [start + 4 + sum(len(text[cut:]) + 1 for _, text in segments[:k]) - cut for k in range(len(segments))]
                self.opening(held.get(at, ()), rows, [page for page, _ in segments], file)
                for (page, text), offset in zip(segments, rows):
                    place(page, offset + cut, offset + len(text))
                self.tables.append({"id": f"{file}:p{n}:layout{len(self.tables)}", "file": file, "page": n,
                                    "start": start, "end": len(self.text), "columns": None, "continues": None,
                                    "rows": None})
            else:
                mark = MARK.match(segments[0][1]) if kind == "p" else None
                if isinstance(kind, tuple):
                    self.node(kind[1], segments[0][1], kind[2], LEVEL[kind[1]], n, file)
                    self.add(file, n, "#" * LEVEL[kind[1]] + " ")
                elif mark and at not in held:   # the opening placed its own
                    self.item(mark[1], n, file, start, line)
                for row, (page, text) in enumerate(segments):
                    if match := recovered.get((at, row)):
                        name, number, label = match
                        recovered_nodes.append((name, label, number, LEVEL[name], page, file, len(self.text)))
                    offset = len(self.text)
                    self.add(file, page, text)
                    place(page, offset, len(self.text))
                if title_of and kind in ("centred", "p") and not mark:   # a title can run over centred lines
                    title_of["title"] = squash(title_of.get("title", "") + " " + self.text[start:])
                    if kind == "centred":
                        continue
            title_of = self.nodes[-1] if isinstance(kind, tuple) and kind[1] in ("bab", "bagian", "paragraf") else None
            if kind not in ("picture", "unread"):
                self.blocks.append({"file": file, "page": n, "start": start, "end": len(self.text)})
        if recovered_nodes:
            for node in recovered_nodes:
                self.node(*node)
            self.nodes[first_node:] = sorted(self.nodes[first_node:], key=lambda node: node["start"])
        return positioned


def on_a_line(box: tuple, lines: list[Line]) -> bool:
    return any(touches(box, (line.x0, line.y0, line.x1, line.y1), padding=line.height / 2) for line in lines)


def located_doubts(page: dict, reasons: list[str], spans: LineSpans, differing: list[dict], text: str,
                   omitted_ink: set[tuple], faded: list[dict]) -> list[Doubt]:
    """Locate a doubt only when its evidence identifies particular characters in the published reading."""
    marks: list[Doubt] = []
    for reason in dict.fromkeys(reasons):
        unknown = Doubt(reason=reason, start=None, end=None, box=None)
        if reason == "ink_outside_the_text":
            boxes = stamp_boxes(page)
            if boxes is None:
                marks.append(unknown)
                continue
            for box in boxes:
                if box in omitted_ink:
                    continue
                placed = [Doubt(reason=reason, start=start, end=end, box=box)
                          for line, start, end in spans if start < end and not line.table
                          and touches(box, (line.x0, line.y0, line.x1, line.y1), padding=line.height / 2)]
                marks.extend(placed or [{**unknown, "box": box}])
        elif reason == "two_readers_disagree_on_a_number":
            raw = page["candidates"][INDRA]["lines"]
            shown = page["candidates"][shown_engine(page)]["lines"]
            for entry in differing:
                index = entry["line"]
                box = tuple(raw[index]["box"])
                words = solid(shown[index]["text"])
                placed = [Doubt(reason=reason, start=start, end=end, box=box) for line, start, end in spans
                          if not line.table and start < end and words in solid(line.text)
                          and line.x0 <= box[0] and line.y0 <= box[1]
                          and box[2] <= line.x1 and box[3] <= line.y1]
                marks.extend(placed if len(placed) == 1 else [{**unknown, "box": box}])
        elif reason == "faded_reader_disputes_digits":
            for entry in faded:   # the published line is the faded reading where it was taken, else the first one
                box = tuple(entry["box"])
                words = solid(entry["faded"] if entry["taken"] else entry["stock"])
                placed = [Doubt(reason=reason, start=start, end=end, box=box) for line, start, end in spans
                          if not line.table and start < end and words in solid(line.text)
                          and line.x0 <= box[0] and line.y0 <= box[1]
                          and box[2] <= line.x1 and box[3] <= line.y1]
                marks.extend(placed if len(placed) == 1 else [{**unknown, "box": box}])
        elif reason == "unreadable_number":
            printed = {tuple(line["box"]) for line in page["lines"]} if page["selected_engine"] == INDRA else set()
            placed = []
            for line, start, end in spans:
                box = (line.x0, line.y0, line.x1, line.y1)
                placed.extend(Doubt(reason=reason, start=match.start(), end=match.end(),
                                    box=box if box in printed else None)
                              for match in UNREADABLE.finditer(text, start, end))
            marks.extend(placed or [unknown])
        else:
            marks.append(unknown)
    return marks


def copy_furniture(file: dict, pages: dict[int, list[Line]], removed: dict,
                   family: certification.Family) -> dict[int, set[tuple]]:
    """Omit copy certifications and return, by page, the ink boxes that touch their lines and no published line."""
    certification.omit(file, pages, removed, family)
    omitted = {}
    for page in file["pages"]:
        copied = [line for line, why in removed[page["page"]] if why == "copy_certification"]
        if copied and page["status"] == "auto_accepted" and stamped(page):
            omitted[page["page"]] = {
                box for box in stamp_boxes(page) or () if on_a_line(box, copied) and not on_a_line(box, pages[page["page"]])}
    return omitted


def hyphen_bits(token: str) -> float:
    """What the packaged character language model says ``token`` costs, for ``Joiner``."""
    model, _ = load_packaged_native()
    return total_bits(model, token)


def read_file(file: dict, writer: Writer, links: list[dict],
              resolved: dict[int, tuple[str | None, dict | None, list[dict]]],
              family: certification.Family) -> list[dict]:
    """Write one PDF or Office file of the regulation; returns its page evidence.

    ``family`` holds the copy certifications that the files before this one printed."""
    doubts = {page["page"]: [] for page in file["pages"]}
    pages = {page["page"]: page_lines(page, doubts[page["page"]]) for page in file["pages"]}
    source = {page["page"]: reading_characters(page, resolved[page["page"]][1]) for page in file["pages"]}
    joiner = Joiner(Counter(word for lines in pages.values() for l in lines
                            for word in WORD.findall(l.text.casefold())[:-1]), hyphen_bits)
    removed = strip_furniture(pages)
    omitted_ink = copy_furniture(file, pages, removed, family)
    urls = {page["page"]: page["source_url"] for page in file["pages"]}
    pictures = {page["page"] for page in file["pages"] if likely_picture(page)}
    captions, starts = {}, {}
    for n, lines in pages.items():
        if n in pictures:
            shown = sorted([*lines, *(l for l, why in removed[n] if why == "reader_label")], key=lambda l: l.y0)
            captions[n] = next((l.text for l in shown if not l.table and len(letters(l.text)) >= 4), None)
            starts[n] = [["picture", [(n, captions[n] or "")], None]]
        if not lines and not removed[n]:
            starts.setdefault(n, []).append(["unread", [(n, "")], None])
    kept = {n: Counter(solid("".join(l.raw for l in lines))) for n, lines in pages.items()}
    pageless = any(office.office_page(page) for page in file["pages"])
    first_node = len(writer.nodes)
    writer.node("file", file["id"], "", 0, 1, file["id"])
    found, centred_lines = paragraphs(pages, starts, joiner)
    by_page = {page["page"]: page for page in file["pages"]}
    restored = defaultdict(list)   # page -> the marks put right, as changed words
    for line, old in restore_letter_l(found, lambda l: raw_mark(by_page[l.page], l) is not None):
        number, raw = raw_mark(by_page[line.page], line)
        restored[line.page].append({"line": number, "word": 0, "box": raw["box"], "read": old, "published": "l."})
    positions = writer.write(file["id"], found, urls, {link["to"]: link["from"] for link in links},
                             recovered_headings(found, centred_lines), pages, pageless=pageless)
    nodes = writer.nodes[first_node:]
    tree(nodes, len(writer.text))   # the checks need the parents; the final tree is made over all files
    skipped = article_gaps(nodes), clause_gaps(nodes, writer.text, KIND.values())
    out = []
    for page in file["pages"]:
        n, why = page["page"], doubts[page["page"]]
        taken = Counter(solid("".join(l.raw for l, _ in removed[n])))
        if source[n] != kept[n] + taken:
            raise LostCharacters(f"{file['id']} page {n}: {source[n] - kept[n] - taken} {kept[n] + taken - source[n]}")
        used = scripts(kept[n])
        shown, candidate, faded_disputed = resolved[n]
        disputed = mixed.disputed(page)
        second = page.get("second_reading") or {}
        indra = page["candidates"].get(INDRA) or {}   # its line indexes are those of the raw reading
        differing = (disagreements(indra["lines"], second["lines"])
                     if second and page["selected_engine"] == INDRA and indra.get("lines") else [])
        why += page_doubts(page, picture=n in pictures, scripts=used,
                           skipped=[(file["id"], n) in found for found in skipped],
                           unreadable=bool(UNREADABLE.search(" ".join(l.text for l in pages[n]))), differing=differing,
                           disputed=disputed, faded_disputed=faded_disputed)
        office_fields = {"source_page": None, "office_visuals": office.visuals(page)} if pageless else {}
        quality = "no_problem_found" if office_fields or sound_scan(page) else QUALITY.get(page["status"])
        marks = located_doubts(page, why, positions[n], differing, writer.text, omitted_ink.get(n, set()), faded_disputed)
        if not source[n] or quality is None:
            quality = "unread"
        elif marks:
            quality = "doubtful"
        out.append({
            "id": f"{file['id']}:p{n}", "file": file["id"], "page": n, "url": page["source_url"],
            **office_fields,
            "reader": READER.get(shown, shown),
            "picture": "likely" if n in pictures else None, "caption": captions.get(n), "scripts": used,
            "quality": quality, "doubts": marks,
            "readings": {READER.get(name, name): reading.get("text") or reading.get("markdown") or ""
                         for name, reading in page["candidates"].items() if name != TABLE_CELLS},
            "changed_words": [*changed_words(page, candidate), *restored[n]],
            "disputed_digits": [*disputed, *faded_disputed],
            "second_reading": {"engine": second["engine"], "model_sha256": second["model_sha256"], "lines": second["lines"],
                               "disagreements": differing} if second else None,
            "removed": [{"text": l.text, "why": reason} for l, reason in removed[n]],
            "line_end_hyphens": [{k: v for k, v in entry.items() if k != "page"}
                                 for entry in joiner.log if entry["page"] == n]})
    return out


def reading_characters(page: dict, candidate: dict | None = None) -> Counter:
    """Every non-space character of the chosen reading, taken from the reader's own output."""
    if page["selected_engine"] == POPPLER:
        return Counter(solid(page["candidates"][POPPLER]["text"]))
    candidate = (page["candidates"].get(shown_engine(page)) or {}) if candidate is None else candidate
    return Counter(solid("".join(block_text(block) for block in candidate.get("blocks", page["blocks"])
                                 if not block.get("nested_table"))))


def raw_mark(page: dict, line) -> tuple[int, dict] | None:
    """The line of the raw Indra reading that starts where the printed ``line`` does with the mark "1." or "I."."""
    if page["selected_engine"] != INDRA:
        return None
    for number, raw in enumerate((page["candidates"].get(INDRA) or {}).get("lines", ())):
        x0, y0, _, y1 = raw["box"]
        if abs(x0 - line.x0) < 1 and line.y0 - 1 <= y0 and y1 <= line.y1 + 1 and raw["text"].split()[:1] in (["1."], ["I."]):
            return number, raw
    return None


def changed_words(page: dict, candidate: dict | None = None) -> list[dict]:
    """Every word of the published reading that the raw Indra reading printed otherwise, and where: the line and
    the word of that line in the raw reading's own numbering, and the box of the line."""
    candidate = (page["candidates"].get(shown_engine(page)) or {}) if candidate is None else candidate
    edits = candidate.get("edits", ())
    return [{"line": edit["line"], "word": edit["token"], "box": edit["box"], "read": edit["old"],
             "published": edit["new"]} for edit in edits]


PUBLISHED_FACTS = {"title": "Judul", "issuer": "T.E.U.", "date_enacted": "Tanggal Penetapan",
                   "date_promulgated": "Tanggal Pengundangan", "date_effective": "Tanggal Berlaku",
                   "gazette": "Sumber", "status": "Status"}


def bpk_facts(facts: dict | None) -> dict:
    """What BPK's page says, as printed there. Unknown is null, never "none"."""
    meta = (facts or {}).get("meta", {})
    return {**{key: meta.get(label) or None for key, label in PUBLISHED_FACTS.items()},
            "relations": (facts or {}).get("relations"), "court_rulings": (facts or {}).get("uji_materi"),
            "read_at": (facts or {}).get("read_at")}


def scope(record: dict) -> tuple[str, str | None]:
    """The type of a regulation and its region: ("perda", "kab-kudus"), or ("uu", None)."""
    jenis = jenis_of(record["files"][0]["id"])
    kind = base_jenis(jenis)
    return kind, jenis[len(kind) + 1:] or None


def automatic_tables(files: list[dict]) -> list[dict]:
    """The tables of the automatic reader (``candidates[TABLE_CELLS]``), one entry each, with the link to the PDF page.

    ``rows`` has the shape of ``tables[].rows``; row ``i`` holds the cells that start in row ``i`` of the grid (a cell
    that spans rows is listed once, in its first row, so a row can be empty). The method does not tell headers, so
    ``header`` is false in every cell."""
    found = []
    for file in files:
        for page in file["pages"]:
            for number, table in enumerate((page["candidates"].get(TABLE_CELLS) or {}).get("tables", ())):
                rows = [[] for _ in range(table["rows"])]
                for cell in table["cells"]:
                    rows[cell["row"]].append({"text": squash(cell["text"]), "column": cell["column"],
                                              "colspan": cell["colspan"], "rowspan": cell["rowspan"], "header": False})
                found.append({"id": f"{file['id']}:p{page['page']}:auto{number}", "file": file["id"], "page": page["page"],
                              "columns": table["columns"], "rows": rows, "method": TABLE_CELLS,
                              "url": page["source_url"]})
    return found


def build(record: dict, facts: dict | None) -> tuple[dict, list[dict]]:
    """The published regulation and the evidence of its pages."""
    files = [file for file in record["files"] if file["pages"]]
    if not files:
        raise ValueError("no page was read")
    first = files[0]["id"]
    kind, region = scope(record)
    number, year = re.match(r"_([^_]+)_(\d{4})", first.removeprefix(jenis_of(first))).groups()
    writer, evidence, family = Writer(), [], certification.Family()
    for file in files:
        resolved = {page["page"]: shown_reading(page) for page in file["pages"]}
        links = annotate(file, reading=lambda page, r=resolved: r[page["page"]][:2])
        evidence += read_file(file, writer, links, resolved, family)
    pages = []
    identifier = language.packaged()
    for row in evidence:
        start, end = writer.spans.get((row["file"], row["page"]), (None, None))
        body = writer.text[start:end] if start is not None else ""
        row["language"] = identifier.page(language.page_body(body, row))
        pages.append({"file": row["file"], "page": row["page"], "start": start, "end": end,
                      **{key: row[key] for key in ("source_page", "office_visuals") if key in row},
                      **{key: row[key] for key in ("reader", "picture", "caption", "scripts", "quality", "doubts", "url",
                                                    "language")}})
        row["regulation"] = first
    language.label_blocks(writer.text, pages, writer.blocks)
    count = Counter(row["quality"] for row in evidence)
    structure = tree(writer.nodes, len(writer.text))
    return {
        "id": first, "bpk_id": record["bpk_id"], "type": kind, "region": region, "number": number,
        "year": int(year), "bpk": bpk_facts(facts),
        "quality": {"checked_by_person": False, "pages": len(evidence),
                    **{f"pages_{name}": count[name] for name in ("no_problem_found", "doubtful", "unread")},
                    "pages_likely_picture": sum(row["picture"] is not None for row in evidence)},
        "files": [{"id": file["id"], "name": file["bpk_filename"], "archive_url": file["archive_url"],
                   "bpk_url": file["bpk_detail_url"], "sha256": file["sha256"], "pages": len(file["pages"])}
                  for file in files],
        "text": writer.text, "structure": structure, "missing_chapters": missing_chapters(structure),
        "tables": writer.tables, "automatic_tables": automatic_tables(files),
        "blocks": writer.blocks, "pages": pages}, evidence


def find_records(folders: list[Path]) -> dict[int, Path]:
    """bpk_id -> its record. Two records of one regulation are an error: which one is right is not ours to guess."""
    found: dict[int, Path] = {}
    for folder in folders:
        for path in sorted(folder.rglob("regulations/*.json")):
            if (other := found.setdefault(int(path.stem), path)) != path:
                raise SystemExit(f"two records of one regulation: {other} and {path}")
    return dict(sorted(found.items()))


@lru_cache(maxsize=4)
def facts_of(kind: str, region: str | None) -> dict[int, dict]:
    return bpk.load(bpk.Store().file(kind, region))


def code_version() -> str:
    """Changes with every module that shapes the published text."""
    folder = Path(ocr.__file__).parent
    version = hashlib.sha256()
    files = [*sorted(folder.rglob("*.py")), *(language.MODEL / name for name in language.MODEL_FILES),
             certification.MODEL]
    for path in files:
        version.update(path.relative_to(folder).as_posix().encode() + b"\0")
        version.update(hashlib.sha256(path.read_bytes()).digest())
    return version.hexdigest()


def packed(rows: list[dict]) -> bytes:
    text = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    return gzip.compress(text.encode(), mtime=0)


def split_files(record: dict, verdicts: list[dict | None]) -> tuple[list[dict], list[dict], list[dict | None]]:
    """The files that stay in the text, the files with pages that belong to another law, and the verdicts of the
    files that stay (aligned to the files with pages)."""
    stay, left, said = [], [], []
    for file, verdict in zip(record["files"], verdicts):
        if verdict and verdict["outcome"] == file_owner.OTHER:
            left.append((file, verdict))
        else:
            stay.append(file)
            if file["pages"]:
                said.append(verdict)
    return stay, left, said


def without_text(regulation: dict) -> dict:
    """The regulation as built from files that are not its own: no file, no text, no page."""
    quality = {name: 0 if name.startswith("pages") else value for name, value in regulation["quality"].items()}
    return {**regulation, "files": [], "text": "", "structure": [], "missing_chapters": [],
            "tables": [], "automatic_tables": [], "blocks": [], "pages": [], "quality": quality}


def build_one(path: Path, code: str, known: str | None, owners: file_owner.Known | None = None) -> tuple | None:
    """The new row of one regulation, or None when the saved one still holds."""
    content = path.read_bytes()
    record = json.loads(content)
    bpk_id = int(path.stem)
    facts = facts_of(*scope(record)).get(bpk_id)
    verdicts = file_owner.judge(record, facts, owners)
    key = hashlib.sha256(b"\0".join((code.encode(), content, json.dumps(facts).encode(),
                                      json.dumps(verdicts).encode()))).hexdigest()
    if key == known:
        return None
    stay, left, said = split_files(record, verdicts)
    try:
        other = left_pages = None
        if left:
            other, left_pages = build({**record, "files": [file for file, _ in left]}, facts)
        if any(file["pages"] for file in stay) or not left:
            regulation, evidence = build({**record, "files": stay}, facts)
        else:   # every file is another law's: the regulation is its listing, without text
            regulation, evidence = without_text(other), []
        if left:
            regulation["files_of_other_laws"] = [{**entry, "owner": verdict} for entry, (_, verdict) in zip(other["files"], left)]
            for row in left_pages:
                # The offsets of the excluded file do not refer to the regulation we publish.
                for doubt in row["doubts"]:
                    doubt.update(start=None, end=None)
                evidence.append({**row, "regulation": regulation["id"], "left_out": file_owner.OTHER})
    except ValueError as error:
        return bpk_id, key, str(error), None, None, None, None
    for entry, verdict in zip(regulation["files"], said):
        if verdict:
            entry["owner"] = verdict
    regulation["quality"].update(
        files_of_other_laws=len(left), files_cannot_tell=sum(bool(v) and v["outcome"] == file_owner.UNCLEAR for v in said))
    row = {**regulation, **regulation["bpk"], **regulation["quality"], "pages": regulation["quality"]["pages"]}
    return (bpk_id, key, None, regulation["type"], json.dumps([row[name] for name in COLUMNS]),
            packed([regulation]), packed(evidence))


def replace(path: Path, chunks) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("wb") as out:
        for chunk in chunks:
            out.write(chunk)
    os.replace(part, path)


def publish(db: sqlite3.Connection, out: Path) -> None:
    """Write the files from what is saved. Gzip members in a row are one valid gzip file."""
    kinds = [kind for kind, in db.execute("SELECT DISTINCT type FROM regulation WHERE error IS NULL ORDER BY type")]
    for column in ("regulation", "pages"):
        folder = out / {"regulation": "regulations", "pages": "pages"}[column]
        for kind in kinds:
            replace(folder / f"{kind}.jsonl.gz", (blob for blob, in db.execute(
                f"SELECT {column} FROM regulation WHERE type = ? AND error IS NULL ORDER BY bpk_id", (kind,))))
        for old in folder.glob("*.jsonl.gz"):
            if old.name.removesuffix(".jsonl.gz") not in kinds:
                old.unlink()
    with (out / "index.csv.part").open("w", encoding="utf-8", newline="") as file:
        lines = csv.writer(file)
        lines.writerow(COLUMNS)
        for row, in db.execute("SELECT row FROM regulation WHERE error IS NULL ORDER BY type, bpk_id"):
            lines.writerow(json.loads(row))
    os.replace(out / "index.csv.part", out / "index.csv")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("record_dir", type=Path, nargs="+")
    args = parser.parse_args(argv)
    records = find_records(args.record_dir)
    if not records:
        raise SystemExit("no regulations/*.json under the record directories")
    args.out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.out / "build.sqlite")
    db.execute(SCHEMA)
    saved = dict(db.execute("SELECT bpk_id, key FROM regulation"))
    with db:
        db.executemany("DELETE FROM regulation WHERE bpk_id = ?", [(old,) for old in saved.keys() - records.keys()])
    owners = file_owner.Known.load(MAPPING) if MAPPING.is_dir() else None
    code, built = code_version(), 0
    for bpk_id, path in records.items():
        if row := build_one(path, code, saved.get(bpk_id), owners):
            with db:
                db.execute("INSERT OR REPLACE INTO regulation VALUES (?, ?, ?, ?, ?, ?, ?)", row)
            built += 1
            if built % 100 == 0:
                print(f"{built} regulations built", flush=True)
    publish(db, args.out)
    failed = db.execute("SELECT bpk_id, error FROM regulation WHERE error IS NOT NULL ORDER BY bpk_id").fetchall()
    print(f"{len(records)} regulations: {built} built now, {len(records) - built} unchanged, {len(failed)} left out")
    for bpk_id, error in failed:
        print(f"  {bpk_id}: {error[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
