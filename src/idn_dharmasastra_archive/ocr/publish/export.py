"""Cut the published regulations into search and RAG chunks.

    export-laws DATASET --out OUT

DATASET is the output of ``build-dataset`` (it holds ``regulations/<type>.jsonl.gz``). Nothing here finds structure:
the chunks follow the ``structure``, ``tables`` and ``pages`` of each published regulation, so a search hit points at
the same article, annex or table the dataset shows. OUT gets ``records.jsonl.gz`` (one chunk per line) and
``export_manifest.json``.

Chunk ``text`` is a slice of the published text, never spelling-corrected. ``search_text`` is a separate lowercased copy
that also carries modern spellings for pre-1973 documents. Nothing here verifies a transcription: check
``quality_status`` (the worst page the chunk stands on, in the dataset's own words) and follow ``sources`` to the scan.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from ..structure.tables import AMOUNT

DIALECT = re.compile("oe|dj|tj|nj|sj|ch|j")
HISTORICAL = {"oe": "u", "dj": "j", "tj": "c", "nj": "ny", "sj": "sy", "ch": "kh", "j": "y"}
QUALITY_ORDER = ("no_problem_found", "doubtful", "unread")   # best to worst, as the dataset says it
CUTS = ("file", "lampiran", "penjelasan", "bab", "bagian", "paragraf", "pasal")   # where a new chunk starts
ROLES = {"penjelasan": "explanation", "lampiran": "annex"}


def identity(regulation: dict) -> dict:
    jenis, nomor, tahun = re.match(r"^(.+?)_([^_]+)_(\d{4})", regulation["id"]).groups()
    return {"bpk_id": regulation["bpk_id"], "regulation_id": f"{jenis}_{nomor}_{tahun}", "jenis": jenis,
            "nomor": nomor, "tahun": int(tahun), "title": f"{jenis.replace('-', ' ').upper()} {nomor}/{tahun}"}


def historical_spelling(word: str) -> str:
    """Map old digraphs in one pass so new j from dj is preserved."""
    return DIALECT.sub(lambda match: HISTORICAL[match[0]], word)


def search_text(text: str, year: int) -> str:
    words = re.findall(r"[^\W_]+", text.casefold())
    if year < 1973:
        words += dict.fromkeys(modern for word in words if (modern := historical_spelling(word)) != word)
    return " ".join(words)


def table_grid(table: dict) -> list[list[str]]:
    """Expand spans so every row carries the value printed for each column."""
    grid = [[""] * table["columns"] for _ in table["rows"]]
    for number, row in enumerate(table["rows"]):
        for cell in row:
            for below in range(number, min(number + cell["rowspan"], len(grid))):
                for column in range(cell["column"], cell["column"] + cell["colspan"]):
                    grid[below][column] = cell["text"]
    return grid


def header_rows(table: dict) -> int:
    rows = table["rows"]
    count = 0
    while count < len(rows) and any(cell["header"] for cell in rows[count]):
        count += 1
    if not count and len(rows) > 1 and not any(AMOUNT.fullmatch(cell["text"]) for cell in rows[0]):
        count = 1
    return count


def is_column_guide(row: list[str]) -> bool:
    return len(row) > 1 and " ".join(row).split() == [str(n) for n in range(1, len(row) + 1)]


def column_labels(table: dict) -> tuple[list[str], int]:
    grid, count = table_grid(table), header_rows(table)
    while count < len(grid) and is_column_guide(grid[count]):
        count += 1
    labels = [" ".join(dict.fromkeys(row[column] for row in grid[:count]
                                     if row[column] and not is_column_guide(row)))
              for column in range(table["columns"])]
    return labels, count


class Chunker:
    """The chunks of one published regulation."""

    def __init__(self, regulation: dict):
        self.regulation = regulation
        self.meta = identity(regulation)
        self.text = regulation["text"]
        self.nodes = {node["id"]: node for node in regulation["structure"]}
        self.cuts = [node for node in regulation["structure"] if node["type"] in CUTS]
        self.starts = [node["start"] for node in self.cuts]
        self.pages = sorted((page for page in regulation["pages"] if page["start"] is not None),
                            key=lambda page: page["start"])
        self.ends = [page["end"] for page in self.pages]
        self.blocks = regulation.get("blocks", [])
        self.block_ends = [block["end"] for block in self.blocks]
        self.sha256 = {file["id"]: file["sha256"] for file in regulation["files"]}
        self.chunks = []

    def active(self, offset: int) -> dict | None:
        """The innermost heading or article in force at a character offset."""
        at = bisect_right(self.starts, offset) - 1
        return self.cuts[at] if at >= 0 else None

    def chain(self, node: dict | None) -> list[dict]:
        found = []
        while node:
            if node["type"] in CUTS[1:]:
                found.append(node)
            node = self.nodes.get(node.get("parent"))
        return found[::-1]

    def pages_in(self, start: int, end: int) -> list[dict]:
        found, at = [], bisect_right(self.ends, start)
        while at < len(self.pages) and self.pages[at]["start"] < end:
            found.append(self.pages[at])
            at += 1
        return found

    def language(self, start: int, end: int, pages: list[dict]) -> str | None:
        """The language the dataset gives most of the characters between ``start`` and ``end`` (its blocks), else
        the label of the pages the chunk comes from. A block it could not label does not outvote one it could."""
        weight: Counter = Counter()
        at = bisect_right(self.block_ends, start)
        while at < len(self.blocks) and self.blocks[at]["start"] < end:
            block = self.blocks[at]
            weight[block.get("language")] += min(end, block["end"]) - max(start, block["start"])
            at += 1
        weight.pop(None, None)
        known = Counter({name: count for name, count in weight.items() if name != "undetermined"})
        if known or weight:
            return (known or weight).most_common(1)[0][0]
        labels = Counter(page.get("language") for page in pages if page.get("language"))
        return labels.most_common(1)[0][0] if labels else None

    def emit(self, kind: str, identifier: str, node: dict | None, text: str, pages: list[dict], *,
             span: tuple[int, int] | None = None, **extra) -> None:
        steps = self.chain(node)
        readers = {page["reader"] for page in pages}
        self.chunks.append({
            "kind": kind, "id": f"{self.regulation['bpk_id']}:{identifier}",
            **{key: self.meta[key] for key in ("bpk_id", "regulation_id", "jenis", "nomor", "tahun")},
            "part_role": next((ROLES[step["type"]] for step in reversed(steps) if step["type"] in ROLES), "body"),
            "breadcrumb": [self.meta["title"], *(step["label"] for step in steps)], "text": text,
            "search_text": search_text(text, self.meta["tahun"]),
            "language": self.language(*span, pages) if span else self.language(0, 0, pages),
            "quality_status": max((page["quality"] for page in pages), key=QUALITY_ORDER.index, default="unread"),
            "reader": readers.pop() if len(readers) == 1 else "mixed" if readers else None,
            "sources": [{"file_id": page["file"], "sha256": self.sha256[page["file"]],
                         "page": page.get("source_page", page["page"]),
                         "url": page["url"]} for page in pages], **extra})

    def text_chunks(self) -> None:
        """Every article is one chunk. Text between headings is cut at the page, so its source is one page."""
        count = 0
        for number, node in enumerate(self.cuts):
            end = self.starts[number + 1] if number + 1 < len(self.cuts) else len(self.text)
            if node["type"] == "pasal":
                if text := self.text[node["start"]:end].strip():
                    self.emit("clause", node["id"], node, text, self.pages_in(node["start"], end),
                              span=(node["start"], end))
                continue
            for page in self.pages_in(node["start"], end):
                text = self.text[max(node["start"], page["start"]):min(end, page["end"])].strip()
                if text and page["quality"] != "unread":
                    count += 1
                    self.emit("clause", f"{node['id']}:c{count}", node, text, [page],
                              span=(max(node["start"], page["start"]), min(end, page["end"])))

    def table_chunks(self) -> None:
        by_page = {(page["file"], page["page"]): page for page in self.regulation["pages"]}
        known: dict[str, tuple[list[str], list[int]]] = {}   # the column labels and pages of each table
        for table in self.regulation["tables"]:
            if table["rows"] is None:   # a layout kept as printed: its text is in the chunks of the text
                continue
            labels, header = column_labels(table)
            pages = [table["page"]]
            if (earlier := known.get(table["continues"])) and not any(labels) and len(earlier[0]) == len(labels):
                labels, pages = earlier[0], sorted({*earlier[1], table["page"]})
            known[table["id"]] = labels, pages
            node = self.active(table["start"])
            context = " > ".join([self.meta["title"], *(step["label"] for step in self.chain(node))])
            sources = [by_page[table["file"], number] for number in pages]
            for number, row in enumerate(table_grid(table)[header:], 1):
                fields = [{"label": label or f"column {column}", "value": value}
                          for column, (label, value) in enumerate(zip(labels, row), 1) if value]
                if fields:
                    text = context + ". " + "; ".join(f"{field['label']}: {field['value']}" for field in fields)
                    self.emit("table_row", f"{table['id']}:r{number}", node, text, sources,
                              span=(table["start"], table["end"]) if "end" in table else None, fields=fields)

    def figure_chunks(self) -> None:
        offset = 0
        for page in self.regulation["pages"]:
            offset = page["start"] if page["start"] is not None else offset
            if page["quality"] == "unread" or page["picture"]:
                caption = page["caption"] or ""
                self.emit("figure", f"{page['file']}:p{page['page']}:figure", self.active(offset), caption, [page],
                          caption=caption)


def regulation_chunks(regulation: dict) -> list[dict]:
    work = Chunker(regulation)
    work.text_chunks()
    work.table_chunks()
    work.figure_chunks()
    return work.chunks


def read_regulations(dataset: Path):
    """The regulations of a ``build-dataset`` output, one at a time."""
    paths = sorted((dataset / "regulations").glob("*.jsonl.gz"))
    if not paths:
        raise ValueError(f"no regulations/*.jsonl.gz in {dataset}")
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)


def export(dataset: Path, out: Path) -> dict:
    """Write the chunks one regulation at a time, so memory does not grow with the corpus."""
    out.mkdir(parents=True, exist_ok=True)
    totals = {key: Counter() for key in ("chunks", "page_quality", "readers")}
    regulations, pages, unresolved = 0, 0, []
    with gzip.open(out / "records.jsonl.gz", "wt", encoding="utf-8") as stream:
        for regulation in read_regulations(dataset):
            chunks = regulation_chunks(regulation)
            for chunk in chunks:
                stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            regulations += 1
            pages += len(regulation["pages"])
            totals["chunks"].update(chunk["kind"] for chunk in chunks)
            totals["page_quality"].update(page["quality"] for page in regulation["pages"])
            totals["readers"].update(page["reader"] for page in regulation["pages"])
            cited = {(source["file_id"], source["page"]) for chunk in chunks for source in chunk["sources"]}
            for page in regulation["pages"]:
                file_id, number = page["file"], page.get("source_page", page["page"])
                if (file_id, number) not in cited:
                    unresolved.append({"file_id": file_id, "page": number, "status": "uncited"})
    manifest = {"regulations": regulations, "pages": pages, **{key: dict(value) for key, value in totals.items()},
                "unresolved": unresolved}
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="the output directory of build-dataset")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = export(args.dataset, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
