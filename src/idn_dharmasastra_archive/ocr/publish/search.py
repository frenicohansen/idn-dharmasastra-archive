"""Full-text search over ``export-laws`` records, with source-page citations.

``search-laws build`` loads ``records.jsonl`` or ``records.jsonl.gz`` into a SQLite FTS5 index
and ``search-laws query`` ranks chunks with BM25. The index covers ``search_text``, the only place
old spellings are aliased, and ``breadcrumb``. Results return the verbatim ``text``.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import re
import sqlite3
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

from ..record import base_jenis

QUALITY_RANKS = {"failed": 0, "visual_crop_required": 1, "tier3_queued": 2, "needs_review": 3, "auto_accepted": 4}
KINDS = ("clause", "table_row", "figure")
BATCH = 2000
SNIPPET = 240
SCHEMA = """
CREATE TABLE chunks(
    rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, bpk_id INTEGER NOT NULL,
    regulation_id TEXT NOT NULL, jenis TEXT NOT NULL, base_jenis TEXT NOT NULL, nomor TEXT NOT NULL,
    tahun INTEGER NOT NULL, part_role TEXT NOT NULL, breadcrumb TEXT NOT NULL, breadcrumb_json TEXT NOT NULL,
    text TEXT NOT NULL, search_text TEXT NOT NULL, fields_json TEXT, bbox_json TEXT, caption TEXT,
    quality_status TEXT NOT NULL, quality_rank INTEGER NOT NULL, tier INTEGER NOT NULL, selected_engine TEXT,
    vlm_guard_status TEXT, review_flags_json TEXT NOT NULL, sources_json TEXT NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    search_text, breadcrumb, content='chunks', content_rowid='rowid', tokenize='unicode61 remove_diacritics 2');
CREATE INDEX chunks_jenis ON chunks(base_jenis, jenis);
CREATE INDEX chunks_tahun ON chunks(tahun);
CREATE INDEX chunks_kind ON chunks(kind);
CREATE INDEX chunks_bpk ON chunks(bpk_id);
CREATE INDEX chunks_quality ON chunks(quality_rank);
"""


def iter_lines(path: Path) -> Iterator[tuple[int, dict]]:
    """Records of a plain or gzipped JSONL file, one line in memory at a time."""
    with path.open("rb") as probe:
        opener = gzip.open if probe.read(2) == b"\x1f\x8b" else open
    with opener(path, "rt", encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: not JSON ({exc})") from exc


def dump(value) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False)


def row_of(record: dict) -> tuple:
    status = record["quality_status"]
    if status not in QUALITY_RANKS:
        raise ValueError(f"unknown quality_status {status!r}")
    return (record["id"], record["kind"], record["bpk_id"], record["regulation_id"], record["jenis"],
            base_jenis(record["jenis"]), str(record["nomor"]), record["tahun"], record["part_role"],
            " > ".join(record["breadcrumb"]), dump(record["breadcrumb"]), record["text"], record["search_text"],
            dump(record.get("fields")), dump(record.get("bbox")), record.get("caption"), status,
            QUALITY_RANKS[status], record["tier"], record.get("selected_engine"), record.get("vlm_guard_status"),
            dump(record["review_flags"]), dump(record["sources"]))


def build(records: Path, out: Path) -> dict:
    """Index the records into ``out``. A failed build leaves any earlier ``out`` untouched."""
    out.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    os.close(handle)
    temp = Path(name)
    try:
        with contextlib.closing(sqlite3.connect(temp)) as db:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.executescript(SCHEMA)
            batch, total = [], 0
            insert = "INSERT INTO chunks VALUES(NULL" + ",?" * 23 + ")"
            for number, record in iter_lines(records):
                try:
                    batch.append(row_of(record))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{records}:{number}: bad record ({exc!r})") from exc
                if len(batch) == BATCH:
                    with db:
                        db.executemany(insert, batch)
                    total, batch = total + len(batch), []
            with db:
                db.executemany(insert, batch)
            total += len(batch)
            if not total:
                raise ValueError(f"{records} holds no records")
            with db:
                db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
            db.execute("PRAGMA optimize")
            summary = {"db": str(out), "chunks": total,
                       "regulations": db.execute("SELECT COUNT(DISTINCT bpk_id) FROM chunks").fetchone()[0],
                       "by_kind": dict(db.execute("SELECT kind, COUNT(*) FROM chunks GROUP BY 1 ORDER BY 2 DESC"))}
        temp.replace(out)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return {**summary, "bytes": out.stat().st_size}


def parse_query(text: str) -> list[str]:
    """Quoted phrases and whitespace tokens, minus any with no letter or digit."""
    parts = [phrase or word for phrase, word in re.findall(r'"([^"]*)"|(\S+)', text)]
    return [part.strip() for part in parts if re.search(r"\w", part)]


def fts_query(tokens: list[str]) -> str:
    return " ".join('"' + token.replace('"', '""') + '"' for token in tokens)


def snippet(text: str, terms: list[str]) -> str:
    flat, lower = " ".join(text.split()), " ".join(text.split()).casefold()
    at = min((i for term in terms if (i := lower.find(term.casefold())) >= 0), default=0)
    start = max(0, at - SNIPPET // 3)
    end = start + SNIPPET
    return ("…" if start else "") + flat[start:end] + ("…" if end < len(flat) else "")


def search(db: sqlite3.Connection, match: str, args: argparse.Namespace) -> list[dict]:
    where, params = ["chunks_fts MATCH ?"], [match]
    if args.jenis:
        marks = ",".join("?" * len(args.jenis))
        where.append(f"(c.jenis IN ({marks}) OR c.base_jenis IN ({marks}))")
        params += args.jenis * 2
    for column, op, value in (("tahun", "=", args.tahun), ("tahun", ">=", args.min_year),
                              ("tahun", "<=", args.max_year), ("kind", "=", args.kind),
                              ("bpk_id", "=", args.bpk_id)):
        if value is not None:
            where.append(f"c.{column} {op} ?")
            params.append(value)
    if args.min_quality:
        where.append("c.quality_rank >= ?")
        params.append(QUALITY_RANKS[args.min_quality])
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT c.*, bm25(chunks_fts, 1.0, 0.5) AS score FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid"
        f" WHERE {' AND '.join(where)} ORDER BY score, c.rowid LIMIT ?", [*params, args.limit]).fetchall()
    hits = []
    for data in rows:
        hit = {key: data[key] for key in ("id", "kind", "bpk_id", "regulation_id", "jenis", "nomor", "tahun",
                                          "part_role")}
        hit.update(breadcrumb=json.loads(data["breadcrumb_json"]), text=data["text"])
        for key, column in (("fields", "fields_json"), ("bbox", "bbox_json")):
            if data[column] is not None:
                hit[key] = json.loads(data[column])
        if data["caption"] is not None:
            hit["caption"] = data["caption"]
        hit.update({key: data[key] for key in ("quality_status", "tier", "selected_engine", "vlm_guard_status")},
                   review_flags=json.loads(data["review_flags_json"]), sources=json.loads(data["sources_json"]),
                   score=data["score"])
        hits.append(hit)
    return hits


def show(hits: list[dict], terms: list[str]) -> None:
    for number, hit in enumerate(hits, 1):
        badges = [hit["kind"], hit["quality_status"], f"tier {hit['tier']}", hit["selected_engine"] or "no engine"]
        if hit["vlm_guard_status"]:
            badges.append(f"guard {hit['vlm_guard_status']}")
        print(f"{number}. {' > '.join(hit['breadcrumb'])}  [{', '.join(badges)}]")
        if hit["review_flags"]:
            print(f"   flags: {', '.join(hit['review_flags'])}")
        print(f"   {snippet(hit['text'], terms)}")
        for source in hit["sources"]:
            print(f"   {source['url']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="index records.jsonl or records.jsonl.gz")
    make.add_argument("records", type=Path)
    make.add_argument("--out", type=Path, required=True, help="SQLite index to write")
    ask = commands.add_parser("query", help="BM25 search of an index")
    ask.add_argument("db", type=Path)
    ask.add_argument("query")
    ask.add_argument("--jenis", action="append", help="jenis or regional base such as perda, repeatable")
    ask.add_argument("--tahun", type=int)
    ask.add_argument("--min-year", type=int)
    ask.add_argument("--max-year", type=int)
    ask.add_argument("--kind", choices=KINDS)
    ask.add_argument("--bpk-id", type=int)
    ask.add_argument("--min-quality", choices=list(QUALITY_RANKS))
    ask.add_argument("--limit", type=int, default=10)
    ask.add_argument("--raw-fts", action="store_true", help="pass the query to FTS5 as written")
    ask.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "build":
        try:
            print(json.dumps(build(args.records, args.out), ensure_ascii=False))
        except (OSError, ValueError, sqlite3.Error) as exc:
            parser.error(str(exc))
        return 0
    if args.limit < 1:
        parser.error("--limit must be positive")
    if not args.db.is_file():
        parser.error(f"{args.db} does not exist")
    tokens = [args.query] if args.raw_fts else parse_query(args.query)
    match = args.query if args.raw_fts else fts_query(tokens)
    if not match.strip():
        parser.error("the query has no searchable words")
    try:
        with contextlib.closing(sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True)) as db:
            hits = search(db, match, args)
    except sqlite3.Error as exc:
        parser.error(f"invalid FTS5 query: {exc}" if args.raw_fts else f"{args.db}: {exc}")
    terms = re.findall(r"\w+", args.query) if args.raw_fts else tokens
    if args.json:
        print(json.dumps({"query": args.query, "fts_query": match, "hits": hits}, ensure_ascii=False, indent=2))
    else:
        show(hits, terms)
        if not hits:
            print("no matches", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
