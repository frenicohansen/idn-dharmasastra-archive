"""SQLite ledger of a ``tiered-laws`` output directory.

``regulations/<bpk_id>.json`` stays the record of truth. ``state.sqlite`` mirrors what resume,
the Tier 3 queue and ``merge-vlm`` need, so they stop parsing every record. One thread writes it:
the main thread upserts a regulation right after its JSON is written. A crash between the two
steps leaves a record the ledger lacks, and ``check_reusable`` or ``sync_untracked`` backfills it.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from ..read.poppler import render_page
from ..record import base_jenis, iter_records, jenis_of, reusable_file, year_of
from ..sources import source_file

USER_VERSION = 1
CHUNK = 500
FILE_PARTS = ("pages", "outline", "table_links")   # the last two are in records of an earlier run only
SCHEMA = """
CREATE TABLE IF NOT EXISTS regulations(
    bpk_id INTEGER PRIMARY KEY, status TEXT NOT NULL, jenis TEXT NOT NULL, base_jenis TEXT NOT NULL,
    year INTEGER NOT NULL, schema_version INTEGER NOT NULL, pipeline_version INTEGER NOT NULL,
    engine_json TEXT NOT NULL, files_meta_json TEXT NOT NULL, reusable INTEGER NOT NULL,
    pages_total INTEGER NOT NULL, tier1 INTEGER NOT NULL, tier2 INTEGER NOT NULL,
    tier3_merged INTEGER NOT NULL, tier3_queued INTEGER NOT NULL, failed INTEGER NOT NULL,
    tier_summary_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tier3_queue(
    page_key TEXT PRIMARY KEY, bpk_id INTEGER NOT NULL REFERENCES regulations(bpk_id) ON DELETE CASCADE,
    file_id TEXT NOT NULL, jenis TEXT NOT NULL, base_jenis TEXT NOT NULL, sha256 TEXT NOT NULL,
    archive_url TEXT NOT NULL, page INTEGER NOT NULL, year INTEGER NOT NULL, route TEXT NOT NULL,
    reasons_json TEXT NOT NULL, status TEXT NOT NULL, turn_index INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS tier3_order ON tier3_queue(status, route, turn_index, bpk_id, page);
CREATE INDEX IF NOT EXISTS tier3_regulation ON tier3_queue(bpk_id);
CREATE INDEX IF NOT EXISTS tier3_jenis ON tier3_queue(status, base_jenis, year);
"""


class StateStore:
    def __init__(self, out: Path):
        self.out = out
        self.path = out / "state.sqlite"
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version > USER_VERSION:
            raise ValueError(f"{self.path}: schema version {version} is newer than this tool reads")
        self.db.executescript(SCHEMA)
        self.db.execute(f"PRAGMA user_version = {USER_VERSION}")

    def close(self) -> None:
        self.db.close()

    def ensure_bootstrapped(self) -> None:
        """Ingest every existing record once, when the ledger is new or empty."""
        if self.db.execute("SELECT 1 FROM regulations LIMIT 1").fetchone():
            return
        with self.db:
            for record in iter_records(self.out):
                self._write(record)

    def sync_untracked(self) -> list[int]:
        """Ingest records on disk the ledger has not seen. Only filenames are scanned for the diff."""
        known = {row[0] for row in self.db.execute("SELECT bpk_id FROM regulations")}
        missing = sorted(bpk_id for path in (self.out / "regulations").glob("*.json")
                         if (bpk_id := int(path.stem)) not in known)
        for bpk_id in missing:
            record = json.loads((self.out / "regulations" / f"{bpk_id}.json").read_text(encoding="utf-8"))
            self.upsert_regulation(record)
        return missing

    def upsert_regulation(self, record: dict) -> None:
        with self.db:
            self._write(record)

    def _write(self, record: dict) -> None:
        bpk_id, files = record["bpk_id"], record["files"]
        jenis = jenis_of(files[0]["id"])
        base, year = base_jenis(jenis), year_of(files[0]["id"])
        summary = record["tier_summary"]
        meta = [{key: value for key, value in file.items() if key not in FILE_PARTS} for file in files]
        reusable = all(reusable_file(file, {}) for file in files)
        self.db.execute("DELETE FROM regulations WHERE bpk_id = ?", (bpk_id,))
        self.db.execute(
            "INSERT INTO regulations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (bpk_id, record["status"], jenis, base, year, record["schema_version"],
             record.get("pipeline_version", 0), json.dumps(record.get("engine") or {}, sort_keys=True),
             json.dumps(meta, ensure_ascii=False), int(reusable), summary["pages"],
             *(summary[key] for key in ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")),
             json.dumps(summary, ensure_ascii=False), datetime.now(timezone.utc).isoformat()))
        turn = Counter()
        for file in files:
            for page in file["pages"]:
                queued = page["status"] == "tier3_queued"
                if not queued and page["tier"] != 3:
                    continue
                route = page["quality"]["route"]
                self.db.execute(
                    "INSERT INTO tier3_queue VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"{file['id']}:p{page['page']}", bpk_id, file["id"], jenis_of(file["id"]),
                     base_jenis(jenis_of(file["id"])), file["sha256"], file["archive_url"], page["page"],
                     year_of(file["id"]), route, json.dumps(page["quality"]["reasons"], ensure_ascii=False),
                     "queued" if queued else "merged", turn[route] if queued else 0))
                if queued:
                    turn[route] += 1

    def check_reusable(self, bpk_id: int, header: dict, entries: list[dict],
                       json_path: Path) -> tuple[bool, str | None, dict | None]:
        """Same verdict as ``record.reusable`` without opening the record.

        ``(False, None, None)`` also covers a row the ledger lacks, so the caller can read the file.
        """
        if not json_path.is_file():
            return False, None, None
        row = self.db.execute(
            "SELECT status, schema_version, pipeline_version, engine_json, files_meta_json, reusable,"
            " tier_summary_json FROM regulations WHERE bpk_id = ?", (bpk_id,)).fetchone()
        if row is None or not row[5]:
            return False, None, None
        status, schema_version, pipeline_version, engine, meta, _, summary = row
        stored = {"schema_version": schema_version, "pipeline_version": pipeline_version,
                  "bpk_id": bpk_id, "engine": json.loads(engine)}
        meta = json.loads(meta)
        if (any(key not in stored or stored[key] != value for key, value in header.items())
                or len(meta) != len(entries)
                or not all(reusable_file(file, entry) for file, entry in zip(meta, entries))):
            return False, None, None
        return True, status, json.loads(summary)

    def bpk_ids_for_page_keys(self, keys: Iterable[str]) -> set[int]:
        keys, found = list(keys), set()
        for start in range(0, len(keys), CHUNK):
            chunk = keys[start:start + CHUNK]
            marks = ",".join("?" * len(chunk))
            found.update(row[0] for row in self.db.execute(
                f"SELECT DISTINCT bpk_id FROM tier3_queue WHERE page_key IN ({marks})", chunk))
        return found

    def queued_entries(self, jenis: Iterable[str] | None = None, max_year: int | None = None) -> list[dict]:
        """Queued pages, hard pages first, taking regulations in turn. Matches ``queue_entries``.

        A filter keeps the order. ``rowid`` breaks ties in file and page order, as the stream did.
        """
        where, params = ["status = 'queued'"], []
        if jenis:
            names = list(jenis)
            marks = ",".join("?" * len(names))
            where.append(f"(jenis IN ({marks}) OR base_jenis IN ({marks}))")
            params += names + names
        if max_year is not None:
            where.append("year <= ?")
            params.append(max_year)
        rows = self.db.execute(
            "SELECT page_key, bpk_id, file_id, sha256, archive_url, page, year, route, reasons_json"
            f" FROM tier3_queue WHERE {' AND '.join(where)}"
            " ORDER BY route != 'escalate_hard_page', turn_index, bpk_id, rowid", params)
        return [{"page_key": key, "bpk_id": bpk_id, "file_id": file_id, "sha256": sha256,
                 "archive_url": url, "page": page, "year": year, "route": route,
                 "reasons": json.loads(reasons)}
                for key, bpk_id, file_id, sha256, url, page, year, route, reasons in rows]

    def summary(self) -> dict:
        def count(sql: str) -> dict:
            return dict(self.db.execute(sql).fetchall())

        engines, guards = Counter(), Counter()
        for (blob,) in self.db.execute("SELECT tier_summary_json FROM regulations"):
            summary = json.loads(blob)
            engines.update(summary.get("engines", {}))
            guards.update(summary.get("vlm_guard", {}))
        totals = self.db.execute(
            "SELECT COUNT(*), TOTAL(pages_total), TOTAL(tier1), TOTAL(tier2), TOTAL(tier3_merged),"
            " TOTAL(tier3_queued), TOTAL(failed) FROM regulations").fetchone()
        queued = "FROM tier3_queue WHERE status = 'queued' GROUP BY 1 ORDER BY 1"
        by_route = count(f"SELECT route, COUNT(*) {queued}")
        return {
            "regulations": totals[0],
            "by_status": count("SELECT status, COUNT(*) FROM regulations GROUP BY 1 ORDER BY 1"),
            "pages": dict(zip(("total", "tier1", "tier2", "tier3_merged", "tier3_queued", "failed"),
                              map(int, totals[1:]))),
            "engines": dict(sorted(engines.items())),
            "vlm_guard": dict(sorted(guards.items())),
            "queue": {"total": sum(by_route.values()), "by_route": by_route,
                      "by_base_jenis": count(f"SELECT base_jenis, COUNT(*) {queued}")},
        }


def queue_entry(bpk_id: int, file: dict, page: dict) -> dict:
    """The Tier 3 queue entry of one queued page."""
    return {
        "page_key": f"{file['id']}:p{page['page']}", "bpk_id": bpk_id,
        "file_id": file["id"], "sha256": file["sha256"], "archive_url": file["archive_url"],
        "page": page["page"], "year": year_of(file["id"]), "route": page["quality"]["route"],
        "reasons": page["quality"]["reasons"],
    }


def queue_entries(records: Iterable[dict]) -> list[dict]:
    """Queued pages, hard pages first, taking regulations in turn so a cap stays diverse."""
    entries = []
    for record in records:
        turn = Counter()
        for file in record["files"]:
            for page in file["pages"]:
                if page["status"] != "tier3_queued":
                    continue
                entry = queue_entry(record["bpk_id"], file, page)
                route = entry["route"]
                entries.append(((route != "escalate_hard_page", turn[route], record["bpk_id"]), entry))
                turn[route] += 1
    return [entry for _, entry in sorted(entries, key=lambda item: item[0])]


def write_queue(out: Path, store: StateStore | None = None) -> list[dict]:
    """Write ``tier3_queue.json`` from the ledger, which is built from the records on first use."""
    own = store is None
    store = store or StateStore(out)
    try:
        store.ensure_bootstrapped()
        queue = store.queued_entries()
    finally:
        if own:
            store.close()
    target = out / "tier3_queue.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out, prefix=".tier3_queue.", delete=False) as temp:
        temp.write(json.dumps(queue, ensure_ascii=False, indent=2) + "\n")
    Path(temp.name).replace(target)
    return queue


def export_bundle(target: Path, queue: list[dict], args: argparse.Namespace) -> int:
    chosen = queue[:args.max_tier3_bundle_pages]
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(target, "w") as bundle:
        def render(entry: dict) -> Path:
            path = source_file({"id": entry["file_id"], "format": "pdf", "sha256": entry["sha256"],
                                "archive_url": entry["archive_url"]},
                               args.local_dir, args.out / ".source-cache", args.fetch)
            with tempfile.TemporaryDirectory(dir=temp) as one:   # every page is p<number>.png: one folder each
                image = render_page(path, entry["page"], Path(one), png=True)
                return image.replace(Path(temp) / f"{entry['file_id']}_p{entry['page']}.png")

        listing = []
        with ThreadPoolExecutor(args.workers) as pool:
            for entry, image in zip(chosen, pool.map(render, chosen)):
                name = f"pages/{image.stem}.png"
                bundle.write(image, name)
                image.unlink()
                listing.append({**entry, "image": name})
        bundle.writestr("tier3_queue.json", json.dumps(listing, ensure_ascii=False, indent=2))
    return len(chosen)
