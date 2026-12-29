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
    regulations/<type>.jsonl.gz     one regulation per line: text, structure, tables, pages, BPK facts
    pages/<type>.jsonl.gz           one page per line: every raw reading, what was left out and why
    build.sqlite                    what is built so far

Each page also lists ``possible_missed_headings``: lines the packaged heading model takes for a heading that
the exact parser did not. They are a hint only. They stay out of ``structure`` and ``text`` and do not make a
page doubtful; ``--headings-in-outline`` also adds them to ``structure`` as nodes that need review (and marks
their pages doubtful), and ``--heading-model FILE`` replaces the packaged model.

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
import sqlite3
from functools import lru_cache
from pathlib import Path

from idn_dharmasastra_archive import ocr
from .. import facts as bpk
from . import dataset_text
from .judge import file_owner
from .structure.heading_model import HeadingModel, packaged

COLUMNS = ("id", "bpk_id", "type", "region", "number", "year", "title", "status", "date_enacted", "pages",
           "pages_no_problem_found", "pages_doubtful", "pages_unread", "pages_likely_picture",
           "files_of_other_laws", "files_cannot_tell")
MAPPING = bpk.FACTS.parent / "mapping"
SCHEMA = """CREATE TABLE IF NOT EXISTS regulation(
    bpk_id INTEGER PRIMARY KEY, key TEXT NOT NULL, error TEXT,
    type TEXT, row TEXT, regulation BLOB, pages BLOB)"""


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
    for path in sorted(folder.rglob("*.py")):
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
    return {**regulation, "files": [], "text": "", "structure": [], "tables": [], "pages": [], "quality": quality}


def build_one(path: Path, code: str, known: str | None, owners: file_owner.Known | None = None, *,
              model: HeadingModel | None = None, in_outline: bool = False) -> tuple | None:
    """The new row of one regulation, or None when the saved one still holds."""
    content = path.read_bytes()
    record = json.loads(content)
    bpk_id = int(path.stem)
    facts = facts_of(*dataset_text.scope(record)).get(bpk_id)
    verdicts = file_owner.judge(record, facts, owners)
    key = hashlib.sha256(b"\0".join((code.encode(), content, json.dumps(facts).encode(),
                                      json.dumps(verdicts).encode()))).hexdigest()
    if key == known:
        return None
    stay, left, said = split_files(record, verdicts)
    try:
        other = left_pages = None
        if left:
            other, left_pages = dataset_text.build({**record, "files": [file for file, _ in left]}, facts,
                                                   model=model, in_outline=in_outline)
        if any(file["pages"] for file in stay) or not left:
            regulation, evidence = dataset_text.build({**record, "files": stay}, facts,
                                                      model=model, in_outline=in_outline)
        else:   # every file is another law's: the regulation is its listing, without text
            regulation, evidence = without_text(other), []
        if left:
            regulation["files_of_other_laws"] = [{**entry, "owner": verdict} for entry, (_, verdict) in zip(other["files"], left)]
            evidence += [{**row, "regulation": regulation["id"], "left_out": file_owner.OTHER} for row in left_pages]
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
    parser.add_argument("--heading-model", type=Path, help="use this heading model file instead of the packaged one")
    parser.add_argument("--headings-in-outline", action="store_true",
                        help="also put the lines the model proposes into structure, as nodes that need review")
    args = parser.parse_args(argv)
    try:
        model = HeadingModel(args.heading_model) if args.heading_model else packaged()
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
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
    code += model.sha256 + str(args.headings_in_outline)
    for bpk_id, path in records.items():
        if row := build_one(path, code, saved.get(bpk_id), owners, model=model,
                            in_outline=args.headings_in_outline):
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
