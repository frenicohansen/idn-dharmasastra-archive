"""Continue the historical Perda backlog using resumable local OCR."""
from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile

from .sources import load_mapping, select_mappings, source_file
from .tiered import INDRA_VERSION, conversion_header, reusable

work = Path("/tmp/dharmasastra-triage/corpus-production")


def execute(command, *, environment=None):
    return subprocess.run(["uv", "run", *command], env=environment, check=False).returncode


def process_shard(batch, paths):
    groups = select_mappings(paths)
    queue = batch / "tier3_queue.json"
    previous_queue = queue.stat().st_ino if queue.is_file() else None
    with tempfile.TemporaryDirectory(dir=work, prefix="historical-shard-") as directory:
        scratch = Path(directory)
        local = scratch / "originals"
        local.mkdir()
        manifest = scratch / "mappings.txt"
        manifest.write_text("".join(f"{p}\n" for p in paths))

        def stage(entry):
            for attempt in range(2):
                try:
                    path = source_file(entry, local, scratch / "downloads", True)
                    (local / f"{entry['id']}.pdf").symlink_to(path)
                    return
                except OSError as exc:
                    if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                        raise
                    if attempt == 1:
                        print(f"Source unavailable for {entry['id']}: {exc}", flush=True)
                except ValueError as exc:
                    if attempt == 1:
                        print(f"Invalid source for {entry['id']}: {exc}", flush=True)

        pending = [
            entry for bpk_id, entries in groups.items()
            if reusable(batch / "regulations" / f"{bpk_id}.json",
                        conversion_header(bpk_id, f"indra-ocr {INDRA_VERSION}"), entries) is None
            for entry in entries if entry["format"] == "pdf"
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(stage, pending))
        env = dict(os.environ, TMPDIR=str(scratch), PYTHONUNBUFFERED="1")
        code = execute(["tiered-laws", "local", "--mapping-list", str(manifest), "--resume",
                        "--local-dir", str(local), "--workers", str(min(4, len(paths))),
                        "--cores", "2", "--out", str(batch)], environment=env)
        fresh_queue = queue.is_file() and queue.stat().st_ino != previous_queue
        if code not in (0, 1) or not fresh_queue:
            raise OSError("OCR subprocess exited without writing a fresh queue")
    if code == 1:
        for bpk_id in groups:
            path = batch / "regulations" / f"{bpk_id}.json"
            record = json.loads(path.read_text())
            errors = [str(file.get(key, "")) for file in record["files"] for key in ("error", "errors")]
            if any("disk quota exceeded" in error.lower() or "no space left on device" in error.lower()
                   for error in errors):
                raise OSError(f"Scratch storage exhausted while processing {bpk_id}")
    return code


def process_with_retry(batch, paths):
    try:
        return process_shard(batch, paths)
    except OSError as exc:
        if len(paths) == 1:
            print(f"Retrying {paths[0].stem} after {exc}", flush=True)
            return process_shard(batch, paths)
        print(f"Splitting {len(paths)} regulations after {exc}", flush=True)
    mid = len(paths) // 2
    return max(process_with_retry(batch, paths[:mid]), process_with_retry(batch, paths[mid:]))


def main():
    work.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    archive_out = repo.parent/'dharmasastra-out'
    out = archive_out/'perda-historical'
    out.mkdir(exist_ok=True)
    evaluation = json.loads((repo/'docs/examples/unseen-full-page-eval.json').read_text())['cases']
    seen = {entry['bpk_id'] for entry in evaluation}
    held_files = {entry['file_id'] for entry in evaluation}
    for previous in (archive_out/'perda-first-tranche', archive_out/'perda-next-tranche'):
        with sqlite3.connect(f"{(previous/'state.sqlite').as_uri()}?mode=ro", uri=True) as db:
            seen.update(row[0] for row in db.execute('select bpk_id from regulations'))
    mapping = {}
    mapping_dir = repo/'data/mapping/perda'
    for path in sorted(mapping_dir.glob('*/*.yaml')):
        if int(path.parent.name)>2000 or path.stem in held_files:
            continue
        entry = load_mapping(path)
        if entry['bpk_id'] not in seen:
            mapping.setdefault(entry['bpk_id'],path)
    print(f'{len(mapping)} additional historical Perda regulations mapped',flush=True)

    choices = list(mapping.values())
    for offset in range(0, len(choices), 250):
        paths = choices[offset:offset+250]
        number = offset//250 + 1
        batch = out / f"batch-{number:03d}"
        batch.mkdir(exist_ok=True)
        export = batch / "export"
        index_path = export / "corpus.sqlite"
        complete = batch / "complete"
        if complete.is_file() and index_path.is_file():
            continue
        (batch / "mappings.txt").write_text("".join(f"{p}\n" for p in paths))
        print(f"Batch {number}: {len(paths)} regulations, {paths[0].parent.name}–{paths[-1].parent.name}", flush=True)
        exit_code = 0
        for start in range(0, len(paths), 16):
            shard = paths[start:start+16]
            exit_code = max(exit_code, process_with_retry(batch, shard))
            print(f"Batch {number}: processed {start+len(shard)}/{len(paths)} regulations", flush=True)
        if execute(["export-laws", str(batch / "regulations"), "--out", str(export), "--gzip", "--skip-html"]):
            raise RuntimeError(f"Export failed for batch {number}")
        if execute(["search-laws", "build", str(export / "records.jsonl.gz"), "--out", str(index_path)]):
            raise RuntimeError(f"Index build failed for batch {number}")
        with sqlite3.connect(f"{index_path.as_uri()}?mode=ro", uri=True) as db:
            if db.execute("pragma quick_check").fetchone() != ("ok",):
                raise RuntimeError(f"Index integrity check failed for batch {number}")
            chunks = db.execute("select count(*) from chunks").fetchone()[0]
        with sqlite3.connect(f"{(batch / 'state.sqlite').as_uri()}?mode=ro", uri=True) as db:
            recorded, failed_pages = db.execute("select count(*), coalesce(sum(failed), 0) from regulations").fetchone()
        if recorded != len(paths):
            raise RuntimeError(f"Batch {number} recorded {recorded}/{len(paths)} regulations")
        complete.write_text(json.dumps({"regulations": recorded, "chunks": chunks,
                                        "failed_pages": failed_pages, "ocr_exit": exit_code}) + "\n")
        print(f"Batch {number} indexed ({chunks} chunks, {failed_pages} failed pages)", flush=True)
    print("Historical Perda backlog finished", flush=True)


if __name__ == "__main__":
    output = Path.cwd().parent / "dharmasastra-out" / "perda-historical"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another historical Perda runner already holds the writer lock") from None
        main()
