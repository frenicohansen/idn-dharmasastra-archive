"""Freeze OCR inputs and compare the observable output of two revisions.

Run from the repository with uv. Use --archive if dharmasastra-out is not
beside the checkout or under ~/Documents/development. Office records for
select go in .work/same-output/office/ (one tiered-laws local run per engine).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "docs/examples/same-output-records.json"
HELD = ROOT / "docs/examples/unseen-full-page-eval.json"
DEFAULT_ARCHIVE = next((path for path in ROOT.parents if (path / "dharmasastra-out").is_dir()),
                       Path.home() / "Documents/development") / "dharmasastra-out"
SCRATCH = Path("/tmp/dharmasastra-triage/same-output")
VLM = "lightonocr_2_1b"
INDRA = "indra_tiny"
RULED = "indra_tiny_ruled_v2"
FACTS = "pdf_facts_v1"
EVALUATION = {
    "tables2": "tables2/predictions/*.json",
    "tables3": "tables3/prediction-*.json",
    "lines": "training/eval/baseline.json",
    "pilot": "gpu-pilot/tier/guard-set.json",
}
TARGETS = {
    "tier1_only", "mixed_1_2_queued", "escalate_hard_page", "retry_contrast",
    "vlm_agree", "vlm_needs_review", "vlm_reject_fallback_to_ocr", "loop_stopped", "token_cap_reached",
    "parsed_vlm_table", "unparsed_vlm_table", "failed_page", "incomplete_missing_or_unsupported",
    "libreoffice", "onlyoffice_x2t", "pdf_facts_v1", "image_body", "former_tier1",
    "second_with_number_disagreement", "second_without_number_disagreement",
    "orientation_indra", "orientation_boxes", "ruled_zero", "ruled_candidate", "reordered_indra",
    "table_links", "column_guide", "old_search_spelling", "other_script", "amends", "possible_missed_headings",
    "belongs_to_another_law", "every_file_another_laws", "covers_several_laws", "cannot_tell",
    "rules_router", "lost_characters", "indra_tiny_lm",
}


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(data):
    return sha256(data).hexdigest()


def read_db(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def locations(archive):
    """Use ledger directories and the trial records, including trials without a ledger."""
    indexed = defaultdict(set)
    sources = ("pp", "uu-perppu", "perda-first-tranche", "perda-next-tranche", "perda-historical", "archive",
               ".work/trial-national", ".work/same-output/office", ".work/second-reader/pass-scan-A",
               ".work/second-reader/pass-scan-B", ".work/integration/jepara/out")
    for source in sources:
        for directory, dirs, names in os.walk(archive / source):
            dirs[:] = [name for name in dirs if not name.startswith(".")]
            folder = Path(directory)
            if "state.sqlite" in names:
                with read_db(folder / "state.sqlite") as db:
                    for bpk_id, in db.execute("SELECT bpk_id FROM regulations"):
                        indexed[bpk_id].add(folder / "regulations" / f"{bpk_id}.json")
            if folder.name == "regulations" or source.endswith("/office"):
                for name in names:
                    if name.endswith(".json") and Path(name).stem.isdecimal():
                        indexed[int(Path(name).stem)].add(folder / name)
    index = archive / ".work/shared-files/record-index.json"
    if index.exists():
        for key, name in load(index).items():
            path = Path(name)
            if path.is_relative_to(archive):
                indexed[int(key)].add(path)
    return indexed


def trial_evidence(archive):
    """Collect saved publish verdicts and the audit's observed Tier 1 predecessors."""
    tags = defaultdict(set)
    former = defaultdict(set)
    work = archive / ".work"
    trial = work / "trial-national"
    with (trial / "image-body-pdf-audit.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["old_reader"] == "text_layer" and row["after_reader"] == INDRA:
                former[int(row["bpk_id"])].add(f"{row['file']}:p{row['page']}")
    for path in sorted(trial.glob("*/build.sqlite")):
        with read_db(path) as db:
            for bpk_id, error, regulation in db.execute("SELECT bpk_id, error, regulation FROM regulation"):
                if error and " page " in error:
                    tags[bpk_id].add("lost_characters")
                if regulation is None:
                    continue
                row = json.loads(gzip.decompress(regulation))
                if row.get("files_of_other_laws"):
                    tags[bpk_id].add("belongs_to_another_law")
                    if not row["files"]:
                        tags[bpk_id].add("every_file_another_laws")
                for file in row["files"]:
                    outcome = (file.get("owner") or {}).get("outcome")
                    if outcome in ("covers_several_laws", "cannot_tell"):
                        tags[bpk_id].add(outcome)
    outcomes = defaultdict(list)
    for row in load(work / "shared-files/archive-rows.json"):
        outcomes[row[0]].append(row[5])
    for key, found in outcomes.items():
        tags[key].update(set(found) & {"belongs_to_another_law", "covers_several_laws", "cannot_tell"})
        if set(found) == {"belongs_to_another_law"}:
            tags[key].add("every_file_another_laws")
    return tags, former


def record_paths(indexed, tags, former, amended):
    entries = []
    for key, paths in indexed.items():
        for path in paths:
            if path.is_file() and (size := path.stat().st_size) < 1_500_000:
                priority = bool(tags[key] or former[key] or key in amended) or any(
                    part in {"same-output", "image-body-followup", "pass-scan-A", "pass-scan-B"} for part in path.parts)
                entries.append((not priority, size, path))
    return sorted(entries)


def classify(record, audit, sought):
    from idn_dharmasastra_archive.ocr import dataset_text, export, page_facts, second_reader, tiered
    from idn_dharmasastra_archive.ocr.sources import year_of
    from idn_dharmasastra_archive.ocr.reading_order import restore_order

    summary = record["tier_summary"]
    tags, former, gpu = set(), [], []
    if summary["pages"] and summary["pages"] == summary["tier1"]:
        tags.add("tier1_only")
    if all(summary[key] for key in ("tier1", "tier2", "tier3_queued")):
        tags.add("mixed_1_2_queued")
    if summary["failed"]:
        tags.add("failed_page")
    if record["status"] == "incomplete" and any(f["status"] in ("missing", "unsupported") for f in record["files"]):
        tags.add("incomplete_missing_or_unsupported")
    tags.update(set(summary["engines"]) & {"libreoffice", "onlyoffice_x2t", "indra_tiny_lm"})
    for file in record["files"]:
        if file.get("table_links"):
            tags.add("table_links")
        year = year_of(file["id"])
        for page in file["pages"]:
            key = f"{file['id']}:p{page['page']}"
            raw = page["candidates"]
            if page["status"] == "tier3_queued":
                tags.add(page["quality"]["route"])
                gpu.append(key)
            quality = page.get("quality") or {}
            if quality.get("router") == "rules" or "oov_rate" in quality.get("metrics", {}):
                tags.add("rules_router")
            if VLM in raw:
                tags.add("vlm_" + page["vlm_guard"]["status"])
                tags.update(flag for flag in ("loop_stopped", "token_cap_reached") if raw[VLM].get(flag))
                for block in tiered.vlm_blocks(raw[VLM]["text"]) if "<table" in raw[VLM]["text"] else ():
                    if block.get("table"):
                        tags.add("parsed_vlm_table")
                    if block.get("table_warning") == "unparsed_vlm_table":
                        tags.add("unparsed_vlm_table")
            if FACTS in page:
                tags.add(FACTS)
                if page_facts.image_body(page):
                    tags.add("image_body")
            if key in audit and {"poppler", INDRA} <= raw.keys() and VLM not in raw:
                former.append(key)
                tags.add("former_tier1")
            if second := page.get("second_reading"):
                if page["selected_engine"] == INDRA and raw[INDRA].get("lines"):
                    different = second_reader.disagreements(raw[INDRA]["lines"], second["lines"])
                    tags.add(f"second_{'with' if different else 'without'}_number_disagreement")
            if orientation := page.get("orientation"):
                tags.add("orientation_" + orientation["by"])
            if RULED in page.get("ruled_tables", {}):
                tags.add("ruled_candidate" if RULED in raw else "ruled_zero")
            if "reordered_indra" in sought and page["selected_engine"] == INDRA:
                if restore_order(raw[INDRA]) is not raw[INDRA]:
                    tags.add("reordered_indra")
            if "column_guide" in sought:
                for block in page.get("blocks", []):
                    if (table := block.get("table")) and any(map(export.is_column_guide, export.table_grid(table))):
                        tags.add("column_guide")
            if text := page.get("markdown"):
                if "old_search_spelling" in sought and year < 1973:
                    if export.search_text(text, year) != export.search_text(text, 1973):
                        tags.add("old_search_spelling")
                if "other_script" in sought and not text.isascii():
                    scripts = dataset_text.scripts(Counter(text))
                    if scripts and scripts[0] != "LATIN":
                        tags.add("other_script")
    return tags, former, gpu


def published_evidence(path):
    """Measure dataset paths on the chosen record with the shipped heading model."""
    from idn_dharmasastra_archive.ocr import dataset, dataset_text, heading_model

    record = load(path)
    facts = dataset.facts_of(*dataset_text.scope(record)).get(record["bpk_id"])
    try:
        _, pages = dataset_text.build(record, facts, model=heading_model.packaged())
    except dataset_text.LostCharacters:
        return {"lost_characters"}
    except ValueError:
        return set()
    return ({"other_script"} if any("other_script" in page["doubts"] for page in pages) else set()) | (
        {"possible_missed_headings"} if any(page["possible_missed_headings"] for page in pages) else set())


def select(archive, manifest, extra):
    cases = load(HELD)["cases"]
    held_ids, held_files = ({case[key] for case in cases} for key in ("bpk_id", "file_id"))
    indexed = locations(archive)
    labels, audited = trial_evidence(archive)
    from idn_dharmasastra_archive import facts
    from idn_dharmasastra_archive.ocr.dataset_text import amends

    amended = {key for path in (ROOT / "data/facts").rglob("*.jsonl")
               for key, fact in facts.load(path).items() if amends(fact)}
    for directory in extra:
        for path in directory.resolve().glob("*.json"):
            if path.stem.isdecimal():
                indexed[int(path.stem)].add(path)
    frozen = archive / ".work/same-output"
    records = frozen / "records"
    records.mkdir(parents=True, exist_ok=True)
    found, coverage, gpu, fillers = {}, Counter(), set(), {}
    # Optional published paths are sampled from chosen records and likely annexes,
    # since building every archival record just to select a few is costly.
    published = {"other_script", "possible_missed_headings", "lost_characters"}
    for _, _, path in record_paths(indexed, labels, audited, amended):
        bpk_id = int(path.stem)
        if bpk_id in held_ids or bpk_id in found:
            continue
        data = path.read_bytes()
        record = json.loads(data)
        if record.get("schema_version") != 2 or any(f["id"] in held_files for f in record["files"]):
            continue
        sought = {key for key in TARGETS if coverage[key] < 2}
        tags, former, queued = classify(record, audited[bpk_id], sought)
        tags |= labels[bpk_id] - published
        if bpk_id in amended:
            tags.add("amends")
        if tags & sought or "lost_characters" in labels[bpk_id]:
            tags = (tags - published) | published_evidence(path)
        # Both office converters have a single fixture.
        origin = path.relative_to(archive) if path.is_relative_to(archive) else path
        entry = {"source": origin.as_posix(), "sha256": digest(data),
                 "covers": sorted(tags & TARGETS), "former_tier1_pages": former}
        if not tags & sought:
            if len(fillers) < 80:
                fillers.setdefault(bpk_id, (path, entry, queued))
            continue
        (records / f"{bpk_id}.json").write_bytes(data)
        found[bpk_id] = entry
        print(f"{bpk_id}: {', '.join(sorted(tags & sought))}", flush=True)
        gpu.update(queued[:2])
        coverage.update(tags)
        if len(found) >= 45:
            break

    for key, (path, entry, queued) in fillers.items():
        if len(found) >= 45:
            break
        if key not in found:
            data = path.read_bytes()
            if digest(data) != entry["sha256"]:
                continue
            (records / f"{key}.json").write_bytes(data)
            found[key] = entry
            gpu.update(queued[:2])
            coverage.update(entry["covers"])

    inputs = frozen / "inputs"
    inputs.mkdir(exist_ok=True)
    checksums = {}
    for kind, pattern in EVALUATION.items():
        paths = sorted((archive / ".work").glob(pattern))
        if not paths:
            raise ValueError(f"No evaluation input for {kind}: {pattern}")
        for path in paths:
            target = inputs / kind / path.name
            target.parent.mkdir(exist_ok=True)
            data = path.read_bytes()
            target.write_bytes(data)
            checksums[target.relative_to(inputs).as_posix()] = digest(data)
    model = archive / ".work/second-reader/models/latin.onnx"
    if model.is_file():
        data = model.read_bytes()
        (inputs / "second-reader.onnx").write_bytes(data)
        checksums["second-reader.onnx"] = digest(data)
    dump(manifest, {"records": {str(key): found[key] for key in sorted(found)},
                    "gpu_pages": sorted(gpu), "inputs": checksums, "uncovered": sorted(TARGETS - coverage.keys())})
    print(f"{len(found)} records, {sum((records / f'{key}.json').stat().st_size for key in found):,} bytes")
    print("Uncovered:", ", ".join(sorted(TARGETS - coverage.keys())))


def run(name, *args, allowed=(0,)):
    command = [str(Path(sys.executable).parent / name), *map(str, args)]
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHON_CPU_COUNT": "2",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    result = subprocess.run(command, cwd=ROOT, capture_output=True, env=env)
    if result.returncode not in allowed:
        raise RuntimeError(f"{name} exited {result.returncode}:\n{result.stderr.decode()}\n{result.stdout.decode()}")
    return result


def entries(stream, lines):
    if lines:
        return [digest(line) for line in stream]
    return digest(stream.read())


def capture(path, *, lines=False):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        return entries(stream, lines)


def result_bytes(data):
    return entries(data.splitlines(keepends=True), True)


def ledger(path, *tables):
    output = {}
    with read_db(path) as db:
        for table in tables:
            columns = [name for _, name, *_ in db.execute(f"PRAGMA table_info({table})") if name != "updated_at"]
            order = ", ".join(str(i) for i in range(1, len(columns) + 1))
            rows = db.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY {order}")
            output[table] = [digest(json.dumps(row, ensure_ascii=False).encode()) for row in rows]
    return output


def copy_records(source, dest):
    shutil.copytree(source, dest / "regulations")


def record_hashes(folder):
    return {path.name: capture(path) for path in sorted(folder.glob("*.json"))}


def routing(work, source):
    out = work / "reroute"
    copy_records(source, out)
    result = run("tiered-laws", "reroute", out, "--json")
    return {"summary": result_bytes(result.stdout), **record_hashes(out / "regulations"),
            "queue": capture(out / "tier3_queue.json", lines=True),
            **ledger(out / "state.sqlite", "regulations", "tier3_queue")}


def merging(work, source):
    out = work / "merge"
    folder = out / "regulations"
    folder.mkdir(parents=True)
    predictions, measurements = {}, []
    for path in sorted(source.glob("*.json")):
        record = load(path)
        keys = set()
        for file in record["files"]:
            for page in file["pages"]:
                if (saved := page["candidates"].pop(VLM, None)) is None:
                    continue
                key = f"{file['id']}:p{page['page']}"
                keys.add(key)
                predictions[key] = saved["text"]
                measurements.append({"case_id": key, "token_cap_reached": saved.get("token_cap_reached", False),
                                     "loop_stopped": saved.get("loop_stopped", False)})
                del page["vlm_guard"]
                page.update(tier=3, status="tier3_queued", selected_engine=INDRA)
        if keys:
            # Bootstrapping needs the Tier 3 pages and their stored router verdicts.
            # Merge recalculates the entire record summary after putting the readings back.
            dump(folder / path.name, record)
    if not predictions:
        raise ValueError("No frozen VLM candidates to merge")
    dump(out / "predictions.json", predictions)
    dump(out / "timing.json", {"measurements": measurements})
    result = run("tiered-laws", "merge-vlm", out, "--predictions", out / "predictions.json", "--timing", out / "timing.json")
    results = {"summary": result_bytes(result.stderr), **record_hashes(folder),
               "queue": capture(out / "tier3_queue.json", lines=True),
               **ledger(out / "state.sqlite", "regulations", "tier3_queue")}
    equivalent = sum(load(path) == load(source / path.name) for path in folder.glob("*.json"))
    return results, equivalent


def ocr_module(*names):
    package = "idn_dharmasastra_archive.ocr"
    for name in names:
        qualified = f"{package}.{name}"
        try:
            return import_module(qualified)
        except ModuleNotFoundError as error:
            if not (qualified == error.name or qualified.startswith(error.name + ".")):
                raise
    raise ImportError(f"No OCR module among {names}")


def undo_apply(record, former, gpu):
    outcome = {}
    for file in record["files"]:
        got = {"indra": {}, "ruled": {}, "png": set(), "facts": {}, "second": {}, "orientation": {},
               "turn": {}, "poppler": None, "errors": []}
        if file_facts := file.pop(FACTS, None):
            got["poppler"] = file_facts["poppler"]
        for page in file["pages"]:
            number = page["page"]
            key = f"{file['id']}:p{number}"
            for slot, stored in (("facts", FACTS), ("second", "second_reading"), ("orientation", "orientation")):
                if stored in page:
                    got[slot][number] = page.pop(stored)
            if RULED in page.pop("ruled_tables", {}):
                got["ruled"][number] = page["candidates"].pop(RULED, None)
            if key in former:
                got["indra"][number] = page["candidates"].pop(INDRA)
                page.update(tier=1, status="auto_accepted", selected_engine="poppler")
            if key in gpu:
                got["png"].add(number)
                orientation = got["orientation"].get(number, {})
                got["turn"][number] = orientation.get("rotation", 0)
        if any(got[key] for key in ("facts", "second", "orientation", "ruled", "indra", "png")):
            outcome[file["id"]] = got
    return outcome


def applying(source, manifest):
    apply_outcome = ocr_module("convert", "records_pass").apply_outcome
    model = ocr_module("judge.ocr_router", "router_ml").load_packaged_router()
    results = {}
    gpu = set(manifest["gpu_pages"])
    for path in sorted(source.glob("*.json")):
        record = load(path)
        former = manifest["records"][path.stem]["former_tier1_pages"]
        if not (outcome := undo_apply(record, former, gpu)):
            continue
        stats, queued = apply_outcome(record, outcome, model)
        results[path.name] = digest((json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode())
        results[f"{path.stem} apply summary"] = digest(json.dumps(
            [dict(sorted(stats.items())), [(f["id"], p["page"], turn) for f, p, turn in queued]]).encode())
        saved = load(path)
        results[f"{path.stem} equals stored JSON"] = digest(str(record == saved).encode())
    if not results:
        raise ValueError("No frozen records-pass outcomes to apply")
    return results


def planning(work, source, inputs, manifest):
    scan = work / "plan"
    out = scan / "corpus"
    copy_records(source, out)
    status = run("tiered-laws", "status", out, "--json")
    gpu = work / "gpu.json"
    dump(gpu, manifest["gpu_pages"])
    model = inputs / "second-reader.onnx"
    second = ("--second-model", model) if model.exists() else ("--no-second-reading",)
    result = run("records-pass", "--scan", scan, "--work", work / "records-work", "--plan", "--gpu-pages", gpu, *second)
    return ({"plan": result_bytes(result.stdout)}, {"summary": result_bytes(status.stdout),
            **ledger(out / "state.sqlite", "regulations", "tier3_queue")})


def export_search(work, source):
    out = work / "export"
    run("export-laws", source, "--out", out, "--gzip")
    results = {name: capture(out / name, lines=name != "export_manifest.json")
               for name in ("records.jsonl", "records.jsonl.gz", "export_manifest.json")}
    results.update({p.relative_to(out).as_posix(): capture(p) for p in sorted((out / "html").glob("*"))})
    db = work / "search.sqlite"
    run("search-laws", "build", out / "records.jsonl", "--out", db)
    return results, ledger(db, "chunks", "chunks_fts")


def dataset(work, source):
    out = work / "dataset"
    result = run("build-dataset", out, source.parent, allowed=(0, 1))
    outputs = {"exit status": digest(str(result.returncode).encode()), "summary": result_bytes(result.stdout),
               "index.csv": capture(out / "index.csv", lines=True)}
    for directory in ("pages", "regulations"):
        outputs.update({p.relative_to(out).as_posix(): capture(p, lines=True)
                        for p in sorted((out / directory).glob("*.jsonl.gz"))})
    return outputs


def evaluation(inputs):
    args = [flag for kind in EVALUATION for flag in (
        f"--{kind}", inputs / kind if kind.startswith("tables") else next((inputs / kind).iterdir()))]
    return {"report": result_bytes(run("evaluate-ocr", "--json", *args).stdout)}


def snapshot(out, frozen, manifest, scratch):
    started = time.monotonic()
    listing = load(manifest)
    input_root = frozen / "inputs"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=scratch) as name:
        work = Path(name)
        source = work / "input/regulations"
        source.mkdir(parents=True)
        for key, entry in listing["records"].items():
            data = (frozen / "records" / f"{key}.json").read_bytes()
            if digest(data) != entry["sha256"]:
                raise ValueError(f"Frozen record {key} fails its SHA-256")
            (source / f"{key}.json").write_bytes(data)
        inputs = work / "inputs"
        for name, checksum in listing["inputs"].items():
            data = (input_root / name).read_bytes()
            if digest(data) != checksum:
                raise ValueError(f"Frozen input {name} fails its SHA-256")
            path = inputs / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        plan, status = planning(work, source, inputs, listing)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {name: pool.submit(function, *args) for name, function, args in (
                ("routing", routing, (work, source)), ("export/search", export_search, (work, source)),
                ("dataset", dataset, (work, source)), ("merging", merging, (work, source)),
                ("apply", applying, (source, listing)), ("evaluation", evaluation, (inputs,)),
            )}
            results = {name: future.result() for name, future in jobs.items()}
        results["plan"], results["status"] = plan, status
        results["export"], results["search"] = results.pop("export/search")
        results["merging"], merge_equal = results["merging"]
        out.mkdir(parents=True, exist_ok=True)
        dump(out / "snapshot.json", results)
        stored_bytes = record_hashes(source)
        merged = {name: value for name, value in results["merging"].items() if name.endswith(".json") and name in stored_bytes}
        reapplied = {name: value for name, value in results["apply"].items() if name.endswith(".json")}
        equal = sum(value == digest(b"True") for name, value in results["apply"].items() if name.endswith("equals stored JSON"))
        print(f"Merge: {sum(stored_bytes[key] == value for key, value in merged.items())}/{len(merged)} stored records "
              f"match bytes, {merge_equal}/{len(merged)} match decoded JSON")
        print(f"Apply: {sum(stored_bytes[key] == value for key, value in reapplied.items())}/{len(reapplied)} stored records "
              f"match bytes, {equal}/{len(reapplied)} match decoded JSON")
    print(f"Snapshot in {time.monotonic() - started:.2f}s: {out / 'snapshot.json'}")


def compare(before, after):
    old, new = (load(path / "snapshot.json") for path in (before, after))
    changed = False
    for name in sorted(old.keys() | new.keys()):
        if old.get(name) == new.get(name):
            continue
        changed = True
        first, second = old.get(name, {}), new.get(name, {})
        key = next(key for key in sorted(first.keys() | second.keys()) if first.get(key) != second.get(key))
        a, b = first.get(key), second.get(key)
        if isinstance(a, list) and isinstance(b, list):
            number = next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), min(len(a), len(b)) + 1)
            key = f"{key}, line {number}"
        print(f"{name}: {key}")
    if not changed:
        print("Snapshots match")
    return int(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=LIST)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("select", help="choose and freeze records from saved archive output")
    choose.add_argument("--records-from", type=Path, action="append", default=[],
                        help="additional directory of saved OCR records, such as finished audit excerpts")
    make = commands.add_parser("snapshot", help="capture the current revision's outputs")
    make.add_argument("out", type=Path)
    diff = commands.add_parser("compare", help="show the first difference in each output")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        return compare(args.before, args.after)
    if args.command == "select":
        select(args.archive.resolve(), args.manifest, args.records_from)
    else:
        snapshot(args.out, args.archive / ".work/same-output", args.manifest, args.scratch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
