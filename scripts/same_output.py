"""Freeze OCR inputs and compare the observable output of two revisions.

Run from the repository with uv. Use --archive if dharmasastra-out is not
beside the checkout or under ~/Documents/development. Office records for
select go in .work/same-output/office/ (one tiered-laws local run per engine).
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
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
# Every value the published output can carry for one page and for the owner of one file.
DOUBTS = ("reading_order", "table_rows_disagree_with_page", "table_without_reliable_cells", "text_side_by_side",
          "columns_or_sentences", "figures_without_table", "likely_picture", "image_body_unread",
          "image_body_unverified", "image_body_partly_unread", "other_script", "article_number_skipped",
          "clause_number_skipped", "unreadable_number", "reader_check", "two_readers_disagree_on_a_number",
          "heading_found_by_model")
QUALITIES = ("no_problem_found", "doubtful", "unread")
OUTCOMES = ("belongs_here", "belongs_to_another_law", "covers_several_laws", "cannot_tell")
REASONS = ("no_reading", "another_law_printed_before_this_one", "number_and_year",
           "same_number_and_year_closer_title", "number_and_year_of_a_law_that_shares_the_file",
           "number_and_year_of_another_law", "number_and_year_on_a_later_page", "partial_number_and_title",
           "title_fits_and_no_other_law_claims_it", "another_number_and_year_printed",
           "number_and_year_do_not_match", "no_number_and_year_printed", "titles_of_several_laws_printed")
ROUTES = ("accept_native", "accept_local_ocr", "escalate_hard_page", "review_office")
GROUPS = {"routing": ("routing",), "export": ("export", "search"), "dataset": ("dataset", "outline"),
          "merging": ("merging",), "apply": ("apply",), "evaluation": ("evaluation",), "plan": ("plan", "status"),
          "ocr-local": ("ocr-local",), "ocr-guided": ("ocr-guided",), "ocr-pass": ("ocr-pass",),
          "ocr-mixed": ("ocr-mixed",)}
OCR = {"ocr-local", "ocr-guided", "ocr-pass", "ocr-mixed"}   # the slow groups, which read PDFs with Indra, run only with --with-ocr
DEFAULT = set(GROUPS) - OCR
TARGETS = {
    "tier1_only", "mixed_1_2_queued", "escalate_hard_page",
    "vlm_agree", "vlm_needs_review", "vlm_reject_fallback_to_ocr", "loop_stopped", "token_cap_reached",
    "parsed_vlm_table", "unparsed_vlm_table", "failed_page", "incomplete_missing_or_unsupported",
    "libreoffice", "onlyoffice_x2t", "pdf_facts_v1", "image_body", "former_tier1",
    "second_with_number_disagreement", "second_without_number_disagreement",
    "orientation_indra", "orientation_boxes", "ruled_zero", "ruled_candidate", "reordered_indra",
    "table_links", "column_guide", "old_search_spelling", "other_script", "possible_missed_headings",
    "belongs_to_another_law", "every_file_another_laws", "cannot_tell",
    "rules_router", "indra_tiny_lm",
    "amends_true", "amends_false", "amends_unknown", "native:retry_contrast",
    *(f"doubt:{name}" for name in DOUBTS), *(f"q:{name}" for name in QUALITIES),
    *(f"owner:{name}" for name in OUTCOMES), *(f"ownerwhy:{name}" for name in REASONS),
    *(f"route:{name}" for name in ROUTES),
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
    export = ocr_module("publish.export", "export")
    from idn_dharmasastra_archive.ocr.judge.page import image_body
    from idn_dharmasastra_archive.ocr.structure.reading_order import restore_order

    disagreements = ocr_attr("disagreements", "read.second_reader", "second_reader")
    year_of = ocr_attr("year_of", "record", "sources")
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
                for block in ocr_attr("vlm_blocks", "structure.view", "tiered")(raw[VLM]["text"]) if "<table" in raw[VLM]["text"] else ():
                    if block.get("table"):
                        tags.add("parsed_vlm_table")
                    if block.get("table_warning") == "unparsed_vlm_table":
                        tags.add("unparsed_vlm_table")
            if FACTS in page:
                tags.add(FACTS)
                if image_body(page):
                    tags.add("image_body")
            if key in audit and {"poppler", INDRA} <= raw.keys() and VLM not in raw:
                former.append(key)
                tags.add("former_tier1")
            if second := page.get("second_reading"):
                if page["selected_engine"] == INDRA and raw[INDRA].get("lines"):
                    different = disagreements(raw[INDRA]["lines"], second["lines"])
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
                    scripts = ocr_attr("scripts", "structure.text", "dataset_text")(Counter(text))
                    if scripts and scripts[0] != "LATIN":
                        tags.add("other_script")
    return tags, former, gpu


def published_evidence(path):
    """Measure dataset paths on the chosen record with the shipped heading model."""
    dataset = ocr_module("publish.dataset", "dataset")
    from idn_dharmasastra_archive.ocr.structure import heading_model

    record = load(path)
    facts = dataset.facts_of(*ocr_attr("scope", "publish.dataset", "dataset", "dataset_text")(record)).get(record["bpk_id"])
    try:
        _, pages = ocr_attr("build", "publish.dataset", "dataset", "dataset_text")(record, facts, model=heading_model.packaged())
    except ocr_attr("LostCharacters", "structure.text", "dataset_text"):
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
    amends = ocr_attr("amends", "publish.dataset", "dataset", "dataset_text")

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


def published_tags(path):
    """What the dataset publishes from one record: page doubts and qualities, owner verdicts, build errors."""
    dataset = ocr_module("publish.dataset", "dataset")
    from idn_dharmasastra_archive.ocr.structure import heading_model
    from idn_dharmasastra_archive.ocr.judge import file_owner

    owners = file_owner.Known.load(dataset.MAPPING)
    row = dataset.build_one(path, "", None, owners, model=heading_model.packaged(), in_structure=False)
    outline = dataset.build_one(path, "", None, owners, model=heading_model.packaged(), in_structure=True)
    tags = set()
    if row[2]:
        return {"lost_characters" if re.search(r"\S+ page \d+: ", row[2]) else "build_error"}
    for result in (row, outline):
        for line in gzip.decompress(result[6]).decode().splitlines():
            page = json.loads(line)
            tags |= {f"q:{page['quality']}", *(f"doubt:{doubt}" for doubt in page["doubts"])}
        for line in gzip.decompress(result[5]).decode().splitlines():
            regulation = json.loads(line)
            for file in regulation["files"] + regulation.get("files_of_other_laws", []):
                if verdict := file.get("owner"):
                    tags |= {f"owner:{verdict['outcome']}", f"ownerwhy:{verdict['reason']}"}
    return tags


def describe(path, bpk_id, audit):
    from idn_dharmasastra_archive import facts
    dataset = ocr_module("publish.dataset", "dataset")

    record = load(path)
    tags, former, queued = classify(record, audit, TARGETS)
    for file in record["files"]:
        for page in file["pages"]:
            if (route := (page.get("quality") or {}).get("route")) in ROUTES:
                tags.add(f"route:{route}")
            if INDRA in page["candidates"] and "poppler" in page["candidates"]:
                route = ocr_attr("native_quality", "judge.native", "tiered")(page["candidates"]["poppler"]["text"], year_of_file(file["id"]),
                                              page["raster_axis_coverage"])["route"]
                tags.add(f"native:{route}")
    if any("indra_tiny_lm" in page["candidates"] for file in record["files"] for page in file["pages"]):
        tags.add("indra_tiny_lm")
    known = dataset.facts_of(*ocr_attr("scope", "publish.dataset", "dataset", "dataset_text")(record)).get(record["bpk_id"])
    if known is not None:
        tags.add({True: "amends_true", False: "amends_false", None: "amends_unknown"}[ocr_attr("amends", "publish.dataset", "dataset", "dataset_text")(known)])
    return tags | published_tags(path), former, queued


def year_of_file(file_id):
    return ocr_attr("year_of", "record", "sources")(file_id)


def freeze(archive, manifest, paths, made=None):
    """Add records to the frozen set: real ones by path, made ones as (parent key, recipe, arguments)."""
    listing = load(manifest)
    frozen = archive / ".work/same-output"
    records = frozen / "records"
    _, audited = trial_evidence(archive)
    entries = [(path, None) for path in paths] + [(None, item) for item in made or ()]
    for key in listing["records"] if not entries else ():   # nothing new: measure the frozen records again
        data = (records / f"{key}.json").read_bytes()
        tags, former, queued = describe(records / f"{key}.json", int(key), audited[int(key)])
        old = set(listing["records"][key]["covers"])
        listing["records"][key].update(covers=sorted((tags | old) & TARGETS), former_tier1_pages=former)
        listing["gpu_pages"] = sorted(set(listing["gpu_pages"]) | set(queued[:2]))
    for path, item in entries:
        if item:
            parent, recipe, arguments, key = item
            source = Path(parent) if parent.endswith(".json") else records / f"{parent}.json"
            record = RECIPES[recipe](load(source), **arguments)
            parent = (source.relative_to(archive) if source.is_relative_to(archive) else source).as_posix() \
                if parent.endswith(".json") else parent
            data = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()
            origin = {"made": {"from": parent, "recipe": recipe, "arguments": arguments}}
            key = str(key)
        else:
            data, key = path.read_bytes(), path.stem
            origin = {"source": (path.relative_to(archive) if path.is_relative_to(archive) else path).as_posix()}
        target = records / f"{key}.json"
        target.write_bytes(data)
        tags, former, queued = describe(target, int(key), audited[int(key)])
        listing["records"][key] = {**origin, "sha256": digest(data), "covers": sorted(tags & TARGETS),
                                    "former_tier1_pages": former}
        listing["gpu_pages"] = sorted(set(listing["gpu_pages"]) | set(queued[:2]) | {
            f"{file['id']}:p{page['page']}" for file in load(target)["files"] for page in file["pages"]
            if page["status"] == "failed"})   # the list may name a page that no reader could read
    coverage = {tag for entry in listing["records"].values() for tag in entry["covers"]}
    listing["uncovered"] = sorted(TARGETS - coverage)
    listing["records"] = dict(sorted(listing["records"].items(), key=lambda item: int(item[0])))
    dump(manifest, listing)
    print(f"{len(listing['records'])} records. Uncovered: {', '.join(listing['uncovered'])}")


def freeze_ocr(archive, manifest, native, scan, reread, lm, lm_sha256):
    """Freeze three PDFs from the source cache, their mapping files and the guided reading's model."""
    listing = load(manifest)
    target = archive / ".work/same-output/ocr"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    held = {case["file_id"] for case in load(HELD)["cases"]}
    files, names = {}, {}
    for kind, path in (("native", native), ("scan", scan), ("reread", reread)):
        if path.stem in held:
            raise ValueError(f"{path.stem} is one of the held-out pages")
        mapping, = ROOT.glob(f"data/mapping/*/*/{path.stem}.yaml")
        data = path.read_bytes()
        if f"sha256: {digest(data)}" not in mapping.read_text(encoding="utf-8"):
            raise ValueError(f"{path} is not the original that {mapping} names")
        names[kind] = path.stem
        for name, content in ((path.name, data), (mapping.name, mapping.read_bytes())):
            (target / name).write_bytes(content)
            files[name] = digest(content)
    data = lm.read_bytes()
    if digest(data) != lm_sha256:
        raise ValueError("the model does not match --lm-sha256")
    (target / lm.name).write_bytes(data)
    files[lm.name] = lm_sha256
    listing["ocr"] = {**names, "lm": lm.name, "files": dict(sorted(files.items()))}
    dump(manifest, listing)
    print(f"Froze {len(files)} files in {target}")


def renumbered(record, bpk_id, file_id=None):
    """The same pages under a new BPK id and file id, so that no two frozen records share a page key."""
    import re

    old = record["files"][0]["id"]
    if bpk_id == record["bpk_id"] and file_id is None:
        return copy.deepcopy(record)
    new = file_id or re.sub(r"_(\d+)_(\d{4})", lambda m: f"_{int(m[1]) + bpk_id}_{m[2]}", old, count=1)
    text = json.dumps(record, ensure_ascii=False).replace(old, new)
    record = json.loads(text)
    record["bpk_id"] = bpk_id
    for file in record["files"]:
        file["bpk_id"] = bpk_id
    return record


def refreshed(record):
    for file in record["files"]:
        ocr_attr("annotate", "structure.view", "tiered")(file)
    ocr_attr("summarize", "convert", "tiered")(record)
    return record


def page_where(record, test):
    for file in record["files"]:
        for page in file["pages"]:
            if test(page):
                return file, page
    raise ValueError("no page fits")


def made_failed_page(record, bpk_id):
    """A page that no engine could read, as route_file leaves it."""
    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: page["selected_engine"] == INDRA)
    page["candidates"].pop(INDRA)
    page.update(tier=2, selected_engine=None, status="failed", quality=None)
    file["errors"] = [f"page {page['page']}: no reading"]
    return refreshed(record)


def made_unparsed_vlm_table(record, bpk_id):
    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: VLM in page["candidates"])
    page["candidates"][VLM]["text"] += "\n<table><tr></tr></table>\n"
    return refreshed(record)


def made_loop_stopped(record, bpk_id):
    """A VLM page whose read was cut by the runner's loop stop; the guard is run again as merge does."""
    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: VLM in page["candidates"])
    ocr_attr("merge_page", "convert", "tiered")(page, page["candidates"][VLM]["text"], False, True)
    return refreshed(record)


def made_second_engine(record, bpk_id):
    """An extra reading under the name the guided reader will use; the base code only keeps it."""
    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: INDRA in page["candidates"])
    page["candidates"]["indra_tiny_lm"] = {**copy.deepcopy(page["candidates"][INDRA]), "edits": [], "model_sha256": "0" * 64}
    return refreshed(record)


def made_vlm_text(record, bpk_id, mode):
    """A VLM page that fails the cross-check in one more way; the guard is run again as merge does."""
    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: VLM in page["candidates"] and len(page["candidates"][VLM]["text"]) > 400)
    text = page["candidates"][VLM]["text"]
    line = next(line for line in text.splitlines() if len(line.split()) > 3)
    text = {"loop": text + ("\n" + line) * 12, "short": " ".join(text.split()[:8]),
            "third": " ".join(text.split()[: len(text.split()) * 35 // 100]), "long": text + "\n" + text + "\n" + text,
            "english": text + "\nThis page shows the table of provisions that is printed in the image above.",
            "marker": "![image](a.png) ![image](b.png)", "figure": "![image](a.png) ![image](b.png)", "partial": text + "\n" + " ".join(text.split()[:12])}[mode]
    if mode == "figure":   # a page of pictures only: Indra read no word either, so only the markers are left to judge
        page["candidates"]["indra_tiny"]["lines"] = []
    ocr_attr("merge_page", "convert", "tiered")(page, text, False)
    return refreshed(record)


def made_two_part_id(record, bpk_id):
    """A record whose file is the first of one part in two, as BPK ids of split files print (name_1_2021_1_1)."""
    return renumbered(record, bpk_id, record["files"][0]["id"] + "_1_1")


def made_ink_out(record, bpk_id, share):
    """An image-body page that Indra read, with the given share of its original ink still outside text boxes."""
    from idn_dharmasastra_archive.ocr.judge.page import image_body

    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: image_body(page) and page["selected_engine"] == INDRA)
    page[FACTS]["ink_out"] = round(page[FACTS]["ink_layer"] * share, 4)
    return record


def made_stale_headings(record, bpk_id):
    """A record that still holds the view-only note of a heading run (old files did)."""
    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: page["blocks"] and VLM in page["candidates"])
    page["possible_missed_headings"] = [{"line": 0, "text": "stale", "kind": "pasal"}]
    return record


def made_boxes_orientation(record, bpk_id):
    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: page.get("orientation", {}).get("by") == INDRA_BY)
    page["orientation"]["by"] = "boxes"
    return record


def made_image_body_poppler(record, bpk_id):
    """A page that the facts show to be an image, still read from the text layer (before records-pass reroutes it)."""
    from idn_dharmasastra_archive.ocr.judge.page import image_body

    record = renumbered(record, bpk_id)
    file, page = page_where(record, lambda page: image_body(page) and "poppler" in page["candidates"])
    page["candidates"].pop(INDRA, None)
    page.update(tier=1, status="auto_accepted", selected_engine="poppler")
    return refreshed(record)


def made_rehomed(record, bpk_id):
    """The pages of another law's record under a BPK id whose facts the repository holds, with its mapped file."""
    import yaml

    mapped = next(yaml.safe_load(path.read_text()) for path in (ROOT / "data/mapping").rglob("*.yaml")
                  if f"bpk_id: {bpk_id}\n" in path.read_text())
    record = renumbered(record, bpk_id, mapped["id"])
    for file in record["files"]:
        file.update({key: mapped[key] for key in ("archive_url", "bpk_detail_url", "bpk_url", "sha256") if key in mapped},
                    bpk_filename=mapped["bpk_filename"])
        for page in file["pages"]:
            page["source_url"] = f"{mapped['archive_url']}#page={page['page']}"
    return record


def made_title_page(record, bpk_id, mode):
    """The head of page 1 replaced by the title lines a shared file prints, for the file owner's three rarer cases.

    ``before``: the other law's number and year as a title, this law's inside a sentence; ``several``: both as titles;
    ``other``: a third number and year as the only title."""
    dataset = ocr_module("publish.dataset", "dataset")
    from idn_dharmasastra_archive.ocr.judge import file_owner

    known = file_owner.Known.load(dataset.MAPPING)
    record = renumbered(record, bpk_id)
    law, file = known.laws[bpk_id], record["files"][0]
    other = known.laws[next(iter(known.by_sha[file["sha256"]] - {bpk_id}))]
    head = {"before": f"NOMOR {other.number} TAHUN {other.year}\nTENTANG\nKETENTUAN UMUM\n"
                      f"sebagaimana diubah dengan nomor {law.number} tahun {law.year}\n",
            "several": f"NOMOR {other.number} TAHUN {other.year}\nNOMOR {law.number} TAHUN {law.year}\nTENTANG\nKETENTUAN UMUM\n",
            "other": "NOMOR 99 TAHUN 1998\nTENTANG\nKETENTUAN LAIN\n"}[mode]
    for candidate in file["pages"][0]["candidates"].values():
        for key in ("text", "markdown"):
            if key in candidate:
                candidate[key] = head
        candidate.pop("lines", None)
        candidate.pop("blocks", None)
    return refreshed(record)


def made_pages(record, bpk_id, keep):
    """A few pages of a long record, as the record of a short law."""
    record = renumbered(record, bpk_id)
    record["files"][0]["pages"] = [page for page in record["files"][0]["pages"] if page["page"] in keep]
    return refreshed(record)


INDRA_BY = "indra"
RECIPES = {
    "title_page": made_title_page, "pages": made_pages, "vlm_text": made_vlm_text, "two_part_id": made_two_part_id,
    "ink_out": made_ink_out, "stale_headings": made_stale_headings,
    "failed_page": made_failed_page, "unparsed_vlm_table": made_unparsed_vlm_table, "loop_stopped": made_loop_stopped,
    "indra_tiny_lm": made_second_engine, "orientation_boxes": made_boxes_orientation,
    "image_body_unread": made_image_body_poppler, "rehomed": made_rehomed,
}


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


def ocr_attr(name, *names):
    """A function the check calls, from the first of the modules that has it: its new home or its old one."""
    for module in names:
        try:
            found = ocr_module(module)
        except ImportError:
            continue
        if hasattr(found, name):
            return getattr(found, name)
    raise ImportError(f"No OCR module among {names} has {name}")


def undo_apply(record, former, gpu):
    outcome = {}
    for file in record["files"]:
        got = {"indra": {}, "guided": {}, "ruled": {}, "png": set(), "facts": {}, "second": {}, "mixed": {}, "orientation": {},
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
    apply_outcome = ocr_attr("apply_outcome", "convert", "records_pass")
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
    built = work / "export-dataset"
    run("build-dataset", built, source.parent, allowed=(0, 1))
    out = work / "export"
    run("export-laws", built, "--out", out)
    results = {name: capture(out / name, lines=name != "export_manifest.json")
               for name in ("records.jsonl.gz", "export_manifest.json")}
    db = work / "search.sqlite"
    run("search-laws", "build", out / "records.jsonl.gz", "--out", db)
    return results, {**ledger(db, "chunks", "chunks_fts"), **queries(out / "records.jsonl.gz", db)}


def queries(records, db):
    """Search the built index with words and filters taken from the records themselves."""
    with gzip.open(records, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    words = Counter(word for row in rows for word in row["text"].lower().split() if word.isalpha() and len(word) > 5)
    common = [word for word, _ in words.most_common(6)]
    first = rows[len(rows) // 2]
    runs = [[common[0]], [" ".join(common[:2])], ["--raw-fts", " OR ".join(common[2:4])], [common[4], "--json"],
            [common[0], "--bpk-id", str(first["bpk_id"])], [common[1], "--tahun", str(first["tahun"])],
            [common[0], "--min-year", "1950", "--max-year", "2030", "--limit", "3"],
            [common[0], "--jenis", first["jenis"], "--json"]]
    runs += [[common[0], "--kind", kind, "--json"] for kind in sorted({row["kind"] for row in rows})]
    runs += [[common[1], "--min-quality", quality, "--json"] for quality in ("no_problem_found", "doubtful")]
    found = {}
    for number, extra in enumerate(runs):
        result = run("search-laws", "query", db, extra[0], *extra[1:], allowed=(0, 2))
        found[f"query {number}"] = digest(result.stdout + b"\0" + str(result.returncode).encode())
    return found


def dataset_outputs(out, result):
    outputs = {"exit status": digest(str(result.returncode).encode()), "summary": result_bytes(result.stdout),
               "index.csv": capture(out / "index.csv", lines=True)}
    for directory in ("pages", "regulations"):
        outputs.update({p.relative_to(out).as_posix(): capture(p, lines=True)
                        for p in sorted((out / directory).glob("*.jsonl.gz"))})
    return outputs


def dataset(work, source, manifest):
    out = work / "dataset"
    outputs = dataset_outputs(out, run("build-dataset", out, source.parent, allowed=(0, 1)))
    # The model's lines as nodes of the structure belong to the pages that have such lines.
    chosen = work / "outline-input/regulations"
    chosen.mkdir(parents=True)
    for key, entry in manifest["records"].items():
        if "possible_missed_headings" in entry["covers"]:
            shutil.copy(source / f"{key}.json", chosen)
    out = work / "outline"
    return outputs, dataset_outputs(out, run("build-dataset", out, chosen.parent, "--headings-in-structure", allowed=(0, 1)))


def zip_members(path):
    """What a bundle holds, by member name: the bytes of each, so a PNG that changes is seen."""
    with zipfile.ZipFile(path) as bundle:
        return {name: digest(bundle.read(name)) for name in sorted(bundle.namelist())}


def converted(out):
    """A tiered-laws output directory: its records, queue and ledger."""
    return {**record_hashes(out / "regulations"), "queue": capture(out / "tier3_queue.json", lines=True),
            **ledger(out / "state.sqlite", "regulations", "tier3_queue")}


def freeze_early(archive, manifest, path):
    """Add a PDF of a law before 1986 (the mixed reader's) to the frozen OCR inputs, beside the others."""
    listing = load(manifest)
    target = archive / ".work/same-output/ocr"
    if path.stem in {case["file_id"] for case in load(HELD)["cases"]}:
        raise ValueError(f"{path.stem} is one of the held-out pages")
    mapping, = ROOT.glob(f"data/mapping/*/*/{path.stem}.yaml")
    data = path.read_bytes()
    if f"sha256: {digest(data)}" not in mapping.read_text(encoding="utf-8"):
        raise ValueError(f"{path} is not the original that {mapping} names")
    for name, content in ((path.name, data), (mapping.name, mapping.read_bytes())):
        (target / name).write_bytes(content)
        listing["ocr"]["files"][name] = digest(content)
    listing["ocr"]["files"] = dict(sorted(listing["ocr"]["files"].items()))
    listing["ocr"]["early"] = path.stem
    dump(manifest, listing)
    print(f"Added {path.stem} to the frozen OCR inputs")


def readers(work, frozen, listing, name):
    """The frozen PDFs, mappings and model of ``--with-ocr`` copied under ``work / name``: the mapping files of
    the three PDFs, the options of the guided reading and the common ones of ``tiered-laws local``."""
    spec, scratch = listing["ocr"], work / name
    for file, checksum in spec["files"].items():
        data = (frozen / "ocr" / file).read_bytes()
        if digest(data) != checksum:
            raise ValueError(f"Frozen OCR input {file} fails its SHA-256")
        target = scratch / ("mapping" if file.endswith(".yaml") else "models" if file.endswith(".npz") else "pdfs") / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if file.endswith(".pdf"):   # the layout of a source cache, for records-pass
            cached = scratch / "cache" / checksum / file
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(data)
    mappings = {kind: scratch / "mapping" / f"{spec[kind]}.yaml" for kind in ("native", "scan", "reread")}
    lm = scratch / "models" / spec["lm"]
    return (scratch, mappings, ("--lm-model", lm, "--lm-sha256", spec["files"][spec["lm"]]),
            ("--local-dir", scratch / "pdfs", "--workers", 1, "--cores", 2))


def reading_local(work, frozen, listing, inputs):
    """``tiered-laws local`` on the three frozen PDFs, with the Tier 3 bundle."""
    scratch, mappings, _, common = readers(work, frozen, listing, "ocr-local")
    run("tiered-laws", "local", *mappings.values(), "--out", scratch / "out", *common,
        "--export-tier3-bundle", scratch / "bundle.zip")
    return {"ocr-local": {**converted(scratch / "out"), "bundle": zip_members(scratch / "bundle.zip")}}


def reading_guided(work, frozen, listing, inputs):
    """``tiered-laws local`` with the guided reading on the scan and on the PDF that records-pass rereads."""
    scratch, mappings, lm_options, common = readers(work, frozen, listing, "ocr-guided")
    run("tiered-laws", "local", mappings["scan"], mappings["reread"], "--out", scratch / "out", *common, *lm_options)
    return {"ocr-guided": converted(scratch / "out")}


def bpk_of(mapping):
    import re
    return int(re.search(r"(?m)^bpk_id: (\d+)$", mapping.read_text(encoding="utf-8"))[1])


def former_tier1(path):
    """Make the first page of a record that Tier 2 accepted look as a Tier 1 page did before Indra read it, as the
    records of ``undo_apply`` do, so that records-pass has an Indra reading to make, with the language model."""
    record = load(path)
    for file in record["files"]:
        for page in file["pages"]:
            if page["tier"] == 2 and page["status"] == "auto_accepted" and INDRA in page["candidates"]:
                page["candidates"].pop(INDRA)
                page.update(tier=1, status="auto_accepted", selected_engine="poppler")
                path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return
    raise ValueError(f"{path.name} has no page that Tier 2 accepted")


def reading_pass(work, frozen, listing, inputs):
    """``records-pass`` with the second reader and the language model on the output of ``local``: one page of the
    third PDF has lost its Indra reading, so the pass makes it (guided); the other pages Tier 2 accepted get a second
    reading."""
    scratch, mappings, lm_options, common = readers(work, frozen, listing, "ocr-pass")
    scan = scratch / "pass"
    run("tiered-laws", "local", *mappings.values(), "--out", scan / "corpus", *common)
    former_tier1(scan / "corpus/regulations" / f"{bpk_of(mappings['reread'])}.json")
    for ledger_file in (scan / "corpus").glob("state.sqlite*"):
        ledger_file.unlink()   # the edited record is not what the ledger saw, so the ledger is built again
    run("tiered-laws", "status", scan / "corpus", "--json")
    model = inputs / "second-reader.onnx"
    run("records-pass", "--scan", scan, "--work", scratch / "work", "--source-cache", scratch / "cache",
        "--gpu-pages", scan / "corpus/tier3_queue.json", *lm_options,
        *(("--second-model", model) if model.exists() else ("--no-second-reading",)))
    renders = {path.name: zip_members(path) for path in sorted((scan / "records-pass/gpu-bundles").glob("*.zip"))}
    return {"ocr-pass": {**converted(scan / "corpus"), **{f"gpu {name}": members for name, members in renders.items()}}}


def reading_mixed(work, frozen, listing, inputs):
    """``tiered-laws local`` with the guided reading on the early law, then ``records-pass --mixed``: the page of a law
    before 1986 that Indra read gets its mixed reading, settled by the second reader."""
    scratch, _, lm_options, common = readers(work, frozen, listing, "ocr-mixed")
    model = inputs / "second-reader.onnx"
    if not model.exists():
        raise ValueError("the mixed reading needs the second reader's model among the inputs")
    scan = scratch / "pass"
    run("tiered-laws", "local", scratch / "mapping" / f"{listing['ocr']['early']}.yaml", "--out", scan / "corpus", *common,
        *lm_options)
    run("tiered-laws", "status", scan / "corpus", "--json")
    run("records-pass", "--scan", scan, "--work", scratch / "work", "--source-cache", scratch / "cache", *lm_options,
        "--second-model", model, "--mixed")
    return {"ocr-mixed": converted(scan / "corpus")}


def evaluation(inputs):
    args = [flag for kind in EVALUATION for flag in (
        f"--{kind}", inputs / kind if kind.startswith("tables") else next((inputs / kind).iterdir()))]
    report = run("evaluate-ocr", "--json", *args)
    saved = inputs / "report.json"
    saved.write_bytes(report.stdout)
    return {"report": result_bytes(report.stdout), "summary": result_bytes(run("evaluate-ocr", *args).stdout),
            "changes": result_bytes(run("evaluate-ocr", "--baseline", saved, *args).stdout)}


def snapshot(out, frozen, manifest, scratch, only=None, with_ocr=False):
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
        chosen = set(only or DEFAULT) | (OCR if with_ocr else set())
        results = {}
        if "plan" in chosen:
            results["plan"], results["status"] = planning(work, source, inputs, listing)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {name: pool.submit(function, *args) for name, function, args in (
                ("ocr-local", reading_local, (work, frozen, listing, inputs)),
                ("ocr-guided", reading_guided, (work, frozen, listing, inputs)),
                ("ocr-pass", reading_pass, (work, frozen, listing, inputs)),
                ("ocr-mixed", reading_mixed, (work, frozen, listing, inputs)),
                ("export", export_search, (work, source)), ("dataset", dataset, (work, source, listing)),
                ("routing", routing, (work, source)), ("merging", merging, (work, source)),
                ("apply", applying, (source, listing)), ("evaluation", evaluation, (inputs,)),
            ) if name in chosen}
            done = {name: future.result() for name, future in jobs.items()}
        for name in OCR & done.keys():
            results.update(done.pop(name))
        if "export" in done:
            results["export"], results["search"] = done.pop("export")
        if "dataset" in done:
            results["dataset"], results["outline"] = done.pop("dataset")
        merge_equal = 0
        if "merging" in done:
            results["merging"], merge_equal = done.pop("merging")
        results.update(done)
        out.mkdir(parents=True, exist_ok=True)
        dump(out / "snapshot.json", results)
        if not DEFAULT <= chosen:
            print(f"Snapshot of {', '.join(sorted(chosen))} in {time.monotonic() - started:.2f}s: {out / 'snapshot.json'}")
            return
        stored_bytes = record_hashes(source)
        merged = {name: value for name, value in results["merging"].items() if name.endswith(".json") and name in stored_bytes}
        reapplied = {name: value for name, value in results["apply"].items() if name.endswith(".json")}
        equal = sum(value == digest(b"True") for name, value in results["apply"].items() if name.endswith("equals stored JSON"))
        print(f"Merge: {sum(stored_bytes[key] == value for key, value in merged.items())}/{len(merged)} stored records "
              f"match bytes, {merge_equal}/{len(merged)} match decoded JSON")
        print(f"Apply: {sum(stored_bytes[key] == value for key, value in reapplied.items())}/{len(reapplied)} stored records "
              f"match bytes, {equal}/{len(reapplied)} match decoded JSON")
    print(f"Snapshot in {time.monotonic() - started:.2f}s: {out / 'snapshot.json'}")


def compare(before, after, only=None):
    old, new = (load(path / "snapshot.json") for path in (before, after))
    changed = False
    names = {name for group in only or DEFAULT for name in GROUPS[group]}
    if only is None:   # the slow outputs count only when both snapshots have them
        names |= OCR & old.keys() & new.keys()
    for name in sorted((old.keys() | new.keys()) & names):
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
    make.add_argument("--only", help=f"comma-separated outputs to capture, from {', '.join(GROUPS)}")
    make.add_argument("--with-ocr", action="store_true",
                      help="also run the readers on the frozen PDFs (slow): tiered-laws local, with and without the "
                           "guided reading, and records-pass with the second reader and the language model, "
                           "and with the mixed reader on a law before 1986")
    pdfs = commands.add_parser("ocr-inputs", help="freeze the PDFs, their mappings and the guided model of --with-ocr")
    pdfs.add_argument("native", type=Path, help="a born-digital PDF with a table")
    pdfs.add_argument("scan", type=Path, help="a scanned PDF")
    pdfs.add_argument("reread", type=Path, help="a PDF with a page that Tier 2 accepts and that has numbers")
    pdfs.add_argument("lm", type=Path, help="the guided reading's model (.npz)")
    pdfs.add_argument("--lm-sha256", required=True)
    early = commands.add_parser("ocr-early", help="add a PDF of a law before 1986 to the frozen inputs of --with-ocr")
    early.add_argument("early", type=Path, help="a scanned law before 1986 that Tier 2 reads as Indonesian")
    more = commands.add_parser("add", help="freeze more stored records and list what they cover")
    more.add_argument("records", type=Path, nargs="*")
    make_one = commands.add_parser("make", help="freeze a record made from a frozen one by a recipe")
    make_one.add_argument("parent")
    make_one.add_argument("recipe", choices=sorted(RECIPES))
    make_one.add_argument("bpk_id", type=int)
    make_one.add_argument("--arg", action="append", default=[], metavar="NAME=JSON", help="more recipe arguments")
    diff = commands.add_parser("compare", help="show the first difference in each output")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    diff.add_argument("--only", help="compare only these outputs")
    args = parser.parse_args()
    if args.command == "compare":
        return compare(args.before, args.after, args.only and args.only.split(","))
    if args.command == "add":
        freeze(args.archive.resolve(), args.manifest, [path.resolve() for path in args.records])
    elif args.command == "make":
        freeze(args.archive.resolve(), args.manifest, [],
               [(args.parent, args.recipe, {"bpk_id": args.bpk_id,
                                            **{name: json.loads(value) for name, value in map(
                                                lambda item: item.split("=", 1), args.arg)}}, args.bpk_id)])
    elif args.command == "ocr-inputs":
        freeze_ocr(args.archive.resolve(), args.manifest, args.native, args.scan, args.reread, args.lm, args.lm_sha256)
    elif args.command == "ocr-early":
        freeze_early(args.archive.resolve(), args.manifest, args.early)
    elif args.command == "select":
        select(args.archive.resolve(), args.manifest, args.records_from)
    else:
        snapshot(args.out, args.archive / ".work/same-output", args.manifest, args.scratch,
                 args.only and args.only.split(","), args.with_ocr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
