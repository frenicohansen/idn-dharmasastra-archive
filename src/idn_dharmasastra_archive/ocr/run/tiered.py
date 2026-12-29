"""Three-tier conversion of mapped regulations into canonical page records.

Tier 1 takes born-digital pages from Poppler. Tier 2 reads scanned or suspect
pages with Indra tiny. Pages the quality router rejects are queued for Tier 3,
a vision-language model run elsewhere, and merged back after a cross-check.

Every engine's raw reading stays under ``candidates``; ``selected_engine`` only
says which one the reading view was built from. ``auto_accepted`` means no
automatic check objected, not that a person verified the text.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from ..convert import convert_group, merge_record, reroute_record
from ..judge.ocr_router import load_packaged_router
from ..read import indra_worker
from ..read.indra_worker import IndraPool
from ..read.poppler import POPPLER_TOOLS, capture
from ..record import INDRA_VERSION, VLM, conversion_header, iter_records, reusable, write_record
from ..sources import select_mappings
from .state import StateStore, export_bundle, write_queue


def reuse(store: StateStore, header: dict, entries: list[dict], path: Path) -> tuple[str, dict] | None:
    """Status and summary of an earlier complete record. The ledger answers without opening the file."""
    hit, status, summary = store.check_reusable(header["bpk_id"], header, entries, path)
    if hit:
        return status, summary
    record = reusable(path, header, entries) if path.is_file() else None
    if record is None:
        return None
    store.upsert_regulation(record)
    return record["status"], record["tier_summary"]


def local(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    for tool in POPPLER_TOOLS:
        if not shutil.which(tool):
            parser.error(f"Poppler's {tool} is required")
    indra = args.indra or shutil.which("indra-ocr")
    args.indra_command = [indra] if indra else ["uvx", "--from", f"indra-ocr=={INDRA_VERSION}", "indra-ocr"]
    paths = list(args.mappings)
    try:
        if args.mapping_list:
            paths.extend(Path(line.strip()) for line in
                         args.mapping_list.read_text(encoding="utf-8").splitlines() if line.strip())
        if not paths:
            parser.error("supply mapping YAMLs or --mapping-list")
        groups = select_mappings(paths)
        version = capture([*args.indra_command, "--version"], timeout=120).strip()
        model = load_packaged_router()
    except (OSError, ValueError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if version != f"indra-ocr {INDRA_VERSION}":
        parser.error(f"Indra {INDRA_VERSION} is required, found {version!r}")
    (args.out / "regulations").mkdir(parents=True, exist_ok=True)

    store = StateStore(args.out)
    try:
        store.ensure_bootstrapped()
        incomplete, todo = False, []
        for bpk_id, entries in sorted(groups.items()):
            header = conversion_header(bpk_id, version)
            path = args.out / "regulations" / f"{bpk_id}.json"
            hit = reuse(store, header, entries, path) if args.resume else None
            if hit is None:
                todo.append((header, entries))
                continue
            print(f"{path}  {hit[0]}  {hit[1]}", file=sys.stderr)
            incomplete |= hit[0] == "incomplete"

        # Warm workers need uv to supply Indra. A custom --indra executable or a missing uv keeps the CLI.
        lm_model = getattr(args, "lm_model", None)
        if lm_model is not None:
            if args.indra or not shutil.which("uv"):
                parser.error("--lm-model needs the warm workers: uv, and no --indra")
            try:
                args.lm_sha256 = indra_worker.verify_lm_file(lm_model, args.lm_sha256)
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
        args.indra_pool = None
        if todo and not args.indra and shutil.which("uv"):
            worker_cmd = [
                "uv", "run", "--no-project", "--with", f"indra-ocr=={INDRA_VERSION}", "python",
                str(Path(indra_worker.__file__)), "--threads", str(args.cores),
            ]
            if lm_model is not None:
                worker_cmd += ["--lm-model", str(lm_model.resolve()), "--lm-sha256", args.lm_sha256]
            args.indra_pool = IndraPool(worker_cmd, args.workers, args.timeout)
        try:
            with ThreadPoolExecutor(args.workers) as pool:
                futures = [pool.submit(convert_group, header, entries, args, model) for header, entries in todo]
                for future in as_completed(futures):
                    path, record = future.result()
                    store.upsert_regulation(record)
                    print(f"{path}  {record['status']}  {record['tier_summary']}", file=sys.stderr)
                    incomplete |= record["status"] == "incomplete"
        finally:
            if args.indra_pool:
                args.indra_pool.close()

        queue = write_queue(args.out, store)
        print(f"Tier 3 queue: {len(queue)} pages", file=sys.stderr)
        if args.export_tier3_bundle:
            chosen = queue
            if args.jenis or args.max_year is not None:
                chosen = store.queued_entries(jenis=args.jenis, max_year=args.max_year)
            count = export_bundle(args.export_tier3_bundle, chosen, args)
            print(f"{args.export_tier3_bundle}  {count} pages", file=sys.stderr)
    finally:
        store.close()
    return int(incomplete)


def merge_records(out: Path, store: StateStore, predictions: dict[str, str], capped: set[str],
                  done: set[int], looped: frozenset[str] = frozenset()) -> int:
    """Merge into the regulations the ledger names, skipping ones already handled."""
    merged = 0
    for bpk_id in sorted(store.bpk_ids_for_page_keys(predictions) - done):
        path = out / "regulations" / f"{bpk_id}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        merged += merge_record(record, predictions, capped, looped)
        write_record(path, record)
        store.upsert_regulation(record)
        done.add(bpk_id)
    return merged


def merge_vlm(out: Path, predictions: dict[str, str], capped: set[str],
              looped: frozenset[str] = frozenset()) -> int:
    store = StateStore(out)
    try:
        store.ensure_bootstrapped()
        done: set[int] = set()
        merged = merge_records(out, store, predictions, capped, done, looped)
        if merged < len(predictions) and store.sync_untracked():
            merged += merge_records(out, store, predictions, capped, done, looped)
        write_queue(out, store)
    finally:
        store.close()
    return merged


def reroute(out: Path, dry_run: bool = False) -> dict:
    """Re-assess every saved page without Poppler or Indra, so a router change shows in seconds.

    Pages with a merged VLM reading and failed pages stay as saved. A dry run writes nothing.
    """
    model = load_packaged_router()
    store = None if dry_run else StateStore(out)
    tiers = ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")
    counted = ("dequeued_pages", "newly_queued_pages", "preserved_vlm_pages", "needs_ocr_pages")
    totals, before, after = Counter(), Counter(), Counter()
    try:
        if store:
            store.ensure_bootstrapped()
        for record in iter_records(out):
            totals["regulations"] += 1
            before.update({key: record["tier_summary"][key] for key in tiers})
            stats = reroute_record(record, model)
            if stats["changed_pages"]:
                totals["updated_regulations"] += 1
                if store:
                    write_record(out / "regulations" / f"{record['bpk_id']}.json", record)
                    store.upsert_regulation(record)
            after.update({key: record["tier_summary"][key] for key in tiers})
            totals.update({key: stats[key] for key in counted})
        if store:
            write_queue(out, store)
    finally:
        if store:
            store.close()
    return {"regulations": totals["regulations"], "updated_regulations": totals["updated_regulations"],
            "before": {key: before[key] for key in tiers}, "after": {key: after[key] for key in tiers},
            **{key: totals[key] for key in counted}}


def status(out: Path, as_json: bool, parser: argparse.ArgumentParser) -> int:
    if not (out / "state.sqlite").exists() and not any((out / "regulations").glob("*.json")):
        parser.error(f"{out} has no state.sqlite and no regulations/*.json")
    store = StateStore(out)
    try:
        store.ensure_bootstrapped()
        summary = store.summary()
    finally:
        store.close()
    if as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    pages, queue = summary["pages"], summary["queue"]
    print(f"{summary['regulations']} regulations: " + ", ".join(f"{n} {k}" for k, n in summary["by_status"].items()))
    print(f"{pages['total']} pages: " + ", ".join(f"{pages[k]} {k}" for k in
                                                    ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")))
    print("engines: " + ", ".join(f"{k} {n}" for k, n in summary["engines"].items()))
    print("vlm guard: " + (", ".join(f"{k} {n}" for k, n in summary["vlm_guard"].items()) or "none"))
    print(f"tier 3 queue: {queue['total']} pages")
    print("  by route: " + ", ".join(f"{k} {n}" for k, n in queue["by_route"].items()))
    print("  by jenis: " + ", ".join(f"{k} {n}" for k, n in queue["by_base_jenis"].items()))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("local", help="Tier 1 and 2 conversion, Tier 3 queue")
    run.add_argument("mappings", nargs="*", type=Path)
    run.add_argument("--mapping-list", type=Path)
    run.add_argument("--local-dir", type=Path, default=Path.cwd())
    run.add_argument("--fetch", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cores", type=int, default=2, help="threads per Indra worker")
    run.add_argument("--workers", type=int, default=2 if (os.cpu_count() or 1) >= 4 else 1,
                     help="regulations converted at once, each with its own warm Indra worker")
    run.add_argument("--timeout", type=int, default=1800, help="Indra time limit per PDF in seconds")
    run.add_argument("--indra", help="Indra executable, defaults to indra-ocr or pinned uvx")
    run.add_argument("--lm-model", type=Path, help="optional no-pickle .npz LM for guarded indra_tiny_lm candidate")
    run.add_argument("--lm-sha256", help="optional pinned SHA-256 for --lm-model")
    run.add_argument("--export-tier3-bundle", type=Path)
    run.add_argument("--max-tier3-bundle-pages", type=int)
    run.add_argument("--jenis", action="append", help="bundle only this jenis or regional base, repeatable")
    run.add_argument("--max-year", type=int, help="bundle only pages of laws up to this year")
    merge = commands.add_parser("merge-vlm", help="cross-check and merge Tier 3 readings")
    merge.add_argument("out", type=Path, help="directory passed to 'local --out'")
    merge.add_argument("--predictions", type=Path, required=True, help="vlm_predictions.json")
    merge.add_argument("--timing", type=Path, help="vlm_timing.json")
    again = commands.add_parser("reroute", help="re-assess saved pages without Poppler or Indra")
    again.add_argument("out", type=Path, help="directory passed to 'local --out'")
    again.add_argument("--dry-run", action="store_true", help="report the changes and write nothing")
    again.add_argument("--json", action="store_true")
    report = commands.add_parser("status", help="corpus counts and Tier 3 queue from state.sqlite")
    report.add_argument("out", type=Path, help="directory passed to 'local --out'")
    report.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "local":
        if min(args.cores, args.workers, args.timeout) < 1:
            parser.error("--cores, --workers and --timeout must be positive")
        if args.max_tier3_bundle_pages is not None and args.max_tier3_bundle_pages < 1:
            parser.error("--max-tier3-bundle-pages must be positive")
        if (args.jenis or args.max_year is not None) and not args.export_tier3_bundle:
            parser.error("--jenis and --max-year need --export-tier3-bundle")
        if args.max_year is not None and args.max_year < 1:
            parser.error("--max-year must be positive")
        return local(args, parser)
    if args.command == "status":
        return status(args.out, args.json, parser)
    if args.command == "reroute":
        if not any((args.out / "regulations").glob("*.json")):
            parser.error(f"{args.out / 'regulations'} has no .json files")
        summary = reroute(args.out, args.dry_run)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            verb = "would update" if args.dry_run else "updated"
            print(f"{summary['regulations']} regulations, {verb} {summary['updated_regulations']}")
            for key in ("before", "after"):
                print(f"{key}: " + ", ".join(f"{n} {k}" for k, n in summary[key].items()))
            print(", ".join(f"{summary[k]} {k.replace('_', ' ')}" for k in
                            ("dequeued_pages", "newly_queued_pages", "preserved_vlm_pages", "needs_ocr_pages")))
        return 0
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    if not isinstance(predictions, dict) or not all(isinstance(v, str) for v in predictions.values()):
        parser.error("predictions must map page keys to text")
    capped, looped = set(), frozenset()
    if args.timing:
        report = json.loads(args.timing.read_text(encoding="utf-8"))
        capped = {item["case_id"] for item in report["measurements"] if item.get("token_cap_reached")}
        looped = frozenset(item["case_id"] for item in report["measurements"] if item.get("loop_stopped"))
    merged = merge_vlm(args.out, predictions, capped, looped)
    print(f"Merged {merged} of {len(predictions)} predictions", file=sys.stderr)
    return int(merged != len(predictions))


if __name__ == "__main__":
    raise SystemExit(main())
