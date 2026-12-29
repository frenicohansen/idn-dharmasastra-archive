"""Score stored OCR readings against the references checked by hand. No OCR, no GPU.

    evaluate-ocr --tables2 DIR --tables3 DIR --lines baseline.json --pilot guard-set.json

Each part runs only when its readings are given. The references (tables, 288
checked lines, pilot grades) are small public regulation text kept in
``docs/examples/ocr-eval``. The readings are scratch output and come from paths:

* ``--tables2`` and ``--tables3``: directories of ``<id>.json`` or
  ``prediction-<id>.json`` files holding ``page`` and the table lists ``current``,
  ``split`` and, for the combined pass, ``combined``. An arm with no table (the
  grid detector abstained) falls back to ``current``.
* ``--lines``: ``{engine: {"predictions": {line id: {"text": ...}}}}``.
* ``--pilot``: ``[{"key", "vlm", "cpu", "capped"}]``. The guard runs here, on
  the current ``vlm_guard`` code, and its decision is set against the grade.

Pages and lines of the 12 held-out evaluation documents are dropped by
``file_id`` and ``bpk_id``. ``--baseline`` lists every figure that moved since an
earlier ``--json`` run.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import unicodedata

from .judge.vlm_guard import check_page

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()), Path.cwd())
REFERENCES = ROOT / "docs/examples/ocr-eval"
HELD_OUT = ROOT / "docs/examples/unseen-full-page-eval.json"
SUPPORT_CONFIDENCE = 0.85  # the split-line agreement rule of the ruled-table report
ARMS = ("current", "split", "combined")


def held_out(path: Path = HELD_OUT) -> tuple[set[str], set[int]]:
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    return {case["file_id"] for case in cases}, {case["bpk_id"] for case in cases}


class Exclusion:
    """Drops every row that belongs to a held-out document and counts what it dropped."""

    def __init__(self, path: Path = HELD_OUT):
        self.file_ids, self.bpk_ids = held_out(path)
        self.dropped: Counter = Counter()

    def keep(self, part: str, row: dict) -> bool:
        if row.get("file_id") in self.file_ids or row.get("bpk_id") in self.bpk_ids:
            self.dropped[part] += 1
            return False
        return True


def collapse(text: str) -> str:
    return " ".join(text.split())


def normalized(text: str) -> str:
    return collapse(unicodedata.normalize("NFC", text))


def digits(text: str) -> str:
    return "".join(char for char in text if char.isdigit())


# Text alignment ---------------------------------------------------------------------------------

def equal_blocks(reference: str, candidate: str) -> tuple[int, list[tuple[int, int, int]]]:
    """Levenshtein distance and the matched runs as (reference start, end, candidate start)."""
    rows, cols = len(reference), len(candidate)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        cost[i][0] = i
    for j in range(cols + 1):
        cost[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + (reference[i - 1] != candidate[j - 1]))
    pairs, i, j = [], rows, cols
    while i and j:
        if reference[i - 1] == candidate[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    blocks: list[list[int]] = []
    for i, j in reversed(pairs):
        if blocks and blocks[-1][1] == i and blocks[-1][2] + blocks[-1][1] - blocks[-1][0] == j:
            blocks[-1][1] = i + 1
        else:
            blocks.append([i, i + 1, j])
    return cost[rows][cols], [tuple(block) for block in blocks]


def numeric_tokens(text: str) -> list[str]:
    """Digit runs with their inner separators, so `1.250,50` is one token and `Pasal` is none."""
    found, run = [], ""
    for index, char in enumerate(text):
        if char.isdecimal() or (run and char in ".,/-:" and index + 1 < len(text) and text[index + 1].isdecimal()):
            run += char
        elif run:
            found.append(run)
            run = ""
    return found + [run] if run else found


def bounded(text: str, start: int, value: str) -> bool:
    end = start + len(value)
    return not (start and value[0].isalnum() and text[start - 1].isalnum()
                or end < len(text) and value[-1].isalnum() and text[end].isalnum())


def locate(reference: str, value: str, offset: int) -> int:
    start = reference.find(value, offset)
    while start >= 0 and not bounded(reference, start, value):
        start = reference.find(value, start + 1)
    if start < 0:
        raise ValueError(f"annotated field {value!r} not found once in {reference!r}")
    return start


def field_results(reference: str, guess: str, fields: list[dict], blocks) -> list[tuple[str, bool]]:
    """A field is exact when its characters sit inside one matched run and its edges stay bounded."""
    offsets: dict[str, int] = defaultdict(int)
    results = []
    for field in fields:
        value = normalized(field["text"])
        start = locate(reference, value, offsets[value])
        end = offsets[value] = start + len(value)
        exact = False
        for ref_start, ref_end, cand_start in blocks:
            if ref_start <= start and end <= ref_end:
                exact = bounded(guess, cand_start + start - ref_start, value)
                break
        results.append((field["kind"], exact))
    return results


# Checked lines ----------------------------------------------------------------------------------

LINE_GROUPS = {
    "all": lambda row: True,
    "tier3": lambda row: row["tier"] == 3,
    "perda": lambda row: row["file_id"].startswith("perda-"),
    "scanned": lambda row: row["tier"] == 3 and row["raster"],
    "clean": lambda row: row["tier"] == 1,
}


def score_lines(rows: list[dict], predictions: dict) -> dict:
    result = {}
    for group, member in LINE_GROUPS.items():
        pool = [row for row in rows if member(row)]
        if not pool:
            continue
        total = Counter(lines=len(pool))
        fields: dict[str, Counter] = defaultdict(Counter)
        for row in pool:
            reference = normalized(row["text"])
            guess = normalized(predictions[str(row["id"])]["text"])
            distance, blocks = equal_blocks(reference, guess)
            total.update(chars=len(reference), edits=distance)
            total["numeric_mismatch_lines"] += numeric_tokens(reference) != numeric_tokens(guess)
            for kind, exact in field_results(reference, guess, row["fields"], blocks):
                fields[kind]["total"] += 1
                fields[kind]["exact"] += exact
        result[group] = {**total, "cer": total["edits"] / total["chars"],
                         "fields": {kind: dict(count) for kind, count in sorted(fields.items())}}
    return result


# Whole tables -----------------------------------------------------------------------------------

def read_table_references(path: Path) -> dict[str, dict[tuple[int, int], str]]:
    """`@id` starts a table, then one `|`-separated row per line. `^` marks a cell a span covers."""
    tables: dict[str, list[list[str]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@"):
            tables[line[1:]] = rows = []
        else:
            rows.append(line.split("|"))
    result = {}
    for name, rows in tables.items():
        cells = {}
        for r, row in enumerate(rows):
            if len(row) != len(rows[0]):
                raise ValueError(f"{path.name} {name}: row {r} has {len(row)} cells, not {len(rows[0])}")
            for c, text in enumerate(row):
                if text == "^":
                    continue
                if text.startswith("~"):
                    text = text.split("~", 2)[2]
                cells[r, c] = collapse(text)
        result[name] = cells
    return result


def printed_value(text: str) -> str | None:
    """A digit-bearing code or amount; prose that merely contains digits is not a value."""
    compact = "".join(text.split())
    if not any(char.isdigit() for char in compact):
        return None
    if any(not (char.isalnum() or char in ".,%()-/–+") for char in compact):
        return None
    letters = sum(char.isalpha() for char in compact)
    if letters > 4 and (len(text.split()) > 1 or letters >= len(compact) / 2):
        return None
    return compact


def first_table(tables: list[dict]) -> dict[tuple[int, int], str]:
    return {(cell["r"], cell["c"]): collapse(cell["text"]) for cell in tables[0]["cells"]} if tables else {}


def score_table(reference: dict, got: dict) -> dict:
    printed = {slot: text for slot, text in reference.items() if text}
    wanted = Counter(token for text in printed.values() for token in text.split())
    found = Counter(token for text in got.values() for token in text.split())
    wrong = [slot for slot, text in printed.items() if (value := printed_value(text))
             and (code := printed_value(got.get(slot, ""))) and code != value]
    return {
        "cells": len(printed),
        "exact": sum(got.get(slot, "") == text for slot, text in printed.items()),
        # A value in a printed numeric slot whose digits, signs or separators differ, and the
        # part of those whose digit sequence changed.
        "wrong_values": len(wrong),
        "wrong_digits": sum(digits(printed[slot]) != digits(got[slot]) for slot in wrong),
        # Both cells hold digits and the digit sequences differ, wherever the value went.
        "digit_errors": sum(bool(digits(text)) and bool(digits(got.get(slot, "")))
                            and digits(text) != digits(got[slot]) for slot, text in printed.items()),
        "tokens": sum(wanted.values()),
        "missing": sum((wanted - found).values()),
        "invented": sum((found - wanted).values()),
    }


def split_support(page: dict, reference: dict) -> tuple[int, int, int]:
    """Cells the split reading proposes, those it and the stored reading agree on, and those that are wrong."""
    current = {(t, cell["r"], cell["c"]): cell for t, table in enumerate(page["current"]) for cell in table["cells"]}
    proposed = accepted = errors = 0
    for t, table in enumerate(page.get("split") or []):
        for cell in table["cells"]:
            proposed += bool(cell["text"].strip())
            before = current.get((t, cell["r"], cell["c"]))
            if not (collapse(cell["text"]) and before and collapse(cell["text"]) == collapse(before["text"])
                    and (cell.get("confidence") or 0) >= SUPPORT_CONFIDENCE):
                continue
            accepted += 1
            errors += not (t == 0 and reference.get((cell["r"], cell["c"])) == collapse(cell["text"]))
    return proposed, accepted, errors


def combined_support(page: dict, reference: dict) -> tuple[int, int, int]:
    proposed = accepted = errors = 0
    for t, table in enumerate(page.get("combined") or []):
        for cell in table["cells"]:
            proposed += bool(cell["text"].strip())
            if cell.get("supported"):
                accepted += 1
                errors += not (t == 0 and reference.get((cell["r"], cell["c"])) == collapse(cell["text"]))
    return proposed, accepted, errors


def score_tables(references: dict, pages: dict[str, dict]) -> dict:
    arms = [arm for arm in ARMS if any(arm in page for page in pages.values())]
    per_page, totals = {}, {arm: Counter() for arm in arms}
    support = {name: Counter() for name in ("split", "combined")}
    for name in sorted(pages):
        page, reference = pages[name], references[name]
        row = {"grid": bool(page.get("split"))}
        for arm in arms:
            row[arm] = score_table(reference, first_table(page.get(arm) or page["current"]))
            totals[arm].update(row[arm])
        for kind, measure in (("split", split_support), ("combined", combined_support)):
            if kind in page:
                proposed, accepted, errors = measure(page, reference)
                support[kind].update(proposed=proposed, accepted=accepted, errors=errors)
        per_page[name] = row
    return {"tables": len(pages), "grids": sum(row["grid"] for row in per_page.values()),
            "totals": {arm: dict(totals[arm]) for arm in arms},
            "support": {kind: dict(count) for kind, count in support.items() if count},
            "pages": per_page}


def load_pages(directory: Path, exclusion: Exclusion, part: str) -> dict[str, dict]:
    pages = {}
    for path in sorted(directory.glob("*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        if "current" in page and exclusion.keep(part, page["page"]):
            pages[page["page"]["id"]] = page
    if not pages:
        raise ValueError(f"no table readings in {directory}")
    return pages


# GPU pilot guard --------------------------------------------------------------------------------

def score_pilot(grades: dict[str, str], readings: list[dict]) -> dict:
    """The guard's decision on each stored VLM reading, counted by the grade a person gave it.

    Grades A, B and C are for the VLM reading of a page the CPU reader failed (and for 60 pages
    the CPU read well, graded A). `table` pages are scored by cells, not by grade.
    """
    decisions, matrix = {}, defaultdict(Counter)
    for reading in readings:
        if reading["key"] not in grades:
            continue
        verdict = check_page(reading["vlm"], reading["cpu"], token_cap_reached=bool(reading.get("capped")))
        decisions[reading["key"]] = {"status": verdict["status"], "flags": verdict["flags"]}
        group = grades[reading["key"]]
        if group == "A" and not reading["key"].startswith("C_"):
            group = "A (CPU grade A)"
        matrix[group][verdict["status"]] += 1
    return {"pages": len(decisions), "by_grade": {grade: dict(sorted(count.items()))
                                                    for grade, count in sorted(matrix.items())},
            "decisions": decisions}


# Command ----------------------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate(args: argparse.Namespace) -> dict:
    exclusion = Exclusion(args.held_out)
    references = Path(args.references)
    report: dict = {}
    for name in ("tables2", "tables3"):
        if directory := getattr(args, name):
            report[name] = score_tables(read_table_references(references / f"{name}.txt"),
                                        load_pages(Path(directory), exclusion, name))
    if args.lines:
        rows = [row for row in read_jsonl(references / "lines.jsonl") if exclusion.keep("lines", row)]
        engines = json.loads(Path(args.lines).read_text(encoding="utf-8"))
        report["lines"] = {engine: score_lines(rows, data["predictions"]) for engine, data in engines.items()}
    if args.pilot:
        grades = {row["key"]: row["grade"] for row in read_jsonl(references / "pilot-grades.jsonl")
                  if exclusion.keep("pilot", row)}
        report["pilot"] = score_pilot(grades, json.loads(Path(args.pilot).read_text(encoding="utf-8")))
    report["held_out_dropped"] = dict(exclusion.dropped)
    return report


def flatten(value, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        return {key: leaf for name, item in value.items() for key, leaf in flatten(item, f"{prefix}{name}.").items()}
    return {prefix.rstrip("."): value}


def changes(before: dict, after: dict) -> list[str]:
    old, new = flatten(before), flatten(after)
    return [f"{key}: {old.get(key)} -> {new.get(key)}" for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)]


def summary(report: dict) -> list[str]:
    lines = []
    for name in ("tables2", "tables3"):
        if name in report:
            part = report[name]
            lines.append(f"{name}: {part['tables']} tables, grid on {part['grids']}")
            for arm, total in part["totals"].items():
                lines.append(f"  {arm:9} exact {total['exact']}/{total['cells']}  wrong values {total['wrong_values']} "
                             f"({total['wrong_digits']} changed digits)  digit errors {total['digit_errors']}  missing {total['missing']}"
                             f"  invented {total['invented']}  (of {total['tokens']} tokens)")
            for kind, count in part["support"].items():
                lines.append(f"  {kind} support: {count['accepted']} of {count['proposed']} cells, "
                             f"{count['errors']} wrong")
    for engine, groups in report.get("lines", {}).items():
        lines.append(f"lines, {engine}:")
        for group, total in groups.items():
            fields = total["fields"]
            lines.append(f"  {group:8} {total['lines']:3} lines  CER {total['cer']:.2%}  numbers "
                         f"{fields['number']['exact']}/{fields['number']['total']}  dates "
                         f"{fields.get('date', {}).get('exact', 0)}/{fields.get('date', {}).get('total', 0)}  "
                         f"numeric mismatch lines {total['numeric_mismatch_lines']}")
    if "pilot" in report:
        lines.append(f"pilot guard, {report['pilot']['pages']} pages (grade: decisions):")
        for grade, count in report["pilot"]["by_grade"].items():
            lines.append(f"  {grade:16} " + ", ".join(f"{status} {n}" for status, n in count.items()))
    if report["held_out_dropped"]:
        lines.append(f"held-out rows dropped: {report['held_out_dropped']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score stored OCR readings against hand-checked references.")
    parser.add_argument("--tables2", help="directory of tables2 prediction files (<id>.json)")
    parser.add_argument("--tables3", help="directory of tables3 prediction files (prediction-<id>.json)")
    parser.add_argument("--lines", help="baseline.json of line readings per engine")
    parser.add_argument("--pilot", help="guard-set.json of stored VLM and CPU readings")
    parser.add_argument("--references", default=str(REFERENCES), help="directory of reference files")
    parser.add_argument("--held-out", type=Path, default=HELD_OUT, help="the held-out evaluation manifest")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument("--baseline", help="an earlier --json report; print the figures that moved")
    args = parser.parse_args(argv)
    if not any((args.tables2, args.tables3, args.lines, args.pilot)):
        parser.error("give at least one of --tables2, --tables3, --lines, --pilot")
    report = evaluate(args)
    if args.baseline:
        moved = changes(json.loads(Path(args.baseline).read_text(encoding="utf-8")), report)
        print("\n".join(moved) if moved else "no figure moved")
    elif args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True))
    else:
        print("\n".join(summary(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
