import copy
import fcntl
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr import convert as conversion
from idn_dharmasastra_archive.ocr.convert import pass_jobs as pagejobs
from idn_dharmasastra_archive.ocr.convert import summarize
from idn_dharmasastra_archive.ocr.judge import mixed as mixedjudge
from idn_dharmasastra_archive.ocr.judge.page import native_page, reroute_file
from idn_dharmasastra_archive.ocr.structure.view import set_view
from idn_dharmasastra_archive.ocr.run import archive_run as archive
from idn_dharmasastra_archive.ocr.run import colab_run as colab
from idn_dharmasastra_archive.ocr.read import page_facts
from idn_dharmasastra_archive.ocr.run import records_pass as rp
from idn_dharmasastra_archive.ocr.judge.ocr_router import load_packaged_router
from idn_dharmasastra_archive.ocr.read import second_reader, table_cells
from idn_dharmasastra_archive.ocr.record import VLM
from idn_dharmasastra_archive.ocr.run.state import StateStore
from idn_dharmasastra_archive.ocr.structure.tables import attach_tables

from test_colab_run import FakeColab

NATIVE = "Pasal 1\nDalam peraturan ini yang dimaksud dengan daerah adalah daerah kabupaten."
SCAN = "Pasal 2\nPemerintah daerah menyelenggarakan urusan pemerintahan daerah kabupaten sesuai dengan peraturan yang berlaku."
TABLE = "<table><tr><td>No</td><td>Uraian</td></tr><tr><td>1</td><td>Retribusi</td></tr></table>"
QUALITY = {"route": "accept_native", "reasons": [], "metrics": {}}
HARD = {"route": "escalate_hard_page", "reasons": ["table_candidate"], "metrics": {}}
PNG = pagejobs.PNG + b"fake image"
RULED = {"status": "needs_review", "dpi": 300, "tables": [{"box": [0, 0, 9, 9], "cells": []}]}
CELLS = {"dpi": 300, "models": {name: model["sha256"] for name, model in table_cells.MODELS.items()},
         "tables": [{"box": [0, 0, 100, 100], "agreement": ["structure"], "rows": 2, "columns": 2, "cells": [
             {"row": r, "column": c, "rowspan": 1, "colspan": 1, "box": [c * 50, r * 50, c * 50 + 50, r * 50 + 50],
              "text": text} for (r, c), text in {(0, 0): "No", (0, 1): "Uraian", (1, 0): "1", (1, 1): "Retribusi"}.items()]}]}


def reading(text, label="Text"):
    return {"markdown": text,
            "lines": [{"text": line, "conf": 0.99, "box": [10, 50 * n, 500, 50 * n + 40]}
                      for n, line in enumerate(text.splitlines())],
            "blocks": [{"label": label, "text": text, "bbox": [0, 0, 100, 100]}]}


def native(number):
    return {"page": number, "source_url": f"u#page={number}", "raster_axis_coverage": 0.0,
            "candidates": {"poppler": {"text": NATIVE}}, "tier": 1, "selected_engine": "poppler",
            "status": "auto_accepted", "quality": QUALITY}


def stale(number):
    """A Tier 1 page that the native check now rejects and that has no Indra reading."""
    return {**native(number), "raster_axis_coverage": 1.0, "candidates": {"poppler": {"text": ""}}}


def scanned(number, text=SCAN, label="Text", queued=False):
    page = {**native(number), "raster_axis_coverage": 1.0, "candidates": {"poppler": {"text": ""},
                                                                          "indra_tiny": reading(text, label)},
            "tier": 2, "selected_engine": "indra_tiny"}
    if queued:
        page.update(tier=3, status="tier3_queued", quality=HARD)
    return page


def facts(**changes):
    return {"size": "595.3 841.9 0", "ink": "0" * 192, "ink_all": 0.01, "ink_out": 0.0, "ink_layer": 0.0,
            "rules": {"h": [], "v": []}, "words": ["", "10.0 20.0 1.0 9.0 Pasal"], **changes}


def make_record(bpk_id, pages, file_id=None, with_facts=True):
    file_id = file_id or f"pp_{bpk_id}_2001"
    for page in pages:
        set_view(file_id, page)
        if with_facts:
            page[page_facts.KEY] = facts()
    file = {"id": file_id, "bpk_id": bpk_id, "format": "pdf", "sha256": "a" * 64, "part": 1, "inner": None,
            "archive_url": f"https://archive.org/download/item/{file_id}.pdf", "status": "processed",
            "page_count": len(pages), "pages": pages}
    attach_tables(pages)
    record = {"schema_version": 2, "pipeline_version": 1, "bpk_id": bpk_id,
              "engine": {"indra": "indra-ocr 1.3.1", "variant": "tiny", "dpi": 300}, "files": [file]}
    summarize(record)
    return record


MODEL = b"a stand-in for the second reader's model"
SECOND_MODEL = hashlib.sha256(MODEL).hexdigest()


def second(lines, text=lambda line: line["text"]):
    """What the second reader gives for ``lines`` (the stored lines of an Indra reading): the lines with numbers."""
    return {"engine": second_reader.ENGINE, "model_sha256": second_reader.MODEL_SHA256,
            "lines": {str(n): {"text": text(line), "conf": 0.9} for n, line in enumerate(lines)
                      if second_reader.wants_second_reading(line["text"])}}


def fake_reader(spec_file, *, fail=(), abstain=(), image_body=(), second_text=lambda line: line["text"],
                during_second=lambda number: None, second_fail=(), turned=None, mixed_text=lambda text: text,
                mixed_second_text=lambda text: text, guided_edits=None, unlike=(), cells_abstain=(), cells_fail=()):
    """Stand in for the reader: a plausible result for every job the spec asks for. A stored page in ``unlike`` is not
    the reading Indra makes now; otherwise the guided job finds ``guided_edits[number]`` (none by default)."""
    spec = json.loads(Path(spec_file).read_text())
    out = Path(spec["out"])
    (out / "pages").mkdir(parents=True)
    for bpk_id, files in spec["regulations"].items():
        outcome = {}
        for file_id, item in files.items():
            got = outcome.setdefault(file_id, pagejobs.empty_outcome())
            got["poppler"] = "26.08.0"
            assert Path(item["pdf"]).is_file()
            for key, job in item["pages"].items():
                number = int(key)
                if number in fail:
                    got["errors"].append(f"{file_id} page {number}: boom")
                    continue
                if job["indra"] or (job["flag"] and number in image_body):
                    got["indra"][number] = reading(TABLE if number == 4 else SCAN, "Table" if number == 4 else "Text")
                if number in got["indra"] or (job["orient"] and (job["facts"] or job["second"] or job["saved"] is not None)):
                    got["orientation"][number] = {"rotation": (turned or {}).get(number, 0), "skew": 0.0,
                                                  "vertical": False, "by": "indra"}
                if spec.get("second_model") and number in second_fail and (job["second"] or number in got["indra"]):
                    got["errors"].append(f"{file_id} page {number}: second reading failed: boom")
                elif spec.get("second_model") and (job["second"] or number in got["indra"]):
                    during_second(number)
                    got["second"][number] = second(got["indra"][number]["lines"] if number in got["indra"]
                                                   else job["lines"], second_text)
                if number in unlike and (job["mixed"] or job.get("guided")):
                    got["unlike"].add(number)
                elif job.get("guided"):
                    got["again"][number] = (guided_edits or {}).get(number, [])
                elif job["mixed"]:
                    texts = [mixed_text(line["text"]) for line in job["lines"]]
                    other = {"markdown": "\n".join(texts), "blocks": [{"label": "Text", "text": "\n".join(texts),
                                                                      "bbox": [0, 0, 100, 100]}],
                             "lines": [{**line, "text": text, "conf": 0.999} for line, text in zip(job["lines"], texts)]}
                    got["mixed"][number] = {"rotation": 0, "stock_edits": [], "reading": other, "edits": [], "second": {
                        str(i): mixed_second_text(other["lines"][i]["text"])
                        for i in mixedjudge.disputed_lines(job["lines"], other["lines"])}}
                if job["facts"]:
                    got["facts"][number] = facts(ink_layer=0.5 if number in image_body else 0.0)
                if job["saved"] is not None:
                    got["ruled"][number] = None if number in abstain else RULED
                elif number in got["indra"] and number == 4:
                    got["ruled"][number] = RULED
                if job.get("cells"):
                    if number in cells_fail:
                        got["errors"].append(f"{file_id} page {number}: table cells failed: boom")
                    else:
                        got["cells"][number] = None if number in cells_abstain else {
                            **CELLS, "models": {n: m["sha256"] for n, m in table_cells.MODELS.items()}}
                if job["gpu"]:
                    (out / "pages" / f"{file_id}_p{number}.png").write_bytes(PNG + (b" turned" if number in (turned or {}) else b""))
                    got["png"].add(number)
                    if number in (turned or {}):
                        got["turn"][number] = turned[number]
        (out / f"{bpk_id}.json").write_text(json.dumps(pagejobs.outcome_to_json(outcome)))


class Setup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.repo = self.base / "repo"
        (self.repo / "data/mapping").mkdir(parents=True)
        (self.repo / "docs/examples").mkdir(parents=True)
        (self.repo / "docs/examples/unseen-full-page-eval.json").write_text('{"cases": []}')
        self.scan = self.base / "out"
        self.work = self.base / "work"
        self.fetches = []
        self.pdf = self.base / "original.pdf"
        self.pdf.write_bytes(b"%PDF")
        self.model = self.base / "models" / second_reader.MODEL_NAME
        self.model.parent.mkdir()
        self.model.write_bytes(MODEL)
        self.missing = set()
        self.reader = fake_reader
        for patcher in (patch.object(archive, "source_file", self.fetch),
                        patch.object(second_reader, "MODEL_SHA256", SECOND_MODEL), patch.object(archive, "SCRATCH_BYTES", 1),
                        patch.object(archive, "MIN_FREE_BYTES", 0), patch.object(archive, "OUTAGE_WAITS", ()),
                        patch.object(archive.Run, "reachable", return_value=True),
                        patch.object(archive.Run, "execute", self.execute),
                        patch.object(colab, "BACKOFF", (0,))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fetch(self, entry, local, cache, fetch):
        self.fetches.append(entry["id"])
        if entry["id"] in self.missing:
            raise OSError("not on archive.org")
        return self.pdf

    def execute(self, command, env):
        self.reader(command[command.index("--read") + 1])
        return 0

    def write(self, directory, *records):
        (self.scan / directory / "regulations").mkdir(parents=True, exist_ok=True)
        for record in records:
            (self.scan / directory / "regulations" / f"{record['bpk_id']}.json").write_text(json.dumps(record))
        store = StateStore(self.scan / directory)
        store.ensure_bootstrapped()
        store.close()

    def read(self, directory, bpk_id):
        return json.loads((self.scan / directory / "regulations" / f"{bpk_id}.json").read_text())

    def runner(self, gpu=(), cls=rp.LocalPass, **options):
        run = cls(self.repo, self.scan / "records-pass", self.work, self.scan, gpu=set(gpu), **options)
        self.addCleanup(run.db.close)
        return run

    def go(self, run):
        batches = list(run.plan({}, set()))
        plan = iter(batches)
        run.plan = lambda index, held: plan
        run.go({}, set())
        return batches

    def leftovers(self):
        return list(self.work.glob("pass-shard-*")) if self.work.exists() else []


class PlanTests(Setup):
    def test_a_finished_record_with_nothing_missing_has_no_work(self):
        record = make_record(1, [native(1), scanned(2), scanned(3, label="Table")])
        record["files"][0]["pages"][2]["candidates"][conversion.RULED] = RULED
        self.assertIsNone(conversion.plan_record(record, set(), set()))

    def test_indra_pages_are_the_pages_reroute_counts_as_needing_ocr(self):
        record = make_record(1, [native(1), stale(2), scanned(3), stale(4)])
        record["files"][0]["pages"][3]["status"] = "failed"
        work = conversion.plan_record(record, set(), set())
        self.assertEqual(work["pp_1_2001"]["indra"], [2])
        self.assertEqual(work["pp_1_2001"]["facts"], [])
        stats = reroute_file(copy.deepcopy(record["files"][0]), load_packaged_router())
        self.assertEqual(stats["needs_ocr_pages"], 1)

    def test_ruled_tables_only_where_the_saved_reading_has_a_table_block_and_the_reader_has_not_looked(self):
        record = make_record(1, [scanned(1), scanned(2, TABLE, "Table"), scanned(3, TABLE, "Table"),
                                 scanned(4, TABLE, "Table")])
        record["files"][0]["pages"][2]["candidates"][conversion.RULED] = RULED
        record["files"][0]["pages"][3]["ruled_tables"] = {conversion.RULED: 0}   # looked, found none
        work = conversion.plan_record(record, set(), set())
        self.assertEqual(work["pp_1_2001"]["tables"], [2])

    def test_every_page_without_facts_is_listed_and_a_page_with_them_is_not(self):
        record = make_record(1, [native(1), scanned(2), native(3)], with_facts=False)
        record["files"][0]["pages"][1][page_facts.KEY] = facts()
        work = conversion.plan_record(record, set(), set())
        self.assertEqual(work["pp_1_2001"]["facts"], [1, 3])
        self.assertEqual((work["pp_1_2001"]["indra"], work["pp_1_2001"]["tables"]), ([], []))

    def test_a_page_whose_text_layer_leaves_the_body_unread_needs_indra_even_if_the_layer_looks_clean(self):
        record = make_record(1, [native(1), native(2)])
        record["files"][0]["pages"][1][page_facts.KEY] = facts(ink_layer=0.5)
        self.assertIsNone(native_page(record["files"][0]["pages"][1], 2001))
        self.assertIsNotNone(native_page(record["files"][0]["pages"][0], 2001))
        work = conversion.plan_record(record, set(), set())["pp_1_2001"]
        self.assertEqual(work["indra"], [2])
        self.assertEqual(work["facts"], [2])  # the old ink map describes the text layer alone

    def test_upright_boxes_are_mapped_back_to_the_pdf_before_counting_ink(self):
        boxes = [[10, 20, 40, 80]]
        self.assertEqual(pagejobs.pdf_frame_boxes(boxes, 90, (100, 200)), [[20, 60, 80, 90]])
        self.assertEqual(pagejobs.pdf_frame_boxes(boxes, 270, (100, 200)), [[120, 10, 180, 40]])

    def test_gpu_pages_must_be_named_queued_unmerged_and_not_yet_rendered(self):
        pages = [scanned(1, queued=True), scanned(2, queued=True), scanned(3), scanned(4, queued=True), stale(5)]
        pages[3]["candidates"][VLM] = {"text": "x"}
        record = make_record(1, pages)
        named = {f"pp_1_2001:p{n}" for n in (1, 2, 3, 4, 5)}
        work = conversion.plan_record(record, named, {("gpu", "a" * 64, 2)})
        self.assertEqual(work["pp_1_2001"]["gpu"], [1, 5])   # 3 is not queued, 4 is merged, 2 is rendered
        self.assertEqual(conversion.plan_record(record, set(), set())["pp_1_2001"]["gpu"], [])

    def test_only_pdfs_that_need_something_are_listed(self):
        record = make_record(1, [native(1)])
        record["files"].append({**copy.deepcopy(make_record(1, [stale(1)], "pp_1_2001_2")["files"][0])})
        work = conversion.plan_record(record, set(), set())
        self.assertEqual(list(work), ["pp_1_2001_2"])
        self.assertEqual(set(work["pp_1_2001_2"]["entry"]), {"id", "format", "sha256", "archive_url"})

    def test_what_is_left_after_an_outcome(self):
        work = {"f": {"entry": {}, "facts": [1, 7], "indra": [1, 2], "tables": [3, 4], "gpu": [5, 6],
                      "second": [8, 9], "mixed": []}}
        got = {"f": {**pagejobs.empty_outcome(), "indra": {1: {}}, "ruled": {3: None}, "png": {6}, "facts": {1: {}},
                     "second": {8: {}}}}
        self.assertEqual(pagejobs.remaining(work, got),
                         {"f": {"entry": {}, "facts": [7], "indra": [2], "tables": [4], "gpu": [5], "second": [9], "mixed": []}})
        full = {"f": {**pagejobs.empty_outcome(), "indra": {1: {}, 2: {}}, "ruled": {3: None, 4: None}, "png": {5, 6},
                      "facts": {1: {}, 7: {}}, "second": {8: {}, 9: {}}}}
        self.assertIsNone(pagejobs.remaining(work, full))


class OutcomeTests(unittest.TestCase):
    def work(self):
        return {"f": {"entry": {}, "facts": [1, 4], "indra": [1], "tables": [2], "gpu": [3], "second": [5], "mixed": []}}

    def outcome(self, **changes):
        got = {**pagejobs.empty_outcome(), "indra": {1: reading(SCAN)}, "ruled": {2: RULED}, "png": {3},
               "facts": {1: facts(), 4: facts()}, "poppler": "26.08.0"}
        return {"f": {**got, **changes}}

    def test_an_outcome_of_what_was_planned_passes(self):
        pagejobs.check_outcome(self.work(), self.outcome())
        pagejobs.check_outcome(self.work(), self.outcome(ruled={2: None, 1: RULED}))   # a page read now may get a table too
        pagejobs.check_outcome(self.work(), self.outcome(indra={1: reading(SCAN), 4: reading(SCAN)}))   # flagged by its ink

    def test_unplanned_pages_files_and_unusable_readings_are_refused(self):
        for outcome in (self.outcome(indra={9: reading(SCAN)}), self.outcome(ruled={9: None}), self.outcome(png={9}),
                        self.outcome(indra={1: {"markdown": 3}}), self.outcome(ruled={2: {"tables": "x"}}),
                        self.outcome(facts={9: facts()}), self.outcome(facts={1: facts(ink="1")}),
                        self.outcome(facts={1: facts(rules={"h": ["a"], "v": []})}),
                        self.outcome(facts={1: {**facts(), "extra": 1}}),
                        {"other": self.outcome()["f"]}):
            with self.assertRaises(ValueError, msg=outcome):
                pagejobs.check_outcome(self.work(), outcome)

    def test_orientations_and_turns_are_checked(self):
        up = {"rotation": 0, "skew": 0.5, "vertical": False, "by": "indra"}
        pagejobs.check_outcome(self.work(), self.outcome(orientation={1: up, 2: {**up, "by": "boxes"}, 3: up, 5: up},
                                                   turn={3: 90}))
        for bad in ({9: up}, {1: {**up, "rotation": 45}}, {1: {**up, "by": "guess"}}, {1: None}):
            with self.assertRaises(ValueError, msg=bad):
                pagejobs.check_outcome(self.work(), self.outcome(orientation=bad))
        for bad in ({1: 90}, {3: 45}, {3: 0}, {9: 90}):   # a turn needs a render, and a quarter turn
            with self.assertRaises(ValueError, msg=bad):
                pagejobs.check_outcome(self.work(), self.outcome(turn=bad))

    def test_guided_edits_come_only_with_a_new_reading_and_round_trip(self):
        edit = {"line": 0, "token": 0, "box": None, "old": "Pasal", "new": "Pasar", "min_p": 0.5, "support_p": 0.3}
        pagejobs.check_outcome(self.work(), self.outcome(guided={1: [edit]}))
        for bad in ({9: []}, {1: "x"}, {2: []}):
            with self.assertRaises(ValueError, msg=bad):
                pagejobs.check_outcome(self.work(), self.outcome(guided=bad))
        outcome = self.outcome(guided={1: [edit]})
        self.assertEqual(pagejobs.outcome_from_json(json.loads(json.dumps(pagejobs.outcome_to_json(outcome)))), outcome)

    def test_guided_edits_become_a_candidate_beside_the_new_reading_only_with_a_pinned_model(self):
        edit = {"line": 1, "token": 3, "box": None, "old": "urusan", "new": "urusen", "min_p": 0.5, "support_p": 0.3}
        model = load_packaged_router()
        for sha in (None, "b" * 64):
            record = make_record(1, [native(1), stale(2)])
            got = {"pp_1_2001": {**pagejobs.empty_outcome(), "indra": {2: reading(SCAN)}, "guided": {2: [edit]}}}
            conversion.apply_outcome(record, got, model, sha)
            candidates = record["files"][0]["pages"][1]["candidates"]
            self.assertEqual(candidates["indra_tiny"], reading(SCAN))
            if sha is None:
                self.assertNotIn("indra_tiny_lm", candidates)
            else:
                self.assertEqual(candidates["indra_tiny_lm"]["model_sha256"], sha)
                self.assertIn("urusen", candidates["indra_tiny_lm"]["lines"][1]["text"])
                self.assertIn("urusen", candidates["indra_tiny_lm"]["markdown"])
                self.assertEqual(candidates["indra_tiny_lm"]["edits"], [edit])

    def test_table_cells_come_only_for_planned_pages_and_only_by_the_pinned_models(self):
        work = {"f": {**self.work()["f"], "cells": [2]}}
        pagejobs.check_outcome(work, self.outcome(cells={2: CELLS}))
        pagejobs.check_outcome(work, self.outcome(cells={2: None}))   # looked, nothing found
        for bad in ({9: CELLS}, {2: {**CELLS, "models": {}}}, {2: {"tables": []}}, {2: {**CELLS, "tables": [{"cells": []}]}},
                    {2: {**CELLS, "tables": [{"cells": [{"row": 0, "column": 0, "rowspan": 0, "colspan": 1, "text": "x"}]}]}}):
            with self.assertRaises(ValueError, msg=bad):
                pagejobs.check_outcome(work, self.outcome(cells=bad))
        with self.assertRaises(ValueError):
            pagejobs.check_outcome(self.work(), self.outcome(cells={2: CELLS}))   # nothing was planned
        outcome = self.outcome(cells={2: CELLS, 3: None})
        self.assertEqual(pagejobs.outcome_from_json(json.loads(json.dumps(pagejobs.outcome_to_json(outcome)))), outcome)
        old = pagejobs.outcome_to_json(self.outcome())
        for got in old.values():
            del got["cells"]   # the result of a session that has no table job
        self.assertEqual(pagejobs.outcome_from_json(old)["f"]["cells"], {})
        self.assertEqual(pagejobs.remaining({"f": {**self.work()["f"], "cells": [2, 3]}},
                                            self.outcome(cells={2: None}))["f"]["cells"], [3])

    def test_the_json_form_round_trips(self):
        outcome = self.outcome(errors=["x"], orientation={1: {"rotation": 90, "skew": None, "vertical": None,
                                                                "by": "boxes"}}, turn={3: 90})
        self.assertEqual(pagejobs.outcome_from_json(json.loads(json.dumps(pagejobs.outcome_to_json(outcome)))), outcome)


class RunTests(Setup):
    def setUp(self):
        super().setUp()
        self.record = make_record(1, [native(1), stale(2), scanned(3, TABLE, "Table"), scanned(4, queued=True)])
        self.quiet = make_record(2, [native(1), scanned(2)])
        self.write("pp", self.record, self.quiet)

    def test_each_pdf_is_fetched_once_for_all_three_jobs_and_then_deleted(self):
        run = self.runner(gpu=["pp_1_2001:p4"])
        batches = self.go(run)
        self.assertEqual(self.fetches, ["pp_1_2001"])
        self.assertEqual([(label, [reg.bpk_id for reg in members]) for label, _, members in batches], [("pp", [1])])
        record = self.read("pp", 1)
        pages = record["files"][0]["pages"]
        self.assertIn("indra_tiny", pages[1]["candidates"])
        self.assertEqual(pages[1]["selected_engine"], "indra_tiny")
        self.assertIn(conversion.RULED, pages[2]["candidates"])
        self.assertEqual(self.leftovers(), [])
        self.assertEqual(run.fetched, 4)
        self.assertEqual(run.finished, {1, 2})

    def test_nothing_changes_but_the_additions(self):
        before = self.read("pp", 1)
        self.go(self.runner(gpu=["pp_1_2001:p4"]))
        after = self.read("pp", 1)
        for old, new in zip(before["files"][0]["pages"], after["files"][0]["pages"]):
            for engine, saved in old["candidates"].items():
                self.assertEqual(new["candidates"][engine], saved)
            if old["page"] not in (2, 3):
                self.assertEqual(new, old)
        self.assertEqual(set(after["files"][0]["pages"][1]["candidates"]), {"poppler", "indra_tiny"})
        self.assertEqual(set(after["files"][0]["pages"][2]["candidates"]), {"poppler", "indra_tiny", conversion.RULED})
        self.assertEqual(self.read("pp", 2), self.quiet)
        self.assertEqual(after["tier_summary"]["pages"], 4)
        stats = reroute_file(after["files"][0], load_packaged_router())
        self.assertEqual(stats["needs_ocr_pages"], 0)

    def test_a_regulation_with_nothing_to_do_fetches_nothing(self):
        self.write("quiet", make_record(5, [native(1), scanned(2)]), make_record(6, [native(1)]))
        shutil.rmtree(self.scan / "pp")
        run = self.runner()
        self.assertEqual(self.go(run), [])
        self.assertEqual(self.fetches, [])
        self.assertEqual(run.works, {})

    def test_gpu_renders_go_into_a_bundle_the_runner_can_read(self):
        run = self.runner(gpu=["pp_1_2001:p4", "pp_1_2001:p3"])
        self.go(run)
        bundles = sorted((self.scan / "records-pass/gpu-bundles").glob("*.zip"))
        self.assertEqual(len(bundles), 1)
        with zipfile.ZipFile(bundles[0]) as bundle:
            listing = json.loads(bundle.read("tier3_queue.json"))
            self.assertEqual([item["page_key"] for item in listing], ["pp_1_2001:p4"])   # p3 is not queued
            self.assertEqual(listing[0]["image"], "pages/pp_1_2001_p4.png")
            self.assertEqual(bundle.read(listing[0]["image"]), PNG)
            self.assertEqual(sorted(bundle.namelist()), ["pages/pp_1_2001_p4.png", "tier3_queue.json"])
        self.assertEqual(listing[0]["sha256"], "a" * 64)
        self.assertIn("pp_1_2001:p4", [item["page_key"] for item in
                                       json.loads((self.scan / "pp/tier3_queue.json").read_text())])

    def test_the_orientation_indra_reports_is_kept_once_and_a_turn_is_noted_in_the_bundle(self):
        self.reader = lambda spec_file: fake_reader(spec_file, turned={2: 180, 4: 90})
        self.go(self.runner(gpu=["pp_1_2001:p4", "pp_1_2001:p3"]))
        pages = {page["page"]: page for page in self.read("pp", 1)["files"][0]["pages"]}
        self.assertEqual(pages[2]["orientation"], {"rotation": 180, "skew": 0.0, "vertical": False, "by": "indra"})
        self.assertEqual(pages[3]["orientation"]["rotation"], 0)
        self.assertNotIn("orientation", pages[1])   # a page Indra did not read has none
        self.assertNotIn("orientation", pages[4])   # its render is bundled once, so a retry could not give it one again
        with zipfile.ZipFile(sorted((self.scan / "records-pass/gpu-bundles").glob("*.zip"))[0]) as bundle:
            item = json.loads(bundle.read("tier3_queue.json"))[0]
            self.assertEqual((item["turn"], item["image"], item["page_key"]), (90, "pages/pp_1_2001_p4.png", "pp_1_2001:p4"))
            self.assertEqual(bundle.read(item["image"]), PNG + b" turned")

    def test_an_upright_page_has_no_turn_in_the_bundle_and_keeps_its_bytes(self):
        self.go(self.runner(gpu=["pp_1_2001:p4"]))
        with zipfile.ZipFile(sorted((self.scan / "records-pass/gpu-bundles").glob("*.zip"))[0]) as bundle:
            self.assertNotIn("turn", json.loads(bundle.read("tier3_queue.json"))[0])
            self.assertEqual(bundle.read("pages/pp_1_2001_p4.png"), PNG)

    def test_a_stored_orientation_is_never_replaced(self):
        self.go(self.runner())
        record = self.read("pp", 1)
        record["files"][0]["pages"][2]["orientation"] = {"rotation": 90, "skew": None, "vertical": None, "by": "boxes"}
        (self.scan / "pp/regulations/1.json").write_text(json.dumps(record))
        self.reader = lambda spec_file: fake_reader(spec_file, turned={3: 180})
        self.go(self.runner(second_model=self.model))
        self.assertEqual(self.read("pp", 1)["files"][0]["pages"][2]["orientation"]["rotation"], 90)

    def test_a_second_run_does_nothing_and_fetches_nothing(self):
        self.go(self.runner(gpu=["pp_1_2001:p4"]))
        self.fetches.clear()
        again = self.runner(gpu=["pp_1_2001:p4"])
        self.assertEqual(self.go(again), [])
        self.assertEqual(self.fetches, [])

    def test_a_table_the_reader_abstained_on_is_noted_in_the_record_and_not_examined_again(self):
        self.reader = lambda spec: fake_reader(spec, abstain={3})
        self.go(self.runner())
        pages = self.read("pp", 1)["files"][0]["pages"]
        self.assertNotIn(conversion.RULED, pages[2]["candidates"])
        self.assertEqual(pages[2]["ruled_tables"], {conversion.RULED: 0})   # looked and found none, not "not run"
        self.assertNotIn("ruled_tables", pages[0])
        self.fetches.clear()
        self.assertEqual(self.go(self.runner()), [])
        self.assertEqual(self.fetches, [])

    def test_a_ruled_candidate_is_noted_with_the_number_of_tables(self):
        self.go(self.runner())
        pages = self.read("pp", 1)["files"][0]["pages"]
        self.assertEqual(pages[2]["ruled_tables"], {conversion.RULED: len(RULED["tables"])})
        self.assertEqual(pages[2]["candidates"][conversion.RULED], RULED)

    def test_facts_are_stored_beside_the_readings_for_every_page(self):
        self.write("facts", make_record(7, [native(1), scanned(2), native(3)], with_facts=False))
        before = self.read("facts", 7)
        run = self.runner()
        self.go(run)
        record = self.read("facts", 7)
        for old, new in zip(before["files"][0]["pages"], record["files"][0]["pages"]):
            self.assertEqual(new[page_facts.KEY], facts())
            self.assertEqual(new["candidates"], old["candidates"])
            self.assertEqual({key: new[key] for key in old}, old)
        self.assertEqual(record["files"][0][page_facts.KEY], {"poppler": "26.08.0", "dpi": page_facts.DPI})
        self.assertEqual(record["tier_summary"], before["tier_summary"])
        self.fetches.clear()
        self.assertEqual(self.go(self.runner()), [])
        self.assertEqual(self.fetches, [])

    def test_a_page_whose_text_layer_leaves_the_body_unread_is_read_by_indra_in_the_same_visit(self):
        self.write("flag", make_record(8, [native(1), native(2), native(3)], with_facts=False))
        self.reader = lambda spec: fake_reader(spec, image_body={2})
        self.go(self.runner())
        pages = self.read("flag", 8)["files"][0]["pages"]
        self.assertEqual(self.fetches.count("pp_8_2001"), 1)
        self.assertEqual((pages[0]["selected_engine"], pages[2]["selected_engine"]), ("poppler", "poppler"))
        self.assertIn("indra_tiny", pages[1]["candidates"])
        self.assertIn("poppler", pages[1]["candidates"])
        self.assertIn(pages[1]["tier"], (2, 3))
        self.assertEqual(pages[1]["selected_engine"], "indra_tiny")
        # a later reroute keeps it: the facts keep the flag, so the Poppler reading is not taken back
        stats = reroute_file(self.read("flag", 8)["files"][0], load_packaged_router())
        self.assertEqual(stats["engine_changes"], 0)

    def test_a_missing_pdf_is_logged_retried_and_never_touches_the_record(self):
        self.write("other", make_record(3, [stale(1)], "pp_3_2001"))
        before = (self.scan / "pp/regulations/1.json").read_bytes()
        self.missing = {"pp_1_2001"}
        run = self.runner()
        self.go(run)
        self.assertEqual((self.scan / "pp/regulations/1.json").read_bytes(), before)
        self.assertEqual(run.attempts(), {1: archive.MAX_ATTEMPTS})
        self.assertIn("indra_tiny", self.read("other", 3)["files"][0]["pages"][0]["candidates"])   # the rest went on
        self.assertEqual(self.fetches.count("pp_1_2001"), 2 * archive.MAX_ATTEMPTS)
        self.assertNotIn(1, run.finished)

    def test_a_failed_attempt_is_retried_on_the_next_start_and_a_recovered_pdf_finishes(self):
        self.missing = {"pp_1_2001"}
        self.go(self.runner())
        self.missing.clear()
        fetched = len(self.fetches)
        again = self.runner()
        self.go(again)
        self.assertEqual(len(self.fetches), fetched)   # abandoned after three attempts: it waits for --retry
        again.db.execute("DELETE FROM failures")
        self.go(self.runner())
        self.assertIn("indra_tiny", self.read("pp", 1)["files"][0]["pages"][1]["candidates"])

    def test_a_reader_that_dies_leaves_every_record_as_it_was(self):
        before = {n: (self.scan / f"pp/regulations/{n}.json").read_bytes() for n in (1, 2)}
        with patch.object(archive.Run, "execute", return_value=3):
            run = self.runner()
            self.go(run)
        self.assertEqual({n: (self.scan / f"pp/regulations/{n}.json").read_bytes() for n in (1, 2)}, before)
        self.assertEqual(run.attempts(), {1: archive.MAX_ATTEMPTS})
        self.assertEqual(run.examined(), set())
        self.assertEqual(self.leftovers(), [])

    def test_a_page_that_fails_is_kept_for_the_next_attempt_and_the_rest_is_saved(self):
        self.write("pp", make_record(1, [stale(1), stale(2)]))
        specs = []

        def reader(spec):
            pages = json.loads(Path(spec).read_text())["regulations"]["1"]["pp_1_2001"]["pages"]
            specs.append([int(n) for n, job in pages.items() if job["indra"]])
            fake_reader(spec, fail={2} if len(specs) == 1 else ())

        self.reader = reader
        run = self.runner()
        self.go(run)
        self.assertEqual(specs, [[1, 2], [2]])   # the second attempt rereads only the page that failed
        self.assertEqual(run.attempts(), {1: 1})
        pages = self.read("pp", 1)["files"][0]["pages"]
        self.assertTrue(all("indra_tiny" in page["candidates"] for page in pages))
        self.assertIn(1, run.finished)

    def test_a_refused_outcome_changes_nothing(self):
        def reader(spec):
            fake_reader(spec)
            path = next(Path(json.loads(Path(spec).read_text())["out"]).glob("1.json"))
            data = json.loads(path.read_text())
            data["pp_1_2001"]["indra"]["9"] = reading(SCAN)
            path.write_text(json.dumps(data))

        self.reader = reader
        before = (self.scan / "pp/regulations/1.json").read_bytes()
        run = self.runner()
        self.go(run)
        self.assertEqual((self.scan / "pp/regulations/1.json").read_bytes(), before)
        self.assertEqual(run.attempts(), {1: archive.MAX_ATTEMPTS})

    def test_records_are_replaced_whole_and_the_ledger_follows(self):
        self.go(self.runner())
        self.assertEqual(sorted(path.name for path in (self.scan / "pp/regulations").iterdir()), ["1.json", "2.json"])
        rows = archive.read_directory(self.scan / "pp")
        self.assertEqual(rows[1].tier1 + rows[1].tier2 + rows[1].tier3_queued, 4)
        self.assertGreaterEqual(rows[1].tier2 + rows[1].tier3_queued, 3)   # the stale page left Tier 1

    def test_shards_use_the_original_sizes_and_the_gpu_pages(self):
        index = {1: archive.Regulation(1, "x.yaml", "pp", 2001, 1000)}
        run = self.runner(gpu=["pp_1_2001:p4"])
        (batch,) = list(run.plan(index, set()))
        self.assertEqual(batch[2][0].size, 1000 + rp.GPU_PAGE_BYTES)


class AutomaticTableTests(Setup):
    """The pass that reads the automatic tables (``--table-models``): what it plans, keeps and notes."""

    def setUp(self):
        super().setUp()
        self.models = self.base / "table-models"
        self.record = make_record(1, [native(1), scanned(2), scanned(3, TABLE, "Table"), scanned(4, TABLE, "Table"),
                                      scanned(5, TABLE, "Table", queued=True), scanned(6, TABLE, "Table")])
        self.record["files"][0]["pages"][5]["status"] = "failed"
        self.record["files"][0]["pages"][5]["selected_engine"] = None
        self.write("pp", self.record)

    def plan(self, record=None, cells=True):
        return conversion.plan_record(record or self.record, set(), set(), cells=cells)["pp_1_2001"]["cells"]

    def test_only_scanned_pages_with_a_table_block_are_planned_and_only_when_the_models_are_given(self):
        self.assertEqual(self.plan(), [3, 4, 5])
        self.assertEqual(self.plan(cells=False), [])
        pages = self.record["files"][0]["pages"]
        pages[3]["candidates"][table_cells.ENGINE] = CELLS               # a table was found
        pages[4][table_cells.NOTE] = {table_cells.ENGINE: 0}             # looked, found none
        pages[2]["candidates"]["indra_tiny"]["blocks"][0].pop("bbox")    # a Table block without a box
        self.assertEqual(self.plan(), [])
        pages[4][table_cells.NOTE] = {"another_rule": 0}                 # looked by another rule: look again
        self.assertEqual(self.plan(), [5])

    def test_a_table_is_kept_beside_the_reading_and_the_text_of_the_page_does_not_change(self):
        before = copy.deepcopy(self.record["files"][0]["pages"])
        self.go(self.runner(table_models=self.models))
        pages = self.read("pp", 1)["files"][0]["pages"]
        for page, old in zip(pages, before):
            self.assertEqual({key: page[key] for key in ("markdown", "lines", "blocks", "selected_engine", "status", "tier",
                                                         "quality", "source_url")},
                             {key: old[key] for key in ("markdown", "lines", "blocks", "selected_engine", "status", "tier",
                                                        "quality", "source_url")})
            for engine, reading in old["candidates"].items():
                self.assertEqual(page["candidates"][engine], reading)
        for number in (3, 4, 5):
            self.assertEqual(pages[number - 1]["candidates"][table_cells.ENGINE], CELLS)
            self.assertEqual(pages[number - 1][table_cells.NOTE], {table_cells.ENGINE: 1})
        for number in (1, 2, 6):
            self.assertNotIn(table_cells.ENGINE, pages[number - 1]["candidates"])
            self.assertNotIn(table_cells.NOTE, pages[number - 1])

    def test_a_page_with_no_table_is_noted_and_a_rerun_looks_at_nothing_and_fetches_nothing(self):
        self.reader = lambda spec: fake_reader(spec, cells_abstain={4})
        self.go(self.runner(table_models=self.models))
        pages = self.read("pp", 1)["files"][0]["pages"]
        self.assertNotIn(table_cells.ENGINE, pages[3]["candidates"])
        self.assertEqual(pages[3][table_cells.NOTE], {table_cells.ENGINE: 0})   # looked and found none, not "not looked at"
        self.fetches.clear()
        self.assertEqual(self.go(self.runner(table_models=self.models)), [])
        self.assertEqual(self.fetches, [])

    def test_a_failure_leaves_every_other_result_of_the_page_and_the_page_waits_for_the_next_pass(self):
        self.reader = lambda spec: fake_reader(spec, cells_fail={3})
        run = self.runner(table_models=self.models)
        self.go(run)
        pages = self.read("pp", 1)["files"][0]["pages"]
        self.assertIn(conversion.RULED, pages[2]["candidates"])      # the other table reader's result is kept
        self.assertIn(page_facts.KEY, pages[2])
        self.assertNotIn(table_cells.ENGINE, pages[2]["candidates"])
        self.assertNotIn(table_cells.NOTE, pages[2])                 # not looked at: the next plan lists it again
        self.assertEqual(self.plan(self.read("pp", 1)), [3])
        self.assertEqual(pages[3]["candidates"][table_cells.ENGINE], CELLS)
        self.assertIn(1, run.works)

    def test_nothing_is_read_without_the_models(self):
        self.go(self.runner())
        pages = self.read("pp", 1)["files"][0]["pages"]
        self.assertFalse(any(table_cells.ENGINE in page["candidates"] or table_cells.NOTE in page for page in pages))


class LaneTests(Setup):
    class FakePassColab(FakeColab):
        def run(self, name, command):
            if command != rp.UNIT:
                return super().run(name, command)
            remote = self.base / "remote" / name
            with tarfile.open(remote / "unit.tgz") as tar:
                tar.extractall(remote / "r", filter="data")
                self.unit_members = tar.getnames()
            model = self.base / "models" / second_reader.MODEL_NAME   # what the code bundle brings
            if model.is_file():
                (remote / "r/models").mkdir(exist_ok=True)
                shutil.copy(model, remote / "r/models" / model.name)
            tables = self.base / "table-models"   # the table models travel in the code bundle too
            if tables.is_dir():
                shutil.copytree(tables, remote / "r/models/tables", dirs_exist_ok=True)
            code = rp.remote(remote / "r/unit.json", remote / "result.tgz", remote / "scratch")
            if self.garble:
                (remote / "result.tgz").write_bytes(self.garble)
            return f"COLAB-EXIT {code}\n"

    def records(self):
        return [make_record(1, [native(1), stale(2), scanned(3, TABLE, "Table"), scanned(4, queued=True)]),
                make_record(2, [stale(1), scanned(2, queued=True)])]

    def lane_run(self, directory, gpu):
        fake = self.FakePassColab(self.base)
        run = self.runner(gpu=gpu, second_model=self.model)
        batches = list(run.plan({}, set()))
        plan = iter(batches)
        run.plan = lambda index, held: plan
        bundle = self.base / "code.tgz"
        bundle.write_bytes(b"code")
        driver = colab.Driver(run, fake, bundle, 1, lane=rp.PassLane)
        driver.start({}, set())
        try:
            self.assertTrue(driver.go())
        finally:
            driver.release()
        return fake, run

    def test_a_lane_gives_the_records_a_local_run_gives(self):
        gpu = ["pp_1_2001:p4", "pp_2_2001:p2"]
        self.write("local", *self.records())
        self.write("lane", *self.records())
        shutil.copytree(self.scan / "lane", self.base / "lane-input")
        shutil.rmtree(self.scan / "lane")
        self.go(self.runner(gpu=gpu, second_model=self.model))
        local = {n: self.read("local", n) for n in (1, 2)}
        local_bundles = sorted(path.name for path in (self.scan / "records-pass/gpu-bundles").glob("*.zip"))
        shutil.rmtree(self.scan / "local")
        shutil.rmtree(self.scan / "records-pass")   # the lane starts with an empty ledger of what was examined
        shutil.copytree(self.base / "lane-input", self.scan / "lane")
        fake, run = self.lane_run("lane", gpu)
        self.assertEqual({n: self.read("lane", n) for n in (1, 2)}, local)
        self.assertEqual(sorted(path.name for path in (self.scan / "records-pass/gpu-bundles").glob("*.zip")),
                         local_bundles)
        self.assertEqual(fake.sessions, set())
        self.assertEqual(run.finished, {1, 2})
        self.assertEqual(self.leftovers(), [])

    def test_a_lane_is_sent_the_plan_and_no_record(self):
        self.write("lane", *self.records())
        fake, _ = self.lane_run("lane", ["pp_1_2001:p4"])
        self.assertEqual(fake.unit_members, ["unit.json"])
        unit = json.loads((self.base / "remote/ocr-archive-1/r/unit.json").read_text())
        self.assertEqual([item["reg"]["bpk_id"] for item in unit], [1, 2])
        self.assertEqual(unit[0]["work"]["pp_1_2001"]["indra"], [2])
        self.assertEqual(sorted(page for page, item in unit[0]["info"]["pp_1_2001"].items() if "saved" in item), ["3"])
        self.assertNotIn("candidates", json.dumps(unit[0]["work"]))

    def test_a_lane_that_cannot_fetch_leaves_the_record_alone(self):
        self.write("lane", *self.records())
        before = (self.scan / "lane/regulations/1.json").read_bytes()
        self.missing = {"pp_1_2001"}
        _, run = self.lane_run("lane", [])
        self.assertEqual((self.scan / "lane/regulations/1.json").read_bytes(), before)
        self.assertIn(1, run.attempts())
        self.assertIn("indra_tiny", self.read("lane", 2)["files"][0]["pages"][0]["candidates"])

    def archive(self, members, **special):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for name, data in members.items():
                info = special.get(name) or tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        path = self.base / "result.tgz"
        path.write_bytes(buffer.getvalue())
        return path

    def test_a_result_with_anything_unexpected_is_refused_whole(self):
        wanted = {1: {"f": {"entry": {}, "facts": [1], "indra": [1], "tables": [], "gpu": [3], "second": [], "mixed": []}}}
        good = json.dumps(pagejobs.outcome_to_json({"f": {**pagejobs.empty_outcome(), "indra": {1: reading(SCAN)},
                                                    "facts": {1: facts()}, "png": {3}}})).encode()
        failures = b"[]"
        pages = self.base / "pages"
        outcomes, _ = rp.read_pass_result(
            self.archive({"results/1.json": good, "pages/f_p3.png": PNG, "failures.json": failures}), wanted, pages)
        self.assertEqual(sorted(outcomes[1]["f"]["indra"]), [1])
        self.assertEqual((pages / "f_p3.png").read_bytes(), PNG)
        for members in ({"results/2.json": good, "failures.json": failures},       # not requested
                        {"results/1.json": good, "pages/f_p9.png": PNG, "failures.json": failures},   # not requested
                        {"results/1.json": good, "pages/f_p3.png": b"not a png", "failures.json": failures},
                        {"results/1.json": good, "../x": b"1", "failures.json": failures},
                        {"results/1.json": good},                                    # no failures.json, no outcome for 1? it has
                        {"failures.json": failures}):
            with self.assertRaises(colab.ResultError, msg=list(members)):
                rp.read_pass_result(self.archive(members), wanted, self.base / "other")
        with self.assertRaises(colab.ResultError):
            rp.read_pass_result(self.base / "missing.tgz", wanted, self.base / "other")


class MixedTests(Setup):
    """The mixed reading of pages of early laws, beside the Indra readings."""

    SHA = "a" * 64
    LM = "language model of the guided reading"

    def setUp(self):
        super().setUp()
        self.lm = self.base / "lm.npz"
        self.lm.write_bytes(self.LM.encode())
        self.early = make_record(1, [scanned(1), scanned(2, queued=True)], file_id="pp_1_1970")
        self.late = make_record(2, [scanned(1)], file_id="pp_2_2001")
        self.write("pp", self.early, self.late)

    def runner(self, gpu=(), cls=rp.LocalPass, **options):
        return super().runner(gpu, cls, second_model=self.model, lm_model=self.lm, lm_sha256=self.SHA, mixed=True,
                              **options)

    def pages(self, bpk_id=1):
        return self.read("pp", bpk_id)["files"][0]["pages"]

    def mixed_pages(self, bpk_id=1):
        return {page["page"]: page.get("candidates", {}).get("indra_mixed") for page in self.pages(bpk_id)}

    def test_only_indonesian_pages_of_laws_before_the_limit_are_planned_and_a_finished_page_is_not_again(self):
        work = conversion.plan_record(self.early, set(), set(), None, self.SHA)
        self.assertEqual([1, 2], work["pp_1_1970"]["mixed"])   # a page queued for the GPU reader has its Indra text still
        self.assertIsNone(conversion.plan_record(self.late, set(), set(), None, self.SHA))
        self.assertEqual([], conversion.plan_record(self.early, set(), set(), "0" * 64)["pp_1_1970"]["mixed"]
                         if conversion.plan_record(self.early, set(), set(), "0" * 64) else [])
        with patch.object(mixedjudge, "page_label", lambda reading: "en"):
            self.assertIsNone(conversion.plan_record(self.early, set(), set(), None, self.SHA))
        with patch.object(mixedjudge, "YEAR_BEFORE", 1970):
            self.assertIsNone(conversion.plan_record(self.early, set(), set(), None, self.SHA))
        self.early["files"][0]["pages"][0]["candidates"]["indra_mixed"] = {
            "recognizer_sha256": mixedjudge.RECOGNIZER_SHA256, "model_sha256": self.SHA, "edits": []}
        self.assertEqual([2], conversion.plan_record(self.early, set(), set(), None, self.SHA)["pp_1_1970"]["mixed"])

    def test_the_job_needs_the_flag(self):
        self.go(super().runner(second_model=self.model, lm_model=self.lm, lm_sha256=self.SHA))
        self.assertEqual({1: None, 2: None}, self.mixed_pages())

    def test_a_page_gets_a_mixed_candidate_and_nothing_else_about_it_changes(self):
        self.reader = lambda spec: fake_reader(
            spec, mixed_text=lambda text: text.replace("Pasal 2", "Pasal 3").replace("berlaku.", "berlaku,"))
        before = self.read("pp", 1)
        self.go(self.runner())
        after = self.read("pp", 1)
        candidate = self.mixed_pages()[1]
        self.assertEqual(["3", "berlaku,"], [edit["new"] for edit in candidate["edits"]])
        self.assertEqual(["2", "berlaku."], [edit["old"] for edit in candidate["edits"]])
        self.assertEqual(mixedjudge.RECOGNIZER_SHA256, candidate["recognizer_sha256"])
        self.assertEqual(self.SHA, candidate["model_sha256"])
        self.assertTrue(candidate["lines"][0]["text"].endswith("3"))
        self.assertEqual([{"line": 0, "box": [10, 0, 500, 40], "stock": "Pasal 2", "mixed": "Pasal 3",
                           "words": [["2", "3"]], "second": "Pasal 3", "taken": True}], candidate["disputed"])
        for old, new in zip(before["files"][0]["pages"], after["files"][0]["pages"]):
            self.assertEqual(old["candidates"]["indra_tiny"], new["candidates"]["indra_tiny"])
            other = ("candidates", "second_reading", "orientation", "ruled_tables")   # what the other jobs of the pass add
            self.assertEqual({k: v for k, v in old.items() if k not in other}, {k: v for k, v in new.items() if k not in other})
            self.assertEqual(set(old["candidates"]), set(new["candidates"]) - {"indra_mixed"})
        self.assertEqual(self.mixed_pages(2), {1: None})

    def test_the_second_reader_settles_a_disputed_line_only_when_it_prints_the_same_numbers(self):
        self.reader = lambda spec: fake_reader(spec, mixed_text=lambda text: text.replace("Pasal 2", "Pasal 3"),
                                               mixed_second_text=lambda text: text.replace("3", "2"))
        self.go(self.runner())
        candidate = self.mixed_pages()[1]
        self.assertEqual([], candidate["edits"])
        self.assertEqual([("Pasal 2", "Pasal 3", "Pasal 2", False)],
                         [(d["stock"], d["mixed"], d["second"], d["taken"]) for d in candidate["disputed"]])

    def test_a_mixed_reading_that_fails_costs_nothing_else_and_is_tried_again(self):
        def broken(spec):
            fake_reader(spec)
            for path in Path(json.loads(Path(spec).read_text())["out"]).glob("*.json"):
                data = json.loads(path.read_text())
                for got in data.values():
                    got["mixed"] = {}
                    got["errors"].append("pp_1_1970 page 1: mixed reading failed: boom")
                path.write_text(json.dumps(data))
        self.reader = broken
        run = self.runner()
        self.go(run)
        self.assertEqual({1: None, 2: None}, self.mixed_pages())
        self.assertEqual(set(run.attempts()), {1})
        self.reader = fake_reader
        again = self.runner()
        again.db.execute("DELETE FROM failures")
        self.go(again)
        self.assertTrue(all(self.mixed_pages().values()))

    def test_a_page_that_is_not_the_stored_reading_keeps_it_gets_no_candidate_and_does_not_fail_the_law(self):
        before = self.read("pp", 1)["files"][0]["pages"][0]
        self.reader = lambda spec: fake_reader(spec, unlike={1})
        run = self.runner()
        self.go(run)
        self.assertEqual((None, True), (self.mixed_pages()[1], bool(self.mixed_pages()[2])))
        self.assertEqual(before["candidates"], self.pages()[0]["candidates"])   # the other jobs of the pass still add their own
        self.assertEqual((set(), 2), (set(run.attempts()), run.stored["unlike_pages"]))   # page 1 of both laws
        sha = self.early["files"][0]["sha256"]
        self.assertIn(("unlike", sha, 1), run.examined())
        work = conversion.plan_record(self.early, set(), run.examined(), None, self.SHA, guided_with=self.SHA)["pp_1_1970"]
        self.assertEqual(([2], []), (work["mixed"], work["guided"]))   # the page is looked at and neither job wants it

    def test_an_outcome_may_hold_mixed_readings_only_for_planned_pages_and_only_whole_ones(self):
        work = {"f": {"entry": {}, "facts": [], "indra": [], "tables": [], "gpu": [], "second": [], "mixed": [3]}}
        found = {"rotation": 0, "stock_edits": [], "reading": reading(SCAN), "edits": [], "second": {"0": "Pasal 2"}}
        got = {"f": {**pagejobs.empty_outcome(), "mixed": {3: found}}}
        pagejobs.check_outcome(work, got)
        self.assertEqual(pagejobs.outcome_from_json(json.loads(json.dumps(pagejobs.outcome_to_json(got)))), got)
        for bad in ({9: found}, {3: {**found, "rotation": 45}}, {3: {**found, "edits": "x"}},
                    {3: {**found, "reading": {"lines": []}}}, {3: {**found, "second": {"x": "1"}}},
                    {3: {k: v for k, v in found.items() if k != "second"}}, {3: None}):
            with self.assertRaises(ValueError, msg=bad):
                pagejobs.check_outcome(work, {"f": {**got["f"], "mixed": bad}})
        self.assertEqual(pagejobs.remaining(work, {"f": pagejobs.empty_outcome()})["f"]["mixed"], [3])
        self.assertIsNone(pagejobs.remaining(work, got))


class GuidedTests(Setup):
    """The guided reading of stored pages: pages Indra read before, which get edits beside their raw reading."""

    SHA = "b" * 64
    OTHER = "c" * 64

    def setUp(self):
        super().setUp()
        self.lm = self.base / "lm.npz"
        self.lm.write_bytes(b"language model")
        self.record = make_record(1, [scanned(1), scanned(2, queued=True), scanned(3), native(4)])
        self.write("pp", self.record)

    def runner(self, gpu=(), cls=rp.LocalPass, **options):
        return super().runner(gpu, cls, lm_model=self.lm, lm_sha256=self.SHA, **options)

    def pages(self):
        return {page["page"]: page for page in self.read("pp", 1)["files"][0]["pages"]}

    def plan(self, record=None, examined=(), mixed_with=None, guided_with=None):
        work = conversion.plan_record(record or self.record, set(), set(examined), None, mixed_with,
                                      guided_with=guided_with or self.SHA)
        return work["pp_1_2001"]["guided"] if work else []

    def test_a_stored_indonesian_indra_page_is_planned_queued_pages_too_and_a_page_without_it_is_not(self):
        self.assertEqual([1, 2, 3], self.plan())
        pages = self.record["files"][0]["pages"]
        pages[0]["candidates"]["indra_tiny_lm"] = {"model_sha256": self.SHA, "edits": []}
        pages[1]["candidates"]["indra_tiny_lm"] = {"model_sha256": self.OTHER, "edits": []}
        self.assertEqual([2, 3], self.plan())   # a guided reading by another language model does not count
        pages[2]["selected_engine"] = "lightonocr_2_1b"
        self.assertEqual([2], self.plan())
        with patch.object(mixedjudge, "page_label", lambda reading: "en"):
            self.assertEqual([], self.plan())
        pages[1]["candidates"]["indra_tiny"]["lines"] = []
        self.assertEqual([], self.plan())
        self.assertIsNone(conversion.plan_record(self.record, set(), set(), None, None))   # no model, no job

    def test_a_page_the_mixed_reader_covers_is_not_planned_for_both(self):
        early = make_record(1, [scanned(1), scanned(2, queued=True)], file_id="pp_1_1970")
        work = conversion.plan_record(early, set(), set(), None, self.SHA, guided_with=self.SHA)["pp_1_1970"]
        self.assertEqual(([1, 2], []), (work["mixed"], work["guided"]))
        early["files"][0]["pages"][0]["candidates"]["indra_mixed"] = {
            "recognizer_sha256": mixedjudge.RECOGNIZER_SHA256, "model_sha256": self.SHA, "edits": []}
        work = conversion.plan_record(early, set(), set(), None, self.SHA, guided_with=self.SHA)["pp_1_1970"]
        self.assertEqual(([2], []), (work["mixed"], work["guided"]))   # a finished mixed page is not the guided job's
        work = conversion.plan_record(early, set(), set(), None, None, guided_with=self.SHA)["pp_1_1970"]
        self.assertEqual([1, 2], work["guided"])   # without the mixed reader the guided one reads them

    def test_a_page_that_was_looked_at_is_not_planned_again(self):
        sha = self.record["files"][0]["sha256"]
        seen = [("unlike", sha, 1), (conversion.guided_step(self.SHA), sha, 2), (conversion.guided_step(self.OTHER), sha, 3)]
        self.assertEqual([3], self.plan(examined=seen))
        early = make_record(1, [scanned(1)], file_id="pp_1_1970")
        sha = early["files"][0]["sha256"]
        work = conversion.plan_record(early, set(), {("unlike", sha, 1)}, None, self.SHA, guided_with=self.SHA)
        self.assertIsNone(work)   # neither the mixed nor the guided job takes a page that is not its stored reading

    def test_edits_become_a_candidate_beside_the_raw_reading_and_the_rest_of_the_page_stays(self):
        old = self.read("pp", 1)
        edit = {"line": 0, "token": 1, "box": [10, 0, 500, 40], "old": "2", "new": "3", "min_p": .9, "support_p": .8}
        self.reader = lambda spec: fake_reader(spec, guided_edits={1: [edit]})
        run = self.runner()
        self.go(run)
        pages = self.pages()
        candidate = pages[1]["candidates"]["indra_tiny_lm"]
        self.assertEqual((self.SHA, ["3"]), (candidate["model_sha256"], [e["new"] for e in candidate["edits"]]))
        self.assertTrue(candidate["lines"][0]["text"].endswith("3"))
        self.assertEqual(pages[1]["candidates"]["indra_tiny"], old["files"][0]["pages"][0]["candidates"]["indra_tiny"])
        self.assertEqual("indra_tiny", pages[1]["selected_engine"])
        self.assertEqual("tier3_queued", pages[2]["status"])
        self.assertNotIn("indra_tiny_lm", pages[2]["candidates"])   # read, no edit: nothing is added
        self.assertNotIn("indra_tiny_lm", pages[4]["candidates"])
        self.assertEqual({"guided_stored_pages": 1, "guided_unedited_pages": 2, "unlike_pages": 0}, dict(run.stored))
        self.assertEqual(set(), set(run.attempts()))

    def test_a_page_read_without_edits_is_not_planned_again_and_a_second_run_reads_nothing(self):
        run = self.runner()
        self.go(run)
        self.assertEqual({k: 3 for k in ("guided_unedited_pages",)}, {k: v for k, v in run.stored.items() if v})
        before = list(self.fetches)
        self.go(self.runner())
        self.assertEqual(before, self.fetches)
        self.assertEqual([], self.plan(examined=self.runner().examined()))
        self.assertEqual([1, 2, 3], self.plan(examined=self.runner().examined(), guided_with=self.OTHER))   # another model reads again

    def test_a_page_that_is_not_the_stored_reading_keeps_it_and_fails_nothing(self):
        before = self.read("pp", 1)
        self.reader = lambda spec: fake_reader(spec, unlike={2})
        run = self.runner()
        self.go(run)
        self.assertEqual(before["files"][0]["pages"][1], self.pages()[2])
        self.assertEqual({"guided_unedited_pages": 2, "unlike_pages": 1}, {k: v for k, v in run.stored.items() if v})
        self.assertEqual(set(), set(run.attempts()))
        sha = before["files"][0]["sha256"]
        self.assertIn(("unlike", sha, 2), run.examined())
        self.assertNotIn(("unlike", sha, 1), run.examined())
        self.assertEqual([], self.plan(examined=run.examined()))   # the page that was not the stored reading waits for nothing

    def test_a_pass_that_does_not_name_the_language_model_plans_no_guided_page(self):
        self.assertEqual([], list(super().runner().plan({}, set())))   # the pages have nothing else to do

    def test_an_outcome_may_hold_guided_readings_only_for_planned_pages_and_only_whole_ones(self):
        work = {"f": {"entry": {}, "facts": [], "indra": [], "tables": [], "gpu": [], "second": [], "mixed": [4],
                      "guided": [3]}}
        got = {"f": {**pagejobs.empty_outcome(), "again": {3: []}, "unlike": {4}}}
        pagejobs.check_outcome(work, got)
        for bad in ({"again": {5: []}}, {"again": {3: "x"}}, {"again": {3: [1]}}, {"unlike": {5}},
                    {"again": {3: []}, "unlike": {3}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pagejobs.check_outcome(work, {"f": {**pagejobs.empty_outcome(), **bad}})
        self.assertEqual(pagejobs.remaining(work, got), None)
        self.assertEqual(pagejobs.remaining(work, {"f": pagejobs.empty_outcome()})["f"]["guided"], [3])
        round_trip = pagejobs.outcome_from_json(json.loads(json.dumps(pagejobs.outcome_to_json(got))))
        self.assertEqual((round_trip["f"]["again"], round_trip["f"]["unlike"]), ({3: []}, {4}))
        total = pagejobs.merge_outcome({}, got)
        self.assertEqual((total["f"]["again"], total["f"]["unlike"]), ({3: []}, {4}))

    def test_a_lane_gives_the_records_a_local_run_gives(self):
        class Lane(LaneTests.FakePassColab):
            def run(self, name, command):
                if not command.startswith(rp.UNIT.rstrip("\n")):
                    return super().run(name, command)
                remote = self.base / "remote" / name
                with tarfile.open(remote / "unit.tgz") as tar:
                    tar.extractall(remote / "r", filter="data")
                (remote / "r/models").mkdir(exist_ok=True)
                shutil.copy(self.base / "lm.npz", remote / "r/models" / rp.LM_NAME)   # what the code bundle brings
                code = rp.remote(remote / "r/unit.json", remote / "result.tgz", remote / "scratch", command.split()[-1])
                return f"COLAB-EXIT {code}\n"

        self.SHA = hashlib.sha256(self.lm.read_bytes()).hexdigest()
        edit = {"line": 0, "token": 1, "box": [10, 0, 500, 40], "old": "2", "new": "3", "min_p": .9, "support_p": .8}
        self.reader = lambda spec: fake_reader(spec, guided_edits={1: [edit]}, unlike={3})
        self.go(self.runner())
        local = self.read("pp", 1)
        self.write("pp", self.record)
        shutil.rmtree(self.scan / "records-pass")   # the lane starts with an empty ledger of what was examined
        run = self.runner()
        plan = iter(list(run.plan({}, set())))
        run.plan = lambda index, held: plan
        bundle = self.base / "code.tgz"
        bundle.write_bytes(b"code")
        driver = colab.Driver(run, Lane(self.base), bundle, 1, lane=rp.PassLane)
        driver.start({}, set())
        try:
            self.assertTrue(driver.go())
        finally:
            driver.release()
        self.assertEqual(self.read("pp", 1), local)
        self.assertEqual({"guided_stored_pages": 1, "guided_unedited_pages": 1, "unlike_pages": 1}, dict(run.stored))
        self.assertIn(("unlike", self.record["files"][0]["sha256"], 3), run.examined())


class SecondTests(Setup):
    """The second reading of the lines that hold numbers, beside the Indra readings."""

    def setUp(self):
        super().setUp()
        self.record = make_record(1, [native(1), stale(2), scanned(3, TABLE, "Table"), scanned(4, queued=True)])
        self.quiet = make_record(2, [native(1), scanned(2)])
        self.write("pp", self.record, self.quiet)

    def sha(self):
        return second_reader.verify_model(self.model)

    def pages(self, bpk_id=1):
        return self.read("pp", bpk_id)["files"][0]["pages"]

    def test_pages_whose_text_is_an_indra_reading_without_a_second_reading_by_this_model_are_planned(self):
        done, other, nobox = scanned(2), scanned(3), scanned(4)
        done["second_reading"] = second(done["candidates"]["indra_tiny"]["lines"])
        other["second_reading"] = {**second(other["candidates"]["indra_tiny"]["lines"]), "model_sha256": "0" * 64}
        for line in nobox["candidates"]["indra_tiny"]["lines"]:
            del line["box"]
        record = make_record(1, [native(1), done, other, nobox, scanned(5, queued=True), scanned(6)])
        record["files"][0]["pages"][5]["status"] = "needs_review"
        work = conversion.plan_record(record, set(), set(), self.sha())
        self.assertEqual(work["pp_1_2001"]["second"], [3, 5, 6])   # 5 is queued for Tier 3: its text is still Indra's
        self.assertNotIn("second", json.dumps(conversion.plan_record(record, set(), set()) or {}).replace('"second": []', ""))
        record["files"][0]["pages"][2]["second_reading"]["model_sha256"] = self.sha()
        self.assertEqual(conversion.plan_record(record, set(), set(), self.sha())["pp_1_2001"]["second"], [5, 6])

    def test_the_jobs_of_a_page_carry_its_lines(self):
        work = conversion.plan_record(self.record, set(), set(), self.sha())
        run = self.runner(second_model=self.model)
        info = run.page_info(rp.Regulation(1, "pp/regulations/1.json", "pp", 2001, None), work)
        jobs = conversion.page_jobs(work["pp_1_2001"], info["pp_1_2001"])
        self.assertTrue(jobs["3"]["second"])
        self.assertEqual([line["text"] for line in jobs["3"]["lines"]],
                         [line["text"] for line in self.record["files"][0]["pages"][2]["candidates"]["indra_tiny"]["lines"]])
        self.assertTrue(all(set(line) == {"text", "conf", "box"} for line in jobs["3"]["lines"]))
        self.assertTrue(jobs["3"]["orient"])
        self.assertIsNone(jobs["3"]["orientation"])
        self.assertFalse(jobs["2"]["second"])
        self.assertIsNone(jobs["2"]["lines"])

    def test_an_outcome_may_hold_second_readings_for_planned_pages_and_pages_read_in_the_same_visit(self):
        work = {"f": {"entry": {}, "facts": [], "indra": [1], "tables": [], "gpu": [], "second": [5], "mixed": []}}
        lines = reading(SCAN)["lines"]
        got = {"f": {**pagejobs.empty_outcome(), "indra": {1: reading(SCAN)}, "second": {1: second(lines), 5: second(lines)}}}
        pagejobs.check_outcome(work, got)
        for bad in ({9: second(lines)}, {5: {**second(lines), "model_sha256": "0" * 64}}, {5: {**second(lines), "engine": "x"}},
                    {5: {"engine": second_reader.ENGINE, "model_sha256": second_reader.MODEL_SHA256,
                         "lines": {"x": {"text": "1", "conf": 1}}}}, {5: None}):
            with self.assertRaises(ValueError, msg=bad):
                pagejobs.check_outcome(work, {"f": {**got["f"], "second": bad}})
        self.assertEqual(pagejobs.outcome_from_json(json.loads(json.dumps(pagejobs.outcome_to_json(got)))), got)

    def test_a_second_reading_is_added_beside_every_reading_and_changes_none(self):
        before = self.read("pp", 1)
        self.go(self.runner(gpu=["pp_1_2001:p4"], second_model=self.model))
        after = self.read("pp", 1)
        for old, new in zip(before["files"][0]["pages"], after["files"][0]["pages"]):
            for engine, saved in old["candidates"].items():
                self.assertEqual(new["candidates"][engine], saved)
            self.assertEqual({k: v for k, v in new.items() if k not in ("second_reading", "candidates", "markdown", "lines",
                                                                       "blocks", "status", "tier", "selected_engine",
                                                                       "quality", "ruled_tables", "orientation")},
                             {k: v for k, v in old.items() if k not in ("second_reading", "candidates", "markdown", "lines",
                                                                       "blocks", "status", "tier", "selected_engine",
                                                                       "quality", "ruled_tables", "orientation")})
        pages = {page["page"]: page for page in after["files"][0]["pages"]}
        for number in (2, 3):   # 2 was read by Indra in this pass, 3 had its reading
            reading_of = pages[number]["second_reading"]
            self.assertEqual((reading_of["engine"], reading_of["model_sha256"]), (second_reader.ENGINE, self.sha()))
            self.assertEqual(set(reading_of["lines"]), {"0"})
        self.assertNotIn("second_reading", pages[1])
        self.assertEqual(set(pages[4]["second_reading"]["lines"]), {"0"})   # queued for Tier 3, its text is still Indra's
        self.assertEqual(pages[2]["candidates"]["indra_tiny"]["lines"][0]["text"], "Pasal 2")
        self.assertEqual(self.read("pp", 2)["files"][0]["pages"][1]["second_reading"]["lines"], {"0": {"text": "Pasal 2", "conf": 0.9}})

    def test_a_second_run_reads_nothing_and_another_model_is_read_again(self):
        self.go(self.runner(second_model=self.model))
        self.fetches.clear()
        self.go(self.runner(second_model=self.model))
        self.assertEqual(self.fetches, [])
        record = self.read("pp", 2)
        record["files"][0]["pages"][1]["second_reading"]["model_sha256"] = "0" * 64
        (self.scan / "pp/regulations/2.json").write_text(json.dumps(record))
        self.go(self.runner(second_model=self.model))
        self.assertEqual(self.fetches, ["pp_2_2001"])
        self.assertEqual(self.pages(2)[1]["second_reading"]["model_sha256"], self.sha())

    def test_the_job_is_left_out_without_a_model(self):
        self.go(self.runner())
        self.assertTrue(all("second_reading" not in page for page in self.pages()))
        self.assertEqual(self.fetches, ["pp_1_2001"])

    def test_a_second_reading_that_fails_costs_nothing_else_and_is_tried_again(self):
        self.reader = lambda spec: fake_reader(spec, second_fail=(3,))
        run = self.runner(second_model=self.model)
        self.go(run)
        pages = {page["page"]: page for page in self.pages()}
        self.assertIn("pdf_facts_v1", pages[3])
        self.assertNotIn("second_reading", pages[3])   # planned, failed: the regulation stays on the list
        self.assertIn("indra_tiny", pages[2]["candidates"])   # the Indra page read in the same visit is kept
        self.assertEqual(set(run.attempts()), {1})
        self.assertIn("second_reading", self.pages(2)[1])
        self.reader = fake_reader
        self.fetches.clear()
        again = self.runner(second_model=self.model)
        again.db.execute("DELETE FROM failures")   # what --retry does
        self.go(again)
        self.assertIn("second_reading", {page["page"]: page for page in self.pages()}[3])
        self.assertEqual(self.fetches, ["pp_1_2001"])

    def test_the_text_a_second_reader_gives_never_replaces_the_stored_text(self):
        self.reader = lambda spec: fake_reader(spec, second_text=lambda line: line["text"].replace("2", "7"))
        self.go(self.runner(second_model=self.model))
        page = self.pages(2)[1]
        self.assertEqual(page["second_reading"]["lines"]["0"]["text"], "Pasal 7")
        self.assertEqual(page["candidates"]["indra_tiny"]["lines"][0]["text"], "Pasal 2")
        self.assertEqual(page["lines"][0]["text"], "Pasal 2")
        self.assertIn("Pasal 2", page["markdown"])

    def test_loading_the_second_reader_first_does_not_hide_the_other_engines(self):
        """Found by a real run: a reader process that made a second reading before an Indra reading had no Indra."""
        class Loaded:
            ocr = "ruled"

        fakes = types.SimpleNamespace(__version__=rp.INDRA_VERSION, load=lambda **options: Loaded(),
                                      setNumThreads=lambda n: None)
        with patch.dict(pagejobs._engines, clear=True), patch.dict(sys.modules, {"cv2": fakes, "indra_ocr": fakes}), \
                patch.object(second_reader, "SecondReader", lambda path, threads: ("second", str(path), threads)):
            self.assertEqual(pagejobs.second_engine("m.onnx"), ("second", "m.onnx", 2))
            self.assertEqual(set(pagejobs.engines()), {"second", "read", "ruled"})

    def unit(self, directory):
        run = self.runner(second_model=self.model)
        batches = list(run.plan({}, set()))
        members = [reg for _, _, group in batches for reg in group]
        items = [{"reg": rp.asdict(reg), "work": run.works[reg.bpk_id], "info": run.page_info(reg, run.works[reg.bpk_id])}
                 for reg in members]
        directory.mkdir(parents=True)
        (directory / "unit.json").write_text(json.dumps(items))
        return directory / "unit.json"

    def test_a_session_without_the_pinned_model_does_nothing_and_says_so(self):
        for name, put in (("missing", None), ("other file", b"another model")):
            with self.subTest(name):
                shutil.rmtree(self.base / "lane", ignore_errors=True)
                unit = self.unit(self.base / "lane")
                if put:
                    (unit.parent / "models").mkdir()
                    (unit.parent / "models" / second_reader.MODEL_NAME).write_bytes(put)
                self.fetches.clear()
                self.assertEqual(rp.remote(unit, self.base / "lane-result.tgz", self.base / "lane-scratch"), rp.EXIT_MODEL)
                self.assertFalse((self.base / "lane-result.tgz").exists())
                self.assertEqual(self.fetches, [])

    def test_the_session_reads_with_the_model_that_came_with_the_code(self):
        unit = self.unit(self.base / "lane")
        (unit.parent / "models").mkdir()
        shutil.copy(self.model, unit.parent / "models" / second_reader.MODEL_NAME)
        self.assertEqual(rp.remote(unit, self.base / "lane-result.tgz", self.base / "lane-scratch"), 0)
        with tarfile.open(self.base / "lane-result.tgz") as tar:
            outcome = json.loads(tar.extractfile("results/1.json").read())
        self.assertEqual(sorted(outcome["pp_1_2001"]["second"]), ["2", "3", "4"])   # read now, read before, queued


class LanguageModelTests(unittest.TestCase):
    def test_the_colab_command_names_the_pinned_model_only_when_there_is_one(self):
        lane = rp.PassLane.__new__(rp.PassLane)
        for sha, expected in ((None, rp.UNIT), ("c" * 64, rp.UNIT.rstrip("\n") + " --lm-sha256 " + "c" * 64 + "\n")):
            lane.driver = type("Driver", (), {"run": type("Run", (), {"lm_sha256": sha})()})()
            self.assertEqual(lane.command, expected)

    def test_a_session_without_the_pinned_model_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            unit = Path(temp) / "unit.json"
            unit.write_text("[]")
            self.assertEqual(rp.remote(unit, Path(temp) / "r.tgz", Path(temp) / "s", "c" * 64), rp.EXIT_MODEL)


class CommandTests(Setup):
    def test_lanes_do_the_whole_job_from_the_command(self):
        self.write("pp", make_record(1, [native(1), stale(2), scanned(3, queued=True)]))
        listing = self.base / "gpu.json"
        listing.write_text(json.dumps(["pp_1_2001:p3"]))
        fake = LaneTests.FakePassColab(self.base)
        with patch.object(Path, "cwd", return_value=self.repo), patch.object(rp.signal, "signal"):
            code = rp.main(["--second-model", str(self.model), "--lanes", "1", "--gpu-pages", str(listing), "--scan", str(self.scan),
                            "--work", str(self.work)], colab=fake)
        self.assertEqual(code, 0)
        self.assertIn("indra_tiny", self.read("pp", 1)["files"][0]["pages"][1]["candidates"])
        self.assertEqual(len(list((self.scan / "records-pass/gpu-bundles").glob("*.zip"))), 1)
        self.assertEqual(fake.sessions, set())

    def run_main(self, *arguments):
        with patch.object(Path, "cwd", return_value=self.repo), patch.object(rp.signal, "signal"):
            return rp.main(["--scan", str(self.scan), "--work", str(self.work), *map(str, arguments)],
                           colab=LaneTests.FakePassColab(self.base))

    def test_a_missing_or_other_model_stops_the_run_before_anything_is_fetched(self):
        self.write("pp", make_record(1, [native(1), stale(2), scanned(3)]))
        before = (self.scan / "pp/regulations/1.json").read_bytes()
        other = self.base / "other.onnx"
        other.write_bytes(b"not the model")
        for name, arguments in (("missing", ["--second-model", self.base / "nothing.onnx"]),
                                ("other file", ["--second-model", other]), ("default place", [])):
            for extra in ((), ("--plan",), ("--lanes", 1)):
                with self.subTest(name, extra=extra), self.assertRaises(SystemExit) as stop:
                    self.run_main(*arguments, *extra)
                self.assertEqual(stop.exception.code, rp.EXIT_MODEL)
                self.assertEqual((self.scan / "pp/regulations/1.json").read_bytes(), before)
                self.assertEqual(self.fetches, [])
        self.assertEqual(self.run_main("--no-second-reading"), 0)
        self.assertNotIn("second_reading", json.dumps(self.read("pp", 1)))

    def test_the_default_place_of_the_model_is_beside_the_records(self):
        self.write("pp", make_record(1, [native(1), scanned(2)]))
        (self.scan / "models").mkdir()
        shutil.copy(self.model, self.scan / "models" / second_reader.MODEL_NAME)
        self.assertEqual(self.run_main(), 0)
        self.assertIn("second_reading", self.read("pp", 1)["files"][0]["pages"][1])

    def test_the_model_goes_to_the_lane_with_the_code_and_only_when_it_is_used(self):
        self.write("pp", make_record(1, [native(1), stale(2), scanned(3)]))
        bundles = []
        real = colab.build_code_bundle

        def spy(repo, target, extra=None):
            real(repo, target, extra)
            with tarfile.open(target) as tar:
                bundles.append({name: tar.extractfile(name).read() for name in tar.getnames() if name.startswith("models/")})
        with patch.object(colab, "build_code_bundle", spy):
            self.assertEqual(self.run_main("--second-model", self.model, "--lanes", 1), 0)
            self.write("uu", make_record(3, [stale(1)], file_id="uu_3_2001"))
            self.assertEqual(self.run_main("--no-second-reading", "--lanes", 1), 0)
        self.assertEqual(bundles, [{f"models/{second_reader.MODEL_NAME}": MODEL}, {}])
        self.assertIn("second_reading", self.read("pp", 1)["files"][0]["pages"][2])

    def test_the_table_models_are_checked_before_anything_is_planned_and_go_to_the_lane_when_used(self):
        self.write("pp", make_record(1, [native(1), stale(2), scanned(3, TABLE, "Table")]))
        folder = self.base / "table-models"
        folder.mkdir()
        files = {model["file"]: f"model {name}".encode() for name, model in table_cells.MODELS.items()}
        for name, data in files.items():
            (folder / name).write_bytes(data)
        pinned = {name: {**model, "sha256": hashlib.sha256(files[model["file"]]).hexdigest()}
                  for name, model in table_cells.MODELS.items()}
        before = (self.scan / "pp/regulations/1.json").read_bytes()
        with self.assertRaises(SystemExit) as stop:   # the files are not the pinned ones
            self.run_main("--second-model", self.model, "--table-models", folder, "--plan")
        self.assertEqual(stop.exception.code, rp.EXIT_MODEL)
        with self.assertRaises(SystemExit) as stop:   # the second reader is part of the rule
            self.run_main("--no-second-reading", "--table-models", folder, "--plan")
        self.assertEqual(stop.exception.code, 2)
        self.assertEqual((self.scan / "pp/regulations/1.json").read_bytes(), before)
        bundles = []
        real = colab.build_code_bundle

        def spy(repo, target, extra=None):
            real(repo, target, extra)
            with tarfile.open(target) as tar:
                bundles.append(sorted(name for name in tar.getnames() if name.startswith("models/")))
        with patch.dict(table_cells.MODELS, pinned), patch.object(colab, "build_code_bundle", spy):
            self.assertEqual(self.run_main("--second-model", self.model, "--table-models", folder, "--lanes", 1), 0)
        self.assertEqual(bundles, [sorted([f"models/{second_reader.MODEL_NAME}",
                                           *(f"models/tables/{name}" for name in files)])])
        page = self.read("pp", 1)["files"][0]["pages"][2]
        self.assertEqual(page[table_cells.NOTE], {table_cells.ENGINE: 1})   # the lane's reader had the models too

    def test_a_regulation_too_big_for_a_lane_is_left_for_a_local_run(self):
        (self.repo / "data/mapping/pp/2001").mkdir(parents=True)
        (self.repo / "data/mapping/pp/2001/pp_1_2001.yaml").write_text(
            "id: pp_1_2001\nbpk_id: 1\narchive_url: https://archive.org/download/item/pp_1_2001.pdf\n"
            f"sha256: {'a' * 64}\nbytes: {rp.LANE_RESULT_BYTES + 1}\n")
        self.write("pp", make_record(1, [native(1), stale(2)]))
        before = (self.scan / "pp/regulations/1.json").read_bytes()
        fake = LaneTests.FakePassColab(self.base)
        with patch.object(Path, "cwd", return_value=self.repo), patch.object(rp.signal, "signal"):
            rp.main(["--second-model", str(self.model), "--lanes", "1", "--scan", str(self.scan), "--work", str(self.work)], colab=fake)
        self.assertEqual((self.scan / "pp/regulations/1.json").read_bytes(), before)
        self.assertEqual(self.fetches, [])

    def test_it_refuses_while_the_archive_runner_or_the_colab_driver_runs(self):
        (self.scan / "archive").mkdir(parents=True)
        for name in (".writer.lock", ".colab.lock"):
            with (self.scan / "archive" / name).open("a") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                with self.assertRaises(SystemExit), patch.object(Path, "cwd", return_value=self.repo):
                    rp.main(["--second-model", str(self.model), "--scan", str(self.scan), "--work", str(self.work)])

    def test_plan_prints_the_work_and_writes_nothing(self):
        self.write("pp", make_record(1, [native(1), stale(2)]))
        before = (self.scan / "pp/regulations/1.json").read_bytes()
        with patch.object(Path, "cwd", return_value=self.repo), patch("builtins.print"), \
                patch.object(rp, "log") as log:
            self.assertEqual(rp.main(["--plan", "--second-model", str(self.model), "--scan", str(self.scan), "--work", str(self.work)]), 0)
        self.assertIn("1 regulations, 1 PDFs, 0 pages for facts, 1 Indra pages, 0 table pages, 0 second readings, 0 mixed readings, 0 guided readings, 0 GPU renders",
                      log.call_args_list[0][0][0])
        self.assertEqual(self.fetches, [])
        self.assertEqual((self.scan / "pp/regulations/1.json").read_bytes(), before)

    def test_gpu_page_lists_may_be_keys_or_queue_entries(self):
        path = self.base / "list.json"
        path.write_text(json.dumps(["a_1_2000:p1", {"page_key": "b_2_2001:p22", "bpk_id": 2}]))
        self.assertEqual(rp.load_gpu_pages(path), {"a_1_2000:p1", "b_2_2001:p22"})
        path.write_text(json.dumps(["nonsense"]))
        with self.assertRaises(ValueError):
            rp.load_gpu_pages(path)
        self.assertEqual(rp.load_gpu_pages(None), set())


if __name__ == "__main__":
    unittest.main()
