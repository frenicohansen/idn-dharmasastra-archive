import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from idn_dharmasastra_archive.ocr import export as exporter
from idn_dharmasastra_archive.ocr import tiered as pipeline
from idn_dharmasastra_archive.ocr.router_ml import LinearRouter

NATIVE = "Pasal 1\nDalam peraturan ini yang dimaksud dengan daerah adalah daerah kabupaten."
FRAGMENTED = "\n".join(["Pen yesu aian pen siu n pok ok sebagaim an a dim ak su d dalam Pasal 2 dit et apk an den gan Kepu t u san"] * 12)
SCAN_TEXT = "Pasal 2\nPemerintah daerah menyelenggarakan urusan pemerintahan daerah kabupaten sesuai dengan peraturan yang berlaku."


def reading(text):
    return {"markdown": text, "lines": [{"text": line, "conf": 0.99} for line in text.splitlines()],
            "blocks": [{"label": "Text", "text": text, "bbox": [0, 0, 100, 100]}]}


def entry(file_id="perda-kab-contoh_1_1990", fmt="pdf", bpk_id=7):
    return {"id": file_id, "bpk_id": bpk_id, "format": fmt, "sha256": "a" * 64, "part": 1, "inner": None,
            "archive_url": f"https://archive.org/download/item/{file_id}.{fmt}"}


class TieredPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        (self.out / "regulations").mkdir()
        self.args = argparse.Namespace(local_dir=self.out, out=self.out, fetch=False)

    def convert(self, pages, rasters, readings, item=None):
        calls = []

        def indra(path, numbers, args):
            calls.append(numbers)
            return {n: reading(readings[n]) for n in numbers if n in readings}, []

        with patch.multiple(pipeline, source_file=lambda *a: self.out / "x.pdf",
                            pdf_page_count=lambda path: len(pages),
                            poppler_pages=lambda path, count: pages,
                            raster_coverage=lambda path, count: dict(enumerate(rasters, 1)),
                            run_indra=indra):
            return pipeline.convert_file(item or entry(), 1990, self.args), calls

    def record(self, file, bpk_id=7):
        record = {"schema_version": 2, "bpk_id": bpk_id, "files": [file]}
        pipeline.summarize(record)
        (self.out / "regulations" / f"{bpk_id}.json").write_text(json.dumps(record))
        return record

    def test_born_digital_pages_never_reach_indra(self):
        file, calls = self.convert([NATIVE, NATIVE], [0.0, 0.1], {})
        self.assertEqual(calls, [])
        self.assertEqual([(p["tier"], p["selected_engine"], p["status"]) for p in file["pages"]],
                         [(1, "poppler", "auto_accepted")] * 2)
        self.assertEqual([node["label"] for node in file["outline"]], ["Pasal 1", "Pasal 1"])

    def test_a_text_layer_with_split_words_is_read_by_indra_though_no_scan_covers_the_page(self):
        file, calls = self.convert([NATIVE, FRAGMENTED], [0.0, 0.0], {2: SCAN_TEXT})
        self.assertEqual(calls, [[2]])
        first, second = file["pages"]
        self.assertEqual((first["tier"], first["quality"]["router"], first["quality"]["route"]),
                         (1, "ml_native", "accept_native"))
        self.assertEqual((second["tier"], second["selected_engine"]), (2, "indra_tiny"))
        self.assertIn("poppler", second["candidates"])

    def test_only_scanned_pages_are_read_and_rejects_are_queued(self):
        table = "Rp. 100\nRp. 200\nRp. 300"
        file, calls = self.convert([NATIVE, "", ""], [0.0, 1.0, 1.0], {2: SCAN_TEXT, 3: table})
        self.assertEqual(calls, [[2, 3]])
        self.assertEqual([p["tier"] for p in file["pages"]], [1, 2, 3])
        self.assertEqual(file["pages"][2]["status"], "tier3_queued")
        record = self.record(file)
        self.assertEqual(record["status"], "tier3_queued")
        queue = pipeline.queue_entries([record])
        self.assertEqual([(e["page_key"], e["route"]) for e in queue],
                         [("perda-kab-contoh_1_1990:p3", "escalate_hard_page")])

    def test_local_defaults_to_ml_and_scores_furniture_per_pdf(self):
        long_pdf, short_pdf = entry(), entry("perda-kab-contoh_1_1990_2")
        sizes = {long_pdf["id"]: 5, short_pdf["id"]: 2}
        scan = reading(SCAN_TEXT)
        scan["lines"][0]["box"] = [10, 5, 25, 15]
        scan["lines"][1]["box"] = [5, 45, 80, 55]
        lm, _ = pipeline.load_packaged_router()
        model = LinearRouter(["furniture_line_frac"], [0], [1], [4], -1, 0.6)

        args = ["local", "input.yaml", "--out", str(self.out), "--indra", "indra-ocr"]
        with patch.multiple(
            pipeline, select_mappings=lambda paths: {7: [long_pdf, short_pdf]},
            capture=lambda *a, **k: "indra-ocr 1.3.1", source_file=lambda item, *a: Path(item["id"]),
            pdf_page_count=lambda path: sizes[path.name],
            poppler_pages=lambda path, count: [NATIVE, *([""] * (count - 1))],
            raster_coverage=lambda path, count: {n: float(n > 1) for n in range(1, count + 1)},
            run_indra=lambda path, numbers, args: ({n: scan for n in numbers}, []),
        ), patch.object(pipeline.shutil, "which", return_value="/usr/bin/tool"), \
                patch.object(pipeline, "load_packaged_router", return_value=(lm, model)) as load, \
                patch.object(pipeline, "furniture_line_indices", wraps=pipeline.furniture_line_indices) as furniture, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(pipeline.main(args), 0)
        load.assert_called_once_with()
        self.assertEqual(sorted(len(call.args[0]) for call in furniture.call_args_list), [1, 4])
        first, second = next(pipeline.iter_records(self.out))["files"]
        self.assertEqual([item["tier"] for item in first["pages"]], [1, 3, 3, 3, 3])
        self.assertEqual([item["tier"] for item in second["pages"]], [1, 2])
        self.assertEqual(first["pages"][1]["quality"], {
            "router": "ml", "route": "escalate_hard_page", "score": 0.73106,
            "threshold": 0.6, "reasons": ["ml_router_flagged"],
        })
        self.assertEqual(second["pages"][1]["quality"], {
            "router": "ml", "route": "accept_local_ocr", "score": 0.26894, "threshold": 0.6, "reasons": [],
        })
        self.assertEqual(first["pages"][1]["candidates"]["indra_tiny"], scan)

    def test_unread_page_fails_and_unknown_format_is_recorded(self):
        file, _ = self.convert([""], [1.0], {})
        self.assertEqual(file["pages"][0]["status"], "failed")
        office = pipeline.convert_file(entry(fmt="zip"), 1990, self.args)
        self.assertEqual((office["status"], office["pages"]), ("unsupported", []))
        self.assertEqual(self.record(office)["status"], "incomplete")

    def test_queue_puts_hard_pages_first_and_alternates_regulations(self):
        def record(bpk_id, routes):
            pages = [{"page": n, "status": "tier3_queued", "quality": {"route": r, "reasons": []}}
                     for n, r in enumerate(routes, 1)]
            return {"bpk_id": bpk_id, "files": [{**entry(f"perda_{bpk_id}_1990"), "pages": pages}]}

        hard, retry = "escalate_hard_page", "retry_contrast"
        queue = pipeline.queue_entries([record(1, [retry, hard, hard]), record(2, [hard])])
        self.assertEqual([e["page_key"] for e in queue],
                         ["perda_1_1990:p2", "perda_2_1990:p1", "perda_1_1990:p3", "perda_1_1990:p1"])

    def test_merge_keeps_cpu_reading_and_follows_the_guard(self):
        ocr = "retribusi daerah kabupaten\nRp. 100\nretribusi daerah kabupaten\nRp. 200\npasar\nRp. 300"
        table = ("<table><tr><th>Jenis</th><th>Tarif</th></tr>"
                 "<tr><td>retribusi daerah kabupaten</td><td>Rp. 100</td></tr>"
                 "<tr><td>retribusi daerah kabupaten</td><td>Rp. 200</td></tr>"
                 "<tr><td>pasar</td><td>Rp. 900</td></tr></table>")
        cases = {"needs_review": table, "reject_fallback_to_ocr": "> **Note**: I am unable to read this."}
        for status, vlm in cases.items():
            with self.subTest(status=status):
                file, _ = self.convert([""], [1.0], {1: ocr})
                self.record(file)
                key = "perda-kab-contoh_1_1990:p1"
                self.assertEqual(pipeline.merge_vlm(self.out, {key: vlm}, set()), 1)
                record = next(pipeline.iter_records(self.out))
                page = record["files"][0]["pages"][0]
                self.assertEqual(page["vlm_guard"]["status"], status)
                self.assertEqual(page["candidates"]["indra_tiny"]["markdown"], ocr)
                self.assertEqual(page["candidates"]["lightonocr_2_1b"]["text"], vlm)
                rejected = status == "reject_fallback_to_ocr"
                self.assertEqual(page["selected_engine"], "indra_tiny" if rejected else "lightonocr_2_1b")
                self.assertEqual(page["status"], "needs_review")
                self.assertEqual(any("table" in b for b in page["blocks"]), not rejected)
                self.assertEqual(record["tier_summary"]["tier3_merged"], 1)
                self.assertEqual(json.loads((self.out / "tier3_queue.json").read_text()), [])

    def test_prose_wrapping_before_an_amount_is_not_a_detached_value(self):
        prose = ("Realisasi pendapatan negara tahun anggaran sebesar\n"
                 "Rp1.000.000 (satu juta rupiah);\nbelanja negara sebesar\nRp2.000.000 (dua juta rupiah).")
        wrapped = pipeline.assess_page(prose, source="native", year=2017)
        self.assertNotIn("detached_currency_values", wrapped["reasons"])
        self.assertNotEqual(wrapped["route"], "escalate_hard_page")
        detached = prose + "\nRp. 100.000,-\nRp. 200.000"
        self.assertIn("detached_currency_values",
                      pipeline.assess_page(detached, source="native", year=2017)["reasons"])

    def test_vlm_blocks_drop_markup_and_keep_words(self):
        blocks = pipeline.vlm_blocks("![image](a.png)\n# BAB I\n**Pasal 1**\njang berhak")
        self.assertEqual([b["text"] for b in blocks], ["BAB I", "Pasal 1", "jang berhak"])

    def test_vlm_blocks_drop_inline_tags_the_model_writes(self):
        raw = '<div style="text-align: center;">\n  <strong>PRESIDEN</strong><br/>\n  <strong>REPUBLIK INDONESIA</strong>\n</div>\n\nPasal 1 <small>(1)</small> jang berhak'
        for block in pipeline.vlm_blocks(raw):
            self.assertNotRegex(block["text"], r"</?(?:strong|small|br|div)")
        self.assertIn("Pasal 1 (1) jang berhak", [" ".join(b["text"].split()) for b in pipeline.vlm_blocks(raw)])

    def test_vlm_blocks_unwrap_latex_boxes_the_model_writes_around_stamps(self):
        raw = "$\\boxed{6}$\n$\\boxed{\\text{CS}}$ Dipindai dengan CamScanner\nPasal 1"
        text = " ".join(b["text"] for b in pipeline.vlm_blocks(raw))
        self.assertEqual("6 CS Dipindai dengan CamScanner Pasal 1", " ".join(text.split()))

    def test_merged_vlm_table_with_spans_and_line_breaks_exports_one_chunk_per_row(self):
        ocr = "Kelas\nTarif\nRp. 100\nRp. 200"
        vlm = ('<div style="text-align: center;">\n  ![image](image_1.png)\n</div>\n\n'
               "<table><thead><tr><th>Kelas</th><th>Tarif</th></tr></thead><tbody>"
               '<tr><td rowspan="2">Sewa<br/>kios</td><td>Rp. 100</td></tr>'
               "<tr><td>Rp. 200</td></tr>"
               '<tr><td colspan="2">Jumlah</td></tr></tbody></table>')
        file, _ = self.convert([""], [1.0], {1: ocr})
        self.record(file)
        key = "perda-kab-contoh_1_1990:p1"
        self.assertEqual(pipeline.merge_vlm(self.out, {key: vlm}, set()), 1)
        record = next(pipeline.iter_records(self.out))
        page = record["files"][0]["pages"][0]
        self.assertEqual(page["candidates"]["indra_tiny"]["markdown"], ocr)
        self.assertEqual(page["candidates"]["lightonocr_2_1b"]["text"], vlm)
        self.assertEqual(page["selected_engine"], "lightonocr_2_1b")
        table = next(b["table"] for b in page["blocks"] if "table" in b)
        self.assertEqual(table["rows"][1][0]["text"], "Sewa kios")
        rows = [i for i in exporter.regulation_records(record) if i["kind"] == "table_row"]
        self.assertEqual([[f["value"] for f in row["fields"]] for row in rows],
                         [["Sewa kios", "Rp. 100"], ["Sewa kios", "Rp. 200"], ["Jumlah", "Jumlah"]])
        self.assertFalse(any("<br" in row["text"] for row in rows))

    def test_a_read_cut_by_the_loop_stop_falls_back_to_the_cpu_reading(self):
        ocr = "Pasal 1\nretribusi daerah"
        file, _ = self.convert([""], [1.0], {1: ocr})
        self.record(file)
        key = "perda-kab-contoh_1_1990:p1"
        self.assertEqual(pipeline.merge_vlm(self.out, {key: ocr}, set(), frozenset({key})), 1)
        page = next(pipeline.iter_records(self.out))["files"][0]["pages"][0]
        self.assertEqual(page["vlm_guard"]["flags"], ["vlm_repetition_loop"])
        self.assertTrue(page["candidates"]["lightonocr_2_1b"]["loop_stopped"])
        self.assertEqual((page["selected_engine"], page["status"]), ("indra_tiny", "needs_review"))

    def test_iter_records_streams_in_numeric_id_order_and_parses_lazily(self):
        for bpk_id in (10, 9):
            file, _ = self.convert([NATIVE], [0.0], {})
            self.record(file, bpk_id=bpk_id)
        (self.out / "regulations" / "100.json").write_text("{not json")
        records = pipeline.iter_records(self.out)
        self.assertIs(iter(records), records)
        self.assertEqual([next(records)["bpk_id"], next(records)["bpk_id"]], [9, 10])
        with self.assertRaises(ValueError):
            next(records)

    def test_the_queue_is_built_from_a_stream_of_records(self):
        table = "Rp. 100\nRp. 200\nRp. 300"
        for bpk_id in (3, 4):
            item = entry(f"perda-kab-contoh_{bpk_id}_1990", bpk_id=bpk_id)
            file, _ = self.convert([NATIVE, "", ""], [0.0, 1.0, 1.0], {2: SCAN_TEXT, 3: table}, item)
            self.record(file, bpk_id=bpk_id)
        queue = pipeline.write_queue(self.out)
        self.assertEqual([(entry["bpk_id"], entry["page"]) for entry in queue], [(3, 3), (4, 3)])
        self.assertEqual(json.loads((self.out / "tier3_queue.json").read_text()), queue)

    def test_bundle_renders_pages_concurrently_but_lists_them_in_queue_order(self):
        queue = [{"page_key": f"f{n}:p1", "file_id": f"f{n}", "page": 1, "sha256": "a" * 64,
                  "archive_url": f"https://archive.org/download/item/f{n}.pdf"} for n in range(5)]

        def render(command, timeout):
            Path(command[-1]).with_suffix(".png").write_bytes(Path(command[-1]).name.encode())

        args = argparse.Namespace(local_dir=self.out, out=self.out, fetch=False, workers=3,
                                  max_tier3_bundle_pages=4)
        target = self.out / "bundle.zip"
        with patch.multiple(pipeline, source_file=lambda *a: self.out / "x.pdf", capture=render):
            self.assertEqual(pipeline.export_bundle(target, queue, args), 4)
        with zipfile.ZipFile(target) as bundle:
            listing = json.loads(bundle.read("tier3_queue.json"))
            self.assertEqual([item["image"] for item in listing], [f"pages/f{n}_p1.png" for n in range(4)])
            self.assertEqual([bundle.read(item["image"]) for item in listing], [f"f{n}_p1".encode() for n in range(4)])

    def saved_page(self, number):
        return next(pipeline.iter_records(self.out))["files"][0]["pages"][number - 1]

    def test_reroute_dequeues_a_page_the_router_no_longer_rejects(self):
        file, _ = self.convert([NATIVE, "", ""], [0.0, 1.0, 1.0], {2: SCAN_TEXT, 3: SCAN_TEXT})
        file["pages"][2].update(tier=3, status="tier3_queued",
                                quality={"route": "retry_contrast", "reasons": ["high_oov"], "metrics": {}})
        self.record(file)
        summary = pipeline.reroute(self.out, router="rules")
        page = self.saved_page(3)
        self.assertEqual((page["tier"], page["selected_engine"], page["status"]), (2, "indra_tiny", "auto_accepted"))
        self.assertEqual(page["quality"]["route"], "accept_local_ocr")
        self.assertEqual((summary["updated_regulations"], summary["dequeued_pages"], summary["newly_queued_pages"]),
                         (1, 1, 0))
        self.assertEqual((summary["before"]["tier3_queued"], summary["after"]["tier3_queued"]), (1, 0))
        self.assertEqual(next(pipeline.iter_records(self.out))["status"], "auto_accepted")
        self.assertEqual(json.loads((self.out / "tier3_queue.json").read_text()), [])

    def test_reroute_requeues_a_page_the_router_now_rejects(self):
        file, _ = self.convert([""], [1.0], {1: SCAN_TEXT})
        self.record(file)
        rejecting = {"route": "escalate_hard_page", "reasons": ["table_candidate"], "metrics": {}}
        with patch.object(pipeline, "assess_page", return_value=rejecting):
            summary = pipeline.reroute(self.out, router="rules")
        self.assertEqual((summary["newly_queued_pages"], summary["dequeued_pages"]), (1, 0))
        self.assertEqual(self.saved_page(1)["status"], "tier3_queued")
        self.assertEqual([item["page_key"] for item in json.loads((self.out / "tier3_queue.json").read_text())],
                         ["perda-kab-contoh_1_1990:p1"])

    def test_reroute_promotes_a_scan_to_tier_1_and_rebuilds_its_view(self):
        file, _ = self.convert([NATIVE], [0.8], {1: SCAN_TEXT})
        self.assertEqual((file["pages"][0]["tier"], file["pages"][0]["selected_engine"]), (2, "indra_tiny"))
        self.record(file)
        with patch.object(pipeline, "RASTER_THRESHOLD", 0.9):
            summary = pipeline.reroute(self.out, router="rules")
        page = self.saved_page(1)
        self.assertEqual((page["tier"], page["selected_engine"], page["status"]), (1, "poppler", "auto_accepted"))
        self.assertIn("indra_tiny", page["candidates"])
        self.assertEqual(page["markdown"], NATIVE)
        self.assertEqual((summary["before"]["tier2"], summary["after"]["tier1"]), (1, 1))

    def test_reroute_keeps_merged_vlm_and_failed_pages_as_saved(self):
        table = "Rp. 100\nRp. 200\nRp. 300"
        file, _ = self.convert([NATIVE, "", ""], [0.8, 1.0, 1.0], {1: SCAN_TEXT, 2: table})
        self.record(file)
        self.assertEqual(pipeline.merge_vlm(self.out, {"perda-kab-contoh_1_1990:p2": "retribusi daerah"}, set()), 1)
        saved = json.loads((self.out / "regulations" / "7.json").read_text())
        self.assertEqual(saved["files"][0]["pages"][2]["status"], "failed")
        with patch.object(pipeline, "RASTER_THRESHOLD", 0.9):
            summary = pipeline.reroute(self.out, router="rules")
        self.assertEqual((summary["updated_regulations"], summary["preserved_vlm_pages"]), (1, 1))
        pages = json.loads((self.out / "regulations" / "7.json").read_text())["files"][0]["pages"]
        self.assertEqual(pages[0]["selected_engine"], "poppler")
        self.assertEqual(pages[1:], saved["files"][0]["pages"][1:])
        self.assertEqual(pages[1]["selected_engine"], pipeline.VLM)

    def test_reroute_leaves_a_native_page_that_has_no_scan_and_counts_it(self):
        file, _ = self.convert([NATIVE], [0.0], {})
        self.record(file)
        with patch.object(pipeline, "RASTER_THRESHOLD", 0.0):
            summary = pipeline.reroute(self.out, router="rules")
        self.assertEqual((summary["updated_regulations"], summary["needs_ocr_pages"]), (0, 1))
        self.assertEqual(self.saved_page(1)["tier"], 1)

    def test_reroute_carries_the_article_number_from_the_cpu_reading_of_a_merged_page(self):
        def scan(number, engines):
            return {"page": number, "tier": 3, "selected_engine": engines[-1], "status": "needs_review",
                    "quality": None, "raster_axis_coverage": 1.0,
                    "candidates": {name: reading(SCAN_TEXT.replace("2", str(number + 1))) if name == "indra_tiny"
                                   else {"text": "Pasal 1"} for name in engines}}

        merged, next_page = scan(1, ["indra_tiny", pipeline.VLM]), scan(2, ["indra_tiny"])
        next_page.update(tier=2, status="auto_accepted")
        stats = pipeline.reroute_file({**entry(), "pages": [merged, next_page]})
        self.assertEqual(stats["preserved_vlm_pages"], 1)
        self.assertEqual(next_page["quality"]["route"], "accept_local_ocr")


if __name__ == "__main__":
    unittest.main()
