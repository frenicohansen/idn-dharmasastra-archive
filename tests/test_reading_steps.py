"""A new reading must survive collection, retry merging and process JSON without another field list."""
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from idn_dharmasastra_archive.ocr import convert
from idn_dharmasastra_archive.ocr.convert import pass_jobs, readings


class ReadingResults(unittest.TestCase):
    def task(self, directory):
        return {"pdf": "unused.pdf", "file_id": "f", "pages_dir": directory,
                "pages": [{"page": 1, "facts": False, "saved": None, "gpu": False}]}

    def run_step(self, step, directory):
        # These tests exercise lifecycle handling rather than a particular image library.
        with patch.dict("sys.modules", {"cv2": SimpleNamespace(), "numpy": SimpleNamespace()}), \
                patch.object(readings, "READINGS", (step,)):
            return readings.read_chunk(self.task(directory))

    def test_every_listed_step_survives_collection_merge_and_json(self):
        for listed in readings.READINGS:
            with self.subTest(step=listed.__name__), tempfile.TemporaryDirectory() as directory:
                name = listed.__name__

                def step(page):
                    page.result[name] = {"raw": ["an unchanged reading", 12]}

                chunk = self.run_step(step, directory)
                pool = SimpleNamespace(map=lambda *args, **kwargs: [chunk])
                spec = {"out": directory, "workers": 1, "regulations": {
                    "7": {"f": {"pdf": "unused.pdf", "pages": {"1": {"facts": False}}}}}}
                with patch.object(convert.concurrent.futures, "ProcessPoolExecutor") as executor, \
                        patch.object(convert, "read_chunk"), \
                        patch.object(convert.page_facts, "poppler_version", return_value="test"):
                    executor.return_value.__enter__.return_value = pool
                    outcome = convert.read_spec(spec)["7"]
                merged = pass_jobs.merge_outcome({}, outcome)
                restored = pass_jobs.outcome_from_json(json.loads(json.dumps(pass_jobs.outcome_to_json(merged))))
                self.assertEqual({1: {"raw": ["an unchanged reading", 12]}}, restored["f"][name])

    def test_every_listed_step_discards_all_results_at_the_page_failure_boundary(self):
        for listed in readings.READINGS:
            with self.subTest(step=listed.__name__), tempfile.TemporaryDirectory() as directory:
                def step(page):
                    page.result[listed.__name__] = {"partial": True}
                    page.result["another_reading"] = "earlier result"
                    raise RuntimeError("failed reading")

                result = self.run_step(step, directory)["pages"][1]
                self.assertEqual({"errors": ["f page 1: RuntimeError: failed reading"]}, result)

    def test_a_failed_gpu_move_does_not_deliver_the_turn(self):
        chunk = {"pages": {1: {"errors": ["render failed"], "turn": 90}}, "seconds": {}}
        pool = SimpleNamespace(map=lambda *args, **kwargs: [chunk])
        with tempfile.TemporaryDirectory() as directory:
            spec = {"out": directory, "workers": 1, "regulations": {
                "7": {"f": {"pdf": "unused.pdf", "pages": {"1": {"facts": False}}}}}}
            with patch.object(convert.concurrent.futures, "ProcessPoolExecutor") as executor, \
                    patch.object(convert.page_facts, "poppler_version", return_value="test"):
                executor.return_value.__enter__.return_value = pool
                got = convert.read_spec(spec)["7"]["f"]
        self.assertEqual(({}, set(), ["render failed"]), (got["turn"], got["png"], got["errors"]))

    def test_a_new_job_reaches_the_page_and_resumes_without_another_job_list(self):
        item = {"entry": {}, **{name: [] for name in pass_jobs.JOBS}, "extra_reading": [2]}
        self.assertTrue(convert.page_jobs(item, {})["2"]["extra_reading"])
        self.assertEqual([2], pass_jobs.remaining({"f": item}, {})["f"]["extra_reading"])
        got = {"f": {**pass_jobs.empty_outcome(), "extra_reading": {2: {"raw": "reading"}}}}
        pass_jobs.check_outcome({"f": item}, got)
        self.assertIsNone(pass_jobs.remaining({"f": item}, got))
        got["f"]["extra_reading"][3] = {"raw": "unplanned"}
        with self.assertRaisesRegex(ValueError, "results for pages that were not planned"):
            pass_jobs.check_outcome({"f": item}, got)

    def test_old_checkpoints_supply_defaults_for_later_readings(self):
        old = {"f": {"indra": {}, "ruled": {}, "facts": {}, "poppler": None, "png": [], "errors": []}}
        self.assertEqual({"f": pass_jobs.empty_outcome()}, pass_jobs.outcome_from_json(old))


if __name__ == "__main__":
    unittest.main()
