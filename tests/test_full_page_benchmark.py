import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
benchmark = importlib.import_module("full_page_benchmark")
sys.path.pop(0)


class FullPageBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.case = {"id": "test", "stratum": "native", "year": 2020,
                     "reference_text": "Pasal 1", "critical_fields": [{"id": "article", "text": "Pasal 1"}]}
        self.cases = [self.case]
        engines = {key: benchmark.score(self.case, "Pasal 1", source="native") for key in
                   ("poppler", "default-2", "default-4", "tiny-2", "tiny-4")}
        self.cache = {"reference_sha256": benchmark.reference_digest(self.cases, 300),
                      "results": [{"id": "test", "stratum": "native", "engines": engines}]}
        benchmark.SCRATCH.mkdir(exist_ok=True)

    def test_reuse_scores_external_without_running_ocr(self):
        with tempfile.TemporaryDirectory(dir=benchmark.SCRATCH) as path, patch.object(
            benchmark, "measured", side_effect=AssertionError("ran builtin")
        ):
            result = benchmark.evaluate(self.cases, {"external": {"test": "Pasal 2"}},
                                        out=Path(path), dpi=300, cache=self.cache)
        self.assertEqual(result["summary"]["poppler"]["overall"]["cer"], 0)
        self.assertEqual(result["summary"]["external"]["overall"]["exact_critical_field_accuracy"], 0)

    def test_rejects_stale_cache_and_incomplete_predictions(self):
        with tempfile.TemporaryDirectory(dir=benchmark.SCRATCH) as path:
            with self.assertRaisesRegex(ValueError, "reference digest"):
                benchmark.evaluate(self.cases, {}, out=Path(path), dpi=301, cache=self.cache)
            with self.assertRaisesRegex(ValueError, "one string per case"):
                benchmark.evaluate(self.cases, {"external": {}}, out=Path(path), dpi=300, cache=self.cache)

    def test_multiline_html_row_keeps_label_with_value(self):
        raw = "<table>\n<tr>\n  <td>BAB I</td>\n  <td>Rp. 1</td>\n</tr>\n</table>"
        field = {"row_label": "BAB I", "row_value": "Rp. 1"}
        self.assertTrue(benchmark.exact_field(field, benchmark.prediction_text(raw)))

    def test_edit_distance_handles_insertions_deletions_and_token_sequences(self):
        for reference, candidate, expected in (
            ("kitten", "sitting", 3), ("Pasal 14", "Pasal 1", 1),
            (["Pasal", "1"], ["Pasal", "11", "a"], 2), ("", "abc", 3),
            ("a" * 100 + "b", "a" * 100 + "c", 1),
        ):
            self.assertEqual(benchmark.edit_distance(reference, candidate), expected)
            self.assertEqual(benchmark.edit_distance(candidate, reference), expected)

    def test_manifest_cases_must_be_distinct_documents(self):
        manifest = json.loads((benchmark.ROOT / "docs/examples/unseen-full-page-eval.json").read_text())
        self.assertEqual(len(benchmark.load_cases(benchmark.ROOT / "docs/examples/unseen-full-page-eval.json")["cases"]), 12)
        manifest["cases"].append({**manifest["cases"][0], "id": "again"})
        with tempfile.TemporaryDirectory() as path:
            copy = Path(path) / "manifest.json"
            copy.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "duplicate document"):
                benchmark.load_cases(copy)
