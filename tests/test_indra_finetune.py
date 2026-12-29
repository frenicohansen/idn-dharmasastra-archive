import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "scripts" / "indra_finetune"


def load(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(f"indra_ft_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    import numpy as np
except ImportError:  # the fine-tune tools run in their own environment, not in the archiver's
    np = None


@unittest.skipIf(np is None, "numpy is not installed")
class ShardTests(unittest.TestCase):
    def test_shard_round_trip_keeps_images_ids_and_meta(self):
        data_io = load("data_io")
        items = [
            dict(img=np.arange(96 * w, dtype=np.uint8).reshape(96, w), ids=list(range(1, n + 1)), meta=dict(text="x" * n, retain=n == 2))
            for w, n in ((40, 2), (64, 5))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.npz"
            data_io.write_shard(path, items)
            back = data_io.read_shard(path)
        self.assertEqual(len(back), 2)
        for before, after in zip(items, back):
            self.assertTrue((before["img"] == after["img"]).all())
            self.assertEqual(before["ids"], after["ids"])
            self.assertEqual(before["meta"], after["meta"])


@unittest.skipIf(np is None, "numpy is not installed")
@unittest.skipIf(np is None, "numpy is not installed")
class TrainingHelperTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch is not installed")
        self.finetune = load("finetune")

    def test_edit_distance(self):
        edit = self.finetune.edit
        self.assertEqual(edit([1, 2, 3], [1, 2, 3]), 0)
        self.assertEqual(edit([1, 2, 3], [1, 3]), 1)
        self.assertEqual(edit([], [1, 2]), 2)

    def test_greedy_ctc_decode_collapses_repeats_and_blanks(self):
        import torch

        logits = torch.zeros(1, 7, 5)
        for t, c in enumerate([1, 1, 0, 1, 2, 2, 0]):
            logits[0, t, c] = 5.0
        self.assertEqual(self.finetune.greedy(logits, torch.tensor([7])), [[1, 1, 2]])


class ExclusionTests(unittest.TestCase):
    """The rule that keeps test laws out of training: one shared key is enough, and it spreads over the law index."""

    def setUp(self):
        import gzip

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        rows = [
            dict(file_id="a", bpk_id=1, sha="s1"),
            dict(file_id="b", bpk_id=1, sha="s2"),  # same law number as a
            dict(file_id="c", bpk_id=2, sha="s2"),  # same file bytes as b
            dict(file_id="d", bpk_id=3, sha="s3"),  # unrelated
        ]
        self.index = tmp / "law_index.jsonl.gz"
        with gzip.open(self.index, "wt") as handle:
            handle.write("".join(json.dumps(row) + "\n" for row in rows))
        self.listing = tmp / "list.json"
        self.listing.write_text(json.dumps(dict(file_ids=["a"])))
        self.excl = load("excl")

    def test_one_shared_key_spreads_to_every_file_of_the_same_law_or_bytes(self):
        out = self.excl.load(self.listing, index=self.index)
        for file_id, bpk in (("a", 1), ("b", 1), ("c", 2)):
            self.assertTrue(out.has(file_id, bpk), file_id)
        self.assertFalse(out.has("d", 3))
        self.assertTrue(out.has(None, 2))
        self.assertTrue(out.has("zzz", None, "s1"))

    def test_check_shards_fails_on_a_hit_and_on_a_line_without_a_law_id(self):
        check = load("check_shards")
        out = self.excl.load(self.listing, index=self.index)
        clean = Path(self.tmp.name) / "clean.json"
        clean.write_text(json.dumps([dict(file_id="d", bpk_id=3)]))
        dirty = Path(self.tmp.name) / "dirty.json"
        dirty.write_text(json.dumps([dict(file_id="d", bpk_id=3), dict(file_id="x", bpk_id=2)]))
        nameless = Path(self.tmp.name) / "nameless.json"
        nameless.write_text(json.dumps([dict(text="no law")]))
        self.assertEqual(check.check(out, [str(clean)]), (1, {}, 0))
        self.assertEqual(list(check.check(out, [str(dirty)])[1]), [("x", 2)])
        self.assertEqual(check.check(out, [str(nameless)])[2], 1)


class RepositoryRuleTests(unittest.TestCase):
    def test_tools_name_no_machine_paths_and_read_them_from_the_environment(self):
        for path in TOOLS.glob("*.py"):
            text = path.read_text()
            self.assertNotIn("/home/", text, path.name)


if __name__ == "__main__":
    unittest.main()
