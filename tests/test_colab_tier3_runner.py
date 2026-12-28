import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("colab_tier3_runner", ROOT / "scripts/colab_tier3_runner.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

HEAD = "".join(f"Huruf {chr(97 + n)} mengatur ketentuan {chr(65 + n)}.\n" for n in range(12)) + "\n"
CREST = '<div style="text-align: center;">\n  ![image](image_{n}.png)\n</div>\n\n'


def encode(text):
    return list(text)


def decode(ids):
    return "".join(ids)


class LoopTests(unittest.TestCase):
    def test_a_repeated_unit_with_a_counter_is_a_loop(self):
        text = HEAD + "".join(CREST.format(n=n) for n in range(1, 30))
        onset = runner.loop_onset(text)
        self.assertIsNotNone(onset)
        self.assertLess(onset, len(text))

    def test_identical_table_rows_are_not_a_loop(self):
        rows = "<tr><td>Sewa kios</td><td>100.000,00</td><td>100.000,00</td></tr>\n" * 40
        self.assertIsNone(runner.loop_onset(HEAD + f"<table>\n{rows}</table>"))

    def test_dotted_leaders_and_short_text_are_not_a_loop(self):
        self.assertIsNone(runner.loop_onset(HEAD + "Daftar isi " + "." * 300))
        self.assertIsNone(runner.loop_onset("Cukup jelas. " * 5))

    def test_a_table_that_never_closes_is_masked_to_its_end(self):
        self.assertIsNone(runner.loop_onset(HEAD + "<table>\n" + "<tr><td>a</td><td>b</td></tr>\n" * 60))


class SettleTests(unittest.TestCase):
    LOOP = HEAD + "".join(CREST.format(n=n) for n in range(1, 40))

    def test_a_read_vllm_stopped_on_its_own_is_kept_whole(self):
        result = runner.settle(self.LOOP, list(self.LOOP), "stop", encode, decode)
        self.assertEqual((result["text"], result["loop_stopped"], result["token_cap_reached"]),
                         (self.LOOP, False, False))

    def test_a_looping_read_is_cut_forty_tokens_after_the_onset(self):
        result = runner.settle(self.LOOP, list(self.LOOP), "length", encode, decode)
        onset = runner.loop_onset(self.LOOP)
        self.assertTrue(result["loop_stopped"])
        self.assertTrue(result["token_cap_reached"])
        self.assertEqual(result["text"], self.LOOP[:onset + runner.LOOP_GRACE_TOKENS])
        self.assertEqual((result["tokens"], result["generated_tokens"], result["loop_onset_tokens"]),
                         (onset + runner.LOOP_GRACE_TOKENS, len(self.LOOP), onset))
        self.assertFalse(result["unconfirmed"])

    def test_a_read_already_short_of_the_cut_keeps_its_text(self):
        short = self.LOOP[:runner.loop_onset(self.LOOP) + 10]
        result = runner.settle(short, list(short), "repetition", encode, decode)
        self.assertEqual(result["text"], short)
        self.assertTrue(result["loop_stopped"])

    def test_a_cap_without_a_loop_is_only_capped(self):
        result = runner.settle(HEAD, list(HEAD), "length", encode, decode)
        self.assertEqual((result["token_cap_reached"], result["loop_stopped"], result["unconfirmed"]),
                         (True, False, False))

    def test_a_vllm_cut_without_a_loop_is_unconfirmed(self):
        result = runner.settle(HEAD, list(HEAD), "repetition", encode, decode)
        self.assertEqual((result["token_cap_reached"], result["loop_stopped"], result["unconfirmed"]),
                         (False, False, True))


class FakeLlm:
    """Answers each page key with a canned (text, finish_reason) per sampling mode."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def get_tokenizer(self):
        return SimpleNamespace(encode=lambda text, add_special_tokens=False: list(text),
                               decode=lambda ids, skip_special_tokens=True: "".join(ids))

    def chat(self, conversations, sampling_params, use_tqdm):
        self.calls.append((sampling_params, [c[0]["content"][0]["image_url"]["url"] for c in conversations]))
        out = []
        for conversation in conversations:
            text, reason = self.answers[(conversation[0]["content"][0]["image_url"]["url"], sampling_params)]
            out.append(SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=list(text), finish_reason=reason)]))
        return out


class ReadTests(unittest.TestCase):
    def test_a_page_vllm_cut_that_the_loop_test_does_not_confirm_is_read_again_without_the_stop(self):
        answers = {("a", "detect"): ("Pasal 1 isi", "stop"), ("b", "detect"): (HEAD, "repetition"),
                   ("b", "plain"): (HEAD + "dan seterusnya", "stop")}
        llm = FakeLlm(answers)
        with patch.object(runner, "sampling", lambda detect: "detect" if detect else "plain"):
            results = runner.read_pages(llm, {"a": "a", "b": "b"})
        self.assertEqual([call[0] for call in llm.calls], ["detect", "plain"])
        self.assertEqual(llm.calls[1][1], ["b"])
        self.assertEqual(results["b"]["text"], HEAD + "dan seterusnya")
        self.assertTrue(results["b"]["read_again"])
        self.assertNotIn("read_again", results["a"])

    def test_a_confirmed_loop_is_not_read_again(self):
        looping = SettleTests.LOOP
        llm = FakeLlm({("c", "detect"): (looping, "repetition")})
        with patch.object(runner, "sampling", lambda detect: "detect"):
            results = runner.read_pages(llm, {"c": "c"})
        self.assertEqual(len(llm.calls), 1)
        self.assertTrue(results["c"]["loop_stopped"])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        patcher = patch.object(runner, "OUTPUT", Path(temp.name) / "predictions.zip")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_checkpoint_round_trips_and_resume_skips_nothing_new(self):
        self.assertEqual(runner.resume("float32"), ({}, []))
        runner.checkpoint({"f:p1": "teks"}, {"dtype": "float32", "measurements": [{"case_id": "f:p1"}]})
        with zipfile.ZipFile(runner.OUTPUT) as archive:
            self.assertEqual(sorted(archive.namelist()), ["vlm_predictions.json", "vlm_timing.json"])
        self.assertEqual(runner.resume("float32"), ({"f:p1": "teks"}, [{"case_id": "f:p1"}]))

    def test_a_run_never_mixes_dtypes(self):
        runner.checkpoint({"f:p1": "teks"}, {"dtype": "float32", "measurements": []})
        with self.assertRaises(SystemExit):
            runner.resume("bfloat16")

    def test_dtype_defaults_to_float32_and_never_offers_float16(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "DTYPE_FILE", Path(temp) / "dtype"):
            self.assertEqual(runner.read_dtype(), "float32")
            runner.DTYPE_FILE.write_text("bfloat16\n")
            self.assertEqual(runner.read_dtype(), "bfloat16")
            runner.DTYPE_FILE.write_text("float16\n")
            with self.assertRaises(SystemExit):
                runner.read_dtype()

    def test_timing_is_what_merge_vlm_reads(self):
        measurement = dict(case_id="f:p1", token_cap_reached=False, loop_stopped=True)
        runner.checkpoint({"f:p1": "x"}, {"dtype": "float32", "measurements": [measurement]})
        with zipfile.ZipFile(runner.OUTPUT) as archive:
            timing = json.loads(archive.read("vlm_timing.json"))
        self.assertEqual([m["case_id"] for m in timing["measurements"] if m["loop_stopped"]], ["f:p1"])


if __name__ == "__main__":
    unittest.main()
