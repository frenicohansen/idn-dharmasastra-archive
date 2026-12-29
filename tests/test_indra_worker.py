import argparse
import sys
import tempfile
import textwrap
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.read import indra
from idn_dharmasastra_archive.ocr.read.indra_worker import IndraPool, WorkerError, read_page

# A stand-in that speaks the worker protocol without Indra. MODE picks its behavior.
FAKE = textwrap.dedent('''
    import json, os, sys, time
    mode = sys.argv[1]
    if mode == "never_ready":
        sys.exit("model files missing")
    print(json.dumps({"ready": "indra-ocr 1.3.1"}), flush=True)
    served = 0
    for line in sys.stdin:
        served += 1
        if mode == "die_on_second" and served == 2:
            os._exit(1)
        if mode == "hang":
            time.sleep(60)
        if mode == "garbage":
            print("not json", flush=True)
            continue
        images = json.loads(line)["images"]
        reading = lambda n: {"markdown": f"{os.getpid()}:{served}", "lines": [], "blocks": []}
        print(json.dumps({"pages": {n: reading(n) for n in images if n != "9"},
                          "errors": [f"page {n}: unreadable" for n in images if n == "9"]}), flush=True)
''')


class PoolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.script = Path(temp.name) / "fake_worker.py"
        self.script.write_text(FAKE)

    def pool(self, mode="ok", size=1, timeout=20):
        pool = IndraPool([sys.executable, str(self.script), mode], size, timeout)
        self.addCleanup(pool.close)
        return pool

    def test_one_worker_serves_many_requests(self):
        pool = self.pool()
        first, _ = pool.read({3: Path("a.ppm")})
        second, errors = pool.read({4: Path("b.ppm"), 9: Path("c.ppm")})
        (pid, count), (pid_again, count_again) = (first[3]["markdown"].split(":"), second[4]["markdown"].split(":"))
        self.assertEqual((pid, count, count_again), (pid_again, "1", "2"))
        self.assertEqual((set(second), errors), ({4}, ["page 9: unreadable"]))
        self.assertEqual(pool.started, 1)

    def test_concurrent_requests_never_exceed_the_pool_size(self):
        pool = self.pool(size=2)
        results = []
        threads = [threading.Thread(target=lambda n=n: results.append(pool.read({n: Path("x.ppm")})))
                   for n in range(1, 7)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(results), 6)
        pids = {reading["markdown"].split(":")[0] for readings, _ in results for reading in readings.values()}
        self.assertLessEqual(len(pids), 2)
        self.assertLessEqual(pool.started, 2)

    def test_a_worker_that_dies_is_replaced_by_the_next_request(self):
        pool = self.pool("die_on_second")
        pool.read({1: Path("a.ppm")})
        with self.assertRaises(WorkerError):
            pool.read({2: Path("b.ppm")})
        readings, _ = pool.read({3: Path("c.ppm")})
        self.assertEqual(readings[3]["markdown"].split(":")[1], "1")
        self.assertTrue(pool.usable)

    def test_workers_that_never_start_make_the_pool_give_up(self):
        pool = self.pool("never_ready")
        for _ in range(IndraPool.MAX_STARTUP_FAILURES):
            with self.assertRaisesRegex(WorkerError, "model files missing"):
                pool.read({1: Path("a.ppm")})
        self.assertFalse(pool.usable)
        with self.assertRaisesRegex(WorkerError, "unavailable"):
            pool.read({1: Path("a.ppm")})

    def test_bad_replies_and_timeouts_raise_worker_error(self):
        with self.assertRaises(WorkerError):
            self.pool("garbage").read({1: Path("a.ppm")})
        with self.assertRaises(WorkerError):
            self.pool("hang", timeout=1).read({1: Path("a.ppm")})


@dataclass
class _Line:
    text: str
    conf: float
    box: tuple = (0, 0, 10, 10)
    words: list | None = None


LATIN = "Pasal 1 Dalam peraturan ini yang dimaksud dengan daerah adalah"


class _Page:
    def __init__(self, conf, rotation=0, vertical=False, source="engine", text=LATIN):
        self.lines = [_Line(text, conf)] if conf is not None else []
        self.rotation, self.skew, self.vertical, self.source, self.note = rotation, 0.5, vertical, source, "bad"
        self.markdown, self.blocks = f"read at {conf}", []


class _Converter:
    """Reads a page at one confidence, and upside down (``rotation=180``) at another; counts the readings."""

    def __init__(self, plain, upside_down, rotation=0, vertical=False, text=LATIN):
        self.plain, self.upside_down, self.rotation, self.vertical, self.text, self.calls = (
            plain, upside_down, rotation, vertical, text, [])

    def ocr(self, gray, rotation=None):
        self.calls.append(rotation)
        if rotation == 180:
            return _Page(self.upside_down, rotation=180, text=self.text)
        return _Page(self.plain, rotation=self.rotation, vertical=self.vertical)


class ReadPageTests(unittest.TestCase):
    def read(self, converter):
        turn = {}
        return read_page(converter, object(), turn), turn

    def test_a_confident_page_is_read_once(self):
        converter = _Converter(0.97, 0.99)
        reading, turn = self.read(converter)
        self.assertEqual((converter.calls, reading["markdown"], turn), ([None], "read at 0.97", {"rotation": 0, "skew": 0.5, "vertical": False}))

    def test_an_upside_down_page_is_read_again_and_the_better_reading_kept(self):
        converter = _Converter(0.68, 0.88)
        reading, turn = self.read(converter)
        self.assertEqual((converter.calls, reading["markdown"], turn["rotation"]), ([None, 180], "read at 0.88", 180))

    def test_an_upright_page_of_low_confidence_keeps_its_reading(self):
        for upside_down in (0.4, 0.70, 0.72):   # worse, or better by less than the gain
            converter = _Converter(0.68, upside_down)
            reading, turn = self.read(converter)
            self.assertEqual((converter.calls, reading["markdown"], turn["rotation"]), ([None, 180], "read at 0.68", 0))

    def test_a_better_reading_that_is_not_clear_latin_script_is_not_taken(self):
        for text in ("条約第一条の規定により、締約国は次のとおり合意した" * 2, "Pasal 1", "ءذا نشأ أي نزاع بين الطرفين المتعاقدين"):
            converter = _Converter(0.5, 0.9, text=text)
            reading, turn = self.read(converter)
            self.assertEqual((reading["markdown"], turn["rotation"]), ("read at 0.5", 0), text)
        converter = _Converter(0.5, 0.65)   # Latin and better, but not confident enough to be real text
        self.assertEqual(self.read(converter)[0]["markdown"], "read at 0.5")

    def test_pages_indra_turned_or_found_vertical_are_not_read_again(self):
        for converter in (_Converter(0.5, 0.9, rotation=90), _Converter(0.5, 0.9, vertical=True)):
            self.read(converter)
            self.assertEqual(converter.calls, [None])

    def test_a_page_indra_cannot_read_is_an_error(self):
        class Broken(_Converter):
            def ocr(self, gray, rotation=None):
                return _Page(None, source="error")

        with self.assertRaises(ValueError):
            self.read(Broken(0, 0))


class RunIndraTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(indra_pool=None)

    def run_with(self, pool, cold=None):
        self.args.indra_pool = pool
        cold = cold or ({}, [])
        with patch.object(indra, "render_page", side_effect=lambda path, number, temp, png: temp / f"p{number}.ppm"), \
                patch.object(indra, "run_indra_cli", return_value=cold) as cli:
            return indra.run_indra(Path("x.pdf"), [1, 2], self.args), cli

    def test_without_a_pool_the_cli_reads_every_page(self):
        (readings, errors), cli = self.run_with(None, ({1: "cli"}, ["cold"]))
        self.assertEqual((readings, errors), ({1: "cli"}, ["cold"]))
        cli.assert_called_once()
        self.assertEqual(cli.call_args.args[1], [1, 2])

    def test_warm_readings_skip_the_cli_and_invalid_pages_are_reported(self):
        good = {"markdown": "m", "lines": [], "blocks": []}

        class Pool:
            size, usable = 1, True

            def read(self, images, edits_out=None):
                (number,) = images
                return ({number: good} if number == 1 else {number: {"markdown": "m", "lines": 5, "blocks": []}}), []

        (readings, errors), cli = self.run_with(Pool())
        self.assertEqual(readings, {1: good})
        self.assertEqual(errors, ["Indra page 2 has invalid blocks or lines"])
        cli.assert_not_called()

    def test_pages_a_failed_worker_cannot_read_fall_back_to_the_cli(self):
        class Pool:
            size, usable = 1, True

            def read(self, images, edits_out=None):
                raise WorkerError("worker stopped")

        (readings, _), cli = self.run_with(Pool(), ({1: "cli1", 2: "cli2"}, []))
        self.assertEqual(readings, {1: "cli1", 2: "cli2"})
        self.assertEqual(cli.call_args.args[1], [1, 2])


if __name__ == "__main__":
    unittest.main()
